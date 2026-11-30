"""The painter: a small, single-purpose U-Net that turns the raw G-buffer into a
finished frame in ONE fixed style. It is not a general image model; it only
knows this G-buffer layout and this one look, which is why it can be tiny.

The network takes the raw render targets exactly as WebGL's readPixels
hands them over (NHWC, RGBA float32), so the browser does zero reshuffling:

    t0 (1,H,W,4) = normal.xyz, depth/FAR
    t1 (1,H,W,4) = world.xyz, moon N.L * hard shadow
    t2 (1,H,W,4) = tag/10, instance hash, N.V, blade alpha at the pixel centre
    t3 (1,H,W,4) = grass-blade coverage (alpha) at the four 2x output pixels inside each pixel
    t4 (1,H,W,4) = grass-blade height fraction at the same four 2x pixels
    t5 (1,H,W,4) = base colour rgb, emissive strength
    t6 (1,H,W,4) = unshadowed local light rgb (pumpkins + moving wisps), 0
    t7 (1,H,W,4) = fog glow rgb, 0

t0..t6 are concatenated into the 28-channel v6 input (a Concat of 7 inputs: the widest the WebGPU
backend allows). t7 is the engine's closed-form, unshadowed integral of the wisp kernel along the view
ray (scene.glsl wispGlow); it joins the stem as separate parts (linear and log1p(4x)), never through a
Concat. The painter adds the shadowing, patchy density and surface interaction.

and returns (1, 2H, 2W, 4) RGBA in [0,1] (alpha = 1), ready to upload as a texture.

Division of labour: the ENGINE owns world state (what exists and where, down to
every grass blade; what it is made of; where the moving lights are); the painter
only adds expensive LIGHT: soft shadows, global
illumination, coloured volumetrics, translucency, anti-aliasing. It never invents
content. Two stages: a U-Net at the raw resolution for light and atmosphere, and a
2x head that lights the engine's blades at the output resolution.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_TAGS = 10
N_FOURIER = 12  # random directions; each gives sin + cos
AXIS_FREQS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # cycles/m along world x, y, z (sin + cos)
HI_AXIS_FREQS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)  # finer bands for the 2x head (blade spacing ~5 cm)


def fourier_basis(seed: int = 7, lo: float = 0.35, hi: float = 7.0) -> torch.Tensor:
    """Fixed random directions with log-spaced frequencies lo..hi cycles/m."""
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(N_FOURIER, 3, generator=g)
    d = d / d.norm(dim=1, keepdim=True)
    freqs = torch.logspace(math.log10(lo), math.log10(hi), N_FOURIER)
    return d * freqs[:, None] * 2 * math.pi


class SplitConv1x1(nn.Module):
    """1x1 conv over a list of feature tensors, computed as a sum of per-part
    convs. Mathematically identical to conv(cat(parts)), but the ONNX graph has
    no wide Concat: WebGPU caps storage buffers per shader stage (8 by default)
    and onnxruntime-web's Concat binds one buffer per input."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1)

    def forward(self, parts):
        out, i = None, 0
        for p in parts:
            c = p.shape[1]
            y = F.conv2d(p, self.conv.weight[:, i:i + c])
            out = y if out is None else out + y
            i += c
        assert i == self.conv.in_channels, (i, self.conv.in_channels)
        return F.relu(out + self.conv.bias.view(1, -1, 1, 1))


def conv(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2), nn.ReLU(inplace=True))


def identity_init_(conv2d: nn.Conv2d):
    """Make a same-width conv an exact identity (centre tap = 1). After a ReLU the input is
    non-negative, so conv+ReLU passes features through unchanged: adding the layer to a
    trained network does not disturb it."""
    with torch.no_grad():
        conv2d.weight.zero_(); conv2d.bias.zero_()
        k = conv2d.kernel_size[0] // 2
        for i in range(conv2d.out_channels):
            conv2d.weight[i, i, k, k] = 1.0


class Painter(nn.Module):
    def __init__(self, w0: int = 24, w1: int = 48, w2: int = 96, stem: int = 32, hi: int = 16):
        super().__init__()
        self.register_buffer("B", fourier_basis())
        self.register_buffer("B_hi", fourier_basis(seed=11, lo=2.0, hi=24.0))
        self.register_buffer("A", torch.tensor(AXIS_FREQS).view(1, -1, 1, 1, 1) * 2 * math.pi)
        self.register_buffer("A_hi", torch.tensor(HI_AXIS_FREQS).view(1, -1, 1, 1, 1) * 2 * math.pi)
        self.register_buffer("tags", torch.arange(NUM_TAGS, dtype=torch.float32).view(1, NUM_TAGS, 1, 1))
        n_feat = 4 + 1 + 1 + 3 + NUM_TAGS + 4 + 4 + 4 + 3 + 2 * N_FOURIER + 2 * 3 * len(AXIS_FREQS) + 6   # 94 (v6) + glow 3 + log glow 3 = 100
        # --- low-res U-Net: lighting, materials, atmosphere
        self.stem = SplitConv1x1(n_feat, stem)
        self.enc0 = conv(stem, w0)
        self.down1 = nn.Sequential(conv(w0, w1, 3, 2), conv(w1, w1))
        self.down2 = nn.Sequential(conv(w1, w2, 3, 2), conv(w2, w2), conv(w2, w2))
        self.up2 = nn.Sequential(conv(w2 + w1, w1, 1), conv(w1, w1))
        self.up1 = nn.Sequential(conv(w1 + w0, w0, 1), conv(w0, w0))
        self.head_lo = nn.Conv2d(w0, 3, 1)                     # base colour (logits), upsampled
        # --- 2x head: fine detail at the output resolution
        self.to_hi = nn.Conv2d(w0, hi * 4, 1)                  # -> PixelShuffle(2) -> hi channels
        n_hi = hi + 2 + 2 * N_FOURIER + 2 * 3 * len(HI_AXIS_FREQS)   # + blade alpha, blade height (2x)
        self.hi_stem = SplitConv1x1(n_hi, 24)
        # dilated 3x3: widens the detail stage's view to ~9 px so it can shape grass tufts
        self.hi_dil = nn.Sequential(nn.Conv2d(24, 24, 3, 1, padding=2, dilation=2), nn.ReLU(inplace=True))
        self.hi_conv = conv(24, hi)
        self.head_hi = nn.Conv2d(hi, 3, 1)                     # detail (logits), added to base

    @staticmethod
    def encode(pos, B, A):
        proj = torch.einsum("bchw,fc->bfhw", pos, B)
        b, _, h, w = pos.shape
        axis = (pos.unsqueeze(1) * A).reshape(b, -1, h, w)
        return [torch.sin(proj), torch.cos(proj), torch.sin(axis), torch.cos(axis)]

    def features(self, g):
        pos = g[:, 4:7]
        tag = g[:, 8:9]
        onehot = F.relu(1.0 - (tag * NUM_TAGS - self.tags).abs())
        # normal+depth(4) height*0.2 moon inst/ndv/alpha(3) onehot(10) blade alpha(4) blade height(4)
        # base colour+emissive(4) log local light(3) + positional encoding
        # (the v6 inputs, unchanged; the fog glow from t7 is appended by forward())
        return [g[:, 0:4], g[:, 5:6] * 0.2, g[:, 7:8], g[:, 9:12], onehot, g[:, 12:16], g[:, 16:20],
                g[:, 20:24], torch.log1p(g[:, 24:27] * 4.0)] + self.encode(pos, self.B, self.A)

    def forward(self, t0, t1, t2, t3, t4, t5, t6, t7):
        # the 7 v6 targets are concatenated as before: this stays the widest Concat in the ONNX graph
        g = torch.cat([t0, t1, t2, t3, t4, t5, t6], dim=3).permute(0, 3, 1, 2)  # NHWC -> NCHW, 28 ch
        # the engine's fog glow (t7.rgb) joins the stem as two separate parts, never through a Concat
        glow = t7[..., :3].permute(0, 3, 1, 2)
        x = self.stem(self.features(g) + [glow, torch.log1p(glow * 4.0)])
        e0 = self.enc0(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        # bilinear, not nearest: nearest turned the 1/4-res branch into hard 8x8-pixel blocks
        # around bright features (the wisps' glow)
        d1 = self.up2(torch.cat([F.interpolate(e2, scale_factor=2.0, mode="bilinear", align_corners=False), e1], 1))
        d0 = self.up1(torch.cat([F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False), e0], 1))
        base = F.interpolate(self.head_lo(d0), scale_factor=2.0, mode="bilinear", align_corners=False)
        up = F.relu(F.pixel_shuffle(self.to_hi(d0), 2))
        pos_hi = F.interpolate(g[:, 4:7], scale_factor=2.0, mode="bilinear", align_corners=False)
        blade_a = F.pixel_shuffle(g[:, 12:16], 2)                 # the engine's blades at 2x
        blade_h = F.pixel_shuffle(g[:, 16:20], 2)
        h = self.hi_conv(self.hi_dil(self.hi_stem([up, blade_a, blade_h] + self.encode(pos_hi, self.B_hi, self.A_hi))))
        rgb = torch.sigmoid(base + self.head_hi(h))
        rgba = torch.cat([rgb, torch.ones_like(rgb[:, :1])], 1)
        return rgba.permute(0, 2, 3, 1)  # NHWC for direct texture upload


N_TARGETS = 8


def split_gbuffer(x: torch.Tensor):
    """(N,32,H,W) dataset tensor -> eight NHWC tensors as WebGL readPixels gives them."""
    x = x.permute(0, 2, 3, 1)
    return tuple(x[..., 4 * i:4 * i + 4] for i in range(N_TARGETS))


def flops(h: int, w: int, model: Painter | None = None) -> float:
    """Multiply-add count x2 for one frame (convolutions only)."""
    model = model or Painter()
    total, hooks = 0, []

    def hook(m, i, o):
        nonlocal total
        k = m.kernel_size[0] * m.kernel_size[1]
        total += 2 * o.numel() * m.in_channels * k // m.groups

    def split_hook(m, i, o):
        nonlocal total
        total += 2 * o.numel() * m.conv.in_channels

    for m in model.modules():
        if isinstance(m, SplitConv1x1):
            hooks.append(m.register_forward_hook(split_hook))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(hook))
    z = torch.zeros(1, h, w, 4)
    with torch.no_grad():
        model(*([z] * N_TARGETS))
    for hk in hooks:
        hk.remove()
    return float(total)


if __name__ == "__main__":
    m = Painter()
    print(f"params {sum(p.numel() for p in m.parameters()):,}   "
          f"GFLOP/frame @320x192 -> 640x384 {flops(192, 320, m) / 1e9:.2f}")
    z = torch.zeros(1, 192, 320, 4)
    print("output", tuple(m(*([z] * N_TARGETS)).shape))
