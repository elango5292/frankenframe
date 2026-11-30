"""Headless driver for the raw renderer's shaders (desktop GL 4.1 via moderngl).

The model side never re-implements the scene: it compiles the exact GLSL files
from ../raw/shaders that the WebGL game uses, so training data and the live
game see byte-identical geometry, tags and lighting.
"""
from __future__ import annotations

import math
from pathlib import Path

import moderngl
import numpy as np

SHADERS = Path(__file__).resolve().parent.parent / "raw" / "shaders"
DESKTOP_HEADER = "#version 410 core\n"

W, H = 320, 192          # raw G-buffer resolution (both divisible by 16)
UP = 2                   # the painter (and the reference) output at UP x the raw resolution
FOV = math.radians(62.0)
FAR = 60.0
N_TARGETS = 7            # G-buffer render targets (28 channels), see raw/shaders/gbuffer.frag

# Where the wisps float when nothing moves them (the game drifts them around these).
DEFAULT_WISPS = [(-5.6, 1.55, -2.6), (4.6, 1.90, -10.4), (9.6, 1.35, 8.2),
                 (-10.8, 2.20, 11.6), (-3.2, 2.40, 13.0), (6.5, 1.25, -1.0)]


def _src(*names: str) -> str:
    return "".join((SHADERS / n).read_text() + "\n" for n in names)


def ground_h(x: float, z: float) -> float:
    """Mirror of groundH() in scene.glsl (used for camera placement)."""
    return 0.18 * math.sin(0.31 * x) * math.cos(0.23 * z) + 0.06 * math.sin(1.13 * x + 0.71 * z)


def cam_basis(yaw: float, pitch: float) -> np.ndarray:
    """Columns = right, up, back (matches uCamRot in scene.glsl)."""
    f = np.array([-math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
    r = np.cross(f, [0.0, 1.0, 0.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, -f])  # rows here == columns in GLSL (column-major upload)


class Renderer:
    def __init__(self, w: int = W, h: int = H, up: int = UP):
        self.w, self.h, self.up = w, h, up
        self.ctx = moderngl.create_standalone_context(require=410)
        vert = DESKTOP_HEADER + _src("fullscreen.vert")
        self.prog = {
            "gbuffer": self.ctx.program(vertex_shader=vert, fragment_shader=DESKTOP_HEADER + _src("scene.glsl", "ref_common.glsl", "materials.glsl", "gbuffer.frag")),
            "surface": self.ctx.program(vertex_shader=vert, fragment_shader=DESKTOP_HEADER + _src("scene.glsl", "ref_common.glsl", "materials.glsl", "haunt_common.glsl", "ref_haunt_surface.frag")),
            "fog": self.ctx.program(vertex_shader=vert, fragment_shader=DESKTOP_HEADER + _src("scene.glsl", "ref_common.glsl", "materials.glsl", "haunt_common.glsl", "ref_haunt_fog.frag")),
            "resolve": self.ctx.program(vertex_shader=vert, fragment_shader=DESKTOP_HEADER + _src("ref_resolve.frag")),
        }
        self._ss = {}   # supersampling factor -> (surface tex/fbo, fog tex/fbo)
        self.vao = {k: self.ctx.vertex_array(p, []) for k, p in self.prog.items()}
        self.gtex = [self.ctx.texture((w, h), 4, dtype="f4") for _ in range(N_TARGETS)]
        self.wisps = list(DEFAULT_WISPS)
        self.gfbo = self.ctx.framebuffer(color_attachments=self.gtex)
        self.ctex = self.ctx.texture((w * up, h * up), 4, dtype="f1")
        self.cfbo = self.ctx.framebuffer(color_attachments=[self.ctex])

    def _uniforms(self, prog, pos, yaw, pitch, quality, scale=1):
        prog["uRes"].value = (float(self.w * scale), float(self.h * scale))
        prog["uCamPos"].value = tuple(float(v) for v in pos)
        prog["uCamRot"].write(cam_basis(yaw, pitch).astype("f4").tobytes())
        prog["uFov"].value = FOV
        if "uQuality" in prog:
            prog["uQuality"].value = quality
        if "uJitter" in prog:
            prog["uJitter"].value = (0.0, 0.0)
        if "uWisps" in prog:
            prog["uWisps"].write(np.asarray(self.wisps, dtype="f4").tobytes())

    def gbuffer(self, pos, yaw, pitch) -> np.ndarray:
        """(28, H, W) float32, rows bottom-up (GL convention, same as WebGL readPixels)."""
        self._uniforms(self.prog["gbuffer"], pos, yaw, pitch, 1.0)
        self.gfbo.use(); self.gfbo.clear()
        self.vao["gbuffer"].render(moderngl.TRIANGLES, vertices=3)
        planes = [np.frombuffer(self.gfbo.read(attachment=i, components=4, dtype="f4"), dtype="f4")
                  .reshape(self.h, self.w, 4) for i in range(N_TARGETS)]
        return np.concatenate(planes, axis=2).transpose(2, 0, 1).copy()

    def _ss_targets(self, f):
        if f not in self._ss:
            size = (self.w * self.up * f, self.h * self.up * f)
            st, ft = self.ctx.texture(size, 4, dtype="f4"), self.ctx.texture(size, 4, dtype="f4")
            self._ss[f] = (st, self.ctx.framebuffer([st]), ft, self.ctx.framebuffer([ft]))
        return self._ss[f]

    def _tiled(self, fbo, vao, w, h, tile):
        fbo.use(); fbo.clear()
        for y in range(0, h, tile):
            fbo.scissor = (0, y, w, min(tile, h - y))
            vao.render(moderngl.TRIANGLES, vertices=3)
            self.ctx.finish()   # one strip at a time: never long enough to trip the GPU watchdog
        fbo.scissor = None

    def reference(self, pos, yaw, pitch, quality: float = 1.0, tile: int = 64) -> np.ndarray:
        """Film-grade Haunt reference: (H*up, W*up, 3) uint8, rows bottom-up.

        surface pass -> fog pass -> resolve. At quality 1 the first two passes run
        at 2x the output resolution and the resolve box-filters 2x2 (supersampling)."""
        f = 2 if quality >= 0.999 else 1
        W2, H2 = self.w * self.up, self.h * self.up
        st, sfbo, ft, ffbo = self._ss_targets(f)
        for name in ("surface", "fog"):
                self._uniforms(self.prog[name], pos, yaw, pitch, quality, self.up * f)
        self._tiled(sfbo, self.vao["surface"], W2 * f, H2 * f, tile)
        st.use(0); self.prog["fog"]["uSurface"].value = 0
        self._tiled(ffbo, self.vao["fog"], W2 * f, H2 * f, tile)
        ft.use(0); self.prog["resolve"]["uSrc"].value = 0; self.prog["resolve"]["uFactor"].value = f
        self.cfbo.use(); self.cfbo.clear()
        self.vao["resolve"].render(moderngl.TRIANGLES, vertices=3)
        return np.frombuffer(self.cfbo.read(components=3), dtype=np.uint8).reshape(H2, W2, 3).copy()

    def finish(self):
        self.ctx.finish()
