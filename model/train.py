"""Train the Haunt painter: raw G-buffer (320x192) -> film-grade frame (640x384).

    python train.py --steps 24000

Loss = L1 + 0.5 * gradient-L1 (reconstruction), plus, after --warm steps, a
conditional PatchGAN hinge loss. Its weight is set adaptively each step (as in
VQGAN): the adversarial gradient is scaled to match the reconstruction gradient
at the last layer, so it sharpens blades and grain without overpowering colour
and lighting. The discriminator is training-only; the browser never runs it.

Holds out the last --val frames (unseen camera positions). Survives power cuts:
a snapshot is written atomically every 1000 steps and a re-run resumes from it.
Writes checkpoints/haunt.pt, haunt_metrics.json and haunt_val.png.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from painter import Painter, identity_init_, split_gbuffer

SN = nn.utils.spectral_norm


class PatchD(nn.Module):
    """Conditional PatchGAN: judges 640x384 frames given the (upsampled) G-buffer."""

    def __init__(self, cin: int = 3 + 5, w: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            SN(nn.Conv2d(cin, w, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(w, w * 2, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(w * 2, w * 4, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(w * 4, w * 4, 3, 1, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(w * 4, 1, 3, 1, 1)))

    def forward(self, img_nchw, cond_nchw, features: bool = False):
        x = torch.cat([img_nchw, cond_nchw], 1)
        feats = []
        for layer in self.net:
            x = layer(x)
            if isinstance(layer, nn.LeakyReLU):
                feats.append(x)
        return (x, feats) if features else x


def cond_of(xb: torch.Tensor) -> torch.Tensor:
    """normal, depth, tag from the low-res G-buffer, nearest-upsampled to 2x."""
    c = torch.cat([xb[:, 0:4], xb[:, 8:9]], 1)
    return F.interpolate(c, scale_factor=2.0, mode="nearest")


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(-10 * torch.log10(F.mse_loss(a, b) + 1e-10))


def grad_l1(a, b):  # NHWC
    dxa, dxb = a[:, :, 1:] - a[:, :, :-1], b[:, :, 1:] - b[:, :, :-1]
    dya, dyb = a[:, 1:] - a[:, :-1], b[:, 1:] - b[:, :-1]
    return (dxa - dxb).abs().mean() + (dya - dyb).abs().mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="haunt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--gbuffer", default="gbuffer.npy", help="G-buffer file inside --data")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--warm", type=int, default=3000, help="reconstruction-only steps before the GAN joins")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--crop", type=int, default=96, help="low-res crop (output crop is 2x)")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--init", default="", help="start G from these weights (fine-tune)")
    ap.add_argument("--adv-weight", type=float, default=0.0,
                    help="fixed adversarial weight; 0 = adaptive (VQGAN-style, can fade out)")
    ap.add_argument("--fm-weight", type=float, default=0.0, help="discriminator feature-matching weight")
    ap.add_argument("--preview-every", type=int, default=0, help="write a held-out preview every N steps")
    args = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    data = Path(args.data)
    X = np.load(data / args.gbuffer, mmap_mode="r")
    Y = np.load(data / f"{args.style}.npy", mmap_mode="r")
    n = X.shape[0]; ntr = n - args.val
    print(f"loading {n} frames into RAM ...", flush=True)
    Xtr = torch.from_numpy(np.array(X[:ntr]))              # fp16 (N,12,H,W)
    Ytr = torch.from_numpy(np.array(Y[:ntr]))              # u8 (N,2H,2W,3)
    Xva = torch.from_numpy(np.array(X[ntr:])).float()
    Yva = torch.from_numpy(np.array(Y[ntr:])).float() / 255.0
    H, W = Xtr.shape[2], Xtr.shape[3]
    assert Ytr.shape[1] == 2 * H and Ytr.shape[2] == 2 * W, "targets must be 2x the G-buffer"

    G = Painter().to(dev)
    if args.init:
        missing, unexpected = G.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True), strict=False)
        assert not unexpected, unexpected
        if any(k.startswith("hi_dil.") for k in missing):
            identity_init_(G.hi_dil[0])     # new layer starts as a no-op on the trained painter
        assert all(k.startswith("hi_dil.") for k in missing), missing
        print(f"initialised G from {args.init} (new: {missing})", flush=True)
    D = PatchD().to(dev)
    optG = torch.optim.AdamW(G.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.5, 0.99))
    optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(optG, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    ck = Path("checkpoints"); ck.mkdir(exist_ok=True)
    c = args.crop
    t0 = time.time()

    resume_path = ck / f"{args.style}_resume.pt"
    start = 1
    if resume_path.exists():   # survive power cuts: pick up from the last snapshot
        snap = torch.load(resume_path, map_location="cpu", weights_only=True)
        G.load_state_dict(snap["G"]); D.load_state_dict(snap["D"])
        optG.load_state_dict(snap["optG"]); optD.load_state_dict(snap["optD"]); sched.load_state_dict(snap["sched"])
        torch.set_rng_state(snap["rng"]); start = snap["step"] + 1
        print(f"resuming {args.style} from step {snap['step']}", flush=True)

    def snapshot(step):
        tmp = resume_path.with_suffix(".tmp")
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "optG": optG.state_dict(), "optD": optD.state_dict(),
                    "sched": sched.state_dict(), "rng": torch.get_rng_state(), "step": step}, tmp)
        tmp.replace(resume_path)   # atomic: a cut mid-write never corrupts the snapshot

    def evaluate(limit=None):
        G.eval(); ps = []
        m = Xva.shape[0] if limit is None else min(limit, Xva.shape[0])
        with torch.no_grad():
            for i in range(0, m, 4):
                t = [z.to(dev) for z in split_gbuffer(Xva[i:min(i + 4, m)])]
                out = G(*t)[..., :3].clamp(0, 1)
                ps += [psnr(out[j], Yva[i + j].to(dev)) for j in range(out.shape[0])]
        G.train()
        return float(np.mean(ps))

    def save_preview(path):
        G.eval()
        with torch.no_grad():
            sel = [int(f * (Xva.shape[0] - 1)) for f in (0.05, 0.22, 0.5, 0.75)]
            t = [z.to(dev) for z in split_gbuffer(Xva[sel])]
            o = G(*t)[..., :3].clamp(0, 1).cpu()
        G.train()
        rows = [torch.cat([o[k], Yva[sel[k]]], 1).flip(0) for k in range(len(sel))]
        Image.fromarray((torch.cat(rows, 0).numpy() * 255).astype(np.uint8)).save(path)

    last_layer = G.head_hi.weight
    lam_hist = []
    for step in range(start, args.steps + 1):
        idx = torch.randint(0, ntr, (args.batch,))
        ys = torch.randint(0, H - c + 1, (1,)).item() // 4 * 4
        xs = torch.randint(0, W - c + 1, (1,)).item() // 4 * 4
        xb = Xtr[idx, :, ys:ys + c, xs:xs + c].float().to(dev)
        yb = Ytr[idx, 2 * ys:2 * (ys + c), 2 * xs:2 * (xs + c)].float().to(dev) / 255.0
        if torch.rand(1).item() < 0.5:   # horizontal flip is exactly valid for screen-space data
            xb, yb = xb.flip(3), yb.flip(2)
        out = G(*split_gbuffer(xb))[..., :3]
        rec = F.l1_loss(out, yb) + 0.5 * grad_l1(out, yb)
        gan_on = step > args.warm
        cond = cond_of(xb)
        if gan_on:
            ramp = min(1.0, (step - args.warm) / 2000.0)
            logits, f_fake = D(out.permute(0, 3, 1, 2), cond, features=True)
            adv = -logits.mean()
            if args.adv_weight > 0:
                lam = torch.tensor(args.adv_weight, device=dev)
            else:
                g_rec = torch.autograd.grad(rec, last_layer, retain_graph=True)[0]
                g_adv = torch.autograd.grad(adv, last_layer, retain_graph=True)[0]
                lam = (g_rec.norm() / (g_adv.norm() + 1e-4)).clamp(0, 1e3).detach() * 0.5
            lossG = rec + ramp * lam * adv
            if args.fm_weight > 0:   # match the critic's view of real grass statistics (pix2pixHD)
                with torch.no_grad():
                    _, f_real = D(yb.permute(0, 3, 1, 2), cond, features=True)
                fm = sum(F.l1_loss(a, b) for a, b in zip(f_fake, f_real)) / len(f_real)
                lossG = lossG + ramp * args.fm_weight * fm
            lam_hist.append(float(lam) * ramp)
        else:
            lossG = rec
        optG.zero_grad(set_to_none=True)
        lossG.backward()
        optG.step(); sched.step()

        if step > args.warm - 500:   # start the critic a little before the generator listens to it
            real = yb.permute(0, 3, 1, 2)
            lossD = F.relu(1 - D(real, cond)).mean() + F.relu(1 + D(out.detach().permute(0, 3, 1, 2), cond)).mean()
            optD.zero_grad(set_to_none=True)
            lossD.backward()
            optD.step()

        if step % 500 == 0 or step == args.steps:
            lam_s = f"  adv w {np.mean(lam_hist[-500:]):.4f}" if lam_hist else ""
            print(f"[{args.style}] step {step}/{args.steps}  rec {rec.item():.4f}{lam_s}  "
                  f"val PSNR {evaluate(32):.2f} dB  {time.time() - t0:.0f}s", flush=True)
        if step % 1000 == 0:
            snapshot(step)
        if args.preview_every and step % args.preview_every == 0:
            save_preview(ck / f"{args.style}_preview_{step}.png")

    torch.save(G.state_dict(), ck / f"{args.style}.pt")
    resume_path.unlink(missing_ok=True)
    final = evaluate()
    report = {"style": args.style, "val_frames": int(Xva.shape[0]), "val_psnr_db": round(final, 2),
              "steps": args.steps, "train_seconds": round(time.time() - t0),
              "output": f"{2 * W}x{2 * H}", "params": sum(p.numel() for p in G.parameters())}
    (ck / f"{args.style}_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)

    # visual: held-out frames, painted (left) vs reference (right)
    G.eval()
    with torch.no_grad():
        sel = [int(f * (Xva.shape[0] - 1)) for f in (0.0, 0.19, 0.46)]
        t = [z.to(dev) for z in split_gbuffer(Xva[sel])]
        out = G(*t)[..., :3].clamp(0, 1).cpu()
    rows = [torch.cat([out[k], Yva[sel[k]]], 1).flip(0) for k in range(len(sel))]
    Image.fromarray((torch.cat(rows, 0).numpy() * 255).astype(np.uint8)).save(ck / f"{args.style}_val.png")


if __name__ == "__main__":
    main()
