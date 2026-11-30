"""Evaluate a painter checkpoint on the held-out frames, exactly like train.py's evaluate().

    python eval_ckpt.py --ckpt checkpoints/v7_init.pt --data /path/to/model/data --gbuffer gbuffer_new.npy

The held-out set is the LAST --val frames of the G-buffer file (the same split as train.py), run in
batches of 4 with the output clamped to [0, 1]; prints the mean PSNR in dB against <data>/<style>.npy.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from painter import Painter, split_gbuffer


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:   # same as train.py
    return float(-10 * torch.log10(F.mse_loss(a, b) + 1e-10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--gbuffer", default="gbuffer.npy")
    ap.add_argument("--style", default="haunt")
    ap.add_argument("--val", type=int, default=160)
    args = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data = Path(args.data)
    X = np.load(data / args.gbuffer, mmap_mode="r")
    Y = np.load(data / f"{args.style}.npy", mmap_mode="r")
    n = X.shape[0]
    assert Y.shape[0] == n, f"{args.gbuffer} has {n} frames, {args.style}.npy has {Y.shape[0]}"
    ntr = n - args.val
    assert ntr >= 0, f"--val {args.val} exceeds the {n} frames available"
    Xva = torch.from_numpy(np.array(X[ntr:])).float()
    Yva = torch.from_numpy(np.array(Y[ntr:])).float() / 255.0

    G = Painter().to(dev)
    G.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True), strict=True)
    G.eval()
    ps = []
    m = Xva.shape[0]
    with torch.no_grad():
        for i in range(0, m, 4):
            t = [z.to(dev) for z in split_gbuffer(Xva[i:min(i + 4, m)])]
            out = G(*t)[..., :3].clamp(0, 1)
            ps += [psnr(out[j], Yva[i + j].to(dev)) for j in range(out.shape[0])]
    print(f"{args.ckpt}: mean PSNR {float(np.mean(ps)):.2f} dB over {m} held-out frames "
          f"(frames {ntr}..{n - 1} of {args.gbuffer}, device {dev})")


if __name__ == "__main__":
    main()
