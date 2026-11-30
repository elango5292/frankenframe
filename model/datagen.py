"""Render the training set: raw G-buffer (320x192, 28 ch) -> film-grade Haunt frame (640x384).

    python datagen.py --n 3200 --out data            # cameras + G-buffers + targets
    python datagen.py --out data --targets-only      # re-render targets for existing cameras

Cameras are sampled the way a player moves (eye height on the ground, mostly
level) plus some elevated "crane" shots so the painter sees top faces too.
Frames where the eye is inside / pressed against geometry are rejected.
Every frame gets its own random wisp layout (half of the wisps near the camera), so the
painter has to learn how ANY arrangement of moving lights looks, not memorise one.

Resumable: progress is recorded in <out>/progress.json after every frame, and a
re-run continues where it stopped (the targets take ~0.3-0.5 s per frame).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from render import FAR, H, N_TARGETS, UP, W, Renderer, ground_h


def sample_camera(rng: np.random.Generator):
    x, z = rng.uniform(-18.5, 18.5, size=2)
    if rng.random() < 0.15:
        y = ground_h(x, z) + rng.uniform(2.5, 6.5)
        pitch = rng.uniform(-0.6, 0.0)
    else:
        y = ground_h(x, z) + rng.uniform(1.25, 2.0)
        pitch = float(np.clip(rng.normal(-0.04, 0.14), -0.5, 0.4))
    yaw = rng.uniform(-math.pi, math.pi)
    return (float(x), float(y), float(z)), float(yaw), pitch


def sample_wisps(rng: np.random.Generator, cam_pos):
    wisps = []
    for i in range(6):
        if i < 3:   # near the camera, where their light matters most
            a, r = rng.uniform(0, 2 * math.pi), rng.uniform(1.0, 7.0)
            x, z = cam_pos[0] + r * math.cos(a), cam_pos[2] + r * math.sin(a)
        else:
            x, z = rng.uniform(-18.5, 18.5, size=2)
        x, z = float(np.clip(x, -19.0, 19.0)), float(np.clip(z, -19.0, 19.0))
        wisps.append((x, ground_h(x, z) + float(rng.uniform(0.7, 2.8)), z))
    return wisps


def open_array(path: Path, shape, dtype, fresh: bool):
    if not fresh and path.exists():
        a = np.load(path, mmap_mode="r+")
        if a.shape == shape and a.dtype == dtype:
            return a
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3200)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--targets-only", action="store_true", help="keep cameras + G-buffers, re-render targets")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    prog_path = out / "progress.json"
    progress = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    r = Renderer()

    # ---- cameras + G-buffers --------------------------------------------------
    cams_path = out / "cameras.json"
    if args.targets_only:
        cams = json.loads(cams_path.read_text())["cameras"]
        n = len(cams)
    else:
        n = args.n
        rng = np.random.default_rng(args.seed)
        X = open_array(out / "gbuffer.npy", (n, 4 * N_TARGETS, H, W), np.float16, fresh=True)
        cams, rejected = [], 0
        while len(cams) < n:
            pos, yaw, pitch = sample_camera(rng)
            r.wisps = sample_wisps(rng, pos)
            g = r.gbuffer(pos, yaw, pitch)
            if np.mean(g[3] * FAR < 0.7) > 0.04 or np.mean(g[3] >= 1.0) > 0.8:
                rejected += 1
                continue
            X[len(cams)] = g.astype(np.float16)
            cams.append({"pos": pos, "yaw": yaw, "pitch": pitch, "wisps": r.wisps})
        X.flush()
        cams_path.write_text(json.dumps({"w": W, "h": H, "up": UP, "cameras": cams}))
        progress = {}
        print(f"g-buffers: {n} frames, {rejected} rejected", flush=True)

    # ---- targets (slow, resumable) --------------------------------------------
    start = progress.get("haunt_done", 0) if progress.get("haunt_shape") == [n, H * UP, W * UP] else 0
    Y = open_array(out / "haunt.npy", (n, H * UP, W * UP, 3), np.uint8, fresh=(start == 0))
    t0 = time.time()
    for i in range(start, n):
        c = cams[i]
        r.wisps = [tuple(w) for w in c["wisps"]]
        Y[i] = r.reference(tuple(c["pos"]), c["yaw"], c["pitch"])
        if (i + 1) % 25 == 0 or i + 1 == n:
            Y.flush()
            prog_path.write_text(json.dumps({"haunt_done": i + 1, "haunt_shape": [n, H * UP, W * UP]}))
        if (i + 1) % 200 == 0:
            rate = (time.time() - t0) / (i + 1 - start)
            print(f"targets {i + 1}/{n}  {rate:.2f} s/frame  eta {rate * (n - i - 1) / 60:.0f} min", flush=True)
    print(f"done: {n} targets at {W * UP}x{H * UP}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
