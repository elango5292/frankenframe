"""Render the training set: raw G-buffer (320x192, 32 ch) -> film-grade Haunt frame (640x384).

    python datagen.py --n 3200 --out data            # cameras + G-buffers + targets
    python datagen.py --out data --targets-only      # re-render targets for existing cameras
    python datagen.py --out data --gbuffers-only [--gbuffer-out gbuffer_v7.npy]
                                                     # re-render G-buffers into <out>/<gbuffer-out> (default
                                                     # gbuffer_new.npy) for the cameras in <out>/cameras.json;
                                                     # targets, cameras and gbuffer.npy are untouched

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
import os
import sys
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


def update_progress(path: Path, **keys):
    """Read-merge-write progress.json: load the current file, change only `keys`, write a temp file
    and atomically replace. Other keys (e.g. the targets' haunt_done) are preserved."""
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur.update(keys)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cur))
    os.replace(tmp, path)


PROTECTED = {"gbuffer.npy", "haunt.npy", "cameras.json", "progress.json"}


def gbuffer_out_name(name: str) -> str:
    """Validate the --gbuffer-out file name: a plain .npy name that cannot hit the dataset's own files."""
    if Path(name).name != name or not name.endswith(".npy") or name in PROTECTED:
        sys.exit(f"--gbuffer-out must be a plain *.npy file name other than {sorted(PROTECTED)}, got {name!r}")
    return name


def gbuffers_only(r: Renderer, out: Path, prog_path: Path, out_name: str = "gbuffer_new.npy"):
    """Re-render the G-buffers for the saved cameras and wisp layouts into <out>/<out_name>.

    Only ADDS <out_name> and the progress keys <stem>_done / <stem>_shape (stem = out_name without .npy,
    e.g. gbuffer_v7_done / gbuffer_v7_shape for gbuffer_v7.npy). Never opens, creates, truncates or
    rewrites haunt.npy, gbuffer.npy or cameras.json. Resumable."""
    out_name = gbuffer_out_name(out_name)
    key = Path(out_name).stem
    cams_path = out / "cameras.json"
    if not cams_path.exists():
        sys.exit(f"{cams_path} not found: --gbuffers-only needs the cameras of an existing dataset")
    cams = json.loads(cams_path.read_text())["cameras"]
    n = len(cams)
    shape = (n, 4 * N_TARGETS, H, W)
    path = out / out_name
    if path.exists():   # refuse to continue into (and silently recreate) a file that does not match
        try:
            old = np.load(path, mmap_mode="r")
            ok = old.shape == shape and old.dtype == np.float16
            found = f"{old.shape} {old.dtype}"
            del old
        except Exception as e:
            ok, found = False, f"unreadable ({e})"
        if not ok:
            sys.exit(f"{path} exists with {found}, expected {shape} float16: not touching it. "
                     f"Move or delete it yourself to start over.")
    existed = path.exists()
    X = open_array(path, shape, np.float16, fresh=False)
    progress = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    start = progress.get(f"{key}_done", 0) if existed and progress.get(f"{key}_shape") == list(shape) else 0
    start = min(start, n)
    if start:
        print(f"resuming g-buffers at frame {start}/{n}", flush=True)
    t0 = time.time()
    for i in range(start, n):
        c = cams[i]
        r.wisps = [tuple(w) for w in c["wisps"]]
        X[i] = r.gbuffer(tuple(c["pos"]), c["yaw"], c["pitch"]).astype(np.float16)
        if (i + 1) % 25 == 0 or i + 1 == n:
            X.flush()   # data first, then the cursor: a cut never leaves the cursor ahead of the data
            update_progress(prog_path, **{f"{key}_done": i + 1, f"{key}_shape": list(shape)})
        if (i + 1) % 200 == 0:
            rate = (time.time() - t0) / (i + 1 - start)
            print(f"g-buffers {i + 1}/{n}  {rate:.3f} s/frame  eta {rate * (n - i - 1) / 60:.1f} min", flush=True)
    X.flush()
    if start >= n:   # already complete: make sure the cursor says so
        update_progress(prog_path, **{f"{key}_done": n, f"{key}_shape": list(shape)})
    print(f"done: {n} g-buffers {shape} -> {path}, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3200)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--targets-only", action="store_true", help="keep cameras + G-buffers, re-render targets")
    ap.add_argument("--gbuffers-only", action="store_true",
                    help="re-render G-buffers for the cameras in <out>/cameras.json into <out>/<--gbuffer-out>; "
                         "touches nothing else")
    ap.add_argument("--gbuffer-out", default="gbuffer_new.npy",
                    help="output file name for --gbuffers-only (progress keys <stem>_done / <stem>_shape)")
    args = ap.parse_args()
    if args.gbuffers_only and args.targets_only:
        ap.error("--gbuffers-only and --targets-only are mutually exclusive")

    out = Path(args.out)
    prog_path = out / "progress.json"
    if args.gbuffers_only:
        gbuffers_only(Renderer(), out, prog_path, args.gbuffer_out)   # never reaches the sections below
        return
    out.mkdir(parents=True, exist_ok=True)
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
            update_progress(prog_path, haunt_done=i + 1, haunt_shape=[n, H * UP, W * UP])
        if (i + 1) % 200 == 0:
            rate = (time.time() - t0) / (i + 1 - start)
            print(f"targets {i + 1}/{n}  {rate:.2f} s/frame  eta {rate * (n - i - 1) / 60:.0f} min", flush=True)
    print(f"done: {n} targets at {W * UP}x{H * UP}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
