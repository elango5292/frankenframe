"""Native (desktop GL + PyTorch MPS) timing of every stage.

    python bench.py

The painter turns a WxH G-buffer into a 2Wx2H frame; the reference renders that
2Wx2H frame directly. Run with nothing else using the GPU. Writes checkpoints/bench.json.
"""
import json
import math
import time

import numpy as np
import torch

from painter import Painter, flops
from render import Renderer, ground_h

VIEWS = [  # (x, z, yaw, pitch): gate, mid-graveyard, toward the moon, near the crypt
    (0.6, -12.0, math.pi, 0.0), (6.0, -6.0, math.radians(-40), -0.15),
    (-4.0, -2.0, math.radians(150), 0.1), (0.8, 6.0, 0.0, 0.05),
]


def median_ms(fn, n):
    fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


def main():
    dev = torch.device("mps")
    out = []
    for (w, h) in [(320, 192), (640, 384)]:
        r = Renderer(w, h)
        m = Painter().to(dev).eval()
        z = torch.zeros(1, h, w, 4, device=dev)

        def paint():
            with torch.no_grad():
                m(*([z] * 7))
            torch.mps.synchronize()
        row = {"gbuffer": f"{w}x{h}", "output": f"{2 * w}x{2 * h}",
               "painter_gflop": round(flops(h, w) / 1e9, 2), "painter_mps_ms": median_ms(paint, 21)}
        raws, refs = [], {0.0: [], 0.5: [], 1.0: []}
        for (x, zz, yaw, pitch) in VIEWS:
            pos = (x, ground_h(x, zz) + 1.65, zz)
            raws.append(median_ms(lambda: r.gbuffer(pos, yaw, pitch), 11))
            for q in refs:
                refs[q].append(median_ms(lambda: r.reference(pos, yaw, pitch, q), 3))
        row["raw_gbuffer_ms_incl_readback"] = float(np.mean(raws))
        for q, v in refs.items():
            row[f"reference_q{q}_ms"] = float(np.mean(v))
        out.append(row)
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    with open("checkpoints/bench.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
