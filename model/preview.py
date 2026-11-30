"""Render a few fixed views (raw channels + both references) to PNG for eyeballing."""
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from render import Renderer, ground_h

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "preview")
OUT.mkdir(parents=True, exist_ok=True)

VIEWS = [
    ((0.0, None, -17.0), math.pi, 0.02),          # at the gate looking at the crypt
    ((0.8, None, 6.0), 0.0, 0.05),            # near the crypt
    ((-4.0, None, -2.0), math.radians(150), 0.1),  # looking back at the moon
    ((6.0, None, -6.0), math.radians(-40), -0.15),
    ((-2.5, None, -6.5), math.radians(35), -0.05),   # toward the teal wisp
    ((3.0, None, -4.0), math.radians(-60), -0.08),   # toward the green wisp
]

r = Renderer()
for i, (p, yaw, pitch) in enumerate(VIEWS):
    pos = (p[0], ground_h(p[0], p[2]) + 1.65, p[2])
    t0 = time.perf_counter(); g = r.gbuffer(pos, yaw, pitch); r.finish(); tg = time.perf_counter() - t0
    t0 = time.perf_counter(); a = r.reference(pos, yaw, pitch); r.finish(); ta = time.perf_counter() - t0
    flip = lambda x: x[::-1]
    up = lambda x: np.repeat(np.repeat(x, 2, 0), 2, 1)
    light = flip(np.clip(g[24:27].transpose(1, 2, 0) * 2.0, 0, 1))
    base = flip(np.clip(g[20:23].transpose(1, 2, 0) * 1.6, 0, 1))
    # fog glow rgb = t7.rgb = channels 28, 29, 30; soft-clipped like raw_view.frag mode 9
    glow = flip(1.0 - np.exp(-1.5 * g[28:31].transpose(1, 2, 0)))
    # the four 2x blade-coverage samples, unpacked to the output resolution
    blades = np.zeros((g.shape[1] * 2, g.shape[2] * 2), np.float32)
    blades[0::2, 0::2], blades[0::2, 1::2], blades[1::2, 0::2], blades[1::2, 1::2] = g[12], g[13], g[14], g[15]
    blades = np.stack([flip(blades)] * 3, -1)
    Image.fromarray((np.concatenate([up(base), up(light), up(glow), blades, flip(a) / 255.0], axis=1) * 255).astype(np.uint8)).save(OUT / f"view{i}.png")
    print(f"view{i}: raw gbuffer {tg*1e3:.1f} ms   film reference {ta*1e3:.0f} ms ({a.shape[1]}x{a.shape[0]})")
