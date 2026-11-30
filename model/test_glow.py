"""Checks for the wisp fog glow term (spec .kiro/specs/wisp-fog-glow, tasks 2.1-2.3).

    cd model && ../.venv/bin/python test_glow.py

Prints one line per check and exits non-zero if any fails.

  (a) numpy port of the closed form vs a 4096-step numerical integration (1e-4)
  (b) the kernel constant K in scene.glsl equals the literal in volumetrics() in haunt_common.glsl
  (c) a G-buffer rendered by render.Renderer: glow channels (t7.rgb = channels 28, 29, 30) vs a numpy
      recomputation from the camera rays and the G-buffer's own depth (1e-3); channels 0..27 keep the v6
      layout (t2.z = N.V, t6.w = 0), channel 31 = 0
  (d) all glow channels are finite
"""
from __future__ import annotations

import math
import re
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SHADERS = HERE.parent / "raw" / "shaders"
T_MAX = 40.0          # the reference's marched range, see wispGlow()
FAIL = []


def report(name: str, ok: bool, detail: str = ""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAIL.append(name)


# ------------------------------------------------------------ shader parsing ---
def scene_k() -> float:
    m = re.search(r"const\s+float\s+WISP_GLOW_K\s*=\s*([0-9.eE+-]+)\s*;", (SHADERS / "scene.glsl").read_text())
    assert m, "WISP_GLOW_K not found in scene.glsl"
    return float(m.group(1))


def reference_k() -> float:
    src = (SHADERS / "haunt_common.glsl").read_text()
    start = src.index("vec3 volumetrics(")
    end = src.index("\n}\n", start)
    body = src[start:end]
    m = re.search(r"WISP_COLS\[k\]\s*\*\s*WISP_FOG\s*/\s*\(\s*1\.0\s*\+\s*([0-9.eE+-]+)\s*\*\s*dot\(dl,\s*dl\)\s*\)", body)
    assert m, "wisp kernel '1.0 + K * dot(dl, dl)' not found in volumetrics()"
    return float(m.group(1))


def wisp_colours() -> np.ndarray:
    src = (SHADERS / "scene.glsl").read_text()
    m = re.search(r"WISP_COLS\[NUM_WISPS\]\s*=\s*vec3\[NUM_WISPS\]\((.*?)\);", src, re.S)
    assert m, "WISP_COLS not found in scene.glsl"
    cols = re.findall(r"vec3\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)", m.group(1))
    return np.array(cols, dtype=np.float64)


# ----------------------------------------------------------- numpy references ---
def glow_terms(ro, rd, t_end, wisps, k):
    """Per-wisp closed-form integral, shape (N, 6). Port of wispGlow() in scene.glsl.
    ro (3,), rd (N,3) unit, t_end (N,)."""
    ro = np.asarray(ro, np.float64); rd = np.atleast_2d(np.asarray(rd, np.float64))
    t_end = np.atleast_1d(np.asarray(t_end, np.float64))
    w = np.asarray(wisps, np.float64)
    T = np.minimum(t_end, T_MAX)[:, None]
    dl = w - ro                                           # (6, 3)
    t0 = rd @ dl.T                                        # (N, 6)
    b2 = np.maximum((dl * dl).sum(1)[None, :] - t0 * t0, 0.0)
    c = np.maximum(np.sqrt(b2 + 1.0 / k), 1e-4)
    s = (np.arctan((T - t0) / c) - np.arctan(-t0 / c)) / (k * c)
    return np.where(T > 0.0, s, 0.0)


def quadrature(ro, rd, t_end, wisps, k, steps=4096):
    """Midpoint rule of the kernel 1 / (1 + K d^2) over [0, min(t_end, 40)], per wisp, (6,)."""
    T = min(t_end, T_MAX)
    if T <= 0.0:
        return np.zeros(len(wisps))
    t = (np.arange(steps) + 0.5) / steps * T
    p = np.asarray(ro, np.float64)[None, :] + t[:, None] * np.asarray(rd, np.float64)[None, :]
    d2 = ((p[:, None, :] - np.asarray(wisps, np.float64)[None, :, :]) ** 2).sum(2)   # (steps, 6)
    return (1.0 / (1.0 + k * d2)).sum(0) * (T / steps)


def check_closed_form():
    k = scene_k()
    ro = np.zeros(3)
    fwd = np.array([0.0, 0.0, -1.0])
    wisps = np.array([[0.3, 0.2, -4.0],      # in front, slightly off the ray
                      [0.0, 0.2, 3.0],       # behind the camera
                      [0.0, 0.0, -5.0],      # the ray passes through its centre
                      [2.0, 1.0, -15.0],     # far, off axis
                      [-1.0, 0.5, -0.5],     # close to the camera
                      [0.0, 0.0, -30.0]])
    cases = [("wisp in front", 10.0), ("wisp behind the camera", 10.0), ("ray through a wisp", 10.0),
             ("T = 40 (sky, tEnd = FAR)", 60.0), ("T very small", 1e-3), ("T = 0", 0.0)]
    for name, t_end in cases:
        got = glow_terms(ro, fwd[None], [t_end], wisps, k)[0]
        want = quadrature(ro, fwd, t_end, wisps, k)
        err = float(np.abs(got - want).max())
        report(f"(a) closed form vs 4096-step quadrature: {name}", err < 1e-4, f"max err {err:.2e}")
    # a few random oblique rays as well
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(200):
        rd = rng.normal(size=3); rd /= np.linalg.norm(rd)
        t_end = float(rng.choice([rng.uniform(0.0, 60.0), 60.0]))
        w = rng.uniform(-8, 8, size=(6, 3))
        worst = max(worst, float(np.abs(glow_terms(ro, rd[None], [t_end], w, k)[0] - quadrature(ro, rd, t_end, w, k)).max()))
    report("(a) closed form vs quadrature: 200 random rays", worst < 1e-4, f"max err {worst:.2e}")


def check_k_literal():
    a, b = scene_k(), reference_k()
    report("(b) K in scene.glsl equals the kernel literal in volumetrics()", a == b, f"scene {a}, reference {b}")


# ------------------------------------------------------------ G-buffer check ---
def check_gbuffer():
    from render import FAR, FOV, H, W, Renderer, cam_basis, ground_h

    pos = (0.6, ground_h(0.6, -12.0) + 1.65, -12.0)
    yaw, pitch = math.pi, 0.05                              # looking along +z
    fwd = np.array([-math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])

    def at(dx, dz, dy_above_ground):
        x, z = pos[0] + dx, pos[2] + dz
        return (x, ground_h(x, z) + dy_above_ground, z)

    wisps = [(pos[0] + 0.4, pos[1] + 0.1, pos[2] + 4.0),    # in front, a sphere of ~9 px
             (pos[0] - 1.0, pos[1] + 0.5, pos[2] - 3.0),    # BEHIND the camera
             at(-2.5, 9.0, 1.5), at(4.0, 14.0, 2.0), at(-6.0, 20.0, 1.2), at(1.5, 25.0, 1.8)]
    behind = [i for i, w in enumerate(wisps) if np.dot(np.array(w) - pos, fwd) < 0.0]
    report("(c) test setup: at least one wisp behind the camera", len(behind) > 0, f"wisps {behind}")

    try:
        r = Renderer()
    except Exception as e:                                   # no GL context
        report("(c) create the moderngl Renderer", False, repr(e))
        return
    r.wisps = wisps
    g = r.gbuffer(pos, yaw, pitch)                           # (32, H, W), rows bottom-up
    report("(c) the G-buffer has 32 channels (8 targets)", g.shape[0] == 32, f"shape {g.shape}")
    tag = np.rint(g[8] * 10.0).astype(int)
    depth = g[3] * FAR
    sky = g[3] >= 1.0
    counts = {"sky": int(sky.sum()), "grass": int((tag == 1).sum()), "blade": int((tag == 8).sum()), "wisp sphere": int((tag == 9).sum())}
    report("(c) the view contains sky, ground, grass blades and a wisp sphere", all(v > 0 for v in counts.values()), str(counts))

    # camera rays exactly as cameraRay() in scene.glsl: uv = (2 * frag - res) / res.y, rd = normalize(R * (uv * tan(fov/2), -1))
    B = cam_basis(yaw, pitch)                                # rows = right, up, back (the GLSL matrix columns)
    f = math.tan(0.5 * FOV)
    ux = (2.0 * (np.arange(W) + 0.5) - W) / H
    uy = (2.0 * (np.arange(H) + 0.5) - H) / H
    rd = (B[0][None, None, :] * (ux[None, :, None] * f) + B[1][None, None, :] * (uy[:, None, None] * f) - B[2][None, None, :])
    rd /= np.linalg.norm(rd, axis=2, keepdims=True)

    t_end = np.where(sky, FAR, depth)                        # blade pixels: the G-buffer depth is the blade distance
    s = glow_terms(pos, rd.reshape(-1, 3), t_end.reshape(-1), wisps, scene_k())
    want = (s @ wisp_colours()).reshape(H, W, 3)
    got = g[28:31].transpose(1, 2, 0).astype(np.float64)    # t7.rgb = glow (r, g, b)

    err = np.abs(got - want)
    for ch, name in enumerate(["glow.r (t7.x, ch 28)", "glow.g (t7.y, ch 29)", "glow.b (t7.z, ch 30)"]):
        report(f"(c) G-buffer {name} vs numpy recomputation", float(err[..., ch].max()) < 1e-3,
               f"max err {float(err[..., ch].max()):.2e}, max value {float(want[..., ch].max()):.3f}")
    for label, mask in [("sky", sky), ("grass", tag == 1), ("blade", tag == 8), ("wisp sphere", tag == 9)]:
        e = float(err[mask].max()) if mask.any() else float("nan")
        report(f"(c) glow on {label} pixels", mask.any() and e < 1e-3, f"max err {e:.2e}")
    report("(c) the glow is not trivially zero", float(want.max()) > 0.05, f"max {float(want.max()):.3f}")

    # t0..t6 are the v6 layout: t2.z = N.V in [0, 1], t6.w = 0, t2.w = centre blade alpha in [0, 1], sky has 0 there
    ndv, alpha, t6w = g[10], g[11], g[27]
    report("(c) channel 10 (t2.z) is N.V in [0, 1]", float(ndv.min()) >= 0.0 and float(ndv.max()) <= 1.0 + 1e-6,
           f"range [{float(ndv.min()):.3f}, {float(ndv.max()):.3f}]")
    report("(c) channel 11 (t2.w) is the centre blade alpha in [0, 1]", float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0 + 1e-6,
           f"range [{float(alpha.min()):.3f}, {float(alpha.max()):.3f}]")
    report("(c) channel 27 (t6.w) is 0", float(np.abs(t6w).max()) == 0.0, f"max {float(np.abs(t6w).max()):.2e}")
    report("(c) channel 31 (t7.w) is 0", float(np.abs(g[31]).max()) == 0.0, f"max {float(np.abs(g[31]).max()):.2e}")
    report("(c) sky pixels have N.V = 0", float(np.abs(ndv[sky]).max()) == 0.0)
    n_xyz = g[0:3].transpose(1, 2, 0).astype(np.float64)
    ndv_want = np.maximum((n_xyz * -rd).sum(2), 0.0)
    e_ndv = float(np.abs(ndv - ndv_want)[~sky].max())
    report("(c) N.V equals max(dot(normal, -ray), 0) on non-sky pixels", e_ndv < 1e-3, f"max err {e_ndv:.2e}")

    report("(d) glow channels are finite", bool(np.isfinite(g[28:31]).all()))
    report("(d) the whole G-buffer is finite", bool(np.isfinite(g).all()))


def main() -> int:
    for fn in (check_closed_form, check_k_literal, check_gbuffer):
        try:
            fn()
        except Exception:
            traceback.print_exc()
            report(fn.__name__ + " raised", False)
    print(f"{'ALL CHECKS PASSED' if not FAIL else str(len(FAIL)) + ' CHECK(S) FAILED'}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
