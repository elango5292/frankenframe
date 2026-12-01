"""Property-based tests of the closed-form wisp fog glow (hypothesis).

    cd model && ../.venv/bin/python test_glow_pbt.py

Prints one line per property and exits non-zero if any fails. Needs `hypothesis` (development-only:
`.venv/bin/pip install hypothesis`). The math is not re-ported: glow_terms() and quadrature() come from
test_glow.py, which ties the numpy port to the GLSL on a real G-buffer. These tests exercise the port on
many generated rays and layouts; they do not run the shader.

Settings are derandomized with the example database off, so every machine draws the same examples.
"""
from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hypothesis
from hypothesis import given, settings, strategies as st

from test_glow import T_MAX, glow_terms, quadrature, scene_k, wisp_colours

settings.register_profile("repeatable", derandomize=True, database=None, max_examples=200, deadline=None)
settings.load_profile("repeatable")

K = scene_k()                  # the kernel constant, parsed from scene.glsl
COLOURS = wisp_colours()       # (6, 3) wisp colours, parsed from scene.glsl

# ----------------------------------------------------------------------- strategies ---
_coord = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
vec3 = st.tuples(_coord, _coord, _coord)
six_wisps = st.lists(vec3, min_size=6, max_size=6)
azimuth = st.floats(min_value=0.0, max_value=2.0 * math.pi, allow_nan=False, allow_infinity=False)
elevation = st.floats(min_value=-math.pi / 2, max_value=math.pi / 2, allow_nan=False, allow_infinity=False)
t_end_any = st.floats(min_value=0.0, max_value=80.0, allow_nan=False, allow_infinity=False)
t_end_far = st.floats(min_value=T_MAX, max_value=80.0, allow_nan=False, allow_infinity=False)
colour_scale = st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False)
wisp_index = st.integers(min_value=0, max_value=5)


def unit(az: float, el: float) -> np.ndarray:
    c = math.cos(el)
    return np.array([c * math.cos(az), math.sin(el), c * math.sin(az)])


def terms(ro, rd, t_end, wisps) -> np.ndarray:
    """Per-wisp integrals for one ray, shape (6,)."""
    return glow_terms(ro, rd[None, :], [t_end], wisps, K)[0]


def weighted(per_wisp: np.ndarray, colours: np.ndarray = COLOURS) -> np.ndarray:
    return per_wisp @ colours


# ---------------------------------------------------------------------- properties ---
@given(ro=vec3, az=azimuth, el=elevation, t_end=t_end_any, wisps=six_wisps)
def prop_finite_nonnegative(ro, az, el, t_end, wisps):
    s = terms(ro, unit(az, el), t_end, wisps)
    g = weighted(s)
    assert np.isfinite(s).all() and np.isfinite(g).all(), (s, g)
    assert s.min() >= -1e-12 and g.min() >= -1e-12, (s, g)


@given(ro=vec3, az=azimuth, el=elevation, t1=t_end_any, t2=t_end_any, wisps=six_wisps)
def prop_non_decreasing_in_t_end(ro, az, el, t1, t2, wisps):
    lo, hi = min(t1, t2), max(t1, t2)
    rd = unit(az, el)
    s = glow_terms(ro, np.stack([rd, rd]), [lo, hi], wisps, K)       # (2, 6)
    assert (s[1] - s[0]).min() >= -1e-12, (lo, hi, s)
    assert (weighted(s[1]) - weighted(s[0])).min() >= -1e-12


@given(ro=vec3, az=azimuth, el=elevation, t_far=t_end_far, wisps=six_wisps)
def prop_no_effect_beyond_range(ro, az, el, t_far, wisps):
    rd = unit(az, el)
    assert np.array_equal(terms(ro, rd, t_far, wisps), terms(ro, rd, T_MAX, wisps)), (t_far, T_MAX)


@given(ro=vec3, az=azimuth, el=elevation, t_end=t_end_any, wisps=six_wisps)
def prop_bounded_by_pi_over_k_c(ro, az, el, t_end, wisps):
    rd = unit(az, el)
    s = terms(ro, rd, t_end, wisps)
    dl = np.asarray(wisps, np.float64) - np.asarray(ro, np.float64)
    t0 = dl @ rd
    c = np.sqrt(np.maximum((dl * dl).sum(1) - t0 * t0, 0.0) + 1.0 / K)   # only c is recomputed here
    bound = math.pi / (K * c)
    assert (s <= bound + 1e-12).all(), (s, bound)


@given(ro=vec3, az=azimuth, el=elevation, t_end=t_end_any, wisps=six_wisps, v=vec3)
def prop_translation_invariant(ro, az, el, t_end, wisps, v):
    rd = unit(az, el)
    shift = np.asarray(v, np.float64)
    a = terms(ro, rd, t_end, wisps)
    b = terms(np.asarray(ro, np.float64) + shift, rd, t_end, np.asarray(wisps, np.float64) + shift)
    assert np.abs(a - b).max() <= 1e-9, (a, b)


@given(ro=vec3, az=azimuth, el=elevation, t_end=t_end_any, wisps=six_wisps, j=wisp_index, scale=colour_scale)
def prop_colour_scales_contribution(ro, az, el, t_end, wisps, j, scale):
    s = terms(ro, unit(az, el), t_end, wisps)
    scaled = COLOURS.copy()
    scaled[j] *= scale
    expected = weighted(s) + (scale - 1.0) * s[j] * COLOURS[j]
    assert np.abs(weighted(s, scaled) - expected).max() <= 1e-9, (weighted(s, scaled), expected)


@given(ro=vec3, az=azimuth, el=elevation, t_end=t_end_any, wisps=six_wisps)
def prop_matches_quadrature(ro, az, el, t_end, wisps):
    rd = unit(az, el)
    closed = terms(ro, rd, t_end, wisps)
    numeric = quadrature(ro, rd, t_end, wisps, K)
    assert np.abs(closed - numeric).max() < 1e-4, (closed, numeric)


PROPERTIES = [
    ("(a) finite and not negative", prop_finite_nonnegative),
    ("(b) non-decreasing in t_end", prop_non_decreasing_in_t_end),
    ("(c) no effect beyond the 40 m range", prop_no_effect_beyond_range),
    ("(d) each wisp bounded by pi / (K * c)", prop_bounded_by_pi_over_k_c),
    ("(e) translation of camera and wisps leaves glow unchanged", prop_translation_invariant),
    ("(f) wisp colour scales its contribution linearly", prop_colour_scales_contribution),
    ("(g) closed form matches the numerical quadrature", prop_matches_quadrature),
]


def main() -> int:
    print(f"# hypothesis {hypothesis.__version__}, profile 'repeatable' (derandomized, no database), K = {K}", flush=True)
    failed = 0
    for name, prop in PROPERTIES:
        try:
            prop()
            print(f"ok   {name}", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL {name}", flush=True)
            traceback.print_exc()
    print("ALL PROPERTIES PASSED" if not failed else f"{failed} PROPERTY(IES) FAILED", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
