# Requirements: wisp fog glow

## Problem

The painted frame shows soft square "glow boxes" around the six will-o'-wisps. The film reference adds
coloured in-scattering around each wisp in `volumetrics()` (`raw/shaders/haunt_common.glsl`, kernel
`WISP_COLS[k] * WISP_FOG / (1.0 + 6.0 * dot(dl, dl))` per fog sample). The painter has to invent that halo
from the few pixels where the wisp sphere is visible, and its 1/4-resolution U-Net branch spreads it in a
blocky shape. Bilinear upsampling softened the boxes but did not remove them.

## Core rule (`.kiro/steering/product.md`)

The engine owns what exists and where the lights are. The painter adds expensive light and never invents
content. So the engine supplies a cheap, unshadowed halo; the painter adds moon-shadowing of the fog, patchy
density and interaction with surface lighting.

## Glossary

- **Glow term**: per pixel, `sum over 6 wisps of WISP_COLS[i] * I_i`, with
  `I_i = integral from 0 to T of dt / (1 + K * d_i(t)^2)`. `d_i(t)` is the distance from wisp i to the point at
  distance `t` on the view ray, `K = 6.0` (the reference's literal), and `T = min(distance to the visible
  surface or sky, 40.0)` (the reference's marched range). No density, no `WISP_FOG`, no transmittance, no shadow.
- **Option A / option B**: where the glow lives in the G-buffer. A packed it into `t6.w`, `t2.z`, `t2.w` (7 targets, replacing N·V and the centre blade alpha). **B (chosen)** adds an 8th target `t7 = (glow r, glow g, glow b, 0)` and keeps `t0` to `t6` exactly as in v6. A failed its start-quality gate (R7.2); see design.md section 2.
- **Wisp-facing view**: the browser evaluation view that faces a wisp (27.0 dB today).
- **Baseline**: the shipped `model/export/haunt.onnx`, evaluated with the same harness (`stitch/eval.html`).
  Measured on 2026-11-30 (Chromium 156, macOS, Apple M6, WebGPU; two runs, `evidence/baseline.json`; backups in `model/export/v6/` and `model/checkpoints/v6_bilinear/`):

  | | value |
  |---|---|
  | wisp-facing view (view 5) | 27.03 dB |
  | views 1-4 | 29.78, 29.40, 29.73, 30.62 dB; **mean of the 4 others 29.88 dB** |
  | mean of all 5 views | 29.31 dB (this is the README's "29.3 dB") |
  | repeatability, run 1 vs run 2 | 0.00 dB on every view |
  | live time, run 1 / run 2 | **39.25** / 39.10 ms (engine 8.5, hand-off 6.4-6.55, painter 24.0, TAA 0.2) |
  | square-halo metric, max / range | 1.0745 / 0.85 to 1.07 across all wisps |
- **Worktree**: this checkout, where all work runs. **Main checkout**: the main checkout, read-only
  for this work until the merge is approved.
- **Sample data**: the 8-frame `model/data/` in the worktree. **Full data**: the 2400-frame set and
  `cameras.json` in the main checkout's `model/data/`.

## User stories and acceptance criteria

### R1. Measurement harness exists before any change
*As the maintainer, I want the numbers I must beat to be reproducible from the repo.*

1. THE repo SHALL contain a browser harness that reports, for the 5 views over 3 wisp layouts, PSNR of the painted frame against the browser-rendered reference, per view and as a mean of the non-wisp-facing views.
2. THE same harness SHALL report the square-halo metric defined in design.md and the Benchmark stage timings (median of at least 30 frames).
3. WHEN run twice on the baseline THE harness SHALL reproduce itself to within 0.05 dB, and its baseline SHALL be within 0.3 dB of the README figures. RESULT: met. Repeatability is 0.00 dB; wisp-facing is 27.03 dB (README 27.0); the mean of all 5 views is 29.31 dB (README 29.3). The README's 29.3 dB is the mean of all 5 views, not of the 4 others (29.88 dB), so R8 gates on the harness numbers in the Glossary.
4. THE harness SHALL work with both the 7-input baseline model and the 8-input candidate in one session (the input count comes from the model).

### R2. Engine computes the glow term analytically
*As a player, I want wisp halos computed from the engine's own knowledge of where the wisps are, so the glow stays attached to the wisps as they drift.*

1. WHEN the raw pass shades a pixel (surface, grass blade, wisp sphere or sky) THE engine SHALL compute the glow term from `uWisps`, the camera ray and the pixel's hit distance, using the closed form with `atan` and no ray marching.
2. THE glow term SHALL match a 4096-step numerical integration of the same kernel to within 1e-4 absolute, including wisps behind the camera, rays through a wisp, and `T = 40` for sky pixels.
3. THE glow computation SHALL NOT include fog density, `WISP_FOG`, moon shadow, transmittance or noise.
4. THE kernel constant in the raw shaders SHALL equal the literal in `volumetrics()`, and a test SHALL fail if they diverge. `haunt_common.glsl` and the reference targets SHALL NOT change.

### R3. The term is an 8th G-buffer target; the Concat stays within the WebGPU limit
*Option A (glow in the 7 existing targets) failed R7.2: removing N·V costs 3.2 dB (design.md section 2). The glow is therefore added, not swapped in.*
1. THE G-buffer SHALL have 8 RGBA32F targets and 32 channels; `N_TARGETS` SHALL be 8 in `painter.py`, `render.py` and `engine.js`.
2. `t0` to `t6` SHALL be exactly the v6 layout (channels 0 to 27, bit-identical to the v6 G-buffer, including N·V in `t2.z`, the centre blade alpha in `t2.w` and `t6.w = 0`). THE glow RGB SHALL be `t7.rgb` (channels 28 to 30) and `t7.w` SHALL be 0.
3. THE painter SHALL concatenate only `t0` to `t6` (7 inputs) and SHALL feed `t7` to the stem as separate `SplitConv1x1` parts, so the exported ONNX graph contains no `Concat` with more than 7 inputs (the `export.py` assertion passes).
4. THE engine SHALL require `MAX_DRAW_BUFFERS >= 8` and `MAX_COLOR_ATTACHMENTS >= 8` and SHALL fail with a clear message otherwise. The test browser reports 8; other devices are not verified.

### R4. Both GL stacks agree
1. THE glow code SHALL live in `raw/shaders/scene.glsl` and compile under GLSL 4.10 core and GLSL ES 3.00 with no per-stack code.
2. FOR the same camera and wisp layout, glow channels from WebGL (`readGBuffer`) and moderngl (`Renderer.gbuffer`) SHALL agree within 1e-3 absolute on every pixel where both stacks resolve the same surface (same tag and hit distance). RESULT with option A placement: met, with 1.1e-4 worst case on 61,438 of 61,440 pixels (mean 6.3e-7, peak 2.7081 in both). The remaining 2 pixels, (120,67) and (127,67), differ by 0.022 and 0.020 because the stacks resolve a different surface there (WebGL: ground, tag 1, 11.3 m; moderngl: blade, tag 8, 9.9 m). The centre blade coverage sits at the 0.5 decision threshold in `gbuffer.frag` and the two drivers round it differently. This is a known, pre-existing cross-stack difference in the blade decision, independent of the glow: with the same surface, the glow agrees. It is not a glow error and is not fixed here. The comparison is repeated on `t7` after the layout change (task 5.6). RESULT so far for option B: `test_glow.py` passes all 27 checks (glow channels 28 to 30 vs numpy within 2.65e-4), and WebGL's glow peak is 2.7081, the same as moderngl; the per-pixel WebGL vs moderngl comparison on `t7` (same camera and wisps, fresh render) agrees within 1.1e-4 on the 61,438 pixels where both stacks resolve the same surface (mean abs diff 6.3e-7); the same 2 blade-threshold pixels differ as before (pre-existing, not the glow). Met.
3. THE glow channels SHALL be finite on every pixel of the validation frames.

### R5. The painter uses the term and keeps its role
1. THE painter SHALL take the glow term as input features and SHALL output the halo from it plus the moon-shadowing, patchy density and surface interaction it learned.
2. THE painter SHALL NOT receive wisp positions or decide where lights are.
3. ALL v6 painter input features (N·V and the centre blade alpha included) SHALL stay; the glow SHALL be appended as 6 stem columns (linear glow, `log1p(4 * glow)`), giving `n_feat = 100`. Nothing after the stem changes.
4. THE GAN SHALL stay disabled (`--warm 1000000`).

### R6. Training data: G-buffers only
1. `datagen.py` SHALL provide a G-buffer-only mode (`--gbuffers-only`) that re-renders the G-buffers from the cameras and wisp layouts in `<out>/cameras.json`. It runs from this worktree with `--out` pointing at the main checkout's `model/data` folder, and writes the file named by `--gbuffer-out` (default `gbuffer_new.npy`; this work uses `gbuffer_v7.npy`).
2. NOTHING in the main checkout SHALL change until the work is accepted and the user approves the merge. In the main data folder the mode SHALL only ADD its output file and its own progress keys. It SHALL NOT rename, overwrite, truncate or delete any existing file, SHALL NOT open `haunt.npy` or `cameras.json` for writing, and SHALL preserve the `haunt_done` and `haunt_shape` keys in `progress.json`.
3. THE mode SHALL be resumable: its own progress keys (derived from the output file stem), written atomically at most every 25 frames, continuing after a power cut. It SHALL refuse to touch an existing output file whose shape or dtype differs.
4. `gbuffer_v7.npy` SHALL have shape `(n, 32, 192, 320)` float16.
5. FOR 20 sampled frames (all 8 on the sample data), channels 0 to 27 SHALL equal the old `gbuffer.npy` (opened read-only) within float16 precision, channel 31 SHALL be 0, and the glow channels 28 to 30 SHALL be finite. RESULT: met (20 random frames: channels 0 to 27 identical, max diff 0.0; channel 31 zero; glow finite, range 0.020 to 1.958).
6. `train.py`, `export.py` and `eval_ckpt.py` SHALL each accept a `--gbuffer` file name (default `gbuffer.npy`, so default behaviour is unchanged) and read `gbuffer_v7.npy` through `--data <main model/data>`, with no rename. Checkpoints, resume snapshots and exports stay in this worktree.
7. THE rename of `gbuffer_v7.npy` to `gbuffer.npy` in the main data folder (old file kept as `gbuffer_v6.npy`) SHALL happen only in the promote step, after acceptance (R8, R9) and after the user approves the merge.
8. THE superseded 28-channel `gbuffer_new.npy` (option A, this work's own artifact) SHALL be removed from the main data folder only after R6.5 passes for `gbuffer_v7.npy`, together with its `gbuffer_new_*` progress keys, and nothing else SHALL be deleted. RESULT: done after R6.5 passed; `gbuffer_v7.npy` (2400, 32, 192, 320) float16 was rendered in 37 s, and `haunt.npy` and `gbuffer.npy` stayed unchanged (mtime, size) and `cameras.json` byte-identical.

### R7. Retraining is a resumable fine-tune
1. THE fine-tune SHALL start from the shipped weights (`checkpoints/v6_bilinear/haunt.pt`) migrated to the new feature layout by appending 6 zero columns to the stem and changing nothing else.
2. WITH zero glow weights, validation PSNR before training SHALL be within 0.05 dB of the baseline PyTorch value (29.35 dB); the migrated network computes the same function as v6, so it should match to float noise. RESULT for option A (N·V removed, centre alpha from `t3`, bias fold): **26.15 dB, failed** (gate was within 0.3 dB). Diagnostic on the shipped v6 painter and the old G-buffers, 160 held-out frames, one input replaced at a time: as shipped 29.35 dB; N·V replaced by its mean 26.16 dB; centre alpha replaced by the mean of the four `t3` alphas 29.34 dB; both 26.15 dB. N·V alone costs 3.2 dB and cannot be rebuilt (it needs the camera position), so option B was chosen. RESULT for option B (6 zero columns appended, nothing else changed): **29.35 dB on the 160 held-out frames, exactly the v6 value (pass).**
3. THE fine-tune SHALL use `train.py` with its atomic `haunt_resume.pt` snapshots, about 8,000 steps at lr 5e-4, run from this worktree with `--data <main model/data> --gbuffer gbuffer_v7.npy`. It SHALL NOT overwrite the shipped `haunt.pt`, `haunt.onnx` or `manifest.json` before R8 passes (the v6 backups already exist).

### R8. Measured quality
Same harness, same session, baseline vs new model.
1. WISP-FACING view (view 5): new model at least 27.5 dB (baseline 27.03 dB). RESULT: **28.91 dB (+1.88), PASS.**
2. OTHER views (views 1-4): mean at least 29.88 dB (the baseline mean of those 4 views), and no view more than 0.1 dB below its baseline (29.78, 29.40, 29.73, 30.62 dB). RESULT: **mean 30.837 dB (+0.96); views 30.943, 31.179, 30.561, 30.666 dB; no view worse (smallest gain +0.051, view 4); PASS.** The candidate ran twice with identical results; the same-session v6 baseline reproduced the task 1 figures exactly (`evidence/task9_eval.json`).
3. PyTorch validation PSNR over 160 held-out full-data frames at least 29.35 dB. RESULT: **30.77 dB (+1.42 dB; pass)** after the 8,000-step fine-tune (1189 s, no interruption). The browser gates R8.1 and R8.2 are not yet measured.
4. REPLACED by R8.5. The square-halo metric is not a gate. On the baseline (which has the boxes) it measured at most 1.0745, with all ratios between 0.85 and 1.07, below the 1.15 threshold and indistinguishable from smooth, so it does not detect the boxes. The harness still reports it for information; a pass or fail on it proves nothing. (Candidate: max 1.074, not a gate.)
5. A side-by-side visual check (wisp near screen centre, in fog, over grass) SHALL show no square or blocky halo outline. Screenshots are saved with the spec. RESULT: **PASS** (`evidence/task9_visual_v6_glow_reference.png`; columns v6, candidate, reference; a PyTorch render of the same views and layouts that reproduces the browser PSNR exactly). v6 shows hard-edged square glow boxes around the near teal wisp, at the top-left and beside the crypt; the candidate shows round, soft halos with no rectangular edges, close to the reference; pumpkin glow and stones are unchanged. The evidence is a PyTorch render, not browser screenshots. The frame-corner wisp case from the held-out previews was not separately assessed and is a noted limitation.

**R8 verdict: PASS** (R8.1, R8.2, R8.3, R8.5 met; R8.4 replaced by R8.5).

### R9. Measured performance
1. TOTAL live frame time (engine + hand-off + painter + TAA, harness median of 30 runs) SHALL be at most 41.25 ms (baseline 39.25 ms + 2 ms). Run the baseline model again in the same session as the candidate and report both; if the same-session baseline differs from 39.25 by more than 0.3 ms (run 2 was 39.10), judge the candidate against the same-session value + 2 ms. Expected cost of the 8th target: about +0.9 ms hand-off and +0.1 to 0.3 ms engine. IF the gate is exceeded THEN the result and stage breakdown SHALL be reported to the user; the gate is not weakened. RESULT: **40.6 ms (engine 8.6-8.7, hand-off 7.5, painter 24.2-24.3, TAA 0.2), PASS** against the 41.25 ms gate (+1.35 ms over the 7-target baseline of 39.25 ms). The same-session v6 baseline on the 8-target engine measured 40.85 ms (hand-off 7.8), so the candidate is not slower than it; the +2 ms rule against that value (42.85 ms) is met as well. A first baseline run with a second demo tab competing for the GPU gave 47.25 ms and was discarded.
2. THE hand-off SHALL grow by no more than one target's cost (at most +1.2 ms over the baseline's 6.4 to 6.55 ms). ONNX parity (`max_abs_diff_vs_torch < 1e-3`), the widest `Concat` of at most 7 inputs, and GFLOP within 0.1 of 10.8 SHALL hold. RESULT: hand-off 7.5 ms vs 6.4 to 6.55 ms with 7 targets (+0.95 to +1.1 ms, within the +1.2 ms allowance); parity 3.28e-7; widest Concat 7; 10.88 GFLOP; shipped `manifest.json` untouched. PASS.

**R9 verdict: PASS.**

### R10. Consistency and docs
1. THE new layout SHALL be reflected in every file listed in `.kiro/steering/structure.md` ("Files that must change together"), plus `raw/shaders/raw_view.frag`, `model/preview.py`, `model/test_glow.py`, `stitch/eval.js`, the `model/web/painter.js` default, and the steering docs `structure.md`, `tech.md` and `product.md` (target count, channel count, draw-buffer requirement).
2. THE raw viewer SHALL offer a "fog glow" view reading `t7`, and its shades view SHALL read `t2.z` (N·V) as in v6.
3. `README.md` SHALL record the outcome with measured numbers.
