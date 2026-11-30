# Design: wisp fog glow

## Split of work

| Engine (raw/) | Painter (model/) |
|---|---|
| Where the wisps are, their colours, the unshadowed integral of the wisp kernel along the view ray | Moon-shadowing of the fog, height/patchy density, transmittance, interaction with surface light, tone |

The painter gets a smooth, correctly placed halo as an input. It no longer has to create one from the wisp sphere.

## 1. The glow term (engine)

For wisp `w`, ray origin `o`, unit direction `d`, end `T = min(tEnd, 40.0)`:

```
t0 = dot(w - o, d)
b2 = max(dot(w - o, w - o) - t0*t0, 0.0)      // squared miss distance
c  = sqrt(b2 + 1.0/K)
I  = (atan((T - t0)/c) - atan(-t0/c)) / (K*c)  // = integral_0^T dt / (1 + K*|o + t d - w|^2)
glow = sum_i WISP_COLS[i] * I_i                 // K = 6.0
```

Derivation: `1 + K((t-t0)^2 + b2) = K((t-t0)^2 + c^2)`. Works for wisps behind the camera (`t0 < 0`). Maximum per wisp is about pi/sqrt(6) = 1.28, so float16 storage is safe (measured peak of the sum: 2.708). Cost: 6 x (sqrt, 2 atan, div) per pixel.

`tEnd` is `t` for surfaces, `tB` for blade pixels, `tHit` for the wisp sphere, and `FAR` (clamped to 40) for sky. The sky branch of `gbuffer.frag` returns early, so the glow is computed before the branches and written on all exits.

What the reference does that this omits (left to the painter, which has world position, height, Fourier features and the shadow channels): density `0.016 + 0.13*exp(-1.5*h)*(0.5+vnoise)`, transmittance `trans`, the `WISP_FOG = 2.2` scale (absorbed by the first conv's linear weights), and haze beyond 40 m.

Placement: `wispGlow(ro, rd, tEnd)` in `raw/shaders/scene.glsl` next to `cheapLight` (`gbuffer.frag` compiles with `scene.glsl`, `ref_common.glsl`, `materials.glsl`, not `haunt_common.glsl`). `const float WISP_GLOW_K = 6.0;` with a comment pointing at `volumetrics()`. The reference is not edited to share the constant; `model/test_glow.py` compares the literals. Explicit float literals, single-argument `atan`, no extensions (valid in both dialects, per `tech.md`). Camera jitter is irrelevant: the term is smooth and TAA handles it. This part is done and verified (see Results) and does not change with the layout.

## 2. Channel layout: option B, an 8th target (chosen)

Option A (glow packed into the spare `t6.w` plus `t2.z` and `t2.w`) was implemented and **rejected at its first gate**. The glow needs three scalars (the three wisp colours span RGB), and the only free slot was `t6.w`, so A had to overwrite N·V (`t2.z`) and the exact centre blade alpha (`t2.w`).

Diagnostic (task 5.3 of the first plan; shipped v6 painter on the OLD G-buffers, 160 held-out frames, one input replaced at a time):

| input replaced | PSNR |
|---|---|
| none (as shipped) | 29.35 dB |
| centre blade alpha := mean of the four `t3` alphas | 29.34 dB |
| N·V := its mean | 26.16 dB |
| both | 26.15 dB |
| migrated option A checkpoint `v7_init.pt` (the real gate, target 29.35 +- 0.3) | **26.15 dB, failed** |

Removing N·V alone costs 3.2 dB. The painter cannot rebuild it: N·V needs the camera position, which the painter does not receive (it has world position and normals only). The centre alpha costs nothing. A fine-tune could win some of it back, but it would start 3.2 dB down, with a resume cost and a risk that the other views regress. Option B keeps every v6 input and adds the glow as new input.

| Option | Verdict |
|---|---|
| A. glow in `t6.w`, `t2.z`, `t2.w` | Tried and rejected (above) |
| **B. 8th target `t7`, fed to the stem as separate `SplitConv1x1` parts, never through the Concat** | **Chosen.** Concat stays at 7 inputs |
| C. 8th target inside the Concat | Rejected: 8 inputs + output = 9 buffers, breaks the 8-buffer WebGPU cap and the `export.py` assertion |
| D. Scalar glow only, hue from `t6.rgb` | Rejected: sky and far pixels have `t6 = 0`, so hue is unknown |
| E. Pack two values per float | Rejected: float16 dataset and fp32 packing do not mix |

Layout:

| Target | x | y | z | w |
|---|---|---|---|---|
| t0 .. t5 | as v6 | | | |
| t2 | tag/10 | instance hash | N·V | centre blade alpha (as v6) |
| t6 | local light r | local light g | local light b | 0 (as v6) |
| **t7** | **glow r** | **glow g** | **glow b** | **0 (spare)** |

32 channels; the glow is channels 28, 29, 30. Channels 0 to 27 are exactly the v6 layout, so the old `gbuffer.npy` is a bit-for-bit reference for them (task 6.4). `gbuffer.frag` writes `o7 = vec4(glow, 0.0)` on every exit, sky included. The blade decision is unchanged.

Costs (all measured or derived from measurements):
- Hand-off: one more `readPixels` of a 320x192 RGBA32F target. The baseline reads 7 targets in 6.4 to 6.55 ms (about 0.9 ms per target), so about +0.9 ms.
- Engine: one more render-target write, estimated +0.1 to 0.3 ms. Painter: 192 more stem weights (+0.02 GFLOP), negligible. TAA unchanged (reads `t0`, `t1` only). Expected total about +1.2 ms against the +2 ms gate (R9.1), so the margin is about 0.8 ms.
- Browser: `MAX_DRAW_BUFFERS >= 8` and `MAX_COLOR_ATTACHMENTS >= 8` (measured 8 in the test browser, Chromium 156 on Apple M6; other browsers and devices are not verified). The page already needed 7. The engine throws a clear error if fewer.
- Data: 2400 x 32 x 192 x 320 x 2 B = 9,437,184,000 bytes (+128 header); training RAM +1.1 GB (the whole array is loaded).
- ONNX: eight inputs `t0` to `t7`.

## 3. Painter changes (`model/painter.py`)

`N_TARGETS = 8`; `split_gbuffer` returns eight NHWC tensors from `(N, 32, H, W)`.

`features(g)` is the v6 function (94 columns), unchanged. `forward(t0..t7)`:
- `g = torch.cat([t0, ..., t6], dim=3).permute(0, 3, 1, 2)` exactly as in v6: this Concat has 7 inputs and stays the widest in the graph;
- `glow = t7[..., :3].permute(0, 3, 1, 2)` (a slice, not a Concat);
- the stem receives `features(g) + [glow, torch.log1p(4.0 * glow)]`: two more parts to the sum of per-part 1x1 convs, no new Concat;
- everything after the stem is unchanged.

`n_feat = 94 + 3 + 3 = 100`. The docstring lists `t7` and restores `t2`/`t6` to the v6 text.

Checkpoint migration (`model/migrate_ckpt.py`, rewritten): load `checkpoints/v6_bilinear/haunt.pt`; `stem.conv.weight (32, 94, 1, 1)` gets 6 zero columns appended; bias and every other tensor unchanged; load into the new `Painter` with `strict=True`; save `checkpoints/v7b_init.pt` (the option A `v7_init.pt` is left alone). With zero glow weights the function equals v6, so the start quality equals v6 (29.35 dB, expected identical up to float noise). `train.py --init` uses `strict=False` and asserts only `hi_dil` keys are missing, so migrating beforehand avoids touching its logic. Horizontal-flip augmentation in `train.py` is valid for the glow (a per-pixel scalar field, symmetric under a screen flip).

Fine-tune (from this worktree): `train.py --data <main checkout>/model/data --gbuffer gbuffer_v7.npy --init checkpoints/v7b_init.pt --steps 8000 --lr 5e-4 --warm 1000000 --val 160` (about 20 min by the 24,000 steps = 60 min precedent). Resumable through `haunt_resume.pt`; confirm none is left over from an earlier run. The shipped weights are already backed up in `checkpoints/v6_bilinear/`. The reference targets are unchanged, so `haunt.npy` is reused.

## 4. Data regeneration (`model/datagen.py`)

All work runs from this worktree. The main checkout (the main checkout) is not changed until the work is accepted and the user approves the merge. The main `model/data/` is used as a data folder through `--out` / `--data`, and the only things added there are G-buffer files and their progress keys.

`--gbuffers-only` exists (task 4.1, tested). For option B it gets one option, `--gbuffer-out NAME` (default `gbuffer_new.npy`, so existing behaviour is unchanged), and derives its progress keys from the file stem (`<stem>_done`, `<stem>_shape`; the default stem gives the existing `gbuffer_new_*` keys). This work writes `gbuffer_v7.npy`, shape `(n, 4 * N_TARGETS, H, W)` = `(2400, 32, 192, 320)` float16, keys `gbuffer_v7_done` / `gbuffer_v7_shape`. The file name differs from the existing 28-channel `gbuffer_new.npy` on purpose: the mode refuses to touch an existing file with a different shape, and that file must stay until the new one is verified.

Behaviour unchanged from task 4.1: reads `<out>/cameras.json` read-only; per camera sets `r.wisps` and calls `r.gbuffer(pos, yaw, pitch)`; resumable via `open_array` with `mmap_mode r+`; progress read-merge-written through a temp file and `os.replace` every 25 frames; returns before the cameras-writing and targets sections; never opens `haunt.npy` or `gbuffer.npy`.

Verification is stronger than before: since `t0` to `t6` are unchanged, channels 0 to 27 of `gbuffer_v7.npy` must equal the old `gbuffer.npy` exactly (including `t2.z`, `t2.w` and `t6.w = 0`), channel 31 must be 0, and the glow (28 to 30) must be finite.

`train.py`, `export.py` and `eval_ckpt.py` read it with `--data <main model/data> --gbuffer gbuffer_v7.npy`; no rename. Checkpoints, resume snapshots and `export/` stay in this worktree.

The superseded 28-channel `gbuffer_new.npy` (8.26 GB, this work's own artifact, regenerable in 33 s) is removed after the 32-channel file is verified (task 6.5), together with its two progress keys. Nothing else in the main folder is deleted.

Promote step (only after acceptance and the user's merge approval): in the main data folder, rename `gbuffer.npy` to `gbuffer_v6.npy` and `gbuffer_v7.npy` to `gbuffer.npy` (keeping the old file), and remove the `gbuffer_v7_*` progress keys.

Disk: 9.44 GB for the new file; 52 GB were free before the 28-channel run, which used 8.26 GB. Time: about 35 s for 2400 frames.

## 5. Browser and viewer

- `raw/shaders/gbuffer.frag`: `layout(location = 7) out vec4 o7`; `t2`/`t6` restored to the v6 outputs.
- `raw/shaders/raw_view.frag`: `uniform sampler2D uG7`; mode 9 shows `g7.rgb` (soft-clipped `1 - exp(-1.5 * glow)`); mode 4 goes back to reading `t2.z` (N·V), as in v6.
- `raw/web/engine.js`: `N_TARGETS = 8` (FBO attachments, `readGBuffer` loop, readback arrays and `_bindGBuffer` already follow it; the error text follows the constant); `RAW_MODES.fogglow = 9` stays.
- `stitch/app.js` and `stitch/eval.js`: `inputs: 8`; `model/web/painter.js`: default `inputs = 8` so a call without it still warms up correctly.
- `model/render.py`: `N_TARGETS = 8`, comments "32 channels". `model/preview.py` and `model/test_glow.py`: glow channels 28, 29, 30.
- Cache: ship shaders, `engine.js` and the new ONNX together (version query on the model URL); an old G-buffer layout fed to the new model, or the reverse, would silently produce wrong output.
- Any remaining hard-coded `7` or `28` in `model/` (`bench.py`, `export.py`, `train.py`, `eval_ckpt.py`) is found by search in task 5.3.

## 6. Measurement design

Harness (first task): `stitch/eval.html` + `stitch/eval.js`, loaded from the same static server. It reuses the engine and `Painter`, freezes the wisps, renders for each of 5 views x 3 layouts the reference (all strips), the painted frame, and reports PSNR over the 640x384 output (screen-space effects off, as in the README figure), plus timings via the same stage timers as the Benchmark button. A fixed list of views and layouts is stored in the file so runs are comparable. It can load a model URL from the query string to compare baseline and candidate in one session. Results are saved to `.kiro/specs/wisp-fog-glow/evidence/`. Note: the baseline model takes 7 inputs and the candidate 8, so the harness reads the input count from the model (task 5.3) instead of a constant.

Square-halo metric: for each visible wisp, take a 96x96 output-pixel window centred on its screen position. Let `e` = luminance(painted) - luminance(reference). Compute `A` = mean `|e(x+1,y) - e(x,y)|` over column pairs straddling 8-output-pixel boundaries (x mod 8 = 7) and the same for rows, and `B` = same quantity at all other positions. Metric = `A / B`. 8 output pixels is the cell of the coarsest branch (1/4 raw resolution, 2x output). A smooth halo gives about 1.0; blocks give above 1. **Result (baseline, `evidence/baseline.json`): max 1.0745, all ratios between 0.85 and 1.07.** The baseline has the boxes yet stays below the 1.15 threshold, so the metric does not detect them and is NOT a gate (R8.4 is replaced by the visual check R8.5). The harness keeps reporting it for information. The likely reason: the error `e` is dominated by the reference's own detail and by mismatch in the smooth halo, not by seam steps; a better metric would need a window with the box visible and the reference's halo removed. Not worth building unless the visual check is disputed.

Baseline numbers used as references (harness, same session, two runs):

| | wisp-facing (view 5) | views 1-4 | mean of views 1-4 | live total |
|---|---|---|---|---|
| value | 27.03 dB | 29.78, 29.40, 29.73, 30.62 dB | 29.88 dB | 39.25 ms (39.10 on run 2) |
| gate | at least 27.5 dB | none more than 0.1 dB lower each | at least 29.88 dB | at most 39.25 + 2 = 41.25 ms |

The README's 29.3 dB is the mean of all 5 views (29.31). The 39.25 ms total is 1 ms above the README's 38 ms because of the harness's TAA read-back sync (0.2 ms vs 0.1) and run-to-run variation; gates use the harness figures only.

Timing: the harness's stage timers, median of at least 30 runs, baseline and candidate in the same session.

## Results so far

- Baseline (task 1): see section 6 and `evidence/baseline.json`.
- Closed form (task 2, `evidence/test_glow.txt`): all 20 checks of `model/test_glow.py` pass. The numpy port matches 4096-step quadrature within 1e-4, the `K` literal in `scene.glsl` equals the one in `volumetrics()`, and the moderngl G-buffer matches the numpy recomputation within 1e-3 on sky, grass, blade and wisp-sphere pixels. The shader compiles in WebGL with the same peak glow (2.708) as moderngl. These results were obtained with the option A channel placement; the glow values are unchanged by option B, but the channel positions move to `t7`, so the checks are re-run (task 5.6).
- Cross-stack (task 3.3, option A placement): 61,438 of 61,440 pixels agree within 1.1e-4 (mean abs difference 6.3e-7); two pixels, (120,67) and (127,67), differ by about 0.02 because the stacks disagree on blade vs ground there (centre blade coverage at the 0.5 threshold). Pre-existing and independent of the glow; recorded under R4.2.
- Visual (task 3.4, `evidence/task3_fogglow_view.png`): smooth, round halos around the teal and violet wisps, no blocky outlines, fading with distance and stopping at solid objects. The input the painter receives has no box shape of its own.
- Data (task 4, option A layout): 2400 frames in 33 s; the non-glow channels identical to the old G-buffer. This 28-channel file is superseded by the 32-channel one (section 4).
- Option A gate (task 5.3): `v7_init.pt` evaluated at 26.15 dB against the 29.35 dB target. Diagnostic in section 2. Decision: option B.
- Option B code (tasks 5.2 to 5.5, 6.1, 7.1, 7.2), reviewed: `gbuffer.frag` targets 0 to 6 identical to v6 with only `o7` added; `features()` identical to v6 and `forward()` adds the glow as two separate stem parts; `painter.js` feeds only the inputs a session declares; the engine checks `MAX_DRAW_BUFFERS` and `MAX_COLOR_ATTACHMENTS`. `test_glow.py`: all 27 checks pass (N·V = max(dot(normal, -ray), 0) within 1.49e-7, channels 27 and 31 zero, glow vs numpy within 2.65e-4). In WebGL: 8 targets, glow peak 2.7081 (same as moderngl), N·V back in `t2.z`, and the shipped 7-input v6 painter runs correctly again.
- Data (task 6): `gbuffer_v7.npy` (2400, 32, 192, 320) float16 in 37 s, written into the main data folder; existing files unchanged; channels 0 to 27 identical to `gbuffer.npy`; glow range 0.020 to 1.958. The 28-channel `gbuffer_new.npy` was removed after this check.
- Migration (7.3): `v7b_init.pt` starts at 29.35 dB on the 160 held-out frames, exactly the v6 value.
- Fine-tune (8.1, 8.2): 8,000 steps in 1189 s, no interruption; held-out PSNR **30.77 dB** (baseline 29.35, +1.42 dB). Held-out previews show round, soft halos with no square boxes. One partly off-screen wisp at a frame corner is missing its glow in the painted frame; it is checked in 9.4 against the fog-glow view and the reference.
- Still to measure: ONNX export and parity (9.1), the browser PSNR gates (9.2), timing (9.3), the side-by-side visual check (9.4).

## Acceptance verdict (task 9, `evidence/task9_eval.json`)

**R8: PASS. R9: PASS.** Candidate `haunt_glow.onnx` (1,236,746 bytes) vs the shipped v6 model, same browser session, GPU otherwise idle (Chromium 156, Apple M6, WebGPU; candidate run twice with identical results).

| Gate | Result | Threshold |
|---|---|---|
| Wisp-facing PSNR (view 5) | 28.91 dB (v6 27.03, +1.88) | at least 27.5 dB |
| Mean of views 1-4 | 30.837 dB (v6 29.88, +0.96) | at least 29.88 dB |
| Worst per-view change | +0.051 dB (view 4: 30.666 vs 30.615); all five views improve | no view more than 0.1 dB lower |
| PyTorch validation, 160 frames | 30.77 dB (v6 29.35) | at least 29.35 dB |
| Total live frame time | 40.6 ms (v6 on the 8-target engine 40.85; v6 on the 7-target engine 39.25) | at most 41.25 ms |
| Hand-off | 7.5 ms (6.4-6.55 with 7 targets, +0.95 to +1.1) | at most +1.2 ms |
| ONNX parity / widest Concat / GFLOP | 3.28e-7 / 7 / 10.88 | below 1e-3 / at most 7 / within 0.1 of 10.8 |
| Visual: no square halos | v6 has hard-edged square boxes, the candidate has round soft halos | no square or blocky outline |

Per view, candidate vs v6: 30.943 / 31.179 / 30.561 / 30.666 / 28.91 against 29.78 / 29.399 / 29.726 / 30.615 / 27.03. The halo metric (max 1.074, not a gate) is as uninformative as in the baseline. Timing breakdown: engine 8.6-8.7, painter 24.2-24.3 (unchanged), TAA 0.2 ms. The visual evidence (`evidence/task9_visual_v6_glow_reference.png`) is a PyTorch render of the same views and layouts, which reproduces the browser PSNR exactly. Open items: the off-screen corner wisp (not separately assessed) and task 10 (docs, promote after approval).

## Risks

- Hand-off and engine cost of the 8th target: about +1.2 ms expected of the 2 ms budget. If the measured total exceeds 41.25 ms, report it to the user with the stage breakdown; do not weaken the gate.
- Devices with fewer than 8 draw buffers or colour attachments cannot run the demo (it already needed 7). The engine fails with a clear message; not verified outside the test browser.
- Off-screen wisps: in one held-out preview a partly off-screen wisp at a frame corner has no glow in the painted frame. The engine's glow is computed along every view ray, so it should still reach nearby on-screen pixels; whether the input is non-zero there and the painter ignores it, or the painter has too little training signal at frame edges, is not yet known (task 9.4). If it is a real defect, options are more training frames with wisps just outside the view, or a wider receptive field for the glow; neither is done unless 9.4 shows it matters.
- A constant-density integral over-brightens glow near the ground and under-brightens it above. The painter has height and position features to correct this; if halos still look wrong, add a second term with a different `K` (cheap, same closed form) instead of marching. That would need another channel; `t7.w` is spare.
- `K` is duplicated between `scene.glsl` and `haunt_common.glsl`. A test guards it.
- Disk space (9.44 GB for the 32-channel file) and training RAM (+1.1 GB).
- The harness and app must pass the right number of inputs for each model (7 for v6, 8 for v7) when comparing in one session.
