# Structure — FrankenFrame

## Folder layout

```
raw/                       The engine: world state, cheap rendering, no expensive light
  shaders/                   GLSL source, shared byte-for-byte by Python and the browser
    scene.glsl               SDF graveyard geometry, shell-textured grass, wisp uniforms, camera jitter
    materials.glsl           Base colours and patterns (cheap 3-octave version; reference uses 7)
    gbuffer.frag             Raw pass: 8 render targets, 32 channels (see G-buffer layout below)
    haunt_common.glsl        Film-grade reference lighting: GI, 15 soft-shadowed lights, volumetrics
    ref_haunt_surface.frag   Reference pass 1: surface shading
    ref_haunt_fog.frag       Reference pass 2: volumetric fog
    ref_resolve.frag         Reference pass 3: box-filter resolve (supersampling)
    taa.frag                 Temporal anti-aliasing (reprojection through G-buffer world positions)
    raw_view.frag            G-buffer visualiser (normals, depth, tags, blades, albedo, lights, fog glow)
    fullscreen.vert          Full-screen triangle vertex shader
    present.frag             Final blit to the canvas
  web/
    engine.js                WebGL2 engine: G-buffer render, readPixels hand-off, TAA, strip reference
    game.js                  First-person camera, scripted tour, drifting wisps

model/                     The painter: neural network, training, export
  painter.py                 Network definition (Painter, SplitConv1x1, split_gbuffer, N_TARGETS)
  render.py                  Headless GL driver (moderngl): compiles raw/shaders, renders G-buffers and reference frames
  datagen.py                 Dataset generation: random cameras + wisp layouts → gbuffer.npy + haunt.npy, resumable; `--gbuffers-only [--gbuffer-out NAME]` re-renders only the G-buffers from the saved cameras
  train.py                   Training loop (MPS), PatchGAN, atomic checkpointing every 1000 steps
  export.py                  ONNX export + widest-Concat assertion + PyTorch/ONNX parity check
  bench.py                   Native timing: engine pass, readback, painter forward pass
  preview.py                 Sanity renders: base colour, light, blade layer, reference
  check_layout.py            Layout contract check: render-target count, wisp count, groundH() agreement (stdlib only, read-only)
  test_glow_pbt.py           Property-based tests for the fog-glow closed form (needs hypothesis, dev-only)
  web/
    painter.js               onnxruntime-web wrapper: WebGPU-first loading, serialised run() queue
  export/
    haunt.onnx               Shipped model (1.2 MB)
    manifest.json            Export metadata: params, GFLOP, widest_concat, max_abs_diff_vs_torch
  data/                      Training data (gitignored)
    gbuffer.npy              (N, 32, 192, 320) float16 — G-buffers (8 targets; the fog glow is channels 28–30)
    haunt.npy                (N, 384, 640, 3) uint8 — film-grade targets
    cameras.json             Camera positions, orientations, wisp layouts for every training frame
    progress.json            Resume cursor for target rendering
  checkpoints/               Saved weights (not gitignored; not needed at runtime)
    haunt_resume.pt          Atomic resume snapshot written every 1000 steps (deleted when training finishes)
    haunt.pt                 Final weights written once at the end of training
    haunt_metrics.json       PSNR and training step
    haunt_val.png            Validation strip

stitch/                    The demo: wires engine → painter in the browser
  index.html                 UI: canvas, controls, pipeline panel, loading screen
  app.js                     Entry point: boots engine + painter, runs the frame loop, handles layout/split/quad views
  style.css                  Demo styling

index.html                 Repo root redirect to stitch/

.kiro/agents/frankenframe.json   Development agent: no shell, no writes to model/data, checkpoints or export; runs check_layout.py via hooks
```

## G-buffer layout

Eight RGBA32F render targets at 320×192, 32 channels total. Channel assignments are defined in `raw/shaders/gbuffer.frag` and mirrored in `model/painter.py`'s module docstring.

| Target | Channels | Contents |
|---|---|---|
| t0 | normal.xyz, depth/FAR | Geometry normal and normalised depth; sky: ray dir, 1 |
| t1 | world.xyz, moon shadow | World position and `N·L × hard_shadow`; sky: ray dir × 50, moon glow |
| t2 | tag/10, instance hash, N·V, blade α | Material tag, per-instance random id, view dot, centre-pixel blade alpha |
| t3 | blade α (4 × 2× sub-pixels) | Per-sub-pixel grass-blade coverage for the four 2× output pixels |
| t4 | blade height (4 × 2× sub-pixels) | Per-sub-pixel blade height fraction (0 where no blade) |
| t5 | base colour rgb, emissive strength | Cheap material colour; emissive=1 for wisps |
| t6 | unshadowed local light rgb, 0 | Cheap pumpkin + wisp light term, no ray marching |
| t7 | fog glow rgb, 0 | Per-pixel closed-form, unshadowed integral of the wisp kernel `1 / (1 + 6 d²)` along the view ray to the visible surface, blade or sky (`wispGlow()` in `scene.glsl`; no density, shadow or transmittance; peak about 2.7) |

`t0`–`t6` are the original seven targets (channels 0–27) and `t7` is the fog glow (channels 28–30; channel 31 is 0). The painter receives them as eight separate NHWC float32 tensors named `t0`–`t7`, exactly as `readPixels` returns them (bottom-up row order, no channel reordering). It concatenates only `t0`–`t6`, so the widest `Concat` in the ONNX graph stays at 7 inputs; `t7` enters the stem as separate `SplitConv1x1` parts (linear and `log1p(4·glow)`) and never goes through a `Concat`.

Why an 8th target and not spare channels: packing the glow into `t6.w`, `t2.z` and `t2.w` removed N·V, and the shipped painter lost 3.2 dB without it (it cannot rebuild N·V without the camera position). See `.kiro/specs/wisp-fog-glow/design.md`.

## Files that must change together when the G-buffer layout changes

Changing which channels go in which render target, or adding/removing a render target, requires updating all of the following:

| File | What to update |
|---|---|
| `raw/shaders/gbuffer.frag` | The layout itself: output declarations, channel assignments |
| `model/painter.py` | Module docstring channel table; `features()` slice indices; if N_TARGETS changes, update `N_TARGETS` constant, `forward()` arguments and `split_gbuffer()` |
| `model/render.py` | `N_TARGETS` constant; shape of the memmap array in comments if relevant |
| `model/datagen.py` | The `(n, 4 * N_TARGETS, H, W)` shape passed to `open_array` |
| `model/export.py` | Imports `N_TARGETS` from `painter.py`; no direct change needed if only the constant changes |
| `raw/web/engine.js` | `N_TARGETS` constant (controls G-buffer FBO attachment count, `readGBuffer` loop and the `MAX_DRAW_BUFFERS` / `MAX_COLOR_ATTACHMENTS` check) |
| `raw/shaders/raw_view.frag` | `uG*` samplers and the modes that read the changed channels |
| `model/preview.py`, `model/test_glow.py` | Channel indices used for the glow panel and the checks |
| `model/web/painter.js` | `inputs=` default in `Painter.load(...)`; `paint()` feeds only as many inputs as the model declares |
| `stitch/app.js`, `stitch/eval.js` | `inputs: 8` in the `Painter.load` calls |

Run `python3 model/check_layout.py` from the repo root to confirm the change is complete: it must exit 0 with every check `ok`. A failure names each file and value that disagree. The same check covers the wisp count and the `groundH()` terrain function.

After any such change: re-render training data (`datagen.py`), re-train, re-export, and verify the widest-Concat assertion still passes.

## What is not committed

- `model/data/` — training data (~10 GB). Regenerate with `datagen.py`.
- `model/checkpoints/` — training checkpoints. Not needed at runtime; whether to publish them is undecided. They are not gitignored.
- `.venv/` — Python virtualenv.

## What the browser needs at runtime

`index.html`, `stitch/`, `raw/shaders/`, `raw/web/`, `model/web/`, `model/export/haunt.onnx`. Everything else (training data, checkpoints, Python scripts) stays on the developer's machine.
