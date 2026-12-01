# Tech — FrankenFrame

## Stack overview

FrankenFrame has three execution contexts that must stay in sync: Python (dataset generation and training), the browser engine, and the browser painter.

| Layer | Technology |
|---|---|
| Scene / shaders | GLSL (common subset of GLSL 4.10 core and GLSL ES 3.00) |
| Desktop GL (data generation) | Python + moderngl, GL 4.1 |
| Browser engine | WebGL2 (GLSL ES 3.00) |
| Neural network | PyTorch, trained on Apple Silicon (MPS device) |
| Model export | ONNX opset 17 (via `torch.onnx.export`) |
| Browser painter | onnxruntime-web 1.22.0, WebGPU backend (WASM fallback) |
| CDN dependency | onnxruntime-web loaded from jsDelivr at runtime |

## GLSL: shared byte-for-byte between Python and the browser

The Python renderer (`model/render.py`) compiles the GLSL files in `raw/shaders/` directly with moderngl. The browser (`raw/web/engine.js`) fetches the same files from the same directory. No copies, no code generation.

**Consequence:** `raw/shaders/*.glsl` must remain valid under both GLSL 4.10 core and GLSL ES 3.00. Keep all float literals explicit (e.g. `1.0` not `1`), avoid implicit `int` → `float` conversions, and avoid extensions that exist in only one dialect. `render.py` prepends `#version 410 core\n`; `engine.js` prepends `#version 300 es\nprecision highp float;\nprecision highp int;\n`.

## G-buffer hand-off

The engine renders to 8 RGBA32F textures at 320×192 (32 channels). The painter takes them as 8 NHWC float32 inputs named `t0`–`t7`, exactly as `readPixels` returns them (no reordering, no channel swapping). The ONNX model's input names match these keys. `t0`–`t6` are the original seven targets; `t7` is the engine's fog glow (see `structure.md`). The painter concatenates only `t0`–`t6`; `t7` is fed to the stem separately.

## Neural network

**Architecture:** a U-Net with three depth levels (widths 24/48/96 at the low-res branch), a pixel-shuffle 2× head for blade detail, and a `SplitConv1x1` stem. The stem computes the first 1×1 conv as a sum of per-group convolutions to avoid a wide `Concat` node in the ONNX graph (see WebGPU constraint below). NeRF-style Fourier positional encoding of world XYZ (from t1) is passed as a separate part to `SplitConv1x1` and summed in, not concatenated, keeping lighting world-locked rather than screen-locked. 296k parameters, 10.8 GFLOP/frame at 320×192 → 640×384.

**Training device:** `torch.device("mps")` (Apple Silicon). `train.py` falls back to CPU if MPS is unavailable.

**Loss:** L1 + gradient-L1 reconstruction loss. A conditional PatchGAN hinge loss is also implemented and activates after `--warm` steps, but the shipped painter was trained with `--warm 1000000` (far more than the 24 000 training steps), so the GAN never turned on. The GAN is deliberately disabled: an adversarial loss encourages the painter to invent detail, which breaks the core rule that the painter must not invent content the engine did not draw. The discriminator is training-only and not exported.

## ONNX export and parity check

`export.py` exports the trained `Painter` to `export/haunt.onnx` (opset 17) with dynamic height/width axes. After export it:

1. Checks that the widest `Concat` node in the graph has ≤ 7 inputs (the WebGPU storage-buffer limit leaves 1 slot for the output; `assert widest <= 7` in `export.py`). The graph has 8 inputs (`t0`–`t7`), but only `t0`–`t6` are concatenated.
2. Runs PyTorch and ONNX side-by-side on 4 held-out frames and asserts `max_abs_diff < 1e-3`.

## Hard constraints

### WebGPU: 8 storage buffers per shader stage

onnxruntime-web's WebGPU backend binds one storage buffer per `Concat` input plus one for the output. The cap is 8 buffers per stage, so a `Concat` with 8 inputs would exceed it. The widest `Concat` in the exported graph joins the 7 render targets `t0`–`t6` plus 1 output buffer = 8 total. The 8th render target `t7` (the fog glow) is deliberately NOT part of that Concat: the painter reads it separately and the stem adds it as two more `SplitConv1x1` parts. `export.py` asserts `widest <= 7` after every export. Any change to the network that introduces a wider `Concat` will break the WebGPU path, so a 9th target must be fed to the stem the same way.

The `SplitConv1x1` class exists specifically to avoid a wide `Concat` at the stem: instead of `Conv(Cat([t0,...,t6, fourier_features,...]))`, it computes the 1×1 conv as a sum of partial convolutions, one per input group, producing no `Concat` node at all in the ONNX graph.

### onnxruntime-web: one `run()` at a time across all sessions

The WebGPU and WASM backends reject a `run()` call while any other session's `run()` is in flight (`"Session already started"`). `Painter.paint()` in `model/web/painter.js` serialises all calls through a shared static `Promise` chain (`Painter._queue`). Do not call `session.run()` directly; always go through `paint()`.

### Long jobs must be resumable

Both data generation and training checkpoint atomically and resume from where they stopped:

- `datagen.py` writes `data/progress.json` after every 25 frames and resumes from `progress["haunt_done"]` on restart. The memmap arrays are opened with `mmap_mode="r+"` so a partial run is never lost.
- `train.py` writes `checkpoints/haunt_resume.pt` atomically every 1000 steps (write to a `.tmp` file, then rename) and loads it on restart. `checkpoints/haunt.pt` (the final weights, no optimizer state) is written once when training finishes, and `haunt_resume.pt` is then deleted.

This was validated by real power cuts during development. Any new long-running job (e.g. a new data modality) must follow the same pattern.

### Rendered in strips to avoid GPU watchdog timeouts

The film-grade reference renderer (`render.py` and `engine.js`) renders in horizontal strips with a GPU sync between strips. Python syncs with `ctx.finish()`; the browser forces completion with a 1-pixel `readPixels` call. This prevents the OS from killing the GPU context for taking too long. The strip height is configurable (`tile=64` in Python, `REF_STRIP=16` output rows in the browser).

## Browser requirements

- WebGL2 with `EXT_color_buffer_float` and at least 8 draw buffers and colour attachments (`MAX_DRAW_BUFFERS ≥ 8`, `MAX_COLOR_ATTACHMENTS ≥ 8`; 8 measured in Chromium on Apple M6, other devices not verified).
- WebGPU for full-speed painter inference (falls back to WASM/CPU without it).
- HTTPS (or `localhost`): WebGPU is only available on secure origins.
- No backend: the demo is entirely static files.

## Python environment

```
python3.12 -m venv .venv
.venv/bin/pip install torch numpy pillow moderngl onnx onnxruntime
```

No other dependencies. `moderngl` requires a GL 4.1 capable GPU. Tested only on an Apple M6 Mac (via Metal's GL compatibility layer); other platforms have not been tested.

## Development checks and the agent

- `python3 model/check_layout.py` (repo root): stdlib only, Python 3.9 or newer, read-only, under 1 s. Checks that the render-target count, the wisp count and `groundH()` agree across files. Exit 0 means all `ok`; exit 1 prints every file and value that disagree.
- `cd model && ../.venv/bin/python test_glow_pbt.py`: property tests for the fog-glow closed form. Needs `hypothesis` (`.venv/bin/pip install hypothesis`), a development-only dependency that the demo and the training pipeline do not use. Output is repeatable.
- `.kiro/agents/frankenframe.json` is the development agent. It has no shell, so it cannot run training, data generation, tests or exports; the developer runs those. It is configured to deny writes to `model/data`, `model/checkpoints` and `model/export` (the permission rules have not been tested). Hooks run `check_layout.py` at session start and when the agent tries to stop. A PostToolUse hook also runs after writes, but in kiro-cli 3.7.1 its output does not reach the model, so the Stop hook is what forces a fix.
