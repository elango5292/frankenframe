# FrankenFrame

**The engine decides what exists. The model decides how light behaves.**

A game renderer that owns every piece of world state but does none of the expensive lighting,
stitched to a tiny neural painter that adds film-grade light at a fixed cost per frame.

Kiroween 2026 · Frankenstein category

```
 raw/  ──────────────────►  hand-off  ──────────────►  model/
 WebGL2 SDF engine            8 × RGBA32F readPixels     296k-param painter (ONNX, WebGPU)
 owns STATE: geometry,                                   adds LIGHT: soft shadows from 15 lights,
 every grass blade, base                                 bounce light, shadowed and patchy fog,
 colour, the moving wisps,                               translucency, supersampled look
 and each wisp's cheap fog glow.
 Flat, cheap, exact. + TAA
```

## The idea

Why not let an AI generate the whole game frame? Because a model doesn't *remember* the world.
Ask it to paint grass and it invents grass: plausible, but not the game's grass, and not the same
grass next time. Game state has to be exact and consistent. That's what engines are good at.

What engines are bad at in real time is **light**: soft shadows from many lights, light bouncing
between surfaces, glowing participating fog, light passing through thin blades. Those multiply
the cost of every pixel, every frame. They are also smooth functions of what is on screen, which
is exactly what a small network learns well.

So FrankenFrame splits the frame along that line:

1. **The engine** (`raw/`) owns the world. One ray per pixel at 320×192 produces a 32-channel
   G-buffer in eight render targets:
   - geometry: normals, depth, world position
   - what things are: material **tags**, instance ids, and a cheap **base colour** (the
     equivalent of a game's texture maps)
   - **every grass blade** as real geometry, drawn with shell texturing (the cheap technique games
     use for grass and fur) at the 2× output resolution, with analytic anti-aliasing: thin and
     distant blades become partial coverage instead of flickering on and off
   - **where the lights are**: six will-o'-wisps that drift around the graveyard, plus nine
     pumpkins, given to the painter as one cheap, unshadowed light term per pixel
   - **each wisp's fog glow**: per pixel, the integral of the wisp's light falloff along the view
     ray up to the surface (or sky) that pixel shows, in closed form (an `atan` difference, no ray
     marching). It has no fog density, no shadow and no transmittance: those are the painter's job
   - a hard moon shadow

   The engine also has optional **temporal anti-aliasing (TAA)**, off by default: it nudges the
   camera by a sub-pixel amount each frame and reprojects the previous frame through the world
   positions it already knows. On screen the raw frame is flat, textured and unlit.
2. **The painter** (`model/`) is a small network that knows exactly **one** look and only this
   G-buffer layout. It turns the raw frame into the lit 640×384 frame. It never decides what
   exists; it only decides how light behaves on what the engine drew, **wherever the lights are**.
   It is tiny (296k parameters, 10.9 GFLOP per frame) and its cost is **fixed**, however
   expensive the lighting it learned.

The lighting it learned comes from a **film-grade reference renderer** (`raw/shaders/ref_haunt_*`)
that uses the *same* scene, the *same* grass blades, the *same* materials and the *same* wisp
positions as the engine. All of its extra cost is light. Per output pixel it pays for:

- **2×2 supersampling** (everything below runs four times)
- **one-bounce global illumination**: cosine-distributed bounce rays, each shading what it hits
  with the moon and all 15 local lights. Pumpkin orange and wisp teal bleed onto stones and grass.
- **15 soft-shadowed local lights**: 9 warm pumpkins and 6 coloured will-o'-wisps
- **volumetric light**: 48 fog samples per ray, each with its own moon shadow ray, plus coloured
  in-scattering that turns every wisp into a glowing halo in the mist
- lit grass blades with translucency and wrap lighting, full-detail (~7-octave) materials with
  bump mapping, a 96-step soft moon shadow, AO and a procedural night sky

It takes **~600–950 ms per frame** (579 ms natively on an M6, 621–966 ms in the browser), versus
~9 ms for the engine pass (8.6 ms in the browser). In the demo the reference "develops" in strips
whenever you stop moving (the wisps pause so both sides show the same moment), while the painter
keeps up live next to it.

## Why it's a Frankenstein

Each part is ordinary on its own. The point is how they're sewn together:

- **GLSL** scene (signed-distance-field graveyard) compiled by **two GL stacks**: desktop GL 4.1
  through Python/moderngl (dataset generation) and WebGL2/GLSL ES 3.00 (the game). Both compile
  byte-identical source files, so training data and the live game see the same pixels, the same
  blades and the same materials.
- **PyTorch** (Apple-silicon MPS) trains the painter: a U-Net at the raw resolution for light and
  atmosphere, plus a 2× head that unpacks the engine's 2× blade layer (pixel shuffle) and lights
  it. **NeRF-style Fourier features** of world position keep the lighting attached to the world.
  Every training frame has its own random wisp layout, so the painter learns how *any*
  arrangement of moving lights looks instead of memorising one.
- **ONNX** export, checked against PyTorch on held-out frames.
- **onnxruntime-web on WebGPU** runs the painter in the browser, fed straight from WebGL's
  `readPixels`. The network takes the eight render targets in NHWC layout, exactly as WebGL hands
  them over, and returns RGBA ready for `texSubImage2D`.
- **TAA** (optional, off by default, **G**) in the engine (WebGL2) can smooth what the painter
  returns, using the engine's own world positions for reprojection.

## Run it

```bash
python3 -m http.server 8765        # from the repo root
# open http://localhost:8765/stitch/
```

Controls: **WASD** walk, **Shift** run, drag to look, **1** painted / **2** reference, **T** tour,
**G** TAA on/off, **F** freeze the wisps. **Split** puts any two views side by side with a
draggable seam: raw | painted, painted | reference, or one of the G-buffer views (grass blades,
base colour, unshadowed light, fog glow). **Quad** shows raw, painted, the blade layer and the
reference together. **Benchmark** times every stage with GPU synchronisation.

For repeatable numbers open **`/stitch/eval.html`** instead (see "Measure it" below).

## Hosting

There is **no backend**. The demo is static files: HTML, JavaScript, GLSL shaders and a 1.2 MB
ONNX model. Everything runs in the visitor's browser. Any static host works (GitHub Pages,
Netlify, Cloudflare Pages); the root `index.html` redirects to `stitch/`.

- **Publish:** `index.html`, `stitch/`, `raw/shaders/`, `raw/web/`, `model/web/` and
  `model/export/haunt.onnx`. Not needed: `model/data/` (training data, gitignored), `.venv/`,
  `model/checkpoints/`.
- **HTTPS is required** on a real host: browsers only expose WebGPU on secure origins
  (`localhost` counts as secure, which is why the local server works).
- **External resources** loaded at runtime: onnxruntime-web 1.22.0 from the jsDelivr CDN and the
  page fonts from Google Fonts.
- **Visitors need** a desktop browser with WebGL2, `EXT_color_buffer_float` and at least 8 render
  targets (`MAX_DRAW_BUFFERS` and `MAX_COLOR_ATTACHMENTS` of 8 or more; 8 measured in the test
  browser), plus **WebGPU** for the painter to run at speed. The page stops with a message if a
  WebGL feature is missing. Without WebGPU the painter falls back to WASM on the CPU (the pipeline
  panel then reads "WASM (CPU)"), which works but is far slower (not measured). Tested so far: a Chromium-based browser on an Apple M6 Mac only; other
  browsers and mobile have not been tested.

## Rebuild the model

```bash
python3.12 -m venv .venv && .venv/bin/pip install torch numpy pillow moderngl onnx onnxruntime
cd model
../.venv/bin/python preview.py                  # sanity renders: base colour, light, blade layer, fog glow, reference
../.venv/bin/python test_glow.py                # fog-glow checks: closed form vs numerical integral, constants, G-buffer
../.venv/bin/python datagen.py --n 2400         # cameras + 32-channel G-buffers (~2 min) + film targets (~21 min)
../.venv/bin/python datagen.py --targets-only   # (resume the targets after an interruption)
../.venv/bin/python train.py --steps 24000 --warm 1000000 --val 160   # ~60 min on an M6, resumable
../.venv/bin/python export.py                   # ONNX + parity check vs PyTorch
../.venv/bin/python bench.py                    # native timings
```

The shipped model was trained in three stages: 24,000 steps with nearest-neighbour upsampling
inside the U-Net, then 8,000 fine-tuning steps after switching to bilinear upsampling (same
weights, `--init checkpoints/v6_nearest/haunt.pt --steps 8000 --lr 5e-4`), then 8,000 more to add
the fog-glow input (below). `painter.py` now uses bilinear throughout and takes eight inputs;
training it from scratch in one go has not been tested.

**Adding the fog glow to an existing painter (v6 → v7).** The film targets (`haunt.npy`) do not
change, so only the G-buffers are re-rendered, from the saved cameras and wisp layouts, into a new
file next to the old one (nothing is overwritten or renamed; `gbuffer.npy` is the default name and
is refused as an output):

```bash
../.venv/bin/python datagen.py --out data --gbuffers-only --gbuffer-out gbuffer_v7.npy   # 2400 frames, ~40 s, resumable
../.venv/bin/python migrate_ckpt.py             # v6 checkpoint → 6 zero stem columns for the glow (starts at exactly v6 quality)
../.venv/bin/python eval_ckpt.py --ckpt checkpoints/v7b_init.pt --data data --gbuffer gbuffer_v7.npy   # held-out PSNR, expect 29.35
../.venv/bin/python train.py --data data --gbuffer gbuffer_v7.npy --init checkpoints/v7b_init.pt \
    --steps 8000 --lr 5e-4 --warm 1000000 --val 160                                     # ~20 min on an M6, resumable
../.venv/bin/python export.py --name haunt_glow --data data --gbuffer gbuffer_v7.npy    # export/haunt_glow.onnx + haunt_glow.manifest.json
```

`train.py` and `export.py` take `--gbuffer` (default `gbuffer.npy`); `export.py` also takes
`--data`, and a candidate export (any `--name` other than `haunt`) writes its own
`<name>.manifest.json` instead of replacing `manifest.json`. Data generation resumes from
`progress.json` (its own keys per output file); training resumes from `checkpoints/haunt_resume.pt`.

## Measure it

`stitch/eval.html` is a standalone browser harness (it does not load the demo). It renders 5 fixed
views over 3 wisp layouts, the film reference for each, and the painted frame, and reports PSNR per
view, a square-halo metric, and GPU-synchronised stage timings (median of `runs`). The JSON result
is in a text box on the page.

```
http://localhost:8765/stitch/eval.html                                          # shipped model, 30 timing runs
http://localhost:8765/stitch/eval.html?model=../model/export/v6/haunt.onnx&runs=30   # compare another model
```

Close other tabs that use the GPU first: a second open demo tab raised the measured total from
about 41 ms to 47 ms in one run. A model with seven inputs (v6) and one with eight (v7) both work;
the page feeds each only the inputs it declares.

### Guardrails

Two checks guard the things that silently break this project (spec and evidence in
`.kiro/specs/dev-guardrails/`):

```bash
python3 model/check_layout.py                           # engine and painter agree: 8 targets in 9 places, 6 wisps, one terrain function in 3 languages
cd model && ../.venv/bin/python test_glow_pbt.py        # property-based tests of the fog-glow math (needs hypothesis)
```

The Kiro agent in `.kiro/agents/frankenframe.json` runs the layout check through hooks: at session
start, after every file write (shown to you), and again when the agent tries to finish. A failing
check there gives the agent another turn with the failure, so it has to fix the mismatch or explain it.

## Layout

```
raw/                       the body: the engine (state, no expensive light)
  shaders/scene.glsl         shared SDF world, shell-textured grass, wisp uniforms, camera jitter,
                               wispGlow() (the closed-form fog glow)
  shaders/materials.glsl     base colours and patterns (cheap in the engine, full in the reference)
  shaders/gbuffer.frag       the raw pass: 32-channel G-buffer in 8 targets, incl. 2x blade layer and fog glow
  shaders/haunt_common.glsl  film-grade reference lighting: GI, 15 soft lights, volumetrics
  shaders/ref_haunt_surface.frag, ref_haunt_fog.frag, ref_resolve.frag   its three passes
  shaders/taa.frag           temporal anti-aliasing (reprojection through world positions)
  shaders/raw_view.frag      G-buffer visualiser
  web/engine.js              WebGL2 engine (+ TAA, + strip-by-strip reference renderer)
  web/game.js                first-person walk, scripted tour, drifting wisps
model/                     the brain: the painter
  render.py                  headless driver for raw/shaders (moderngl)
  datagen.py                 renders (G-buffer → film frame) pairs with random wisp layouts, resumable;
                               --gbuffers-only re-renders just the G-buffers from the saved cameras
  painter.py                 the network
  train.py, export.py        training + ONNX export with parity check
  migrate_ckpt.py            adds the fog-glow input to a v6 checkpoint (6 zero stem columns)
  eval_ckpt.py               held-out PSNR of a checkpoint
  test_glow.py               checks for the fog-glow term (closed form, shader constants, G-buffer channels)
  test_glow_pbt.py           property-based tests of the fog-glow closed form (hypothesis)
  check_layout.py            cross-file check of the engine/painter contract (stdlib only)
  web/painter.js             onnxruntime-web wrapper
  export/haunt.onnx          the shipped painter (v7, eight inputs)
  export/v6/                 the previous painter (seven inputs, no fog glow), kept for comparison
stitch/                    the stitches: the demo page that wires engine → painter
  index.html, app.js         the demo
  eval.html, eval.js         the measurement harness (PSNR per view, halo metric, stage timings)
.kiro/specs/wisp-fog-glow/ the Kiro spec for the fog-glow change: requirements, design, tasks, evidence
.kiro/specs/dev-guardrails/ the Kiro spec for the two checks and the agent hooks
.kiro/agents/frankenframe.json  Kiro CLI agent: no shell, hooks run check_layout.py
.kiro/steering/            product, tech and structure notes Kiro loads every session
```

## Honest numbers

Measured on an Apple M6 Mac (Nov 2026), Chromium, WebGPU. Browser numbers come from
`stitch/eval.html` (median of 30 runs, GPU otherwise idle); native numbers from `model/bench.py`.

**Speed.** The live path vs the film reference it replaces, per frame:

| | live: engine + hand-off + painter (+ TAA) | film reference (quality 1) | speed-up |
|---|---|---|---|
| browser, 640×384 output (WebGL + ONNX on WebGPU) | 8.6 + 7.5 + 24.3 + 0.2 = **40.6 ms (~25 fps)** | **621–966 ms** | **~15–24×** |
| native, 640×384 output (GL + PyTorch MPS), *measured on v6* | 11.2 + 23.1 ≈ **34 ms** | **579 ms** | **~17×** |
| native, 1280×768 output, *measured on v6* | 33.5 + 108.7 ≈ **142 ms** | **1,827 ms** | **~13×** |

The native rows were measured on the v6 painter (seven render targets, no fog-glow term) and not
repeated for v7; the film reference itself did not change. The reference's cost depends on how
expensive the lighting is: 33 / 105 ms at 640×384 for quality 0 / 0.5 (1 sample, fewer lights and
steps, no bounce rays). The painter's cost doesn't change; it was trained once on the quality-1
lighting. Owning more state costs the engine a little: drawing every grass blade raised the engine
pass from ~4.5 to ~8.5 ms in the browser, and handing over 7 render targets instead of 4 raised the
hand-off from ~4.3 to ~6.8 ms. The 8th target (the fog glow) cost about a millisecond more: in the same
harness the hand-off went from 6.4–6.55 ms (7 targets) to 7.5 ms, the engine stayed at 8.6 ms and
the painter at about 24 ms, so the v6 total of 39.25 ms became 40.6 ms (+1.35 ms).

**Quality.** PSNR of painted frames against the film reference, on camera positions *and wisp
layouts* never seen in training: **30.77 dB** (PyTorch, 160 held-out frames, each with its own
random wisp layout; v6: 29.35 dB). In the browser (WebGL G-buffer → ONNX on WebGPU vs the
browser-rendered reference; 5 views over 3 different wisp layouts):

| | v6 | v7 |
|---|---|---|
| view facing a wisp (the hardest) | 27.03 dB | **28.91 dB** |
| mean of the other 4 views | 29.88 dB | **30.84 dB** (30.56–31.18) |
| mean of all 5 views | 29.31 dB | 30.45 dB |

Every one of the five views improved; the smallest gain is +0.05 dB. ONNX matches PyTorch to
within 3.3e-7 on held-out frames. One caveat: v7 also had 8,000 more fine-tuning steps than v6, and
we did not train a control without the glow input, so we cannot say how much of the gain is the
glow rather than the extra training. The halo boxes themselves are not a PSNR effect (see below).

**Stability.** Moving the camera in 2 cm steps, the share of blade-layer pixels that flip between
frames fell from 14–18% (binary blades with distance popping) to 7.5–11% (anti-aliased coverage,
smooth distance fade). Most of what remains is real parallax: near blades genuinely move. On a
constant-speed camera glide TAA cuts frame-to-frame noise in the painted output by 19% by our
metric, which also counts real motion and so understates the visible difference. It is off by
default: on screen it softens the painted frame and smears it while moving, which looked worse to us
than the shimmer it removes. Toggle it with **G** and judge by eye. (Both figures were measured on v6 and not repeated; TAA costs 0.2 ms in
the current harness.)

**What the painter gets right:** soft moonlight and shadows, ground mist and fog depth, the moon
halo, pumpkin glow spilling onto the grass, **coloured light from the moving wisps landing in the
right place for layouts it never trained on**, round soft halos around the wisps, and lit grass
blades that are exactly the engine's blades. Nothing is invented, so moving the camera moves the
same blades the engine drew.

**Fixed in v7: the glow boxes.** Until v6 the painted frame showed hard-edged square "glow boxes"
around the wisps: the painter had to create each halo in the mist from the few pixels of the wisp
sphere, and its coarsest layer spread that glow in a blocky shape (switching that layer from
nearest to bilinear upsampling softened the boxes but did not remove them). Now the engine supplies
the halo as an input, a closed-form, unshadowed fog-glow term per pixel in its own render target,
and the painter only adds the shadowing and the patchy mist. Side by side on the same views and
wisp layouts, v6 shows square edges around the near teal wisp, at the top left and beside the crypt;
v7 shows round, soft halos close to the reference, with pumpkin glow and stones unchanged. We judged
this by eye, on a PyTorch render of those views that reproduces the browser PSNR exactly. The
square-halo metric in `eval.html` did not separate the two (maximum 1.07 on v6, 1.07 on v7, both
below our 1.15 threshold), so it is reported but is not a pass/fail test.

**What it doesn't (yet):**
- **A mostly off-screen wisp at a frame corner.** In one held-out preview, a wisp that was mostly
  outside the frame, at a corner, got no glow in the painted frame. The engine's glow term is
  computed along every view ray, so we do not yet know whether the painter ignores a non-zero input
  there or has too little training signal at the frame edges. Not investigated further.
- **Fine surface detail.** Marble veins, stone grain and the carved pumpkin faces are clearer in
  the raw base colour than in the painted frame, but still softer than in the reference. So is
  the moon disk.

## How we got here (what didn't work)

- **v1–v3: the model painted textures *and* invented grass.** The raw frame had no grass; the
  painter was asked to produce blades from nothing. Without a GAN it painted a smooth, blade-less
  meadow (30.6 dB, the average of all possible blades). With a GAN it invented plausible,
  world-locked blades (29.5 dB, it looked like grass). But invented content is exactly the problem
  with AI-generated games: it isn't the game's grass. v5 moved the blades into the engine and gave
  the painter only the lighting.
- **v5: lights the painter had memorised.** The six wisps sat at fixed positions, so the painter
  learned one lit scene rather than lighting. v6 lets the wisps move: the engine owns their
  positions and hands over a cheap light term, and every training frame has a different layout.
  Quality on unseen views dropped from 30.4 to 29.35 dB, the price of a harder and more honest task.
- **v5: a raw frame that flickered.** Point-sampled blades at 320×192 and distance-based blade
  popping made the raw frame crawl when you moved, and the painter faithfully painted the crawl.
  v6 anti-aliases the blades analytically, fades them smoothly with distance, and adds TAA.
- **An ink-illustration painter** was dropped to focus on one film-grade look. Its lesson stayed:
  design the look and the raw signal together.
- **v7: the glow boxes.** The painter had to invent every wisp's halo, and no upsampling change
  removed the square boxes, so the engine now computes a cheap, unshadowed fog glow per wisp
  (closed form, no ray marching) and hands it over. Where to put it was the real question.
  **Option A** reused existing channels: the engine had one free channel and the glow needs three,
  so it replaced N·V (the view-angle term) and the centre blade coverage. That failed its first
  gate: the migrated painter started at 26.15 dB instead of 29.35. Diagnostic on the shipped v6
  painter with one input replaced at a time: N·V replaced by its mean cost 3.2 dB (26.16 dB), while
  computing the centre coverage from the four sub-pixel samples cost nothing (29.34 dB). The painter
  cannot rebuild N·V because it never sees the camera position. **Option B** adds an 8th render
  target for the glow and keeps all seven original ones untouched. Because the glow enters the stem
  separately, with six zero-initialised weights, the migrated painter started at exactly v6 quality
  (29.35 dB), and 8,000 fine-tuning steps (~20 min) took it to 30.77 dB (+1.42 dB). The boxes are
  gone in the side-by-side views, and the browser gates held: wisp-facing view +1.88 dB, no view
  worse, total frame time +1.35 ms. The change was built from a Kiro spec
  (`.kiro/specs/wisp-fog-glow/`: requirements, design, tasks and the measured evidence), which also
  kept a record of the dead end.

## Engineering notes (gotchas we hit)

- **One giant shader broke the GPU compiler.** The single-pass film reference returned NaN in the
  blue channel for whole SIMD groups (always 16- or 32-pixel blocks) on Apple's GL-on-Metal stack.
  Disabling *any* stage made it vanish, so it was a compiler problem, not a formula. Splitting
  the work into surface → fog → resolve passes fixed it and made it ~25% faster. The browser
  runs the same three passes.
- **WebGPU caps storage buffers per shader stage at 8.** onnxruntime-web's `Concat` binds one buffer
  per input plus one for the output. The painter's 1×1 stems are computed as sums of per-group
  convolutions (`SplitConv1x1`) so no feature concat gets wide; the widest remaining one joins the
  7 render targets `t0`–`t6`, which with its output uses exactly the 8 allowed. That limit is why
  the 8th render target (the wisp fog glow, `t7`) does not join that `Concat`: it feeds the stem
  directly, as two more `SplitConv1x1` parts (the glow and `log1p(4·glow)`). A ninth target would
  have to do the same. `export.py` asserts the limit.
- **The fog glow is one `atan` per wisp.** Along a ray the wisp kernel `1 / (1 + 6d²)` integrates in
  closed form, so the engine needs no marching and handles wisps behind the camera. The `6` is copied
  from the reference's fog code; `test_glow.py` fails if the two shaders disagree, and checks the
  formula against a 4096-step numerical integral. WebGL and desktop GL agree on the glow to 1.1e-4;
  they disagree on 2 of 61,440 pixels in one test view, where the blade-coverage decision sits
  exactly at its 0.5 threshold and the two drivers round it differently (a blade-edge difference that
  predates the glow).
- **A seven-input model and an eight-input one can share a page.** `Painter.paint` feeds a model only
  the inputs it declares, which is how `eval.html` compares v6 (seven inputs) with v7 in one session.
- **onnxruntime-web allows one `run()` at a time across all sessions.** `Painter.paint` serialises
  every call through a shared queue.
- **Sub-pixel blade samples reuse the centre ray's hit.** The engine draws the blade layer at 2×
  by tracing only the cheap shell layers per sub-pixel, never the full scene four times.
- **Nearest-neighbour upsampling makes boxes.** Inside the U-Net it turned the ¼-resolution branch
  into hard 8×8-pixel blocks around bright features; bilinear upsampling (same weights) softened them.
- **Expensive frames are rendered in strips** (Python and browser), with a GPU sync between
  strips, so a slow frame never trips the OS GPU watchdog or loses the WebGL context. The demo's
  reference gets its own per-frame time budget, so it keeps developing even when the painter is slow.
- **Long jobs survive power cuts.** Target rendering and training both checkpoint atomically and
  resume. (Tested by real power cuts, three times.)
- Screen-space effects (vignette, grain) are applied after painting, not learned: a
  translation-invariant CNN cannot know where the screen edge is.

## License

MIT. See [LICENSE](LICENSE).
