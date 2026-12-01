# Requirements: dev guardrails

## Problem

Three of this repo's invariants live in several files at once and are checked only by reading or by a GPU run:

- the number of render targets (8 today) is written in the G-buffer shader, the engine, the painter, the headless driver, the viewer shader, two `Painter.load` calls, the painter wrapper's default and the exported ONNX graph;
- the number of wisps (6) and the terrain function `groundH()` are copied between GLSL, JavaScript and Python;
- the closed-form fog glow (`wispGlow()`) is tested only at points chosen by hand.

A mismatch in the first two fails late or silently (for example a stale 7-input model still runs, because `Painter.paint` feeds a model only the inputs it declares). The wisp-fog-glow work needed a manual search for every `7` and `28` when the 8th target was added.

## Scope

Two guardrails and one Kiro agent hook that enforces the first while Kiro edits files:

1. `model/check_layout.py`: a fast static cross-file check of the engine/painter contract.
2. `model/test_glow_pbt.py`: property-based tests of the fog-glow closed form.
3. `.kiro/agents/frankenframe.json`: a project agent that runs the check at session start and after every file write.

Not in scope: checking what each G-buffer channel means (only counts are checked), running any GPU or training code, adding CI configuration, changing any shader, engine, painter or model file.

## Facts verified in the repo before writing this spec

These differ from the brief in three places; the spec uses the real names.

| Brief | Real |
|---|---|
| `model/export/manifest.json` holds the `inputs` | It has no `inputs` field (keys: `name`, `ckpt`, `bytes`, `params`, `gflop_320x192_to_640x384`, `widest_concat`, `max_abs_diff_vs_torch`). The input count is read from the graph inside `model/export/haunt.onnx` instead. |
| `groundH()` exists in `game.js` and `scene.glsl` | There is a third copy: `ground_h()` in `model/render.py` (used for camera placement in `datagen.py` and `test_glow.py`). All three are checked. |
| `inputs:` passed to `Painter.load` in `stitch/app.js` | Also in `stitch/eval.js`, and `model/web/painter.js` has a default (`inputs = 8`). All three are checked. |

Other facts used: `N_TARGETS` is a module-level constant in `raw/web/engine.js`, `model/painter.py` and `model/render.py`; `raw/shaders/raw_view.frag` declares `uniform sampler2D uG0, ..., uG7;` (`taa.frag` declares only `uG0, uG1` on purpose and is not checked); `NUM_WISPS` is `#define NUM_WISPS 6` in `raw/shaders/scene.glsl`; `WISP_HOME` is a module-private `const` in `raw/web/game.js`; `DEFAULT_WISPS` is in `model/render.py`; `raw/web/engine.js` allocates `this.wisps = new Float32Array(18)`, which is `3 * NUM_WISPS` and a further copy of the wisp count.

Kiro CLI V3 facts (from the Kiro docs; items marked "to confirm" are settled by task 3.2 and 3.4, not assumed): agent files have no version field; hooks are an array of `{name, trigger, matcher?, action, timeout?}`; the tool names `edit`, `glob` and `grep` are not V3 tool IDs (the IDs are `str_replace`, `file_search`, `grep_search`); `allowedTools` is replaced by `permissions`.

## Glossary

- **Contract**: the facts that must agree across files (R2).
- **Check**: one named comparison in `check_layout.py`, printed as one line.
- **Property**: one `hypothesis` test in `test_glow_pbt.py`.
- **Developer commands**: commands run by the developer in a terminal. Kiro has no shell in this setup, so the agent and Kiro never run them.

## User stories and acceptance criteria

### R1. The layout check is cheap and runs anywhere
*As a developer, I want to run one command and know in under a second whether the engine and painter still agree, without a GPU or the venv.*

1. THE check SHALL be the single file `model/check_layout.py`, using only the Python standard library, runnable as `python3 model/check_layout.py` from any working directory on Python 3.9 or newer, with no GPU, network, numpy or torch.
2. WHEN every check passes THE script SHALL print one line per check to stdout and exit 0.
3. THE total run time on the current tree SHALL be under 1 s (measured in task 1.2, not assumed).
4. IF any check fails THEN THE script SHALL exit 1, print the passing and failing lines to stdout, and print for each failing check to stderr one message that names every file involved with the value found in each and says which values differ.
5. IF a file or an expected pattern is not found THEN THE script SHALL fail that check with the file and the expected pattern in the message; it SHALL NOT skip the check silently.
6. THE script SHALL accept `--root PATH` (default: the repository root, found from the script's own location) so mutations can be tested on a copy of the tree without editing tracked files.
7. THE script SHALL NOT write any file and SHALL NOT read stdin (the Kiro hook passes JSON on stdin).

### R2. What the check compares
1. **Render-target count.** THE following SHALL all give the same number n:
   (a) the count of `layout(location = i) out vec4 oi;` declarations in `raw/shaders/gbuffer.frag`, with locations `0..n-1` each used once;
   (b) `N_TARGETS` in `raw/web/engine.js`, `model/painter.py` and `model/render.py`;
   (c) the number of `uG<i>` samplers declared in `raw/shaders/raw_view.frag`, numbered `0..n-1`;
   (d) `inputs:` in the `Painter.load(...)` call of `stitch/app.js` and of `stitch/eval.js`, and the `inputs = n` default in `model/web/painter.js`;
   (e) the number of graph inputs of `model/export/haunt.onnx`, whose names SHALL be exactly `t0..t(n-1)`.
2. **Manifest.** THE `bytes` field of `model/export/manifest.json` SHALL equal the size of `model/export/haunt.onnx` (it detects a manifest left over from another model), and `widest_concat` SHALL be at most 7 (the WebGPU storage-buffer rule in `tech.md`). These two are additions to the brief, in place of the missing `inputs` field.
3. **Wisps.** `NUM_WISPS` in `raw/shaders/scene.glsl`, the length of `WISP_HOME` in `raw/web/game.js` and the length of `DEFAULT_WISPS` in `model/render.py` SHALL be equal, every entry SHALL have 3 numbers, and the `Float32Array(k)` allocation of `this.wisps` in `raw/web/engine.js` SHALL have `k = 3 * NUM_WISPS`. THE home positions in `WISP_HOME` and `DEFAULT_WISPS` SHALL be equal (addition: `render.py` documents them as the same points).
4. **Terrain.** THE expression returned by `groundH()` in `raw/shaders/scene.glsl`, by `groundH()` in `raw/web/game.js` and by `ground_h()` in `model/render.py` SHALL give the same value (absolute difference below 1e-12) on a fixed grid of at least 25 (x, z) points. THE evaluation SHALL use a restricted evaluator (numbers, `x`, `z`, `+ - * /`, `sin`, `cos`) and SHALL fail on any other syntax rather than guess.
5. THE script SHALL NOT claim to check channel meanings, material tags or the glow formula; those stay with `test_glow.py` and the browser harness.

### R3. Property-based tests of the fog glow
*As a developer, I want the closed-form glow checked on many generated rays and wisp layouts, not only the handful in `test_glow.py`.*

1. THE tests SHALL be in `model/test_glow_pbt.py`, use the `hypothesis` library, and import `glow_terms()`, `quadrature()`, `scene_k()`, `wisp_colours()` and `T_MAX` from `model/test_glow.py` instead of re-porting the math.
2. THE file SHALL be runnable as `../.venv/bin/python test_glow_pbt.py` from `model/`, print one line per property, and exit non-zero if any property fails.
3. THE properties SHALL be, for generated camera positions, unit ray directions, `t_end` values and six wisp positions:
   (a) the per-wisp integrals and the colour-weighted glow are finite and not below -1e-12;
   (b) glow is non-decreasing in `t_end` (tolerance 1e-12);
   (c) for `t_end >= T_MAX` the glow equals the glow at `T_MAX` exactly;
   (d) each wisp's integral is at most `pi / (K * c)` with `c = sqrt(miss^2 + 1/K)`, where `miss` is the wisp's distance from the ray's line;
   (e) translating the camera and all wisps by one vector leaves the glow unchanged (tolerance 1e-9);
   (f) scaling one wisp's colour by `s` scales that wisp's contribution to the glow by `s` (tolerance 1e-9);
   (g) the closed form matches `quadrature()` within 1e-4 per wisp.
4. THE strategies SHALL be bounded (coordinates within +-50 m, `t_end` in [0, 80], no NaN or infinity) and THE settings profile SHALL be derandomized with the example database off, so two runs on any machine run the same examples.
5. `hypothesis` is a development-only dependency installed in the project venv; it SHALL NOT be required at runtime or by `check_layout.py`.
6. THE tests exercise the numpy port in `test_glow.py`, which `test_glow.py` check (c) ties to the GLSL on a real G-buffer. They do not run the shader.

### R4. A Kiro agent enforces the contract while editing
1. `.kiro/agents/frankenframe.json` SHALL define a project agent `frankenframe` in the Kiro CLI V3 format (name, description, prompt, tools, permissions, resources, hooks array), and `kiro-cli agent validate --path .kiro/agents/frankenframe.json` SHALL accept it.
2. THE agent's `tools` SHALL be limited to reading and file writing: read file, list directory, file search (glob), grep, `fs_write`, `fs_append` and `str_replace`. THE agent SHALL have no shell, web, subagent or code-intelligence tool, and no tool that deletes files.
3. THE agent's `resources` SHALL include the steering documents under `.kiro/steering/`.
4. THE agent's permissions SHALL deny writes to `model/data/`, `model/checkpoints/` and `model/export/` (generated artifacts and training data are never edited by hand) and allow writes to the source folders.
5. A `SessionStart` hook SHALL run `python3 model/check_layout.py` with stderr merged into stdout and an exit status of 0, so that the contract status is in the agent's context at the start whether or not it passes.
6. A `PostToolUse` hook with a matcher for the file-writing tools SHALL run `python3 model/check_layout.py`, so that a write that breaks the contract is reported immediately.
7. WHEN the PostToolUse check fails THE agent SHALL be told. The Kiro docs conflict on whether stderr of a non-zero PostToolUse hook reaches the model or only the user; THE behaviour SHALL be tested in a real session (R5.4), and IF the model does not see it THEN a `Stop` hook running the same command SHALL be added (a non-zero `Stop` hook starts another turn with its stderr as the reason, which the docs state clearly).
8. THE hooks SHALL run the command; THE model SHALL NOT be given a shell to run it.

### R5. Evidence
*Commands in this section are run by the developer outside Kiro; evidence is saved in `.kiro/specs/dev-guardrails/evidence/`.*
1. BOTH guardrails SHALL be run on the current tree and pass, with their output saved.
2. THE layout check SHALL be shown to catch real breaks: for each of at least these mutations, applied on a copy of the tree with `--root`, it exits 1 with a message naming both files and both values: engine `N_TARGETS`; painter `N_TARGETS`; a removed `layout(location = ...)` line; a removed `uG7` sampler; `inputs:` in `app.js`; `inputs:` in `eval.js`; the `painter.js` default; `NUM_WISPS`; one entry removed from `WISP_HOME`; one entry removed from `DEFAULT_WISPS`; `Float32Array(18)` changed; one `groundH` coefficient changed in each of its three copies; the 7-input v6 model (`model/export/v6/haunt.onnx`) copied over `haunt.onnx`; a wrong `bytes` in the manifest.
3. THE property tests SHALL be shown to catch real breaks: with a deliberate bug in the numpy port (for example the 40 m clamp removed, or `1/K` removed from `c`) the affected properties fail and `hypothesis` prints a counterexample; after reverting, they pass.
4. THE PostToolUse hook SHALL be shown to fire in a real `kiro-cli --agent frankenframe` session on a scratch branch: a write that breaks the contract produces the failure message, and the transcript shows whether the agent saw it (R4.7).
5. THE session SHALL also show the tool list (no shell), the steering resources loaded, the SessionStart status in the agent's context, and a denied write to `model/data/`.
6. Anything not shown in a transcript or a saved output SHALL be reported as not verified.

### R6. Documentation
1. WHEN all of the above exists THE steering documents `.kiro/steering/structure.md` and `.kiro/steering/tech.md` SHALL list the two new files and the agent, say how to run the checks, and record `hypothesis` as a development-only dependency.
