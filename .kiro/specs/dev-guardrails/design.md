# Design: dev guardrails

All paths are relative to the repository root. Nothing here changes an existing source file except the two steering documents (last task).

## 1. `model/check_layout.py`

### Shape

One file, standard library only (`argparse`, `ast`, `json`, `os`, `pathlib`, `re`, `sys`), compatible with Python 3.9 (no `match`, no `X | Y` types evaluated at runtime; `from __future__ import annotations` at the top). It never reads stdin and never writes.

```
main():
  root = --root or Path(__file__).resolve().parent.parent
  results = [check_targets(root), check_manifest(root), check_wisps(root), check_ground(root)]   # each returns a list of Result
  print one line per Result to stdout:  "ok   <name>: <summary>"  or  "FAIL <name>: <summary>"
  for each failing Result print its detail to stderr
  exit 1 if any failed else 0
```

A `Result` has `name`, `ok`, `summary` (stdout line) and `detail` (stderr text). The shared comparator `agree(name, items)` takes `[(file, label, value), ...]`; it passes when all values are equal, and otherwise builds the message "`<file> (<label>) = <value>`" for every item plus "values differ", so every failure names all files and values. A helper `find(root, relpath, regex, flags)` returns the match or raises `NotFound(relpath, regex)`, which `main()` turns into a failing Result (R1.5); a missing file is the same.

### Checks and patterns (each verified against the file contents on the current tree)

| Check | File | How the value is found |
|---|---|---|
| `targets:gbuffer.frag` | `raw/shaders/gbuffer.frag` | `layout\s*\(\s*location\s*=\s*(\d+)\s*\)\s*out\s+vec4\s+o(\d+)\s*;`; locations must equal the `o<i>` suffixes and be `0..n-1` each once; value = n |
| `targets:engine.js` | `raw/web/engine.js` | `export\s+const\s+N_TARGETS\s*=\s*(\d+)` |
| `targets:painter.py`, `targets:render.py` | `model/painter.py`, `model/render.py` | `ast.parse` the file, find the module-level `Assign` to `N_TARGETS` with an int constant (not a regex, so a comment cannot fool it) |
| `targets:raw_view.frag` | `raw/shaders/raw_view.frag` | all `uniform sampler2D ...;` statements, names matching `uG(\d+)`; must be `0..n-1`; value = n. `taa.frag` is not read (it samples only `uG0, uG1` by design) |
| `targets:app.js`, `targets:eval.js` | `stitch/app.js`, `stitch/eval.js` | `Painter\.load\([^)]*?inputs\s*:\s*(\d+)` |
| `targets:painter.js` | `model/web/painter.js` | `static\s+async\s+load\([^)]*?inputs\s*=\s*(\d+)` (the default) |
| `targets:haunt.onnx` | `model/export/haunt.onnx` | graph input names via the reader in section 1.1; names matching `^t\d+$` must be exactly `t0..t(n-1)`; value = n |
| `manifest:bytes` | `model/export/manifest.json` | `json.load`; `bytes` equals `os.path.getsize` of `haunt.onnx` |
| `manifest:widest_concat` | same | `widest_concat <= 7` (the 8-buffer WebGPU rule, `tech.md`) |
| `wisps:scene.glsl` | `raw/shaders/scene.glsl` | `#define\s+NUM_WISPS\s+(\d+)` |
| `wisps:game.js` | `raw/web/game.js` | `const\s+WISP_HOME\s*=\s*(\[.*?\])\s*;` (DOTALL), `json.loads`; length, and each entry has 3 numbers |
| `wisps:render.py` | `model/render.py` | `ast` module-level `Assign` to `DEFAULT_WISPS`, `ast.literal_eval`; length, 3 numbers each |
| `wisps:engine.js` | `raw/web/engine.js` | `this\.wisps\s*=\s*new\s+Float32Array\((\d+)\)` equals `3 * NUM_WISPS` |
| `wisps:home positions` | game.js, render.py | `WISP_HOME == DEFAULT_WISPS` element-wise (exact, they are the same literals) |
| `ground:game.js`, `ground:scene.glsl`, `ground:render.py` | see below | evaluated expression |

The two additions beyond the brief (`manifest:*`, `wisps:engine.js`, `wisps:home positions`) are cheap and each guards a real coupling; they can be dropped without touching the rest.

### 1.1 Reading ONNX input names without the `onnx` package

The ONNX file is a protobuf. The reader needs only: varint decoding; skipping a field by wire type (0 varint, 1 fixed 8 bytes, 2 length-delimited, 5 fixed 4 bytes); and these field numbers from `onnx.proto`: `ModelProto.graph = 7`, `GraphProto.input = 11`, `ValueInfoProto.name = 1`. It walks the top-level fields, takes the bytes of field 7, walks those for every field 11, and reads each field 1 string. Weight blobs are skipped by length, never copied, so the 1.2 MB file reads in well under a millisecond of parsing. Graph inputs that are not named `t<digits>` are ignored (a graph that lists initializers as inputs would otherwise inflate the count). If the field numbers were ever wrong, the reader finds no inputs and the check fails loudly (R1.5); the mutation test with the 7-input v6 model proves it reads real inputs (R5.2).

The brief proposed the manifest for this; the manifest has no `inputs` field. The alternative, adding `inputs` to `export.py`'s manifest, would change an existing file and would still not check the model that ships, so it is not done.

### 1.2 Comparing the three `groundH` copies

Extract the returned expression from each file:
- `raw/web/game.js`: `export function groundH(x, z) { return <expr>; }` then `Math.sin` to `sin`, `Math.cos` to `cos`;
- `raw/shaders/scene.glsl`: `float groundH(vec2 xz) { return <expr>; }` then `xz.x` to `x`, `xz.y` to `z`;
- `model/render.py`: `ast` finds `def ground_h(x, z)`, takes its `Return` value source, `math.sin` to `sin`, `math.cos` to `cos`.

Each expression is parsed with `ast.parse(..., mode="eval")` and evaluated by a small recursive evaluator that accepts only `Constant` (int, float), `Name` in `{x, z}`, `BinOp` `+ - * /`, unary minus, and `Call` of `sin` or `cos` with one argument. Anything else raises "unsupported syntax in <file>: <node>", which fails the check (so a new term such as `pow(...)` or `abs(...)` forces the checker to be updated rather than being ignored). Each is evaluated at the 25 points of `{-19, -7.3, 0, 2.1, 13.7}` squared, and the three result vectors must agree within 1e-12. The failure message prints the two expression strings and the first grid point where they differ, with both values. This checks the whole expression, not only a list of coefficients, so swapping `sin` and `cos` or an operator is also caught.

### 1.3 Output

stdout, one line per check, for example:
```
ok   targets: 8 (gbuffer.frag 8, engine.js 8, painter.py 8, render.py 8, raw_view.frag 8, app.js 8, eval.js 8, painter.js 8, haunt.onnx 8)
ok   manifest: bytes 1236746, widest_concat 7
ok   wisps: 6 (scene.glsl 6, game.js 6, render.py 6, engine.js Float32Array(18)), home positions equal
ok   ground: game.js, scene.glsl, render.py agree on 25 points
```
On failure the stdout line starts with `FAIL`, and stderr carries, for example:
```
FAIL targets: values differ
  raw/shaders/gbuffer.frag (declared outputs) = 8
  raw/web/engine.js (N_TARGETS) = 7
  ...
  Make them equal (see .kiro/steering/structure.md, "Files that must change together").
```
Exit 0 / 1 as in R1. Time budget: all reads are small files plus one 1.2 MB scan; the expected total is a few tens of milliseconds, measured in task 1.2.

### 1.4 What it cannot catch (stated, not hidden)

It checks counts and one function, not meaning: two files can agree on 8 targets while channel 10 means different things. It reads text with regular expressions, so a refactor that changes the text shape (for example computing `N_TARGETS` from another constant) makes a check fail with "pattern not found"; the fix is to update the checker, which R1.5 forces.

## 2. `model/test_glow_pbt.py`

### Reuse

`from test_glow import glow_terms, quadrature, scene_k, wisp_colours, T_MAX`. `test_glow.py` has no import-time side effects other than inserting its folder in `sys.path`; its `main()` is guarded. `glow_terms(ro, rd, t_end, wisps, k)` returns the per-wisp integrals for each ray, shape `(N, 6)`; `quadrature(...)` returns the per-wisp midpoint integral, shape `(6,)`. Colour weighting (`integrals @ wisp_colours()`) is the one line the properties repeat, because `test_glow.py` has it inline in its G-buffer check.

### Strategies and profile

- camera position and wisp positions: three floats each in [-50, 50], `allow_nan=False`, `allow_infinity=False`; six wisps per example;
- ray direction: two angles (azimuth in [0, 2*pi], elevation in [-pi/2, pi/2]) turned into a unit vector, so no zero-length rays exist;
- `t_end`: float in [0, 80] (covers below, at and above `T_MAX = 40`);
- translation vector: three floats in [-50, 50]; colour scale `s`: float in [0, 10]; wisp index: integer in [0, 5].

`settings.register_profile("repeatable", derandomize=True, database=None, max_examples=200, deadline=None)` is loaded at import, so every machine draws the same examples (R3.4). The file's `main()` calls each property function (hypothesis-decorated functions can be called directly), prints `ok   <name>` or `FAIL <name>` with the exception text, and exits 1 on any failure. No pytest is needed (the venv has none).

### Properties

| ID | Property | Tolerance | Notes |
|---|---|---|---|
| a | per-wisp integral and weighted glow are finite and >= -1e-12 | 1e-12 | the atan difference can round to a tiny negative number for tiny `t_end` |
| b | `t1 <= t2` implies `glow(t1) <= glow(t2) + 1e-12` | 1e-12 | the integrand is positive |
| c | `t_end >= 40` gives glow identical to `t_end = 40` | exact | the code clamps with `np.minimum` |
| d | integral_i <= `pi / (K * c_i)`, `c_i = sqrt(max(|w_i - o|^2 - t0_i^2, 0) + 1/K)` | 1e-12 | the test recomputes only `c`, from the geometry; the bound holds because the atan difference is below `pi` |
| e | translating `ro` and all wisps by `v` leaves glow unchanged | 1e-9 | coordinates up to ~100 m after translation lose ~1e-14 in double precision |
| f | scaling wisp j's colour by `s` changes the glow by exactly `(s-1) * I_j * colour_j` | 1e-9 | close to a tautology of `integrals @ colours`; kept because the engine adds `WISP_COLS[i] * s_i` and the property documents that linearity |
| g | closed form vs `quadrature()` per wisp | 1e-4 | midpoint rule at 4096 steps: error is about `h^2/24 * |f'(T) - f'(0)|`, below 2e-5 for `h = 40/4096` since `|f'| < 1.7`; the same tolerance `test_glow.py` uses |

### What it is worth

Properties a to e and g widen the inputs for the numpy port of the formula. The port is tied to the shader by `test_glow.py` check (c) on a real G-buffer (GPU needed); the properties themselves do not run GLSL. Property f is a sanity check of the port, not a test of the shader. `hypothesis` is the only new dependency (development only, installed in the project venv with `pip install hypothesis`; `tech.md` currently says there are no other dependencies and is updated in the last task).

## 3. `.kiro/agents/frankenframe.json`

### Mapping of the brief to V3

The brief's tool names are old (CLI 2.x) names. V3 uses tags (`read`, `write`, ...) and tool IDs. The intended tool set maps as: read -> `read_file`, glob -> `file_search`, grep -> `grep_search`, plus `list_directory` for orientation; write -> `fs_write`, `fs_append`; edit -> `str_replace`. The tag `write` also covers `code` (a code-rewriting tool) and `delete_file`, and the tag `read` also covers `code` and `introspect`, so the draft uses the tags and removes the extras with `excludedTools`. Whether `tools` accepts exact IDs instead is settled in task 3.2 (the result is recorded; if exact IDs are accepted they are preferred).

### Draft

```json
{
  "name": "frankenframe",
  "description": "FrankenFrame development agent. Reads and edits source files only (no shell). The engine/painter layout contract is checked at session start and after every write.",
  "prompt": "You work on FrankenFrame, a split renderer: the engine (raw/) owns world state and cheap rendering; the painter (model/) only adds expensive lighting and never invents content. Several facts must agree across files: the number of render targets, the number of wisps and the groundH() terrain function. model/check_layout.py checks them; its result is shown to you at session start and after every file write. If a check fails, fix the mismatch first, or tell the user why the change is intended. You have no shell: the user runs training, data generation, tests and exports. Never edit model/data, model/checkpoints or model/export by hand.",
  "tools": ["read", "write"],
  "excludedTools": ["code", "delete_file", "introspect"],
  "permissions": {
    "rules": [
      { "capability": "fs_read", "effect": "allow" },
      { "capability": "fs_write", "match": ["model/data/**", "model/checkpoints/**", "model/export/**"], "effect": "deny" },
      { "capability": "fs_write", "match": ["raw/**", "model/**", "stitch/**", ".kiro/**", "README.md", "index.html"], "effect": "allow" }
    ]
  },
  "resources": ["file://.kiro/steering/**/*.md", "file://README.md"],
  "hooks": [
    {
      "name": "layout-contract-status",
      "trigger": "SessionStart",
      "timeout": 10,
      "action": { "type": "command", "command": "python3 model/check_layout.py 2>&1 || true" }
    },
    {
      "name": "layout-contract-check",
      "trigger": "PostToolUse",
      "matcher": "^(fs_write|fs_append|str_replace)$",
      "timeout": 10,
      "action": { "type": "command", "command": "python3 model/check_layout.py" }
    }
  ]
}
```

### Why the two hooks differ

- **SessionStart**: on exit 0 the hook's stdout is added to the agent's context; on any other exit only a warning goes to the user. The command therefore merges stderr into stdout and always exits 0, so the agent sees the status line by line (including FAIL lines) whether or not the contract holds.
- **PostToolUse**: the tool has already run, so the hook cannot undo it; it can only report. A non-zero exit shows a warning from stderr. The Kiro pages disagree on whether the model also receives that stderr, so this is tested (task 3.4) and not assumed. The matcher is anchored and lists only the three writing tools the agent has; a `write` tag matcher would also match `code` and `delete_file`.
- **Contingency (only if 3.4 shows the model does not see the message)**: add `{ "name": "layout-contract-stop", "trigger": "Stop", "action": { "type": "command", "command": "python3 model/check_layout.py" } }`. For `Stop`, the docs state that exit 1 starts another turn using stderr as the reason, so the agent cannot end its turn while the contract is broken. Cost: one more check per turn; benefit: documented feedback to the model.
- The hook command is run by Kiro in the project root (the docs say "project root"; the script does not rely on it because it finds the repo from its own path). The model has no shell, so it cannot run the command or change the hook.

### Unverified and settled by tasks, not assumed

| Item | Where settled |
|---|---|
| `excludedTools` and the `permissions` rule fields (`match`, `effect`; precedence of deny over allow) behave as drafted | 3.2 (`validate`), 3.3 (tool list), 3.6 (denied write) |
| `tools` accepts the tags `read` and `write` in V3 and the effective tool list has no shell | 3.3 |
| `matcher` with `^(a|b|c)$` matches the three tool IDs | 3.4 (the hook fires on `fs_write` and on `str_replace`) |
| inline hook field `timeout` (seconds) is honoured | 3.2 |
| relative `file://` resources resolve from the workspace root | 3.3 |
| stderr of a failing PostToolUse hook reaches the model | 3.4, with the contingency above |
| `kiro-cli agent validate` checks the V3 schema | 3.2; if it does not, `/agent schema` is used and the limit is noted |

## 4. Evidence plan

Commands are run by the developer in a terminal; Kiro has no shell here. Evidence goes in `.kiro/specs/dev-guardrails/evidence/` (file names in tasks.md). Mutations of the layout check run on a copy of the tree through `--root`, so no tracked file is edited and nothing needs reverting; the one mutation of `test_glow.py` (for the property tests) is made on a copy of `model/` and run from there. The agent session runs on a scratch branch; the contract-breaking write is reverted with git afterwards.

## 5. Risks

- **Pattern drift.** A refactor changes the text a regex expects and the check fails with "pattern not found". Intended: loud, and fixed in one file.
- **Check on every write.** The PostToolUse hook runs the check after every write, including unrelated ones such as a README edit, and reports an existing failure each time. The check is fast, so the cost is noise only when the contract is already broken.
- **Hook feedback may not reach the model.** Handled by task 3.4 and the Stop-hook contingency.
- **Agent file schema.** The V3 schema is documented but several fields above are unconfirmed on this machine; `agent validate` and the session checks in tasks 3.2 to 3.6 decide, and the file is adjusted to what is observed.
- **`hypothesis` is a new dev dependency.** Pinned in the evidence (version printed in the run output); not needed at runtime.
