#!/usr/bin/env python3
"""Static cross-file check of the engine/painter contract. Standard library only.

    python3 model/check_layout.py              # from anywhere; no GPU, no numpy, no venv needed
    python3 model/check_layout.py --root DIR   # check a copy of the tree (used to test the checker)

Prints one line per check on stdout. Exit 0 if every check passes. Exit 1 otherwise: failing details go
to stderr and name every file involved with the value found in it.

What it compares (see .kiro/specs/dev-guardrails/design.md):
  targets   the number of render targets: gbuffer.frag outputs, N_TARGETS (engine.js, painter.py,
            render.py), uG samplers in raw_view.frag, `inputs` of Painter.load (app.js, eval.js,
            the default in painter.js) and the input names t0..tn-1 inside model/export/haunt.onnx
  manifest  model/export/manifest.json describes the shipped model: bytes, widest_concat <= 7
  wisps     NUM_WISPS (scene.glsl), WISP_HOME (game.js), DEFAULT_WISPS (render.py), the Float32Array
            behind uWisps (engine.js), and that the home positions are the same points
  ground    groundH() in scene.glsl and game.js and ground_h() in render.py give the same height

It checks counts and one function, not what each G-buffer channel means. It reads source text, so a
refactor that changes the text shape makes a check fail with "pattern not found": update this file.
It never reads stdin and never writes anything.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

MAX_CONCAT = 7                      # WebGPU: 8 storage buffers per stage, one is the Concat output
GRID = [-19.0, -7.3, 0.0, 2.1, 13.7]   # (x, z) sample grid for the terrain comparison
GROUND_TOL = 1e-12


class CheckError(Exception):
    """A file, pattern or structure the checker expected is missing or malformed."""


class Result:
    def __init__(self, name: str, summary: str, problems: list, hint: str = ""):
        self.name, self.summary, self.problems, self.hint = name, summary, problems, hint

    @property
    def ok(self) -> bool:
        return not self.problems


# ----------------------------------------------------------------------- reading ---
def read_text(root: Path, rel: str) -> str:
    p = root / rel
    if not p.is_file():
        raise CheckError(f"{rel}: file not found")
    return p.read_text(encoding="utf-8", errors="replace")


def find(root: Path, rel: str, pattern: str, flags: int = 0) -> "re.Match":
    m = re.search(pattern, read_text(root, rel), flags)
    if not m:
        raise CheckError(f"{rel}: pattern not found: {pattern}")
    return m


def py_const(root: Path, rel: str, name: str):
    """Value of a module-level `name = <literal>` in a Python file, read with ast (comments cannot fool it)."""
    src = read_text(root, rel)
    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError as e:
        raise CheckError(f"{rel}: cannot parse as Python ({e})")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                raise CheckError(f"{rel}: {name} is not a plain literal")
    raise CheckError(f"{rel}: no module-level assignment to {name}")


def agree(items: list) -> list:
    """items: [(file, label, value)]. Returns problem lines (empty if all values are equal)."""
    if len({v for _, _, v in items}) <= 1:
        return []
    out = ["values differ:"]
    out += [f"  {f} ({label}) = {v}" for f, label, v in items]
    return out


def short(path: str) -> str:
    return path.rsplit("/", 1)[-1]


# ----------------------------------------------------------- ONNX input names ---
def _varint(buf, i: int):
    val, shift = 0, 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, i
        shift += 7


def _fields(buf):
    """Yield (field_number, wire_type, value) of one protobuf message. Length-delimited values are
    zero-copy slices of `buf`; weight blobs are skipped by length and never copied."""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value, i = None, i + 8
        elif wire == 2:
            length, i = _varint(buf, i)
            if i + length > n:
                raise ValueError("length-delimited field runs past the end of the message")
            value, i = buf[i:i + length], i + length
        elif wire == 5:
            value, i = None, i + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield field, wire, value


def onnx_input_names(data: bytes) -> list:
    """Graph input names of an ONNX file. onnx.proto: ModelProto.graph = 7, GraphProto.input = 11,
    ValueInfoProto.name = 1."""
    names = []
    for f, w, graph in _fields(memoryview(data)):
        if f == 7 and w == 2:
            for gf, gw, vi in _fields(graph):
                if gf == 11 and gw == 2:
                    for vf, vw, nm in _fields(vi):
                        if vf == 1 and vw == 2:
                            names.append(bytes(nm).decode("utf-8"))
    return names


# ------------------------------------------------------- restricted expression evaluator ---
def _evaluate(node, x: float, z: float) -> float:
    import math
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, x, z)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in ("x", "z"):
        return x if node.id == "x" else z
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _evaluate(node.operand, x, z)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, b = _evaluate(node.left, x, z), _evaluate(node.right, x, z)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        return a / b
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("sin", "cos")
            and len(node.args) == 1 and not node.keywords):
        v = _evaluate(node.args[0], x, z)
        return math.sin(v) if node.func.id == "sin" else math.cos(v)
    raise CheckError(f"unsupported syntax in a groundH expression: {type(node).__name__} "
                     f"(the checker only knows numbers, x, z, + - * /, sin, cos: extend it deliberately)")


def parse_expr(file: str, expr: str):
    try:
        return ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise CheckError(f"{file}: cannot parse the groundH expression {expr!r} ({e})")


# ----------------------------------------------------------------------- checks ---
def check_targets(root: Path) -> Result:
    items, problems = [], []

    def add(file, label, getter):
        try:
            items.append((file, label, getter()))
        except (CheckError, ValueError, IndexError, UnicodeDecodeError) as e:
            problems.append(str(e) if isinstance(e, CheckError) else f"{file}: {label}: {e}")

    def gbuffer_outputs():
        rel = "raw/shaders/gbuffer.frag"
        src = read_text(root, rel)
        found = re.findall(r"layout\s*\(\s*location\s*=\s*(\d+)\s*\)\s*out\s+vec4\s+o(\d+)\s*;", src)
        if not found:
            raise CheckError(f"{rel}: pattern not found: layout(location = i) out vec4 oi;")
        locs = sorted(int(a) for a, _ in found)
        if locs != list(range(len(found))):
            raise CheckError(f"{rel}: output locations {locs} are not 0..{len(found) - 1} each used once")
        if any(a != b for a, b in found):
            raise CheckError(f"{rel}: a location does not match its oN name: {found}")
        return len(found)

    def sampler_count():
        rel = "raw/shaders/raw_view.frag"
        src = read_text(root, rel)
        idx = []
        for decl in re.findall(r"uniform\s+sampler2D\s+([^;]+);", src):
            idx += [int(m) for m in re.findall(r"\buG(\d+)\b", decl)]
        if not idx:
            raise CheckError(f"{rel}: pattern not found: uniform sampler2D uG0, ...;")
        if sorted(idx) != list(range(len(idx))):
            raise CheckError(f"{rel}: uG samplers {sorted(idx)} are not uG0..uG{len(idx) - 1} each once")
        return len(idx)

    def onnx_inputs():
        rel = "model/export/haunt.onnx"
        p = root / rel
        if not p.is_file():
            raise CheckError(f"{rel}: file not found")
        names = onnx_input_names(p.read_bytes())
        ts = [n for n in names if re.fullmatch(r"t\d+", n)]
        if not ts:
            raise CheckError(f"{rel}: no graph input named t<digits> (inputs found: {names})")
        if sorted(ts, key=lambda s: int(s[1:])) != [f"t{i}" for i in range(len(ts))] or len(set(ts)) != len(ts):
            raise CheckError(f"{rel}: graph inputs {ts} are not t0..t{len(ts) - 1} each once")
        return len(ts)

    def js_int(rel, pattern):
        return lambda: int(find(root, rel, pattern).group(1))

    add("raw/shaders/gbuffer.frag", "declared outputs", gbuffer_outputs)
    add("raw/web/engine.js", "N_TARGETS", js_int("raw/web/engine.js", r"export\s+const\s+N_TARGETS\s*=\s*(\d+)"))
    add("model/painter.py", "N_TARGETS", lambda: py_const(root, "model/painter.py", "N_TARGETS"))
    add("model/render.py", "N_TARGETS", lambda: py_const(root, "model/render.py", "N_TARGETS"))
    add("raw/shaders/raw_view.frag", "uG samplers", sampler_count)
    add("stitch/app.js", "Painter.load inputs", js_int("stitch/app.js", r"Painter\.load\([^)]*?inputs\s*:\s*(\d+)"))
    add("stitch/eval.js", "Painter.load inputs", js_int("stitch/eval.js", r"Painter\.load\([^)]*?inputs\s*:\s*(\d+)"))
    add("model/web/painter.js", "inputs default",
        js_int("model/web/painter.js", r"static\s+async\s+load\s*\([^)]*?inputs\s*=\s*(\d+)"))
    add("model/export/haunt.onnx", "graph inputs", onnx_inputs)

    problems += agree(items)
    values = sorted({v for _, _, v in items})
    detail = ", ".join(f"{short(f)} {v}" for f, _, v in items)
    summary = f"{values[0]} ({detail})" if len(values) == 1 and not problems else f"{len(problems)} problem(s)"
    return Result("targets", summary, problems,
                  'Update every place together: .kiro/steering/structure.md, "Files that must change '
                  'together when the G-buffer layout changes".')


def check_manifest(root: Path) -> Result:
    problems = []
    rel_m, rel_o = "model/export/manifest.json", "model/export/haunt.onnx"
    try:
        manifest = json.loads(read_text(root, rel_m))
    except json.JSONDecodeError as e:
        raise CheckError(f"{rel_m}: not valid JSON ({e})")
    onnx = root / rel_o
    if not onnx.is_file():
        raise CheckError(f"{rel_o}: file not found")
    size = onnx.stat().st_size
    for key in ("bytes", "widest_concat"):
        if not isinstance(manifest.get(key), int):
            problems.append(f"{rel_m}: field {key!r} missing or not an integer (found {manifest.get(key)!r})")
    if not problems:
        if manifest["bytes"] != size:
            problems += ["manifest does not describe this model:",
                         f"  {rel_m} (bytes) = {manifest['bytes']}",
                         f"  {rel_o} (file size) = {size}"]
        if manifest["widest_concat"] > MAX_CONCAT:
            problems += ["a Concat wider than the WebGPU limit:",
                         f"  {rel_m} (widest_concat) = {manifest['widest_concat']}",
                         f"  limit (8 storage buffers per stage, one for the output) = {MAX_CONCAT} inputs"]
    summary = "" if problems else f"bytes {size}, widest_concat {manifest['widest_concat']}"
    return Result("manifest", summary or f"{len(problems)} problem(s)", problems,
                  "Re-export with model/export.py so the manifest and the model come from the same run.")


def _check_wisp_list(file: str, label: str, wisps, problems: list):
    if not isinstance(wisps, (list, tuple)) or any(
            not isinstance(p, (list, tuple)) or len(p) != 3 or not all(isinstance(c, (int, float)) for c in p)
            for p in wisps):
        problems.append(f"{file} ({label}): every entry must be three numbers, found {wisps!r}")
        return False
    return True


def check_wisps(root: Path) -> Result:
    items, problems = [], []
    rel_s, rel_g, rel_r, rel_e = ("raw/shaders/scene.glsl", "raw/web/game.js", "model/render.py", "raw/web/engine.js")
    try:
        n_scene = int(find(root, rel_s, r"#define\s+NUM_WISPS\s+(\d+)").group(1))
        items.append((rel_s, "NUM_WISPS", n_scene))
    except CheckError as e:
        problems.append(str(e)); n_scene = None
    home_js = home_py = None
    try:
        text = find(root, rel_g, r"const\s+WISP_HOME\s*=\s*(\[.*?\])\s*;", re.S).group(1)
        home_js = json.loads(text)
        if _check_wisp_list(rel_g, "WISP_HOME", home_js, problems):
            items.append((rel_g, "len(WISP_HOME)", len(home_js)))
        else:
            home_js = None
    except (CheckError, json.JSONDecodeError) as e:
        problems.append(str(e) if isinstance(e, CheckError) else f"{rel_g}: WISP_HOME is not plain JSON numbers ({e})")
    try:
        home_py = py_const(root, rel_r, "DEFAULT_WISPS")
        if _check_wisp_list(rel_r, "DEFAULT_WISPS", home_py, problems):
            items.append((rel_r, "len(DEFAULT_WISPS)", len(home_py)))
        else:
            home_py = None
    except CheckError as e:
        problems.append(str(e))
    try:
        k = int(find(root, rel_e, r"this\.wisps\s*=\s*new\s+Float32Array\(\s*(\d+)\s*\)").group(1))
        if k % 3:
            problems.append(f"{rel_e}: Float32Array({k}) for wisps is not a multiple of 3 (x, y, z per wisp)")
        else:
            items.append((rel_e, f"Float32Array({k}) / 3", k // 3))
    except CheckError as e:
        problems.append(str(e))
    problems += agree(items)
    if home_js is not None and home_py is not None and [list(p) for p in home_js] != [list(p) for p in home_py]:
        problems += ["home positions differ:", f"  {rel_g} (WISP_HOME) = {home_js}", f"  {rel_r} (DEFAULT_WISPS) = {home_py}"]
    count = sorted({v for _, _, v in items})
    summary = (f"{count[0]} ({', '.join(f'{short(f)} {v}' for f, _, v in items)}), home positions equal"
               if not problems and len(count) == 1 else f"{len(problems)} problem(s)")
    return Result("wisps", summary, problems,
                  "NUM_WISPS, WISP_HOME, DEFAULT_WISPS and the uWisps Float32Array must agree, and the two "
                  "home lists must be the same points.")


def check_ground(root: Path) -> Result:
    rel_s, rel_g, rel_r = "raw/shaders/scene.glsl", "raw/web/game.js", "model/render.py"
    exprs = {}
    glsl = find(root, rel_s, r"float\s+groundH\s*\(\s*vec2\s+xz\s*\)\s*\{\s*return\s+(.+?)\s*;\s*\}", re.S).group(1)
    exprs[rel_s] = glsl.replace("xz.x", "x").replace("xz.y", "z")
    js = find(root, rel_g, r"export\s+function\s+groundH\s*\(\s*x\s*,\s*z\s*\)\s*\{\s*(?://[^\n]*)?\s*return\s+(.+?)\s*;\s*\}", re.S).group(1)
    exprs[rel_g] = js.replace("Math.sin", "sin").replace("Math.cos", "cos")
    src = read_text(root, rel_r)
    try:
        tree = ast.parse(src, filename=rel_r)
    except SyntaxError as e:
        raise CheckError(f"{rel_r}: cannot parse as Python ({e})")
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ground_h"), None)
    ret = next((n for n in (fn.body if fn else []) if isinstance(n, ast.Return)), None)
    if ret is None:
        raise CheckError(f"{rel_r}: no `def ground_h(...)` with a return statement")
    exprs[rel_r] = (ast.get_source_segment(src, ret.value) or "").replace("math.sin", "sin").replace("math.cos", "cos")

    trees = {f: parse_expr(f, e) for f, e in exprs.items()}
    points = [(x, z) for x in GRID for z in GRID]
    values = {f: [_evaluate(t, x, z) for x, z in points] for f, t in trees.items()}
    problems = []
    for other in (rel_g, rel_r):
        for (x, z), a, b in zip(points, values[rel_s], values[other]):
            if abs(a - b) > GROUND_TOL:
                problems += [f"terrain height differs at (x={x}, z={z}):",
                             f"  {rel_s} (groundH) = {a!r}   expression: {exprs[rel_s]}",
                             f"  {other} (ground height) = {b!r}   expression: {exprs[other]}"]
                break
    summary = (f"{short(rel_g)}, {short(rel_s)}, {short(rel_r)} agree on {len(points)} points"
               if not problems else f"{len(problems) // 3} problem(s)")
    return Result("ground", summary, problems,
                  "game.js and render.py mirror groundH() in scene.glsl: change all three together.")


CHECKS = [check_targets, check_manifest, check_wisps, check_ground]


# ------------------------------------------------------------------------- main ---
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Static cross-file check of the engine/painter contract.")
    ap.add_argument("--root", default=None, help="repository root (default: the folder above this script)")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent

    results = []
    for check in CHECKS:
        name = check.__name__.replace("check_", "")
        try:
            results.append(check(root))
        except CheckError as e:
            results.append(Result(name, "cannot check", [str(e)], "The checker expected this file or text; "
                                  "update model/check_layout.py if it was changed on purpose."))
        except Exception as e:   # a guard that crashes must not pass silently
            results.append(Result(name, "internal error", [f"{type(e).__name__}: {e}"], "Bug in model/check_layout.py."))

    for r in results:
        print(f"{'ok  ' if r.ok else 'FAIL'} {r.name}: {r.summary}")
    for r in results:
        if not r.ok:
            print(f"FAIL {r.name}:", file=sys.stderr)
            for line in r.problems:
                print(f"  {line}" if not line.startswith("  ") else line, file=sys.stderr)
            if r.hint:
                print(f"  -> {r.hint}", file=sys.stderr)
    sys.stdout.flush()
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
