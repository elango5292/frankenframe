"""Export the trained painter to ONNX for the browser (onnxruntime-web, WebGPU) and
check the ONNX graph against PyTorch on held-out frames.

    python export.py                       # checkpoints/haunt.pt -> export/haunt.onnx
    python export.py --ckpt some.pt        # any checkpoint
    python export.py --name cand --data D --gbuffer gbuffer_new.npy   # candidate: export/cand.onnx + cand.manifest.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from painter import N_TARGETS, Painter, flops, split_gbuffer

OUT = Path("export"); OUT.mkdir(exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/haunt.pt")
    ap.add_argument("--name", default="haunt")
    ap.add_argument("--data", default="data", help="folder with the parity-check G-buffers")
    ap.add_argument("--gbuffer", default="gbuffer.npy", help="G-buffer file inside --data")
    args = ap.parse_args()

    m = Painter(); m.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True)); m.eval()
    z = torch.zeros(1, 192, 320, 4)
    path = OUT / f"{args.name}.onnx"
    names = [f"t{i}" for i in range(N_TARGETS)]
    dyn = {**{k: {1: "h", 2: "w"} for k in names}, "rgba": {1: "h2", 2: "w2"}}
    torch.onnx.export(m, tuple([z] * N_TARGETS), str(path), input_names=names, output_names=["rgba"],
                      dynamic_axes=dyn, opset_version=17, dynamo=False)
    graph = onnx.load(str(path)).graph
    widest = max((len(n.input) for n in graph.node if n.op_type == "Concat"), default=0)
    assert widest <= 7, f"Concat with {widest} inputs would exceed WebGPU's 8 storage buffers"

    # parity check on real held-out frames
    X = np.load(Path(args.data) / args.gbuffer, mmap_mode="r")
    x = torch.from_numpy(np.ascontiguousarray(X[-4:])).float()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for i in range(4):
        t = split_gbuffer(x[i:i + 1])
        with torch.no_grad():
            ref = m(*t).numpy()
        got = sess.run(None, {k: v.numpy() for k, v in zip(names, t)})[0]
        assert got.shape == ref.shape == (1, 384, 640, 4), got.shape
        worst = max(worst, float(np.abs(ref - got).max()))
    info = {"name": args.name, "ckpt": args.ckpt, "bytes": path.stat().st_size,
            "params": sum(p.numel() for p in m.parameters()),
            "gflop_320x192_to_640x384": round(flops(192, 320, m) / 1e9, 2),
            "widest_concat": widest, "max_abs_diff_vs_torch": worst}
    print(json.dumps(info))
    assert worst < 1e-3, "ONNX output diverges from PyTorch"
    # the shipped manifest belongs to the shipped model: candidates get <name>.manifest.json instead
    manifest = OUT / ("manifest.json" if args.name == "haunt" else f"{args.name}.manifest.json")
    manifest.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
