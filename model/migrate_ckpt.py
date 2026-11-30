"""Migrate a v6 painter checkpoint to the v7 (option B) feature layout: the engine's fog glow as input.

    python migrate_ckpt.py
    python migrate_ckpt.py --ckpt checkpoints/v6_bilinear/haunt.pt --out checkpoints/v7b_init.pt

The v6 stem (SplitConv1x1) has 94 input columns; v7 has 100. Painter.forward() keeps every v6 feature
exactly as it was and appends the glow as two extra parts (linear glow, log1p(4 * glow); 3 + 3 columns)
after the v6 columns. So the migration only appends 6 ZERO columns to stem.conv.weight; the bias and every
other tensor stay as they are. With the glow weights at zero the network computes the same function as v6,
and fine-tuning then learns how to use the glow.
"""
import argparse
from pathlib import Path

import torch

from painter import Painter

OLD_FEAT, NEW_FEAT = 94, 100
N_NEW = NEW_FEAT - OLD_FEAT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v6_bilinear/haunt.pt")
    ap.add_argument("--out", default="checkpoints/v7b_init.pt")
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    w = sd["stem.conv.weight"]
    assert tuple(w.shape) == (32, OLD_FEAT, 1, 1), f"unexpected stem weight {tuple(w.shape)} (already migrated?)"
    print(f"stem.conv.weight {tuple(w.shape)}  stem.conv.bias {tuple(sd['stem.conv.bias'].shape)}")

    sd["stem.conv.weight"] = torch.cat([w, torch.zeros(w.shape[0], N_NEW, 1, 1, dtype=w.dtype)], dim=1).contiguous()
    print(f"-> stem.conv.weight {tuple(sd['stem.conv.weight'].shape)}  (bias and all other tensors unchanged)")

    m = Painter()
    assert m.stem.conv.in_channels == NEW_FEAT, m.stem.conv.in_channels
    m.load_state_dict(sd, strict=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(sd, tmp)
    tmp.replace(out)   # atomic
    print(f"saved {out} (loads into Painter with strict=True)")


if __name__ == "__main__":
    main()
