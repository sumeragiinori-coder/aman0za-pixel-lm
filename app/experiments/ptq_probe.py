"""Post-training weight quantization of saved comparison models (memo 3, in-memory computing).

Question: how far can the precision of the weights drop AFTER training before bpb suffers?
(The ternary part trained at 3 values from the start was +0.146 worse at seed 0; idea 44 uses
ternary weights only after training.) No training here: each saved model is evaluated on the
same 256 evaluation windows as blend_compare.py (rng 123, last 1% of pretrain.bin, ctx 512).

Quantized: the weight of every nn.Linear inside model.blocks (attention and FFN). Embedding,
decoder heads and the qbyte circuit are kept, so the question is about the matrix products.
  int8 / 6 / 4 / 3 : symmetric, one scale per output row (round(W / s), s = max|row| / qmax)
  ternary     : BitNet b1.58 absmean, one scale per matrix (s = mean|W|, round(clip(W/s, -1, 1)))

  python experiments/ptq_probe.py ../models/_exp/swiglu_qbyte@s1.pt [...] [--out results/ptq_YYYYMMDD.json]
GPU with a 0.4 memory cap (measurement windows 07-09 / 17-22 only), else CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATASETS  # noqa: E402
from experiments.blend_compare import evaluate  # noqa: E402
from experiments.recall_probe import load_model  # noqa: E402

RES = Path(__file__).resolve().parent / "results"


def quantize_(model, mode):
    n = 0
    for blk in model.blocks:
        for mod in blk.modules():
            if isinstance(mod, nn.Linear):
                w = mod.weight.data
                if mode == "ternary":
                    s = w.abs().mean().clamp(min=1e-8)
                    w.copy_((w / s).clamp(-1, 1).round() * s)
                else:
                    qmax = {"int8": 127, "int6": 31, "int4": 7, "int3": 3}[mode]
                    s = (w.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
                    w.copy_((w / s).round().clamp(-qmax, qmax) * s)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--modes", default="fp,int8,int6,int4,int3,ternary")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.4)
    px = np.fromfile(DATASETS / "main" / "pretrain.bin", dtype=np.uint8).reshape(-1, 3)
    n_train, T = int(len(px) * 0.99), 512
    starts = np.random.default_rng(123).integers(n_train, len(px) - T - 1, 256)
    res = []
    for p in a.models:
        row = {"model": Path(p).name}
        for mode in a.modes.split(","):
            t0 = time.time()
            model, st = load_model(p)
            nq = 0 if mode == "fp" else quantize_(model, mode)
            model.to(dev)
            row["kind"] = st["kind"]
            row[mode] = round(evaluate(model, px, starts, T, 16, dev) / math.log(2), 4)
            row[f"{mode}_layers"] = nq
            print(f"{st['kind']:<24} {mode:<8} bpb {row[mode]:.4f}  ({nq} linear layers, {time.time() - t0:.0f}s)", flush=True)
            del model
            if dev == "cuda":
                torch.cuda.empty_cache()
        res.append(row)
    out = Path(a.out) if a.out else RES / f"ptq_{time.strftime('%Y%m%d_%H%M')}.json"
    out.write_text(json.dumps({"args": vars(a), "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
