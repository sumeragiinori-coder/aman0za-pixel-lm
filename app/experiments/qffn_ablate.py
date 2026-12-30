"""Inference-time ablations of the quantum-circuit FFN of saved models (memo 4, no training).

Does a trained qffn use what makes it quantum? Evaluated on the 256 evaluation windows of
blend_compare.py (rng 123), each variant from a fresh copy of the saved weights:
  trained   : as saved
  no_cphase : the ring controlled-phases set to 0 -> no entanglement between the 8 qubits;
              each qubit still interferes with itself (single-qubit rotations kept)
  no_ffn    : the QFFN output set to 0 (what the block does without its FFN)
Also reports the learned controlled-phase angles (initialised at pi/2).

  python experiments/qffn_ablate.py ../models/_exp/qffn_qbyte.pt [...]
GPU with a 0.4 memory cap (measurement windows only), else CPU.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATASETS  # noqa: E402
from experiments.arch_mixers import QFFN  # noqa: E402
from experiments.blend_compare import evaluate  # noqa: E402
from experiments.recall_probe import load_model  # noqa: E402

RES = Path(__file__).resolve().parent / "results"


def variant(path, name):
    model, st = load_model(path)
    q = [m for m in model.modules() if isinstance(m, QFFN)]
    if not q:
        raise SystemExit(f"{path}: no QFFN inside")
    for m in q:
        if name == "no_cphase":
            m.cph.data.zero_()
        elif name == "no_ffn":
            m.o.weight.data.zero_()
    return model, st, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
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
        for name in ("trained", "no_cphase", "no_ffn"):
            t0 = time.time()
            model, st, q = variant(p, name)
            if name == "trained":
                row["kind"] = st["kind"]
                ang = torch.stack([m.cph.detach().float() for m in q])        # (layers of model, L, n)
                row["cphase_deg"] = {"mean": round(float(ang.mean()) * 180 / math.pi, 1),
                                     "min": round(float(ang.min()) * 180 / math.pi, 1),
                                     "max": round(float(ang.max()) * 180 / math.pi, 1),
                                     "mean_abs_change_from_init": round(float((ang - math.pi / 2).abs().mean()) * 180 / math.pi, 2)}
            row[name] = round(evaluate(model.to(dev), px, starts, T, 16, dev) / math.log(2), 4)
            print(f"{st['kind']:<24} {name:<10} bpb {row[name]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            del model
        print("  controlled phases (deg):", row["cphase_deg"], flush=True)
        res.append(row)
    out = Path(a.out) if a.out else RES / f"qffn_ablate_{time.strftime('%Y%m%d_%H%M')}.json"
    out.write_text(json.dumps({"args": vars(a), "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
