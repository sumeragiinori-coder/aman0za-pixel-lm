"""Estimate the activation memory each arch_mixers2 part keeps for backward at the night
runs' size (batch 16, T = 511, tiny preset), without allocating it: one forward at batch 1
and one at batch 2 under saved_tensors_hooks, counting the bytes of every distinct saved
tensor, extrapolated linearly to batch 16.
Parameters and optimiser state are left out (they are the same order for every kind).

Flag: more than 3 x the baseline (swiglu+qbyte), or above 4.8 GB (0.4 of a 12 GB card).
Run (CPU): python experiments/mem_arch2.py [--kinds k1,k2]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.arch_mixers2 import ARCHS2, FFNS2  # noqa: E402
from experiments.stress_arch2 import build  # noqa: E402


def _saved(kind, T, b):
    torch.manual_seed(0)
    m = build(kind)
    m.train()
    seen, total = set(), [0]

    def pack(t):
        key = (t.data_ptr(), t.numel(), t.dtype) if t.numel() else None
        if key is not None and key not in seen:
            seen.add(key)
            total[0] += t.numel() * t.element_size()
        return t

    x = torch.randint(0, 256, (b, T + 1, 3))
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = m(x)
    del loss
    return total[0]


def saved_bytes(kind, T=511, batch=16):
    """Batch-independent tensors (scan kernels, powers of a fixed matrix) are kept once, the
    rest grows with the batch: measure at batch 1 and 2 and extrapolate linearly."""
    m1, m2 = _saved(kind, T, 1), _saved(kind, T, 2)
    return (m1 + (batch - 1) * (m2 - m1)) / 2 ** 30


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="")
    ap.add_argument("--base", default="swiglu+qbyte")
    args = ap.parse_args()
    kinds = args.kinds.split(",") if args.kinds else \
        [f"{args.base}+{a}" for a in ARCHS2] + [f"{args.base}+{f}" for f in FFNS2] + [f"{args.base}+swapgate"]
    base = saved_bytes(args.base)
    print(f"base {args.base:34s} {base:6.2f} GB at batch 16", flush=True)
    bad = []
    for k in kinds:
        g = saved_bytes(k)
        flag = g > 3 * base or g > 4.8
        bad += [k] if flag else []
        print(f"{'NG ' if flag else 'OK '} {k:38s} {g:6.2f} GB  ({g / base:4.1f} x base)", flush=True)
    print("ALL OK" if not bad else f"heavy: {bad}")
