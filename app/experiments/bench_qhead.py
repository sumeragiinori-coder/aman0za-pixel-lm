"""Speed and memory of the qbyte-head options at the night-queue size (prepared 2026-12-23):
idea 89 (first layer as a product state, first_prod) and idea 90 (no backward recomputation,
no_recompute), on top of the night setting (kron4, q4 kron, expm auto). Interleaved so a
shared GPU slows every variant alike. GPU only in 07-09 / 17-22.
usage: python experiments/bench_qhead.py [--kinds a,b] [--reps 3]"""
from __future__ import annotations

import argparse
import datetime
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402
from experiments.blend_ffn import swap_ffn  # noqa: E402

VARIANTS = {"night": (False, False), "first": (True, False), "norecomp": (False, True), "both": (True, True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="swiglu+qbyte,swiglu+qbyte+q4,swiglu+qbyte+qqft,swiglu+qbyte+qhalf")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    h = datetime.datetime.now().hour
    if not (7 <= h < 9 or 17 <= h < 22) and not __import__("os").environ.get("N0A_GPU_NOW"):  # N0A_GPU_NOW=1: the user asked for a run now
        sys.exit("GPU tests only 07-09 or 17-22")
    for kind in a.kinds.split(","):
        torch.manual_seed(0)
        m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), kind).cuda().train()
        heads = [hd for hd in m.decoder.heads if hasattr(hd, "first_prod")]
        x = torch.randint(0, 256, (a.batch, a.ctx + 1, 3), device="cuda")
        ts, mem, res = {k: [] for k in VARIANTS}, {}, {}
        for rep in range(a.reps + 1):
            for k, (fp, nr) in VARIANTS.items():
                for hd in heads:
                    hd.first_prod, hd.no_recompute = fp, nr
                m.zero_grad(set_to_none=True)
                torch.manual_seed(1)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(x)
                loss.backward()
                torch.cuda.synchronize()
                if rep:
                    ts[k].append(time.time() - t)
                else:
                    mem[k] = torch.cuda.max_memory_allocated() / 2 ** 30
                    res[k] = (loss.item(), torch.cat([p.grad.flatten().float() for p in m.parameters()
                                                     if p.grad is not None]))
        l0, g0 = res["night"]
        base = statistics.median(ts["night"])
        line = []
        for k in VARIANTS:
            t_ = statistics.median(ts[k])
            dg = ((res[k][1] - g0).abs().max() / g0.abs().max()).item()
            line.append(f"{k} {t_ * 1000:.0f} ms x{base / t_:.2f} {mem[k]:.2f} GB dgrad {dg:.0e}")
        print(f"{kind:24s} " + " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
