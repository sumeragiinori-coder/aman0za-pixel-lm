"""Speed test of the quantum-mixer speed-ups at the night-queue size (prepared 2026-12-23):
QFFN "kron" (idea 87), QSANN "lite" / "lite2" and QRNN "scan" (idea 88), each against the
old path, interleaved so a shared GPU slows both alike. GPU only in the test windows
07-09 / 17-22 (the night queue owns 23-07).
usage: python experiments/bench_qmix.py [--kinds a,b] [--batch 16] [--ctx 512] [--reps 3]"""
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

FAST = {"QFFN": "kron", "QSANN": "lite", "QRNN": "scan"}
KINDS = "swiglu+arch_qsann+qbyte,swiglu+arch_qrnn+qbyte,qffn+arch_qrnn+qbyte,qffn+arch_qsann+qbyte"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default=KINDS)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--qsann", default="lite", choices=("lite", "lite2"))
    ap.add_argument("--only", default="", help="switch only these mixers, e.g. QFFN (the rest stay on the old path)")
    a = ap.parse_args()
    h = datetime.datetime.now().hour
    if not (7 <= h < 9 or 17 <= h < 22) and not __import__("os").environ.get("N0A_GPU_NOW"):  # N0A_GPU_NOW=1: the user asked for a run now
        sys.exit("GPU tests only 07-09 or 17-22")
    FAST["QSANN"] = a.qsann
    for kind in a.kinds.split(","):
        torch.manual_seed(0)
        m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), kind).cuda().train()
        mods = [mod for mod in m.modules() if hasattr(mod, "fast_mix")]
        x = torch.randint(0, 256, (a.batch, a.ctx + 1, 3), device="cuda")
        ts, res = {"old": [], "fast": []}, {}
        for rep in range(a.reps + 1):
            for mode in ts:
                for mod in mods:
                    on = mode == "fast" and (not a.only or type(mod).__name__ in a.only.split(","))
                    mod.fast_mix = FAST.get(type(mod).__name__, False) if on else False
                m.zero_grad(set_to_none=True)
                torch.manual_seed(1)
                torch.cuda.synchronize()
                t = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(x)
                loss.backward()
                torch.cuda.synchronize()
                if rep:
                    ts[mode].append(time.time() - t)
                else:
                    res[mode] = (loss.item(), torch.cat([p.grad.flatten().float() for p in m.parameters()
                                                         if p.grad is not None]))
        (l0, g0), (l1, g1) = res["old"], res["fast"]
        o, f = statistics.median(ts["old"]), statistics.median(ts["fast"])
        used = {type(mod).__name__: FAST.get(type(mod).__name__) for mod in mods
                if not a.only or type(mod).__name__ in a.only.split(",")}
        used["peakGB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print(f"{kind:28s} {o * 1000:7.0f} -> {f * 1000:7.0f} ms  x{o / f:.2f}  dloss {abs(l0 - l1):.1e}  "
              f"dgrad(rel) {((g0 - g1).abs().max() / g0.abs().max()).item():.1e}  {used}", flush=True)


if __name__ == "__main__":
    main()
