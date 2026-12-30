"""Exactness check of the quantum speed-ups (prepared 2026-12-24, user's request).

For every kind it builds the model once, then runs the same batch twice on the CPU in fp32:
  old = every speed-up off (fast_gates, fast_q4, q4_expm, first_prod, no_recompute, fast_mix)
  new = the speed-ups as qfast_mode.txt / the N0A_* variables set them (what the night queue uses)
and compares the loss and every gradient. A kind that does not pass is written to
qfast_block.txt; blend_compare then trains it on the old path (a fresh start only: a paused
run keeps the path it started with).

usage (from app/):  python experiments/qcheck.py                 # the kinds still in the queue
                    python experiments/qcheck.py --kinds a,b     # chosen kinds
                    python experiments/qcheck.py --no-block      # report only
CPU only, batch 1: safe at any hour. fp32 on purpose, at the night context length: an
inexact path shows its error there already and it grows with the length (idea 88 scan:
4.6e-5 at ctx 64 passed, 7e-4 at 256 failed); bf16 only magnifies it (0.13 at 256)."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402
from experiments.blend_ffn import swap_ffn  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BLOCK = HERE / "qfast_block.txt"
HEAD_FLAGS = ("fast_gates", "fast_q4", "q4_expm", "first_prod", "no_recompute")

# pass: the two paths agree to fp32 rounding (the kron4 change measured 2e-6 on the GPU)
PASS_GRAD, PASS_LOSS = 1e-4, 1e-5


def judge(dloss, dgrad, bad):
    """bad: a NaN/inf or a gradient present on one path only."""
    if bad or not (math.isfinite(dloss) and math.isfinite(dgrad)):
        return "FAIL"
    if dgrad <= PASS_GRAD and dloss <= PASS_LOSS:
        return "PASS"
    return "FAIL"


def queue_kinds():
    q = (RESULTS / "queue_quantum.txt").read_text(encoding="utf-8").replace("\n", ",")
    kinds = [k.strip() for k in q.split(",") if k.strip()]
    done = set()
    js = RESULTS / "blend_20261210_1648.json"
    if js.exists():
        done = {r["kind"] for r in json.loads(js.read_text(encoding="utf-8"))["results"] if "error" not in r}
    return [k for k in kinds if k not in done]


def set_path(model, saved, old):
    """old=True: every speed-up off; old=False: back to the values the model was built with."""
    for i, mod in enumerate(model.modules()):
        for f in HEAD_FLAGS + ("fast_mix",):
            if hasattr(mod, f):
                setattr(mod, f, False if old else saved[(i, f)])


def run_once(model, x):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(1)                       # the same draws for anything random in a head
    loss = model(x)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads


def check(kind, batch, ctx):
    spec = re.sub(r"@s\d+$", "", kind)          # the seed only changes the init, not the circuit
    torch.manual_seed(0)
    model = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), spec).train()
    saved = {(i, f): getattr(mod, f) for i, mod in enumerate(model.modules())
             for f in HEAD_FLAGS + ("fast_mix",) if hasattr(mod, f)}
    used = sorted({f"{f}={v}" for (i, f), v in saved.items() if v})
    if not used:
        return {"kind": kind, "verdict": "SAME", "note": "no speed-up applies"}
    g = torch.Generator().manual_seed(2)
    x = torch.randint(0, 256, (batch, ctx + 1, 3), generator=g)
    set_path(model, saved, old=True)
    l0, g0 = run_once(model, x)
    set_path(model, saved, old=False)
    l1, g1 = run_once(model, x)
    bad = set(g0) != set(g1)
    scale = max((v.abs().max().item() for v in g0.values()), default=0.0) or 1.0
    worst, wname = 0.0, ""
    for n in set(g0) & set(g1):
        d = (g1[n] - g0[n]).abs().max().item()
        if not math.isfinite(d):
            bad = True
        if d > worst or not math.isfinite(d):
            worst, wname = d, n
    dgrad, dloss = worst / scale, abs(l1 - l0)
    return {"kind": kind, "verdict": judge(dloss, dgrad, bad), "dloss": dloss, "dgrad": dgrad,
            "worst_param": wname, "speedups": used}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="", help="comma list; default = the kinds still in the queue")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--no-block", action="store_true", help="do not write qfast_block.txt")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads() // 2))      # leave the PC responsive
    kinds = [k for k in a.kinds.split(",") if k] if a.kinds else queue_kinds()
    out, block = [], []
    for k in kinds:
        t = time.time()
        try:
            r = check(k, a.batch, a.ctx)
        except Exception as e:                  # a path that crashes is not safe either
            r = {"kind": k, "verdict": "FAIL", "error": f"{type(e).__name__}: {e}"}
        r["seconds"] = round(time.time() - t, 1)
        out.append(r)
        if r["verdict"] == "FAIL":
            block.append(re.sub(r"@s\d+$", "", k))
        print(f"{r['verdict']:4s} {k:44s} dloss {r.get('dloss', 0):.1e} dgrad {r.get('dgrad', 0):.1e}"
              f"  {r.get('error', ' '.join(r.get('speedups', [])) or r.get('note', ''))}", flush=True)
    stamp = time.strftime("%Y%m%d_%H%M")
    (RESULTS / f"qcheck_{stamp}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if not a.no_block:
        BLOCK.write_text("".join(f"{k}\n" for k in sorted(set(block))), encoding="utf-8")
    n = {v: sum(r["verdict"] == v for r in out) for v in ("PASS", "SAME", "FAIL")}
    print(f"\nPASS {n['PASS']}  SAME (nothing to check) {n['SAME']}  FAIL {n['FAIL']}"
          f"  -> results/qcheck_{stamp}.json" + ("" if a.no_block else f", {BLOCK.name}"), flush=True)


if __name__ == "__main__":
    main()
