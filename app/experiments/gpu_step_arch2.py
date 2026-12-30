"""GPU cost of one training step per part at the night runs' size (tiny preset, batch 16,
T = 511, bf16 autocast, AdamW, clip 1.0), with the GPU memory capped at 0.4 of the card
(the rule for daytime GPU checks). One warm-up step, then the mean of 3 timed steps and the
peak memory. A kind that needs more than the cap is recorded as OOM.
Run (07-09 or 17-22 only): python experiments/gpu_step_arch2.py [--kinds k1,k2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.arch_mixers2 import ARCHS2, FFNS2, WRAPS2  # noqa: E402
from experiments.arch_model2 import MODEL2  # noqa: E402
from experiments.stress_arch2 import build  # noqa: E402


def step_cost(kind, batch=16, T=511):
    torch.manual_seed(0)
    m = build(kind).cuda()
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, betas=(0.9, 0.95), fused=True)
    x = torch.randint(0, 256, (batch, T + 1, 3), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(4):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        if i:
            times.append(time.time() - t0)
    return sum(times) / len(times), torch.cuda.max_memory_allocated() / 2 ** 30


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "gpu_step_arch2_20261229.json"))
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    torch.backends.cuda.matmul.allow_tf32 = True
    kinds = a.kinds.split(",") if a.kinds else ["swiglu+qbyte"] + [f"swiglu+qbyte+{k}" for k in
                                                                    list(ARCHS2) + list(FFNS2) + list(WRAPS2) + list(MODEL2)]
    out = Path(a.out)
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    base = res.get("swiglu+qbyte", {}).get("sec")
    for k in kinds:
        if k in res:
            continue
        try:
            sec, gb = step_cost(k)
            res[k] = {"sec": round(sec, 3), "peak_gb": round(gb, 2)}
            base = base or (sec if k == "swiglu+qbyte" else None)
            rel = f"{sec / base:5.2f} x" if base else ""
            print(f"OK  {k:40s} {sec:7.3f} s/step  {gb:5.2f} GB  {rel}", flush=True)
        except torch.cuda.OutOfMemoryError:
            res[k] = {"oom": True}
            print(f"OOM {k:40s} (over the 0.4 cap)", flush=True)
        except Exception as e:                                               # noqa: BLE001
            res[k] = {"error": repr(e)[:200]}
            print(f"ERR {k}: {e!r}"[:200], flush=True)
        torch.cuda.empty_cache()
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
