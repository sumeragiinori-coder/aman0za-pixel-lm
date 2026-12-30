"""Speed of speculative generation (idea 176) against plain PixelLM.stream for a saved model
with models/<name>/draft.pt, as N0A Studio runs it.

  python experiments/bench_spec.py --model aman0za-chat [--new 128] [--temps 0,0.8]
         [--dtype bf16|fp32] [--device cuda|cpu] [--mem-frac 0.4] [--allow-any-time]

Per temperature and prompt kind (chat questions, held-out data windows) it reports wall time,
pixels per second, forward passes and drafts kept, and at temperature 0 whether both ways wrote
the same pixels. On the GPU it runs only 07-09 and 17-22 (measuring windows) unless
--allow-any-time is given. Writes results/bench_spec_<model>_<YYYYMMDD_HHMM>.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.spec_decode import DraftHeads, spec_stream  # noqa: E402
from paths import DATASETS, MODELS  # noqa: E402
from pixellm import codec  # noqa: E402
from pixellm.model import PixelLM  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"

QUESTIONS = [
    "こんにちは。自己紹介をしてください。",
    "日本の首都はどこですか?",
    "Pythonでリストを逆順にする方法を教えて。",
    "Write a short poem about the sea.",
    "量子ビットとは何ですか?簡単に説明してください。",
    "明日の天気が雨のとき、何をして過ごすのがいいと思う?",
]


def chat_prompts():
    return [codec.format_chat([{"role": "user", "content": q}], add_generation_prompt=True)[0]
            for q in QUESTIONS]


def data_prompts(n, T, seed=7):
    """Windows from the last 1 % of the pretraining pixels (kept apart from training)."""
    px = np.memmap(DATASETS / "main" / "pretrain.bin", dtype=np.uint8, mode="r")
    px = px[: len(px) // 3 * 3].reshape(-1, 3)
    lo, hi = int(len(px) * 0.99), len(px) - T - 1
    rng = np.random.default_rng(seed)
    return [px[i:i + T].astype(np.int64).tolist() for i in rng.integers(lo, hi, n)]


def sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def run(fn, dev):
    sync(dev)
    t0 = time.perf_counter()
    out = [tuple(int(v) for v in p) for p in fn()]
    sync(dev)
    return out, time.perf_counter() - t0


def bench(model, heads, prompts, temp, new, dev, seed=0):
    rows = []
    for i, p in enumerate(prompts):
        st = {}
        torch.manual_seed(seed + i)
        plain, tp = run(lambda: model.stream(p, max_new_pixels=new, temperature=temp, top_k=40,
                                             top_p=0.95, stop=()), dev)
        torch.manual_seed(seed + i)
        spec, ts = run(lambda: spec_stream(model, heads, p, max_new_pixels=new, temperature=temp,
                                           top_k=40, top_p=0.95, stop=(), stats=st), dev)
        same = None
        if temp == 0:
            k = min(len(plain), len(spec))
            same = sum(a == b for a, b in zip(plain[:k], spec[:k])) / max(1, k)
        rows.append({"plain_s": tp, "spec_s": ts, "plain_px": len(plain), "spec_px": len(spec),
                     "steps": st["steps"], "checks": st["checks"], "drafted": st["drafted"],
                     "kept": st["kept"], "same_frac": same})
    tp, ts = sum(r["plain_s"] for r in rows), sum(r["spec_s"] for r in rows)
    npx, nsx = sum(r["plain_px"] for r in rows), sum(r["spec_px"] for r in rows)
    dr, kp = sum(r["drafted"] for r in rows), sum(r["kept"] for r in rows)
    sm = [r["same_frac"] for r in rows if r["same_frac"] is not None]
    return {"plain_px_per_s": npx / tp, "spec_px_per_s": nsx / ts, "speedup": (nsx / ts) / (npx / tp),
            "px_per_forward": nsx / max(1, sum(r["steps"] for r in rows)),
            "kept": kp, "drafted": dr, "accept": kp / max(1, dr),
            "same_frac_t0": (sum(sm) / len(sm)) if sm else None, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="aman0za-chat")
    ap.add_argument("--new", type=int, default=128, help="pixels to write per prompt")
    ap.add_argument("--temps", default="0,0.8")
    ap.add_argument("--n-data", type=int, default=6)
    ap.add_argument("--data-len", type=int, default=192)
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="bf16 = as N0A Studio on GPU")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mem-frac", type=float, default=0.4)
    ap.add_argument("--allow-any-time", action="store_true")
    ap.add_argument("--quick", action="store_true", help="2 prompts per kind, 16 pixels (smoke test)")
    a = ap.parse_args()

    h = dt.datetime.now().hour
    if a.device.startswith("cuda") and not a.allow_any_time and not (7 <= h < 9 or 17 <= h < 22):
        sys.exit("GPU measuring runs only 07-09 and 17-22; pass --allow-any-time to override")
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    folder = MODELS / a.model
    model = PixelLM.load(folder, device=a.device, dtype=dtype)
    model.eval()
    heads = DraftHeads.load(folder / "draft.pt", device=a.device)        # fp32, as N0A Studio
    heads.eval()

    kinds = {"chat": chat_prompts(), "data": data_prompts(a.n_data, a.data_len)}
    new = a.new
    if a.quick:
        kinds = {k: v[:2] for k, v in kinds.items()}
        new = 16
    temps = [float(t) for t in a.temps.split(",")]

    with torch.no_grad():
        bench(model, heads, kinds["chat"][:1], temps[0], 8, a.device)         # warm-up
        res = {"model": a.model, "device": a.device, "dtype": a.dtype, "new": new, "heads_n": heads.n,
               "time": dt.datetime.now().isoformat(timespec="minutes"), "results": {}}
        for t in temps:
            for k, ps in kinds.items():
                r = bench(model, heads, ps, t, new, a.device)
                res["results"][f"T{t}_{k}"] = r
                same = "" if r["same_frac_t0"] is None else f"  same@T0 {r['same_frac_t0']:.3f}"
                print(f"T={t} {k:4s}: plain {r['plain_px_per_s']:7.1f} px/s  spec {r['spec_px_per_s']:7.1f} px/s"
                      f"  x{r['speedup']:.2f}  px/forward {r['px_per_forward']:.2f}"
                      f"  kept {r['kept']}/{r['drafted']} ({r['accept']:.1%}){same}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    tag = "quick_" if a.quick else ""
    out = RESULTS / f"bench_spec_{tag}{a.model}_{a.dtype}_{dt.datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
