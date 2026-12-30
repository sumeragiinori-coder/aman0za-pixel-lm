"""案67: guess how a result changes at lab scale from what fits on an RTX 3060.

The same kinds are trained at several model sizes (presets tiny / small / ...)
and with several seeds. For each kind the final eval bits/byte is fitted with a
power law in the number of parameters,  bpb(N) = a * N^(-b)  (a straight line in
log-log), and extrapolated to 100M / 1B / 9B parameters. Two kinds whose lines
cross swap places at the crossing size: an idea that loses at 2M parameters may
win at 1B (or the other way round). The spread over seeds says how large a
difference must be before it means anything.

Run (night window recommended, it is long):
  python experiments/scale_probe.py --kinds swiglu,swiglu+qbyte --presets tiny,small --seeds 0,1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blend_compare as bc  # noqa: E402

TARGETS = {"100M": 1e8, "1B": 1e9, "9B": 9e9}


def fit(points):
    """points: [(params, bpb)] -> (a, b) of bpb = a * N^-b, or None."""
    pts = [(n, y) for n, y in points if n > 0 and y > 0 and math.isfinite(y)]
    if len({n for n, _ in pts}) < 2:
        return None
    x = np.log([n for n, _ in pts])
    y = np.log([v for _, v in pts])
    slope, icpt = np.polyfit(x, y, 1)
    return float(math.exp(icpt)), float(-slope)


def summarize(rows):
    kinds = sorted({r["kind"] for r in rows})
    out = {}
    for k in kinds:
        rs = [r for r in rows if r["kind"] == k and "final_eval_bpb" in r]
        by_size = {}
        for r in rs:
            by_size.setdefault(r["params"], []).append(r["final_eval_bpb"])
        sizes = sorted(by_size)
        f = fit([(n, float(np.mean(v))) for n, v in by_size.items()])
        out[k] = {
            "points": [{"params": n, "mean": round(float(np.mean(by_size[n])), 4),
                        "seed_spread": round(float(np.ptp(by_size[n])), 4), "runs": len(by_size[n])}
                       for n in sizes],
            "fit": None if f is None else {"a": round(f[0], 4), "b": round(f[1], 4),
                                           **{t: round(f[0] * n ** -f[1], 4) for t, n in TARGETS.items()}},
        }
    # crossing sizes between every pair with a fit
    cross = []
    ks = [k for k in kinds if out[k]["fit"]]
    for i, p in enumerate(ks):
        for q in ks[i + 1:]:
            (a1, b1), (a2, b2) = (out[p]["fit"]["a"], out[p]["fit"]["b"]), (out[q]["fit"]["a"], out[q]["fit"]["b"])
            if abs(b1 - b2) > 1e-6:
                n = math.exp(math.log(a1 / a2) / (b1 - b2))
                cross.append({"pair": [p, q], "cross_params": float(f"{n:.3g}")})
    return {"kinds": out, "crossings": cross}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", required=True)
    ap.add_argument("--presets", default="tiny,small")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-windows", type=int, default=256)
    ap.add_argument("--dataset", default="main")
    ap.add_argument("--limit-mb", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    path = bc.DATASETS / args.dataset / "pretrain.bin"
    count = args.limit_mb * 2**20 // 3 * 3 if args.limit_mb else -1
    px = np.fromfile(path, dtype=np.uint8, count=count).reshape(-1, 3)
    n_train = int(len(px) * 0.99)
    eval_starts = np.random.default_rng(123).integers(n_train, len(px) - args.ctx - 1, args.eval_windows)
    out = Path(args.out) if args.out else bc.RESULTS / f"scale_{time.strftime('%Y%m%d_%H%M')}.json"
    rows = json.loads(out.read_text(encoding="utf-8"))["runs"] if out.exists() else []
    have = {(r["kind"], r["preset"], r["seed"]) for r in rows if "final_eval_bpb" in r}
    for preset in args.presets.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            for k in args.kinds.split(","):
                if (k, preset, seed) in have:
                    continue
                a = copy.copy(args)
                a.preset, a.seed = preset, seed
                try:
                    r = bc.run(k, px, n_train, eval_starts, a, "cuda")
                    r = {key: r[key] for key in ("kind", "params", "final_eval_bpb", "seconds", "peak_vram_gb")}
                except Exception as e:  # noqa: BLE001
                    r = {"kind": k, "error": repr(e)}
                r.update(preset=preset, seed=seed)
                rows.append(r)
                out.write_text(json.dumps({"args": vars(args), "runs": rows, "summary": summarize(rows)},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"{k:28s} {preset:6s} seed {seed}: {r.get('final_eval_bpb', r.get('error'))}", flush=True)
    s = summarize(rows)
    for k, v in s["kinds"].items():
        print(k, v["points"], v["fit"])
    for c in s["crossings"]:
        print("lines cross:", c)
    print("saved ->", out)


if __name__ == "__main__":
    main()
