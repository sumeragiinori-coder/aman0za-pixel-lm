"""Judge a recall_probe result by the rule fixed before the run (research/memo_verification.md, memo 1).

Rule (fixed 2026-12-28, before the full run):
- baseline: swiglu+qbyte@s1..s7 (7 models). Main measure: recall gain at L=64.
- "different": |arch - baseline mean| > 2 * baseline SD.
- stated firmly only if Holm-corrected p < 0.05 over the architectures compared.
  p: one model against the 7 baseline values (prediction interval t, df = n - 1).

  python experiments/recall_judge.py results/recall_20261228_memo1.json [--L 64]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import t_sf2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--L", default="64")
    a = ap.parse_args()
    res = json.loads(Path(a.result).read_text(encoding="utf-8"))["results"]
    base = [r for r in res if re.sub(r"@s\d+$", "", r["kind"]) == "swiglu+qbyte"]   # saved as swiglu+qbyte@sN
    arch = [r for r in res if r not in base]
    for L in sorted({k for r in res for k in r["by_distance"]}, key=int):
        bv = [r["by_distance"][L]["gain_bits"] for r in base]
        print(f"L={L}: baseline n={len(bv)} mean {st.mean(bv):+.4f} sd {st.stdev(bv):.4f}")
    bv = [r["by_distance"][a.L]["gain_bits"] for r in base]
    m, sd, n = st.mean(bv), st.stdev(bv), len(bv)
    rows = []
    for r in arch:
        x = r["by_distance"][a.L]["gain_bits"]
        t = (x - m) / (sd * math.sqrt(1 + 1 / n))
        rows.append({"kind": r["kind"], "gain": x, "diff": x - m, "over_2sd": abs(x - m) > 2 * sd,
                     "p": t_sf2(abs(t), n - 1)})
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    k, prev = len(rows), 0.0
    for rank, i in enumerate(order):                 # Holm step-down, kept monotone
        prev = max(prev, min(1.0, (k - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = prev
    print(f"\nL={a.L}  baseline {m:+.4f} ± {sd:.4f} (2sd = {2 * sd:.4f}), {k} architectures")
    for r in sorted(rows, key=lambda r: r["diff"]):
        tag = "different, firm" if r["over_2sd"] and r["p_holm"] < 0.05 else \
              "different (2sd), not firm" if r["over_2sd"] else "no difference found"
        print(f"{r['kind']:<34} {r['gain']:+.4f}  diff {r['diff']:+.4f}  p {r['p']:.4f}  holm {r['p_holm']:.4f}  {tag}")
    out = Path(a.result).with_name(Path(a.result).stem + "_judge.json")
    out.write_text(json.dumps({"L": a.L, "baseline_mean": m, "baseline_sd": sd, "n_baseline": n,
                               "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
