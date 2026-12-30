"""Seed statistics of the comparison runs (CPU only, reads the results files).

Kinds that were trained with the same three seeds (0, 1, 2) form a randomized block
design: block = seed (same training windows in the same order), treatment = kind.
The kind x seed residual gives one pooled noise estimate, and every kind is compared
with the control of its group (swiglu / blend) with a two-sided t test, Holm-corrected
over all comparisons of the group. Kinds were picked for seeds 1 and 2 because their first
run (seed 0) looked good, so the first run is biased in their favour: "confirm" repeats
the test with seeds 1 and 2 only. Per-seed differences are kept, because with three
seeds the assumption of equal noise for all kinds cannot be checked well.

  python experiments/stats.py          -> results/seed_stats.json and a table
"""
from __future__ import annotations

import glob
import json
import math
import re
import statistics as S
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
OLD = {"blend_neg": "blend+neg", "blend_tri": "blend+tri", "blend_quad": "blend+quad"}
QMODES = {"qhalf", "qzeno", "qwrap", "qdefine", "qpeel", "qlink", "qgb", "q4", "qtwist", "qgrover", "qqft",
          "qmeta", "qab", "qfault", "qblur"}


def canon(kind):
    """(kind with sorted parts, seed): the order in which parts are named has no meaning."""
    m = re.search(r"@s(\d+)$", kind)
    seed = int(m.group(1)) if m else 0
    k = re.sub(r"@s\d+$", "", kind)
    k = OLD.get(k, k)
    base, *parts = k.split("+")
    return "+".join([base] + sorted(parts)), seed


def load(tagged=False):
    """tagged=False (2026-12-31): runs with optimizer tags ("swiglu+conv~muon@s1", idea 183 of the
    proposal system) are left out, so the parts comparison and its report never mix with them."""
    runs = {}
    for f in sorted(glob.glob(str(RES / "blend_*.json"))):
        if "blend_progress" in f:                     # the live progress file, not a results file
            continue
        for r in json.loads(Path(f).read_text(encoding="utf-8")).get("results", []):
            if "error" not in r and "final_eval_bpb" in r and (tagged or "~" not in r["kind"]):
                k, s = canon(r["kind"])
                if not math.isfinite(r["final_eval_bpb"]):    # diverged runs are listed by diverged(), not averaged
                    continue
                runs.setdefault(k, {})[s] = r
    return runs


def diverged():
    """kinds whose loss became nan / inf (2026-12-28: the arch_mingru runs)."""
    out = []
    for f in sorted(glob.glob(str(RES / "blend_*.json"))):
        for r in json.loads(Path(f).read_text(encoding="utf-8")).get("results", []):
            if "final_eval_bpb" in r and not math.isfinite(r["final_eval_bpb"]):
                c = [x for x in r.get("curve") or [] if isinstance(x, dict) and math.isfinite(x.get("eval_bpb", math.nan))]
                out.append({"kind": r["kind"], "last_finite_step": c[-1]["step"] if c else None})
    return out


def t_sf2(t, df):
    """two-sided p value of Student's t (Simpson integration of the density)."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    t, n = abs(t), 4000
    h = t / n
    area = h / 3 * (f(0) + f(t) + 4 * sum(f((2 * i + 1) * h) for i in range(n // 2))
                    + 2 * sum(f(2 * i * h) for i in range(1, n // 2)))
    return max(0.0, 1 - 2 * area)


def t_crit(df, p=0.05):
    lo, hi = 0.0, 100.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_sf2(mid, df) > p else (lo, mid)
    return hi


def group(runs, base, seeds=(0, 1, 2)):
    ks = [k for k, v in runs.items() if k.split("+")[0] == base and all(s in v for s in seeds)]
    if base not in ks or len(ks) < 2:
        return None
    Y = {k: [runs[k][s]["final_eval_bpb"] for s in seeds] for k in ks}
    n = len(seeds)
    grand = S.mean(v for y in Y.values() for v in y)
    bs = [S.mean(Y[k][j] for k in ks) for j in range(n)]
    sse = sum((Y[k][j] - S.mean(Y[k]) - bs[j] + grand) ** 2 for k in ks for j in range(n))
    df = (len(ks) - 1) * (n - 1)
    sd = math.sqrt(sse / df)
    se = sd * math.sqrt(2 / n)
    rows = []
    for k in ks:
        d = [a - b for a, b in zip(Y[k], Y[base])]
        r = runs[k][seeds[0]]
        rows.append({"kind": k, "bpb": Y[k], "mean": S.mean(Y[k]), "sd": S.stdev(Y[k]), "diff": d, "mean_diff": S.mean(d),
                     "params": r.get("params"), "seconds": S.mean(runs[k][s].get("seconds", 0) for s in seeds),
                     "p": None if k == base else t_sf2(S.mean(d) / se, df)})
    tests = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    run = 0.0
    for i, r in enumerate(tests):                       # Holm
        run = max(run, min(1.0, r["p"] * (len(tests) - i)))
        r["p_holm"] = run
    rows.sort(key=lambda r: r["mean"])
    return {"base": base, "seeds": list(seeds), "kinds": len(ks), "tests": len(tests), "df": df, "residual_sd": sd,
            "se_diff": se, "ci95_half": t_crit(df) * se, "seed_means": bs, "rows": rows}


# control study, fixed on 2026-12-21 before any of these runs: is the gain of 案19 / 案74 real,
# and is it more than what a plain local path with the same size gives?
CONTRASTS = [("swiglu+qwalk", "swiglu"), ("swiglu+tunnel", "swiglu"), ("swiglu+conv", "swiglu"),
             ("swiglu+tunopen", "swiglu"), ("swiglu+qwalk", "swiglu+conv"), ("swiglu+tunnel", "swiglu+tunopen")]


# gravity study (案20-23 on SwiGLU), fixed on 2026-12-22 before any of these runs
GRAVITY = [(f"swiglu+{k}", "swiglu") for k in ("grav", "grav+repel", "grav+horizon", "grav+worm")]

# parts that had only been run with the qbyte head, now alone on SwiGLU; fixed on 2026-12-22 before any of these runs
ALONE = [(f"swiglu+{k}", "swiglu") for k in ("ripple", "shatter", "fold", "thick", "shadow", "wrap", "peel", "define")]


def control_study(runs, seeds=(1, 2, 3, 4, 5, 6), contrasts=CONTRASTS):
    """two-way layout (kind x seed) of the kinds in the planned contrasts; Holm over the contrasts.
    Seed 0 is left out: 案19 and 案74 were picked because of it."""
    ks = sorted({k for c in contrasts for k in c})
    missing = [f"{k}@s{s}" for k in ks for s in seeds if s not in runs.get(k, {})]
    if missing:
        return {"seeds": list(seeds), "missing": missing}
    n = len(seeds)
    Y = {k: [runs[k][s]["final_eval_bpb"] for s in seeds] for k in ks}
    grand = S.mean(v for y in Y.values() for v in y)
    bs = [S.mean(Y[k][j] for k in ks) for j in range(n)]
    df = (len(ks) - 1) * (n - 1)
    sd = math.sqrt(sum((Y[k][j] - S.mean(Y[k]) - bs[j] + grand) ** 2 for k in ks for j in range(n)) / df)
    se = sd * math.sqrt(2 / n)
    rows = []
    for a, b in contrasts:
        d = [x - y for x, y in zip(Y[a], Y[b])]
        rows.append({"a": a, "b": b, "diff": d, "mean_diff": S.mean(d), "p": t_sf2(S.mean(d) / se, df)})
    run = 0.0
    for i, r in enumerate(sorted(rows, key=lambda r: r["p"])):
        run = max(run, min(1.0, r["p"] * (len(rows) - i)))
        r["p_holm"] = run
    return {"seeds": list(seeds), "df": df, "residual_sd": sd, "ci95_half": t_crit(df) * se,
            "means": {k: S.mean(v) for k, v in Y.items()}, "rows": rows}


def quantum_pairs(runs):
    """same parts, same seed, with and without the qbyte head."""
    out = []
    for k, v in runs.items():
        p = k.split("+")
        if "qbyte" not in p or any(q in QMODES for q in p):
            continue
        c = "+".join(x for x in p if x != "qbyte")
        for s, r in v.items():
            if s in runs.get(c, {}):
                o = runs[c][s]
                out.append({"kind": c, "seed": s, "classical": o["final_eval_bpb"], "quantum": r["final_eval_bpb"],
                            "diff": r["final_eval_bpb"] - o["final_eval_bpb"],
                            "time_ratio": r["seconds"] / o["seconds"] if o.get("seconds") else None})
    return sorted(out, key=lambda r: r["diff"])


def gates(runs):
    g = [[h.get("gate") for h in r["qubit_heads_RGB"]] for v in runs.values() for r in v.values()
         if len(r.get("qubit_heads_RGB") or []) == 3]
    g = [x for x in g if None not in x]
    return {"n": len(g), "mean_abs": [S.mean(abs(x[i]) for x in g) for i in range(3)],
            "median_abs": [S.median(abs(x[i]) for x in g) for i in range(3)],
            "R_smallest": sum(abs(x[0]) < min(abs(x[1]), abs(x[2])) for x in g)} if g else None


# qbyte seed study (2026-12-26/27): seeds 0-7 of the qbyte head and of qab / qmeta on it.
# Paired t test on the seeds both kinds have (same windows in the same order), no pooling.
PAIRED = [("swiglu+qbyte", "swiglu"), ("swiglu+qab+qbyte", "swiglu+qbyte"), ("swiglu+qbyte+qmeta", "swiglu+qbyte"),
          ("swiglu+qab+qbyte", "swiglu+qbyte+qmeta")]


def paired(runs, a, b):
    ss = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    if len(ss) < 2:
        return {"a": a, "b": b, "seeds": ss}
    d = [runs[a][s]["final_eval_bpb"] - runs[b][s]["final_eval_bpb"] for s in ss]
    m, sd = S.mean(d), S.stdev(d)
    df = len(d) - 1
    se = sd / math.sqrt(len(d))
    return {"a": a, "b": b, "seeds": ss, "diff": d, "mean_diff": m, "sd": sd, "df": df,
            "ci95_half": t_crit(df) * se, "p": t_sf2(m / se, df) if se > 0 else None,
            "worse": sum(x > 0 for x in d)}


def compute():
    runs = load()
    return {"runs": sum(len(v) for v in runs.values()), "kinds": len(runs),
            "groups": {b: group(runs, b) for b in ("swiglu", "blend")},
            "confirm": {b: group(runs, b, (1, 2)) for b in ("swiglu", "blend")},
            "control": {"primary": control_study(runs), "new_seeds_only": control_study(runs, (3, 4, 5, 6)),
                        "gravity": control_study(runs, (1, 2, 3), GRAVITY),
                        "alone": control_study(runs, (0, 1, 2), ALONE)},
            "none": [runs["none"][s]["final_eval_bpb"] for s in sorted(runs.get("none", {}))],
            "quantum_pairs": quantum_pairs(runs), "gates": gates(runs),
            "paired": [paired(runs, a, b) for a, b in PAIRED], "diverged": diverged()}


if __name__ == "__main__":
    d = compute()
    (RES / "seed_stats.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(d["runs"], "runs,", d["kinds"], "kinds")
    for b, g in [*d["groups"].items(), *(("confirm " + b, g) for b, g in d["confirm"].items())]:
        if not g:
            continue
        print(f"\n[{b}] {g['kinds']} kinds, residual sd {g['residual_sd']:.4f} (df {g['df']}), 95% half width {g['ci95_half']:.4f}, "
              f"seed means {[round(x, 4) for x in g['seed_means']]}")
        for r in g["rows"]:
            print(f"  {r['kind']:28s} {r['mean']:.4f} sd {r['sd']:.4f}  diff {r['mean_diff']:+.4f} {[round(x, 4) for x in r['diff']]}"
                  + (f"  p {r['p']:.4f} holm {r['p_holm']:.4f}" if r["p"] is not None else "  (control)") + f"  {r['params']:,}")
    for name, c in d["control"].items():
        print(f"\n[control study, {name}] " + (f"waiting for {len(c['missing'])} runs" if "missing" in c else
              f"residual sd {c['residual_sd']:.4f} (df {c['df']}), 95% half width {c['ci95_half']:.4f}"))
        for r in c.get("rows", []):
            print(f"  {r['a']:19s} - {r['b']:16s} {r['mean_diff']:+.4f}  p {r['p']:.4f} holm {r['p_holm']:.4f}")
    print("\nnone", d["none"])
    for r in d["quantum_pairs"]:
        print("  q", r["kind"], r["seed"], f"{r['diff']:+.4f} x{r['time_ratio']:.1f}")
    print(d["gates"])
