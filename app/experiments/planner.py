"""Adds follow-up kinds to the night queue from the results, without Claude
(user's request 2026-12-11: "if the quantum / classical runs give good results
close to SwiGLU, add them to the architectures too; also add combinations that
look compatible with each architecture").

Run every evening by autorun.ps1 (before the 23:00 run; the runner re-reads the
list every night). Rules (all logged to results/planner_log.json):

 GOOD kinds (from the quantum / classical phase, i.e. kinds without arch_*):
   bpb <= bpb(swiglu) + NEAR            ("close to SwiGLU or better"), or
   bpb <= bpb(its own base) - GAIN      (a clear gain over the plain base)
 Step A - once the quantum / classical phase is complete: the TOP_A best GOOD
   kinds are combined with every selected architecture (good kind + arch_X).
 Step B - for each architecture, once its own variants are done: if a quantum
   variant beat the architecture alone, that variant is combined with the
   TOP_B best GOOD part sets (the "compatible" combinations).
Step S - classical GOOD kinds get two more runs with other seeds ("spec@s1", "@s2"),
   put at the front of what is left (cheap checks before the expensive quantum runs);
   results of the same kind with several seeds are averaged everywhere.
At most MAX_ADD kinds are added in steps A/B. Invalid combinations are skipped.

  python experiments/planner.py            plan + print how many kinds are left
  python experiments/planner.py --dry      only show what would be added
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from experiments.blend_ffn import KINDS, parse_spec  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
QUEUE = RES / "queue_quantum.txt"
LOG = RES / "planner_log.json"
NEAR, GAIN = 0.02, 0.02
TOP_A, TOP_B, MAX_ADD = 3, 2, 50
SEED_MAX = 6                    # step S: at most this many classical kinds get seed checks per run
SEED_TOTAL = 20                 # ... and at most this many kinds with seed checks in the whole queue
ARCHS = ["arch_retnet", "arch_rwkv", "arch_mingru", "arch_griffin", "arch_mamba2",
         "arch_xlstm", "arch_ttt", "arch_fnet", "arch_qrnn", "arch_qsann"]
CONTROLS = {"conv", "tunopen"}    # plain controls for 案19 / 案74: never used as "good parts"
QPARTS = {"qbyte", "qhalf", "qzeno", "qwrap", "qdefine", "qpeel", "qlink", "qgb", "q4",
          "qtwist", "qgrover", "qqft"}


def norm(kind):
    base, opts = parse_spec(kind)
    return base, frozenset(opts)


def load():
    """results by kind; runs of the same kind with other seeds ("spec@s1") are averaged."""
    acc = {}
    for f in sorted(glob.glob(str(RES / "blend_*.json"))):
        for r in json.loads(Path(f).read_text(encoding="utf-8")).get("results", []):
            if "error" not in r and "final_eval_bpb" in r and "~" not in r["kind"]:   # "~muon" etc.: optimizer runs, not parts
                k = r["kind"].split("@")[0]
                acc.setdefault(norm(k), [k, []])[1].append(r["final_eval_bpb"])
    return {key: (k, sum(v) / len(v)) for key, (k, v) in acc.items()}


def spec(base, opts):
    return "+".join([base] + sorted(opts))


def valid(kind):
    try:
        parse_spec(kind)
        return True
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--assume-phase1", action="store_true", help="testing: act as if phase 1 were complete (use with --dry)")
    a = ap.parse_args()
    queue_all = [k for k in QUEUE.read_text(encoding="utf-8").strip().split(",") if k]
    # kinds with optimizer tags ("swiglu+conv~muon@s1", idea 183) are not planned from: they are
    # done when a result with exactly that name exists
    tagged = [k for k in queue_all if "~" in k]
    queue = [k for k in queue_all if "~" not in k]
    qnorm = {norm(k) for k in queue}
    res = load()
    raw = {r["kind"] for f in glob.glob(str(RES / "blend_*.json"))
           for r in json.loads(Path(f).read_text(encoding="utf-8")).get("results", []) if "error" not in r}
    done = {k for k in queue if norm(k) in res} | {k for k in tagged if k in raw}
    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else {"added": [], "runs": []}
    added_n = len(log["added"])

    sw = res.get(norm("swiglu"), (None, None))[1]
    base_bpb = {b: res[(b, frozenset())][1] for (b, o) in res if not o}
    first_arch = next((i for i, k in enumerate(queue) if "arch_" in k or k.startswith("qffn")), len(queue))
    phase1 = queue[:first_arch]            # the quantum / classical phase = everything before the architectures
    phase1_done = all(k in done for k in phase1) or a.assume_phase1

    good = []
    if sw is not None:
        for (b, o), (k, v) in res.items():
            if not o or o & CONTROLS or any(p.startswith("arch_") for p in o) or b == "qffn":
                continue
            ref = base_bpb.get(b)
            if v <= sw + NEAR or (ref is not None and v <= ref - GAIN):
                good.append((v, b, o, k))
    good.sort(key=lambda t: t[0])

    new = []

    def add(kind, why):
        if len(log["added"]) + len(new) >= MAX_ADD:
            return
        if not valid(kind) or norm(kind) in qnorm or any(norm(kind) == norm(n["kind"]) for n in new):
            return
        new.append({"kind": kind, "why": why, "time": time.strftime("%Y-%m-%d %H:%M")})

    if phase1_done:
        for v, b, o, k in good[:TOP_A]:
            for A in ARCHS:
                add(spec(b, set(o) | {A}), f"step A: good kind {k} ({v:.4f}) x {A}")
    for A in ARCHS:
        alone = res.get(norm(f"swiglu+{A}"))
        if alone is None:
            continue
        variants = [(res[norm(k)][1], k) for k in queue if A in k.split("+") and norm(k) in res and k != f"swiglu+{A}"
                    and set(k.split("+")) & QPARTS]
        if not variants:
            continue
        best_v, best_k = min(variants)
        if best_v >= alone[1]:
            continue                                           # quantum parts did not help this architecture
        bb, bo = norm(best_k)
        for v, b, o, k in good[:TOP_B]:
            extra = set(o) - {"twist_angle", "twist_depth"} if "twist_depth" in bo or "twist_angle" in bo else set(o)
            if b != "swiglu" and bb == "swiglu":
                cand = spec(b, set(bo) | extra)                # take the good kind's FFN base too
            else:
                cand = spec(bb, set(bo) | extra)
            add(cand, f"step B: {A}: best quantum variant {best_k} ({best_v:.4f} < alone {alone[1]:.4f}) + good parts of {k}")

    # step S - seed checks: classical GOOD kinds (cheap, no qbyte / arch) that have not been
    # re-run with other seeds get "@s1" and "@s2" runs, placed at the front of what is left,
    # so the next night checks first whether they are really good (at most SEED_MAX kinds)
    reps = []
    have_rep = {k.split("@")[0] for k in queue if "@s" in k}
    if len(have_rep) >= SEED_TOTAL:          # enough seed checks in the queue: keep the time budget
        good_for_seed = []
    else:
        good_for_seed = good
    for v, b, o, k in good_for_seed:
        if len(have_rep) + len(reps) // 2 >= SEED_TOTAL or len(reps) >= 2 * SEED_MAX or "qbyte" in o or any(p.startswith(("arch_", "fmt_")) for p in o):
            continue
        name = spec(b, o)
        if name in have_rep:
            continue
        for sd in (1, 2):
            reps.append({"kind": f"{name}@s{sd}", "why": f"step S: seed check of good classical kind {k} ({v:.4f})",
                         "time": time.strftime("%Y-%m-%d %H:%M")})
    left = [k for k in queue_all if k not in done]
    print(f"swiglu {sw}, good kinds {len(good)} (top: {[g[3] for g in good[:5]]}), phase 1 done: {phase1_done}")
    for n in reps + new:
        print("ADD", n["kind"], "-", n["why"])
    if not a.dry and reps:
        # right after the cheap classical block: before the first expensive kind still to run
        pos = next((i for i, k in enumerate(queue) if k not in done and
                    ("qbyte" in k or "arch_" in k or "fmt_" in k or k.startswith("qffn"))), len(queue))
        queue = queue[:pos] + [n["kind"] for n in reps] + queue[pos:]
        log["added"] += reps
    queue += tagged                     # tagged kinds keep their place: after the old list, before new kinds
    if not a.dry and new:
        queue += [n["kind"] for n in new]
        log["added"] += new
    if not a.dry and (new or reps):
        QUEUE.write_text(",".join(queue), encoding="utf-8")     # (seed checks alone were not saved before)
    if not a.dry:
        log["runs"].append({"time": time.strftime("%Y-%m-%d %H:%M"), "added": len(new),
                            "left_before": len(left), "good": [g[3] for g in good[:10]]})
        LOG.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"LEFT {len(left) + (len(new) + len(reps) if not a.dry else 0)}")


if __name__ == "__main__":
    main()
