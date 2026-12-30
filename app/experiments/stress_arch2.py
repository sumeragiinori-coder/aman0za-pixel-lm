"""Stability check of the arch_mixers2.py parts before they are trained for real
(2026-12-29, after fmt_vq+qbyte collapsed: its layer output jumped 0.4 -> 38 while the
learning rate warmed up, the code loss grew 600-fold and clip 1.0 starved the language
gradient).

Each kind is trained briefly on the real data with the real optimiser (AdamW, betas 0.9 /
0.95, weight decay 0.1 on matrices, clip 1.0, peak lr 1e-3), the real tiny model
(d 256, 4 layers) and bf16 autocast, but with a SHORT warmup (30 steps) so the peak
learning rate comes early: harsher than the night runs. This is a check, not a result:
the losses are not compared with the 3000-step runs.

Verdict, fixed before running (any one = NG):
  nan      a non-finite loss or gradient
  swell    an attention / FFN output RMS at the end > 10 x the largest one of the baseline
           (swiglu+qbyte: 0.866, so > 8.7; fmt_vq reached 38).
           Changed at 01:27, after only the two baselines had run: the first rule
           (end > 20 x step 10) flagged both baselines (55-57 x), because at step 10 the
           warmup has barely begun and every output is still at its small initial size.
  clipped  pre-clip gradient norm > 50 on more than 10 % of the steps after warmup
  regress  mean loss of the last 10 steps > best 10-step mean + 0.5
  stalled  mean loss of the last 10 steps > the baseline's (swiglu+qbyte: 2.720) + 0.5.
           Added at 05:10 after surprise passed the four rules with a stalled loss (4.05)
           and outputs at 0.04 x the baseline: its block weights got no gradient under
           autocast. The four rules only catch growth; this one catches layers that do
           not learn. It flags nothing among the 26 kinds judged before it (all <= 2.86).

Run (CPU): python experiments/stress_arch2.py [--steps 120] [--kinds k1,k2] [--device cpu]
Writes results/stress_arch2_<date>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.arch_mixers2 import ARCHS2, FFNS2, apply_arch2  # noqa: E402
from experiments.arch_model2 import MODEL2, apply_model2  # noqa: E402
from experiments.blend_compare import lr_at, windows  # noqa: E402
from experiments.blend_ffn import swap_ffn  # noqa: E402
from paths import DATASETS  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def build(kind):
    toks = kind.split("+")
    mine = set(ARCHS2) | set(FFNS2) | set(MODEL2) | {"swapgate", "hyb"}
    base = "+".join(t for t in toks if t not in mine)
    extra = {t for t in toks if t in mine}
    m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), base)
    return apply_model2(apply_arch2(m, extra), extra)


def run(kind, px, n_train, args):
    torch.manual_seed(0)
    model = build(kind).to(args.device)
    model.train()
    decay = [p for p in model.parameters() if p.dim() >= 2 and not getattr(p, "no_decay", False)]
    rest = [p for p in model.parameters() if p.dim() < 2 or getattr(p, "no_decay", False)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    rms = {}

    def hook(name):
        def f(_m, _i, out):
            rms[name] = out.detach().float().pow(2).mean().sqrt().item()
        return f
    for i, blk in enumerate(model.blocks):
        blk.attn.register_forward_hook(hook(f"attn{i}"))
        blk.mlp.register_forward_hook(hook(f"mlp{i}"))
    rng = np.random.default_rng(0)
    rec = []
    t0 = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr, args.warmup)
        x = windows(px, rng.integers(0, n_train - args.ctx - 1, args.batch), args.ctx).to(args.device)
        with torch.autocast(args.device, dtype=torch.bfloat16):
            loss = model(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        rec.append({"loss": loss.item(), "gnorm": gn, "rms": dict(rms)})
        if not (math.isfinite(loss.item()) and math.isfinite(gn)):
            break
    sec = (time.time() - t0) / max(1, len(rec))
    return judge(kind, rec, args, sec)


BASE_MAX = 0.866           # largest sublayer output RMS of swiglu+qbyte at the end (2026-12-29 run)
BASE_LAST = 2.720          # its mean loss over the last 10 of 120 steps


def judge(kind, rec, args, sec):
    bad = []
    finite = all(math.isfinite(r["loss"]) and math.isfinite(r["gnorm"]) for r in rec) and len(rec) == args.steps
    if not finite:
        bad.append("nan")
    swell = max(rec[-1]["rms"].values()) / BASE_MAX if rec and rec[-1]["rms"] else 0.0
    if swell > 10:
        bad.append("swell")
    after = [r["gnorm"] for r in rec[args.warmup:]]
    clip_frac = sum(g > 50 for g in after) / max(1, len(after))
    if clip_frac > 0.1:
        bad.append("clipped")
    losses = [r["loss"] for r in rec if math.isfinite(r["loss"])]
    means = [sum(losses[i:i + 10]) / 10 for i in range(0, max(0, len(losses) - 9))]
    last, best = (means[-1], min(means)) if means else (float("nan"), float("nan"))
    if means and last > best + 0.5:
        bad.append("regress")
    if means and last > BASE_LAST + 0.5:
        bad.append("stalled")
    out = {"kind": kind, "ok": not bad, "bad": bad, "steps": len(rec), "sec_per_step": round(sec, 2),
           "loss_first10": round(sum(losses[:10]) / max(1, len(losses[:10])), 4) if losses else None,
           "loss_last10": round(last, 4), "best10": round(best, 4), "swell": round(swell, 2),
           "clip_frac": round(clip_frac, 3), "gnorm_max": round(max(r["gnorm"] for r in rec), 2),
           "rms_end": {k: round(v, 3) for k, v in rec[-1]["rms"].items()},
           "curve": [round(r["loss"], 4) for r in rec]}
    print(f"{'OK ' if out['ok'] else 'NG '} {kind:36s} loss {out['loss_first10']} -> {out['loss_last10']}"
          f"  swell {swell:6.2f}  clip {clip_frac:.2f}  gmax {out['gnorm_max']:7.2f}  {sec:.2f}s/step"
          + (f"  [{','.join(bad)}]" if bad else ""), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--kinds", default="")
    ap.add_argument("--base", default="swiglu+qbyte")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit_mb", type=int, default=24)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    path = DATASETS / "main" / "pretrain.bin"
    px = np.fromfile(path, dtype=np.uint8, count=args.limit_mb * 2 ** 20 // 3 * 3).reshape(-1, 3)
    n_train = len(px)
    if args.kinds:
        kinds = args.kinds.split(",")
    else:
        kinds = [args.base, "swiglu"] + [f"{args.base}+{a}" for a in ARCHS2] + \
                [f"{args.base}+{f}" for f in FFNS2] + [f"{args.base}+swapgate"] + [f"{args.base}+{m}" for m in MODEL2]
    out = Path(args.out) if args.out else RESULTS / f"stress_arch2_{time.strftime('%Y%m%d')}.json"
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"settings": vars(args), "results": []}
    have = {r["kind"] for r in done["results"]}
    for k in kinds:
        if k in have:
            continue
        try:
            done["results"].append(run(k, px, n_train, args))
        except Exception as e:                                       # noqa: BLE001
            print(f"ERR {k}: {e!r}", flush=True)
            done["results"].append({"kind": k, "ok": False, "bad": ["error"], "error": repr(e)})
        out.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [r["kind"] for r in done["results"] if not r["ok"]]
    print("ALL OK" if not bad else f"NG: {bad}")


if __name__ == "__main__":
    main()
