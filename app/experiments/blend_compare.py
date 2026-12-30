"""Compare FFN variants on the tiny preset: swiglu vs blend (35 modes, 10 colours, 1 layer) vs none.

python experiments/blend_compare.py --steps 3000
Writes experiments/results/blend_<timestamp>.json and prints a table.
The last 1 % of pretrain.bin is held out for evaluation; every variant sees the
same training windows (same seed) and the same evaluation windows.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from paths import DATASETS  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402
from experiments.blend_ffn import COMBOS, KINDS, ffn_of, swap_ffn  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def windows(px, starts, T):
    return torch.from_numpy(np.stack([px[i:i + T + 1] for i in starts]).astype(np.int64))


@torch.no_grad()
def evaluate(model, px, starts, T, B, dev):
    model.eval()
    tot = 0.0
    for i in range(0, len(starts), B):
        x = windows(px, starts[i:i + B], T).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += model(x).item() * len(starts[i:i + B])
    model.train()
    return tot / len(starts)


STOP = Path(__file__).resolve().parent / "results" / "STOP"            # created by the stop button
ATTEMPTS = Path(__file__).resolve().parent / "results" / "attempts.json"


class Paused(Exception):
    """raised when the night window closes in the middle of a kind (state saved)."""


CKPT = Path(__file__).resolve().parent / "results" / "ckpt"
PIN = __import__("os").environ.get("N0A_PIN", "on") != "off"        # training batches from pinned memory


def opt_tag(args):
    """idea 183 (2026-12-30): a run with another optimizer or learning rate gets a tag in its
    kind label ("swiglu+conv~muon@s1", "swiglu+conv~lr2e-3"), so its results and paused state
    never mix with the AdamW lr 1e-3 runs. The default run has no tag (labels unchanged)."""
    tag = "~muon" if getattr(args, "opt", "adamw") == "muon" else ""
    lr = getattr(args, "lr", 1e-3)
    if lr != 1e-3:
        tag += f"~lr{lr:g}"
    return tag


def label(kind, args):
    tag = opt_tag(args)
    if not tag:
        return kind
    m_ = re.search(r"@s\d+$", kind)
    return kind[:m_.start()] + tag + m_.group(0) if m_ else kind + tag


def kind_opts(kind, args):
    """per-kind optimizer tags, so one queue line can hold them (2026-12-30): "spec~muon@s1"
    trains with Muon, "spec~lr0.002@s1" with that learning rate. Returns (kind without the
    tags, optimizer, lr); a kind without tags gets the command-line values."""
    opt, lr = getattr(args, "opt", "adamw"), args.lr
    for t in re.findall(r"~([^~@+]+)", kind):
        if t == "muon":
            opt = "muon"
        elif t.startswith("lr"):
            lr = float(t[2:])
        else:
            raise ValueError(f"unknown tag ~{t} in {kind!r}")
    return re.sub(r"~[^~@+]+", "", kind), opt, lr


def ckpt_path(kind, args):
    return CKPT / f"{label(kind, args).replace('+', '_')}_{args.preset}_s{getattr(args, 'seed', 0)}.pt"


def run(kind, px, n_train, eval_starts, args, dev, deadline=None):
    """deadline: time.time() by which the kind must stop; if reached, the full training
    state (model, optimizer, step, curve, random generators) is saved and Paused is
    raised. The next call with the same kind continues from that step."""
    seed = getattr(args, "seed", 0)
    m_ = re.search(r"@s(\d+)$", kind)
    if m_:                                   # per-kind seed: "spec@s1"
        seed = int(m_.group(1))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = PixelLMConfig(**PRESETS[args.preset])
    kind_base, opt_name, lr0 = kind_opts(kind, args)
    model = swap_ffn(PixelLM(cfg), kind_base).to(dev)
    model.train()
    blk = Path(__file__).resolve().parent / "qfast_block.txt"      # kinds that failed qcheck.py
    if blk.exists() and re.sub(r"@s\d+$", "", kind_base) in blk.read_text(encoding="utf-8").split():
        for mod in model.modules():                                 # train them on the old path
            for f in ("fast_gates", "fast_q4", "q4_expm", "first_prod", "no_recompute", "fast_mix"):
                if hasattr(mod, f):
                    setattr(mod, f, False)
        print(f"  ({kind}: in qfast_block.txt, speed-ups off)", flush=True)
    T = min(args.ctx, cfg.max_pixels)
    # p.no_decay (2026-12-28): set only on the fmt_vqn code book; every other kind is unchanged
    decay = [p for p in model.parameters() if p.dim() >= 2 and not getattr(p, "no_decay", False)]
    no_decay = [p for p in model.parameters() if p.dim() < 2 or getattr(p, "no_decay", False)]
    if opt_name == "muon":                              # idea 183: block matrices on Muon, the rest on AdamW
        from experiments.muon import make_muon
        opt = make_muon(model, lr=lr0, weight_decay=0.1, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                                 {"params": no_decay, "weight_decay": 0.0}],
                                lr=lr0, betas=(0.9, 0.95), fused=(dev == "cuda"))
    n_par = sum(p.numel() for p in model.parameters())
    n_ffn = sum(p.numel() for b in model.blocks for p in ffn_of(b).parameters())
    curve, t0, start, prev = [], time.time(), 0, 0.0
    cp = ckpt_path(kind, args)
    if cp.exists():
        st = torch.load(cp, map_location="cpu", weights_only=True)   # RNG states must stay CPU byte tensors
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start, curve, prev = st["step"], st["curve"], st["elapsed"]
        rng.bit_generator.state = st["np_rng"]
        torch.set_rng_state(st["torch_rng"].cpu().to(torch.uint8))
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(st["cuda_rng"].cpu().to(torch.uint8))
        # a paused run keeps the circuit it started with: states saved before 2026-12-23 evening
        # have no "qfast" and were trained with the old path, so they finish on it
        q = st.get("qfast", "off")
        for h in model.decoder.heads:
            if hasattr(h, "fast_gates"):
                h.fast_gates = q if q in ("kron4", "real") else False
                if hasattr(h, "fast_q4"):
                    q4 = st.get("qfast_q4", "off")
                    h.fast_q4 = q4 if q4 in ("exp", "kron") else False
                if hasattr(h, "q4_expm"):
                    e = st.get("q4_expm", "off")
                    h.q4_expm = e if e in ("ps", "auto") else False
                if hasattr(h, "first_prod"):
                    h.first_prod = st.get("qfast_first", "off") == "prod"
                if hasattr(h, "no_recompute"):              # idea 90; states saved before it recompute
                    h.no_recompute = st.get("qfast_recompute", "on") == "off"
        qm = st.get("qfast_mix", {})                          # quantum mixers, by class name
        for mod in model.modules():
            if hasattr(mod, "fast_mix"):
                v = qm.get(type(mod).__name__, "off") if isinstance(qm, dict) else "off"
                mod.fast_mix = v if v in ("kron", "lite", "lite2", "scan") else False
    print(f"\n=== {kind}: {n_par / 1e6:.2f}M params (FFN part {n_ffn / 1e3:.1f}k) ==="
          + (f"  (resumed at step {start})" if start else ""), flush=True)
    for step in range(start, args.steps):
        if (deadline is not None and time.time() >= deadline) or STOP.exists():
            CKPT.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "curve": curve,
                        "elapsed": prev + time.time() - t0, "np_rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                        "qfast": next((h.fast_gates for h in model.decoder.heads if hasattr(h, "fast_gates")),
                                      False) or "off",
                        "qfast_q4": next((h.fast_q4 for h in model.decoder.heads if hasattr(h, "fast_q4")),
                                         False) or "off",
                        "q4_expm": next((h.q4_expm for h in model.decoder.heads if hasattr(h, "q4_expm")),
                                        False) or "off",
                        "qfast_first": "prod" if any(getattr(h, "first_prod", False) for h in model.decoder.heads)
                                       else "off",
                        "qfast_recompute": "off" if any(getattr(h, "no_recompute", False)
                                                        for h in model.decoder.heads) else "on",
                        "qfast_mix": {type(mod).__name__: mod.fast_mix or "off"
                                      for mod in model.modules() if hasattr(mod, "fast_mix")}}, tmp)
            tmp.replace(cp)
            print(f"  ... paused at step {step} (window closing), state saved", flush=True)
            del model, opt
            torch.cuda.empty_cache()
            raise Paused(kind)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, lr0, args.warmup)
        x = windows(px, rng.integers(0, n_train - T - 1, args.batch), T)
        # 2026-12-24: from pinned memory the copy no longer waits for the GPU to finish the
        # last step (a pageable copy syncs the stream), so the CPU can queue the next step.
        # Same bytes, same stream order: results are unchanged. N0A_PIN=off = the old copy.
        x = x.pin_memory().to(dev, non_blocking=True) if PIN and dev == "cuda" else x.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for p_ in model.parameters():          # the fused optimizer needs grads laid out like their params
            if p_.grad is not None and p_.grad.stride() != p_.stride():   # (e.g. size-1 dims of the tensor-train cores)
                p_.grad = torch.empty_like(p_).copy_(p_.grad)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % args.eval_every == 0 or step == args.steps - 1:
            ev = evaluate(model, px, eval_starts, T, args.batch, dev)
            curve.append({"step": step, "train": round(loss.item(), 4),
                          "eval_bpb": round(ev / math.log(2), 4)})
            print(f"  step {step:5d}  train {loss.item():.4f}  eval {ev / math.log(2):.4f} bits/byte"
                  f"  {prev + time.time() - t0:.0f}s", flush=True)
    if cp.exists():
        cp.unlink()                                           # finished: the paused state is no longer needed
    res = {"kind": label(kind, args), "params": n_par, "ffn_params": n_ffn,
           "final_eval_bpb": curve[-1]["eval_bpb"], "seconds": round(prev + time.time() - t0),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "curve": curve}
    f0 = ffn_of(model.blocks[0])
    if hasattr(f0, "mode_report"):
        res["modes_by_layer"] = [ffn_of(b).mode_report() for b in model.blocks]
    if hasattr(f0, "state_report") and getattr(f0, "use_states", True):
        res["opacity_states_by_layer"] = [ffn_of(b).state_report() for b in model.blocks]
    if hasattr(f0, "mass_report") and getattr(f0, "membrane", True):
        res["membrane_mass_by_layer"] = [ffn_of(b).mass_report() for b in model.blocks]
    if getattr(f0, "hue", False):
        res["hue_by_layer"] = [ffn_of(b).hue_report() for b in model.blocks]
    if hasattr(model, "gravity"):
        res["gravity"] = [f.report() for f in model.gravity]
    if hasattr(model, "shatter"):
        res["shatter"] = model.shatter.report()
    if hasattr(model, "twist"):
        res["twist"] = model.twist.report()
    if hasattr(model, "wall"):
        res["wall"] = model.wall.obs_report()
    if hasattr(model, "twin"):
        res["twin_aux_loss"] = round(model.twin.last.item(), 5)

    def chain(b):
        while True:
            yield b
            if not hasattr(b, "blk"):
                return
            b = b.blk
    aux, zeno, fold, wrap, shadow, ripple, peel, define = [], [], [], [], [], [], [], []
    for i, top in enumerate(model.blocks):
        for b in chain(top):
            if hasattr(b, "usage_report"):
                aux.append({"layer": i, "gate_mean_abs": round(b.g.detach().abs().mean().item(), 4),
                            "source_usage": b.usage_report()})
            if hasattr(b, "zeno_report"):
                zeno.append(b.zeno_report())
            if hasattr(b, "shadow_report"):
                shadow.append(b.shadow_report())
            for rn in ("midobs_report", "bsplit_report", "qec_report", "cshadow_report", "kick_report",
                       "swap_report", "epr_report", "walk_report", "wrapkey_report", "twdiff_report", "tunnel_report", "vq_report",
                       "obs_report"):
                if hasattr(b, rn):
                    res.setdefault(rn.replace("_report", "_by_layer"), []).append(getattr(b, rn)())
            if hasattr(b, "attn") and hasattr(b.attn, "attn_report"):
                res.setdefault("attention_by_layer", []).append(b.attn.attn_report())
            if hasattr(b, "define_report"):
                define.append(b.define_report())
            if hasattr(b, "peel_report"):
                peel.append(b.peel_report())
            if hasattr(b, "ripple_report"):
                ripple.append(b.ripple_report())
            if hasattr(b, "wrap_report"):
                wrap.append(b.wrap_report())
            if hasattr(b, "fold_report"):
                fold.append(b.fold_report())
    if aux:
        res["aux_inputs"] = aux
    if zeno:
        res["zeno_observed_share_by_layer"] = zeno
    if fold:
        res["fold_by_layer"] = fold
    if wrap:
        res["wrap_by_layer"] = wrap
    mix = {type(mod).__name__: mod.fast_mix or "off" for mod in model.modules() if hasattr(mod, "fast_mix")}
    if mix:
        res["qfast_mix"] = mix                                # e.g. {"QFFN": "kron", "QSANN": "off"}
    qh = [h.qubit_report() for h in model.decoder.heads if hasattr(h, "qubit_report")]
    if qh:
        res["qubit_heads_RGB"] = qh
        res["qfast"] = next(h.fast_gates for h in model.decoder.heads if hasattr(h, "qubit_report")) or "off"
        res["qfast_first"] = "prod" if any(getattr(h, "first_prod", False) for h in model.decoder.heads) else "off"
        res["qfast_recompute"] = "off" if any(getattr(h, "no_recompute", False) for h in model.decoder.heads) else "on"
        if any(getattr(h, "q4", False) for h in model.decoder.heads):
            res["qfast_q4"] = next(h.fast_q4 for h in model.decoder.heads if hasattr(h, "fast_q4")) or "off"
            res["q4_expm"] = next(h.q4_expm for h in model.decoder.heads if hasattr(h, "q4_expm")) or "off"
    if define:
        res["define_by_layer"] = define
    if peel:
        res["peel_by_layer"] = peel
    if ripple:
        res["ripple_by_layer"] = ripple
    if shadow:
        res["shadow_gate_by_layer"] = shadow
    sm = getattr(args, "save_models", "")
    if sm:
        folder, _, filt = sm.partition("=")
        if not filt or filt in kind:
            Path(folder).mkdir(parents=True, exist_ok=True)
            torch.save({"kind": kind, "preset": args.preset, "seed": getattr(args, "seed", 0),
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
                       Path(folder) / (kind.replace("+", "_") + ".pt"))
    del model, opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return res


def in_window(win, t=None):
    """win = (start_hour, end_hour), may wrap past midnight (23, 7)."""
    t = t or time.localtime()
    h = t.tm_hour + t.tm_min / 60
    a, b = win
    return (a <= h < b) if a < b else (h >= a or h < b)


def seconds_left(win, t=None):
    """seconds until the window closes (assumes we are inside it)."""
    t = t or time.localtime()
    now = time.mktime(t)
    end = list(t)
    end[3], end[4], end[5] = win[1], 0, 0
    e = time.mktime(tuple(end))
    if e <= now:
        e += 86400
    return e - now


def next_open(win, t=None):
    t = t or time.localtime()
    st = list(t)
    st[3], st[4], st[5] = win[0], 0, 0
    s = time.mktime(tuple(st))
    if s <= time.mktime(t):
        s += 86400
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="main")
    ap.add_argument("--preset", default="tiny", choices=list(PRESETS))
    ap.add_argument("--kinds", default="base",
                    help='comma list of kinds / "+" specs; "base" = the 18 single ideas, '
                         '"combos" = ledger combinations, "all" = both')
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--opt", default="adamw", choices=("adamw", "muon"),
                    help="muon = idea 183: Muon for the 2-D weights of the blocks, AdamW for the rest")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-windows", type=int, default=256)
    ap.add_argument("--limit-mb", type=int, default=0, help="use only the first N MB (quick tests)")
    ap.add_argument("--seed", type=int, default=0, help="model init + training batch order")
    ap.add_argument("--window", default="",
                    help='run only inside these local hours, e.g. "23-7" (cheap night power). '
                         'A kind starts only if it is expected to finish before the window closes.')
    ap.add_argument("--exit-when-closed", action="store_true",
                    help="with --window: save the waiting state and exit (code 3) instead of waiting "
                         "in memory; a shell loop starts the script again when the window opens")
    ap.add_argument("--save-models", default="",
                    help="folder: save the trained model of every kind whose spec contains this "
                         "text filter after '=' (e.g. ../models/_exp=qbyte), for later analysis")
    ap.add_argument("--resume", default="", help="results JSON to continue: kinds already in it are skipped")
    args = ap.parse_args()

    dev = "cuda"
    if sys.platform == "win32":
        # run one step below normal priority (user's request 2026-12-15): the PC stays responsive
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)          # BELOW_NORMAL_PRIORITY_CLASS
    if torch.cuda.is_available():
        # never let PyTorch spill past the free VRAM into system memory (Windows "sysmem
        # fallback" made the PC unstable): a kind that needs more fails with an OOM error
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(max(0.2, (free - 0.6 * 2**30) / total))
    if STOP.exists():
        print("... stopped from the progress page (STOP flag); not starting", flush=True)
        sys.exit(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    path = DATASETS / args.dataset / "pretrain.bin"
    count = args.limit_mb * 2**20 // 3 * 3 if args.limit_mb else -1
    print(f"loading {path} ...", flush=True)
    px = np.fromfile(path, dtype=np.uint8, count=count).reshape(-1, 3)
    n_train = int(len(px) * 0.99)
    T = args.ctx
    eval_starts = np.random.default_rng(123).integers(n_train, len(px) - T - 1, args.eval_windows)

    groups = {"base": list(KINDS), "combos": COMBOS, "all": list(KINDS) + COMBOS}
    kinds = [k for part in args.kinds.split(",") for k in groups.get(part, [part])]
    RESULTS.mkdir(exist_ok=True)
    out = Path(args.resume) if args.resume else RESULTS / f"blend_{time.strftime('%Y%m%d_%H%M')}.json"
    results = json.loads(out.read_text(encoding="utf-8"))["results"] if args.resume and out.exists() else []
    done = {r["kind"] for r in results if "error" not in r}
    kinds = [k for k in kinds if label(k, args) not in done]
    win = tuple(int(x) for x in args.window.split("-")) if args.window else None
    state = {}

    def save():
        out.write_text(json.dumps({"args": vars(args), "state": state, "results": results},
                                  ensure_ascii=False, indent=2), encoding="utf-8")

    tries = json.loads(ATTEMPTS.read_text(encoding="utf-8")) if ATTEMPTS.exists() else {}
    for i, k in enumerate(kinds):   # saved after every kind, so a crash loses at most one run
        # a kind that took the whole process down twice (no Python error to catch) is skipped
        if tries.get(k, 0) >= 2:
            results.append({"kind": k, "error": f"crashed the process {tries[k]} times; skipped"})
            save()
            print(f"!!! {k} skipped: it crashed the process {tries[k]} times", flush=True)
            continue
        if win:
            # with mid-kind saving a kind can start whenever a few minutes are left
            need = 10 * 60
            announced = False
            while not (in_window(win) and seconds_left(win) >= need):
                if not announced:
                    when = next_open(win) if not in_window(win) else next_open(win)
                    state = {"waiting_until": when, "next": k, "left": len(kinds) - i,
                             "window": args.window}
                    save()
                    print(f"... waiting for the {args.window} window (next: {k}, opens {when})", flush=True)
                    announced = True
                    if args.exit_when_closed:
                        sys.exit(3)
                time.sleep(60)
        state = {"running": k, "since": time.strftime("%Y-%m-%d %H:%M"), "left": len(kinds) - i,
                 "window": args.window}
        save()
        tries[k] = tries.get(k, 0) + 1
        ATTEMPTS.write_text(json.dumps(tries), encoding="utf-8")
        try:
            dl = (time.time() + seconds_left(win) - 120) if win else None   # stop 2 minutes before the window closes
            results.append(run(k, px, n_train, eval_starts, args, dev, deadline=dl))
            tries.pop(k, None)
            ATTEMPTS.write_text(json.dumps(tries), encoding="utf-8")
        except Paused:
            tries.pop(k, None)                                    # a pause is not a crash
            ATTEMPTS.write_text(json.dumps(tries), encoding="utf-8")
            if STOP.exists():
                state = {"stopped": k, "at": time.strftime("%Y-%m-%d %H:%M"), "left": len(kinds) - i, "window": args.window}
                save()
                print(f"... {k} paused by the stop button (state saved)", flush=True)
                sys.exit(3)
            state = {"paused": k, "at": time.strftime("%Y-%m-%d %H:%M"), "waiting_until": next_open(win),
                     "left": len(kinds) - i, "window": args.window}
            save()
            print(f"... {k} paused for tonight; it continues from the saved step next time", flush=True)
            sys.exit(3)
        except Exception as e:  # noqa: BLE001 - one broken idea must not stop the rest
            print(f"!!! {k} failed: {e!r}", flush=True)
            results.append({"kind": k, "error": repr(e)})
            torch.cuda.empty_cache()
        save()
    state = {"finished": time.strftime("%Y-%m-%d %H:%M")}
    save()
    print("\nkind     params    FFN params   eval bits/byte   time")
    for r in [r for r in results if "error" not in r]:
        print(f"{r['kind']:8s} {r['params'] / 1e6:6.2f}M  {r['ffn_params'] / 1e3:9.1f}k"
              f"   {r['final_eval_bpb']:.4f}         {r['seconds']}s")
    for r in results:
        if "modes_by_layer" in r:
            print(f"[{r['kind']}]")
            for i, m in enumerate(r["modes_by_layer"]):
                print(f"layer {i} top modes:", ", ".join(f"{n} {v:.3f}" for n, v in m[:5]))
    for r in results:
        for i, st in enumerate(r.get("opacity_states_by_layer", [])):
            print(f"[{r['kind']}] layer {i} opacity states: {st}")
        for i, mr in enumerate(r.get("membrane_mass_by_layer", [])):
            print(f"[{r['kind']}] layer {i} membrane: {mr}")
        if "gravity" in r:
            print(f"[{r['kind']}] gravity: {r['gravity']}")
        for a in r.get("aux_inputs", []):
            print(f"[{r['kind']}] aux layer {a['layer']}: gate {a['gate_mean_abs']}  usage {a['source_usage']}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
