"""Re-measure one saved model on other evaluation windows (AES check a, 2026-12-31).

The judged number stays the usual one (256 windows, rng 123). This script adds, for reference:
  orig    the same 256 windows (rng 123): must reproduce the run's own final_eval_bpb
  rng456  1024 windows drawn the same way with another seed (rng 456)
  tiling  the whole held-out last 1 %, cut into back-to-back windows of T pixels
          (each window also reads the next pixel as its last target, nothing is scored twice)
For each set: mean bpb over windows, the standard deviation of the per-window bpb and the
standard error (sd / sqrt(n)).

usage (from app/):
  python experiments/recheck_eval.py ../models/_exp/swiglu_conv~muon~lr0.003@s1.pt \
      --kind "swiglu+conv~muon~lr0.003@s1" --out experiments/results/recheck_muon_lr0.003_s1_eval.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATASETS  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402
from experiments.blend_ffn import swap_ffn  # noqa: E402
from experiments.blend_compare import kind_opts  # noqa: E402


@torch.no_grad()
def per_window_bpb(model, px, starts, T, B, dev):
    """bits per byte of every window: the same loss as PixelLM.forward, averaged per window."""
    out = []
    for i in range(0, len(starts), B):
        x = torch.from_numpy(np.stack([px[s:s + T + 1] for s in starts[i:i + B]]).astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            h = model.hidden(x[:, :-1])
            target = x[:, 1:].long()
            logits = model.decoder(h, target)
        loss = F.cross_entropy(logits.float().reshape(-1, 256), target.reshape(-1), reduction="none")
        out.append(loss.view(target.shape[0], -1).mean(1).cpu())
    return (torch.cat(out) / math.log(2)).numpy()


def summary(v):
    sd = float(v.std(ddof=1))
    return {"n": int(len(v)), "mean_bpb": float(v.mean()), "sd": sd, "se": sd / math.sqrt(len(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--kind", required=True)
    ap.add_argument("--dataset", default="main")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="orig,rng456,tiling")
    ap.add_argument("--mem", type=float, default=0.4, help="GPU memory fraction (house rule for measurements)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem)
    st = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    base, _, _ = kind_opts(a.kind, argparse.Namespace(lr=1e-3, opt="adamw"))
    model = swap_ffn(PixelLM(PixelLMConfig(**PRESETS[st.get("preset", "tiny")])), base)
    model.load_state_dict(st["state_dict"])
    model.to(dev).eval()
    px = np.memmap(DATASETS / a.dataset / "pretrain.bin", dtype=np.uint8, mode="r")
    px = px[: len(px) // 3 * 3].reshape(-1, 3)
    n_train = int(len(px) * 0.99)
    T = a.ctx
    sets = {
        "orig": np.random.default_rng(123).integers(n_train, len(px) - T - 1, 256),
        "rng456": np.random.default_rng(456).integers(n_train, len(px) - T - 1, 1024),
        "tiling": np.arange(n_train, len(px) - T - 1, T),
    }
    res = {"kind": a.kind, "ckpt": a.ckpt, "T": T, "held_out_pixels": int(len(px) - n_train),
           "time": time.strftime("%Y-%m-%d %H:%M"), "sets": {}}
    for name, starts in sets.items():
        if name not in a.sets.split(","):
            continue
        t0 = time.time()
        v = per_window_bpb(model, px, starts, T, a.batch, dev)
        res["sets"][name] = {**summary(v), "seconds": round(time.time() - t0, 1)}
        print(name, json.dumps(res["sets"][name]), flush=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
