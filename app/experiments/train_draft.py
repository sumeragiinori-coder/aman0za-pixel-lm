"""Train the draft heads of idea 176 for a saved model and write models/<name>/draft.pt,
which N0A Studio loads with the model (setting "投機的な生成").

  python experiments/train_draft.py --model aman0za-chat [--n 3] [--steps 3000]
         [--source data|self] [--data path/to/pixels.bin] [--batch 16] [--len 256]

--source data : random windows of a pixel file (uint8 R,G,B ...; default datasets/main/pretrain.bin)
--source self : the model's own continuations of such windows (self-distillation, as Neutrino-2
                trains its draft head); drafts then follow what the model really says
The model is frozen; only the heads (n x 2 x d x d weights) learn. On the GPU this is training,
so it refuses to run outside the night window (23:00-07:00) unless --allow-day is given.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.spec_decode import DraftHeads, draft_loss, train_draft_heads  # noqa: E402
from paths import DATASETS, MODELS  # noqa: E402
from pixellm.model import PixelLM  # noqa: E402


def windows(path, batch, T, seed=0, held_out=False):
    """Endless random (batch, T, 3) windows from the first 99 % of a pixel file
    (held_out: from the last 1 %, which the model's evaluation also keeps apart)."""
    px = np.memmap(path, dtype=np.uint8, mode="r")
    px = px[: len(px) // 3 * 3].reshape(-1, 3)
    cut = int(len(px) * 0.99)
    lo, hi = (cut, len(px) - T - 1) if held_out else (0, cut - T - 1)
    if hi <= lo:
        raise ValueError(f"too little data in {path}")
    rng = np.random.default_rng(seed)
    while True:
        idx = rng.integers(lo, hi, batch)
        yield torch.as_tensor(np.stack([px[i:i + T] for i in idx]).astype(np.int64))


def self_windows(model, src, n_new, temperature, device):
    """Prompt with a data window, keep prompt + the model's own continuation."""
    for px in src:
        out = []
        for row in px:
            prompt = row[: row.shape[0] - n_new].tolist()
            new = [list(p) for p in model.stream(prompt, max_new_pixels=n_new, temperature=temperature,
                                                 top_k=40, top_p=0.95, stop=())]
            seq = prompt + new
            seq += [seq[-1]] * (row.shape[0] - len(seq))          # pad if it stopped short
            out.append(seq[: row.shape[0]])
        yield torch.as_tensor(out, dtype=torch.long)


class OnDevice:
    def __init__(self, it, device):
        self.it, self.device = it, device

    def __iter__(self):
        for x in self.it:
            yield x.to(self.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder name under models/")
    ap.add_argument("--n", type=int, default=3, help="draft pixels per check (heads)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--source", choices=("data", "self"), default="data")
    ap.add_argument("--self-new", type=int, default=64, help="pixels the model writes per window (self)")
    ap.add_argument("--data", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mem-frac", type=float, default=0.4, help="CUDA memory cap (fraction)")
    ap.add_argument("--allow-day", action="store_true")
    ap.add_argument("--out", default=None, help="default models/<model>/draft.pt")
    a = ap.parse_args()

    if a.device.startswith("cuda") and not a.allow_day and 7 <= dt.datetime.now().hour < 23:
        sys.exit("GPU training runs only 23:00-07:00 (night window); pass --allow-day to override")
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    folder = MODELS / a.model
    model = PixelLM.load(folder, device=a.device, dtype=torch.float32)
    model.eval()
    heads = DraftHeads(model.cfg.d_model, a.n).to(a.device)
    data = Path(a.data) if a.data else DATASETS / "main" / "pretrain.bin"
    src = windows(data, a.batch, min(a.len, model.cfg.max_pixels))
    if a.source == "self":
        src = self_windows(model, src, a.self_new, 0.8, a.device)
    t0 = time.time()
    losses = train_draft_heads(model, heads, OnDevice(src, a.device), steps=a.steps, lr=a.lr)
    with torch.no_grad():
        ev = OnDevice(windows(data, a.batch, min(a.len, model.cfg.max_pixels), seed=1, held_out=True), a.device)
        held = float(draft_loss(model, heads, next(iter(ev))))
    out = Path(a.out) if a.out else folder / "draft.pt"
    heads.cpu().save(out)
    k = max(1, len(losses) // 20)
    print(f"draft heads n={a.n}: loss {np.mean(losses[:k]):.3f} -> {np.mean(losses[-k:]):.3f}"
          f" (held-out {held:.3f}) in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
