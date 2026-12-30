"""Train AMAN0ZA PixelLM on an RTX 3060 (12 GB).

Pretrain:  python train.py pretrain --preset base --name aman0za-base
Chat SFT:  python train.py sft --init models/aman0za-base --name aman0za-chat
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pixellm import codec  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"


class PretrainBatches:
    def __init__(self, path, T, B):
        self.px = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 3)
        self.T, self.B = T, B
        if len(self.px) <= T + 1:
            raise SystemExit(f"{path} is too small ({len(self.px)} pixels)")

    def __call__(self):
        idx = np.random.randint(0, len(self.px) - self.T - 1, self.B)
        x = np.stack([self.px[i:i + self.T + 1] for i in idx])
        return torch.from_numpy(x.astype(np.int64)), None


class SFTBatches:
    """Random dialogs, packed back to back into windows of T+1 pixels."""

    def __init__(self, data_dir, T, B):
        self.px = np.memmap(data_dir / "sft.bin", dtype=np.uint8, mode="r").reshape(-1, 3)
        self.mk = np.memmap(data_dir / "sft_mask.bin", dtype=np.uint8, mode="r")
        self.idx = np.load(data_dir / "sft_idx.npy")
        self.T, self.B = T, B
        if len(self.idx) < 2:
            raise SystemExit("sft data is empty")

    def __call__(self):
        L = self.T + 1
        xs = np.zeros((self.B, L, 3), np.int64)
        ms = np.zeros((self.B, L), np.float32)
        for b in range(self.B):
            pos = 0
            while pos < L:
                d = np.random.randint(len(self.idx) - 1)
                s, e = self.idx[d], self.idx[d + 1]
                n = min(e - s, L - pos)
                xs[b, pos:pos + n] = self.px[s:s + n]
                ms[b, pos:pos + n] = self.mk[s:s + n]
                pos += n
        return torch.from_numpy(xs), torch.from_numpy(ms)


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def sample_text(model, prompt, n=48):
    px = np.concatenate([codec.ctrl(codec.BOS), codec.pack_text(prompt)])
    out = list(model.stream(px, max_new_pixels=n, temperature=0.7, top_k=40))
    model.train()
    return prompt + codec.unpack_pixels(np.array(out).reshape(-1, 3) if out else np.zeros((0, 3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pretrain", "sft"])
    ap.add_argument("--name", required=True, help="output folder under models/")
    ap.add_argument("--preset", default="base", choices=list(PRESETS))
    ap.add_argument("--init", type=Path, help="start from this model folder")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=0, help="pixels per sample (0 = model max)")
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--prompt", default="日本の首都は")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    if args.init:
        model = PixelLM.load(args.init, device=dev, dtype=torch.float32)
        cfg = model.cfg
    else:
        cfg = PixelLMConfig(**PRESETS[args.preset])
        model = PixelLM(cfg).to(dev)
    model.grad_ckpt = args.grad_ckpt
    model.train()
    T = min(args.ctx or cfg.max_pixels, cfg.max_pixels)
    lr = args.lr or (3e-4 if args.mode == "pretrain" else 5e-5)
    print(f"params: {model.num_params() / 1e6:.1f}M  ctx: {T} pixels  lr: {lr}")

    batches = (PretrainBatches(args.data / "pretrain.bin", T, args.batch)
               if args.mode == "pretrain" else SFTBatches(args.data, T, args.batch))

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)

    out = MODELS / args.name
    log_path = out / "train_log.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run_loss = None
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, lr, args.warmup)
        total = 0.0
        for _ in range(args.accum):
            x, m = batches()
            x = x.to(dev, non_blocking=True)
            m = m.to(dev) if m is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, m) / args.accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        run_loss = total if run_loss is None else 0.98 * run_loss + 0.02 * total

        if step % 50 == 0 or step == args.steps - 1:
            el = time.time() - t0
            pps = (step + 1) * args.batch * args.accum * T / el
            bpb = run_loss / math.log(2)  # bits per byte (loss is per byte)
            print(f"step {step:6d}  loss {run_loss:.4f}  {bpb:.3f} bits/byte  "
                  f"{pps:,.0f} px/s  {el / 60:.1f} min", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "loss": run_loss, "bpb": bpb}) + "\n")
        if args.eval_every and step > 0 and step % args.eval_every == 0:
            print("  sample:", sample_text(model, args.prompt).replace("\n", " ")[:200])
        if args.save_every and step > 0 and step % args.save_every == 0:
            model.save(out)
    model.save(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
