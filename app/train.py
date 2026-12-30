"""Train AMAN0ZA PixelLM on an RTX 3060 (12 GB).

Pretrain:  python train.py pretrain --preset base --name aman0za-base --dataset main
Chat SFT:  python train.py sft --init aman0za-base --name aman0za-chat --dataset main
Resume:    add --resume (continues from models/<name>/checkpoint.pt)

Output folder models/<name>/:
  config.json      model shape
  model.pt         weights (what N0A Studio loads)
  checkpoint.pt    weights + optimizer + step (for --resume; deleted when done)
  card.json        how this model was made (dataset, steps, final loss, ...)
  train_log.jsonl  loss curve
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
from paths import DATASETS, MODELS  # noqa: E402
from pixellm import codec  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402


class PretrainBatches:
    def __init__(self, path, T, B):
        # read the whole file into RAM: random windows from a memmap on an HDD
        # starve the GPU (seek-bound). ~3 bytes per pixel.
        print(f"loading {path} into RAM ...", flush=True)
        self.px = np.fromfile(path, dtype=np.uint8).reshape(-1, 3)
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


def model_dir(name_or_path) -> Path:
    p = Path(name_or_path)
    return p if p.is_absolute() or p.exists() else MODELS / name_or_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pretrain", "sft"])
    ap.add_argument("--name", required=True, help="output folder under models/")
    ap.add_argument("--dataset", default="main", help="folder under datasets/")
    ap.add_argument("--preset", default="base", choices=list(PRESETS))
    ap.add_argument("--init", help="start from this model (name under models/ or path)")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint.pt")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=0, help="pixels per sample (0 = model max)")
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--prompt", default="日本の首都は")
    args = ap.parse_args()

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    out = MODELS / args.name
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "checkpoint.pt"
    data_dir = DATASETS / args.dataset

    start_step, ckpt = 0, None
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = PixelLMConfig(**ckpt["config"])
        model = PixelLM(cfg)
        model.load_state_dict(ckpt["model"])
        model.to(dev)
        start_step = ckpt["step"] + 1
        print(f"resumed from step {ckpt['step']}")
    elif args.init:
        model = PixelLM.load(model_dir(args.init), device=dev, dtype=torch.float32)
        cfg = model.cfg
    else:
        cfg = PixelLMConfig(**PRESETS[args.preset])
        model = PixelLM(cfg).to(dev)
    model.grad_ckpt = args.grad_ckpt
    model.train()
    T = min(args.ctx or cfg.max_pixels, cfg.max_pixels)
    lr = args.lr or (3e-4 if args.mode == "pretrain" else 5e-5)
    print(f"params: {model.num_params() / 1e6:.1f}M  ctx: {T} pixels  lr: {lr}  "
          f"dataset: {args.dataset}")

    torch.manual_seed(start_step)
    np.random.seed(start_step)
    batches = (PretrainBatches(data_dir / "pretrain.bin", T, args.batch)
               if args.mode == "pretrain" else SFTBatches(data_dir, T, args.batch))

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)
    run_loss = float("nan")
    if ckpt is not None:
        opt.load_state_dict(ckpt["opt"])
        run_loss = ckpt.get("loss", run_loss)
        del ckpt

    card = {
        "name": args.name, "mode": args.mode, "dataset": args.dataset,
        "init": args.init, "preset": None if args.init else args.preset,
        "params_m": round(model.num_params() / 1e6, 1), "ctx_pixels": T,
        "steps": args.steps, "batch": args.batch, "accum": args.accum, "lr": lr,
        "pixels_per_step": args.batch * args.accum * T,
    }

    def save(step, final=False):
        model.save(out)
        card.update(step_done=step, loss=round(run_loss, 4),
                    bits_per_byte=round(run_loss / math.log(2), 4),
                    updated=time.strftime("%Y-%m-%d %H:%M"), finished=final)
        (out / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        if final:
            ckpt_path.unlink(missing_ok=True)
        else:
            tmp = out / "checkpoint.tmp"
            torch.save({"config": cfg.__dict__, "model": model.state_dict(),
                        "opt": opt.state_dict(), "step": step, "loss": run_loss}, tmp)
            tmp.replace(ckpt_path)

    log_path = out / "train_log.jsonl"
    t0 = time.time()
    fresh = True
    for step in range(start_step, args.steps):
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
        run_loss = total if fresh else 0.98 * run_loss + 0.02 * total
        fresh = False

        if step % 50 == 0 or step == args.steps - 1:
            el = time.time() - t0
            done = step - start_step + 1
            pps = done * card["pixels_per_step"] / el
            eta = (args.steps - step - 1) * card["pixels_per_step"] / pps / 3600
            bpb = run_loss / math.log(2)  # bits per byte (loss is per byte)
            print(f"step {step:6d}/{args.steps}  loss {run_loss:.4f}  {bpb:.3f} bits/byte  "
                  f"{pps:,.0f} px/s  残り約{eta:.1f}時間", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "loss": run_loss, "bpb": bpb,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        if args.eval_every and step > start_step and step % args.eval_every == 0:
            print("  sample:", sample_text(model, args.prompt).replace("\n", " ")[:200], flush=True)
        if args.save_every and step > start_step and step % args.save_every == 0:
            save(step)
    save(args.steps - 1, final=True)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
