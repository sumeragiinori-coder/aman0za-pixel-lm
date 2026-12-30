"""One-click training pipeline used by N0A_Train.exe.

Reads train_config.json (in the aman0za folder; created with defaults on first
run) and runs, skipping what is already done:
  1. prepare dataset   -> datasets/<dataset>/
  2. pretrain          -> models/<base_model>/   (resumes from checkpoint.pt)
  3. chat SFT          -> models/<chat_model>/   (resumes from checkpoint.pt)
Safe to stop (close the window / Ctrl+C) and start again at any time.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import APP, DATASETS, MODELS, ROOT  # noqa: E402

CONFIG = ROOT / "train_config.json"
DEFAULT = {
    "dataset": "main",
    "hf_sources": ["wiki-ja", "code", "oasst2-ja", "dolly-ja"],
    "hf_limit_mb": 1500,
    "base_model": "aman0za-base",
    "preset": "base",
    "pretrain_steps": 20000,
    "chat_model": "aman0za-chat",
    "sft_steps": 2000,
    "batch": 8,
    "accum": 4,
}


def finished(model):
    card = MODELS / model / "card.json"
    return card.exists() and json.loads(card.read_text(encoding="utf-8")).get("finished")


def run(args):
    print(">", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, *args], cwd=APP)
    if r.returncode:
        raise SystemExit(f"失敗しました (exit {r.returncode})")


def main():
    if not CONFIG.exists():
        CONFIG.write_text(json.dumps(DEFAULT, ensure_ascii=False, indent=2), encoding="utf-8")
    cfg = {**DEFAULT, **json.loads(CONFIG.read_text(encoding="utf-8"))}
    print("=== N0A Train ===  設定:", CONFIG, flush=True)

    ds = DATASETS / cfg["dataset"]
    if (ds / "manifest.json").exists():
        print(f"[1/3] データセット {cfg['dataset']} は準備済み")
    else:
        print(f"[1/3] データセット {cfg['dataset']} を準備します")
        hf = [a for s in cfg["hf_sources"] for a in ("--hf", s)]
        run(["prepare_data.py", "--name", cfg["dataset"], *hf,
             "--hf-limit-mb", str(cfg["hf_limit_mb"])])

    common = ["--dataset", cfg["dataset"], "--batch", str(cfg["batch"]),
              "--accum", str(cfg["accum"]), "--resume"]
    if finished(cfg["base_model"]):
        print(f"[2/3] 事前学習 {cfg['base_model']} は完了済み")
    else:
        print(f"[2/3] 事前学習 {cfg['base_model']}")
        run(["train.py", "pretrain", "--name", cfg["base_model"], "--preset", cfg["preset"],
             "--steps", str(cfg["pretrain_steps"]), *common])

    if finished(cfg["chat_model"]):
        print(f"[3/3] 会話学習 {cfg['chat_model']} は完了済み")
    else:
        print(f"[3/3] 会話学習 {cfg['chat_model']}")
        run(["train.py", "sft", "--init", cfg["base_model"], "--name", cfg["chat_model"],
             "--steps", str(cfg["sft_steps"]), "--warmup", "100", "--save-every", "500",
             "--prompt", "Python", *common])
    print(f"\nすべて完了。N0A_Studio.exe を開き {cfg['chat_model']} を選んでください。")


if __name__ == "__main__":
    main()
