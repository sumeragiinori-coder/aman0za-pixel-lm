"""Build training files for AMAN0ZA PixelLM.

Pretraining corpus  -> data/pretrain.bin   (uint8, shape (N, 3), documents
                       separated by BOS ... EOT control pixels)
Chat (SFT) corpus   -> data/sft.bin + data/sft_mask.bin + data/sft_idx.npy

Sources:
  --text-dir DIR    every *.txt / *.md / *.py / ... file under DIR is one document
  --jsonl FILE      one JSON object per line with a "text" field (pretrain)
  --chat-jsonl FILE one JSON object per line with "messages": [{role, content}]
  --hf NAME         download from Hugging Face (needs `pip install datasets`);
                    see HF_SOURCES below
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pixellm import codec  # noqa: E402

from paths import DATASETS, HF_CACHE  # noqa: E402
TEXT_EXT = {".txt", ".md", ".py", ".js", ".ts", ".c", ".cpp", ".h", ".cs",
            ".java", ".go", ".rs", ".html", ".css", ".json", ".ps1", ".sh"}

# name -> (dataset id, config, split, kind, field / converter)
HF_SOURCES = {
    "wiki-ja":   ("wikimedia/wikipedia", "20231101.ja", "train", "text", "text"),
    "code":      ("codeparrot/codeparrot-clean", None, "train", "text", "content"),
    "oasst2-ja": ("llm-jp/oasst2-33k-ja", None, "train", "chat", "conversations"),
    "dolly-ja":  ("kunishou/databricks-dolly-15k-ja", None, "train", "chat", "dolly"),
}


class BinWriter:
    def __init__(self, path: Path, mask_path: Path | None = None):
        self.f = open(path, "wb")
        self.m = open(mask_path, "wb") if mask_path else None
        self.n = 0
        self.starts = []

    def write(self, pixels: np.ndarray, mask: np.ndarray | None = None):
        self.starts.append(self.n)
        self.f.write(pixels.astype(np.uint8).tobytes())
        if self.m is not None:
            self.m.write(mask.astype(np.uint8).tobytes())
        self.n += len(pixels)

    def close(self):
        self.f.close()
        if self.m:
            self.m.close()


def doc_pixels(text: str) -> np.ndarray:
    return np.concatenate([codec.ctrl(codec.BOS), codec.pack_text(text),
                           codec.ctrl(codec.EOT)])


def iter_text_dir(d: Path):
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.suffix.lower() in TEXT_EXT:
            try:
                yield p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue


def iter_jsonl(path: Path, field="text"):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)[field]


def iter_hf(name: str, limit_mb: float):
    import os
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    from datasets import load_dataset  # optional dependency
    ds_id, conf, split, kind, field = HF_SOURCES[name]
    ds = load_dataset(ds_id, conf, split=split, streaming=True)
    budget = limit_mb * 1024 * 1024
    used = 0
    for row in ds:
        if kind == "text":
            item = row[field]
            used += len(item.encode("utf-8"))
        else:
            item = to_messages(row, field)
            if not item:
                continue
            used += sum(len(m["content"].encode("utf-8")) for m in item)
        yield kind, item
        if used >= budget:
            break


def to_messages(row, fmt):
    if fmt == "dolly":
        q = row.get("instruction", "")
        if row.get("input"):
            q += "\n\n" + row["input"]
        return [{"role": "user", "content": q},
                {"role": "assistant", "content": row.get("output", "")}]
    if fmt == "conversations":
        conv = row.get("conversations") or row.get("messages") or []
        out = []
        for t in conv:
            role = {"human": "user", "gpt": "assistant"}.get(
                t.get("from", t.get("role")), t.get("from", t.get("role")))
            if role in ("system", "user", "assistant"):
                out.append({"role": role, "content": t.get("value", t.get("content", ""))})
        return out if any(m["role"] == "assistant" for m in out) else None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-dir", type=Path, action="append", default=[])
    ap.add_argument("--jsonl", type=Path, action="append", default=[])
    ap.add_argument("--chat-jsonl", type=Path, action="append", default=[])
    ap.add_argument("--hf", action="append", default=[], choices=list(HF_SOURCES))
    ap.add_argument("--hf-limit-mb", type=float, default=2000,
                    help="max UTF-8 MB to take from each HF source")
    ap.add_argument("--name", default="main", help="dataset folder under datasets/")
    args = ap.parse_args()
    args.out = DATASETS / args.name
    args.out.mkdir(parents=True, exist_ok=True)

    pre = BinWriter(args.out / "pretrain.bin")
    sft = BinWriter(args.out / "sft.bin", args.out / "sft_mask.bin")

    def add_chat(msgs):
        px, mask = codec.format_chat(msgs, add_generation_prompt=False)
        sft.write(px, mask)

    for d in args.text_dir:
        for t in iter_text_dir(d):
            pre.write(doc_pixels(t))
    for p in args.jsonl:
        for t in iter_jsonl(p):
            pre.write(doc_pixels(t))
    for p in args.chat_jsonl:
        for msgs in iter_jsonl(p, "messages"):
            add_chat(msgs)
    for name in args.hf:
        print(f"[hf] {name} ...", flush=True)
        for kind, item in iter_hf(name, args.hf_limit_mb):
            if kind == "text":
                pre.write(doc_pixels(item))
            else:
                add_chat(item)

    pre.close()
    sft.close()
    np.save(args.out / "sft_idx.npy", np.array(sft.starts + [sft.n], dtype=np.int64))
    manifest = {
        "name": args.name, "created": time.strftime("%Y-%m-%d %H:%M"),
        "sources": {"text_dir": [str(d) for d in args.text_dir],
                    "jsonl": [str(p) for p in args.jsonl],
                    "chat_jsonl": [str(p) for p in args.chat_jsonl],
                    "hf": {n: HF_SOURCES[n][0] for n in args.hf},
                    "hf_limit_mb": args.hf_limit_mb},
        "pretrain_pixels": pre.n, "pretrain_docs": len(pre.starts),
        "sft_pixels": sft.n, "sft_dialogs": len(sft.starts),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(f"pretrain pixels: {pre.n:,}  ({pre.n * 3 / 1e6:.1f} MB)")
    print(f"sft pixels: {sft.n:,}  dialogs: {len(sft.starts):,}")


if __name__ == "__main__":
    main()
