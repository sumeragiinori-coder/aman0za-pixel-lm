"""Recall probe for saved comparison models (CPU, no training).

Question of the memo of 2026-12-10 ("is attention needed to relate pixels?"): bpb alone
does not show whether a mixer can fetch information from far back. This probe asks it.

Each trial: "合言葉は「K」。" + filler (L pixels of held-out text) + "合言葉は「K」"
The loss is read only on the pixels of the second K. The control trial is the same, but
the first K is a different random word K', so the second K cannot be copied. The recall
gain at distance L is  control - copy  (bits per byte; 0 = no use of the first mention).
Copy and control share the filler and the second K, so the gain is paired per trial.

Filler is taken from the last 1% of pretrain.bin (never trained on). K is 4 characters
drawn from a fixed list of common kanji, so K is not predictable from the filler.

--target phrase (default): K is a 24-pixel passage of held-out text instead, written without
the "合言葉" frame: passage + filler + passage. The tiny models of the comparison barely copy
a random 4-kanji word (gain < 0.01 bit at every distance, 2026-12-28), but a passage of
natural text is the "repeated phrase" case an induction mechanism is known to use.

  python experiments/recall_probe.py ../models/_exp/swiglu_arch_griffin_qbyte.pt [more.pt ...]
         [--dist 16,64,192,448] [--trials 32] [--seed 0] [--out results/recall_YYYYMMDD_HHMM.json]

Models are rebuilt with swap_ffn(PixelLM(PRESETS[preset]), kind) and loaded strictly.
Runs in fp32 on the CPU; the night window is not touched.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATASETS  # noqa: E402
from pixellm.codec import pack_text  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402
from experiments.blend_ffn import swap_ffn  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
CHARS = list("山川田中木林森石原村本野上下大小高長空海星花風雨雪月日火水金土東西南北春夏秋冬赤青白黒銀竹松梅桜")


def load_model(path):
    st = torch.load(path, map_location="cpu", weights_only=True)
    model = swap_ffn(PixelLM(PixelLMConfig(**PRESETS[st["preset"]])), st["kind"])
    model.load_state_dict(st["state_dict"])
    return model.eval(), st


def build(word_a, word_b, filler):
    """pixels and target mask: the mask marks the pixels of the second mention (word_b).
    str words get the 合言葉 frame; pixel arrays (phrase mode) are used as they are."""
    if isinstance(word_a, str):
        head, ask, tail = pack_text(f"合言葉は「{word_a}」。"), pack_text("合言葉は「"), pack_text(word_b)
    else:
        head, ask, tail = word_a, np.zeros((0, 3), np.uint8), word_b
    px = np.concatenate([head, filler, ask, tail])
    mask = np.zeros(len(px), dtype=bool)
    mask[len(px) - len(tail):] = True
    return px, mask


@torch.no_grad()
def masked_bits(model, px, mask):
    x = torch.from_numpy(px.astype(np.int64))[None]
    m = torch.from_numpy(mask)[None]
    return model(x, loss_mask=m).item() / math.log(2)      # nats per byte -> bits per byte


def probe(model, filler_src, dists, trials, seed, max_px, target="phrase", plen=24):
    rng = np.random.default_rng(seed)
    out = {}
    for L in dists:
        gains = []
        for _ in range(trials):
            if target == "phrase":
                i, j = (int(x) for x in rng.integers(0, len(filler_src) - plen, 2))
                k, k2 = filler_src[i:i + plen], filler_src[j:j + plen]
            else:
                k = "".join(rng.choice(CHARS, 4))
                k2 = "".join(rng.choice(CHARS, 4))
                while k2 == k:
                    k2 = "".join(rng.choice(CHARS, 4))
            s = int(rng.integers(0, len(filler_src) - L))
            filler = filler_src[s:s + L]
            a, ma = build(k, k, filler)
            b, mb = build(k2, k, filler)
            if len(a) > max_px + 1:
                raise ValueError(f"distance {L} does not fit the context ({len(a)} > {max_px + 1})")
            gains.append(masked_bits(model, b, mb) - masked_bits(model, a, ma))
        g = np.array(gains)
        out[str(L)] = {"gain_bits": float(g.mean()), "se": float(g.std(ddof=1) / math.sqrt(len(g))),
                       "positive": int((g > 0).sum()), "trials": len(g)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--dist", default="16,64,192,448")  # phrase mode: L + 48 must fit 512
    ap.add_argument("--trials", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="main")
    ap.add_argument("--target", default="phrase", choices=["phrase", "word"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    px = np.fromfile(DATASETS / a.dataset / "pretrain.bin", dtype=np.uint8).reshape(-1, 3)
    held = px[int(len(px) * 0.99):]                    # the evaluation part, never trained on
    dists = [int(x) for x in a.dist.split(",")]
    res = []
    for p in a.models:
        t0 = time.time()
        model, st = load_model(p)
        r = probe(model, held, dists, a.trials, a.seed, PRESETS[st["preset"]].get("max_pixels", 512), a.target)
        res.append({"model": Path(p).name, "kind": st["kind"], "seed": st.get("seed", 0), "by_distance": r,
                    "seconds": round(time.time() - t0, 1)})
        print(st["kind"], " ".join(f"L{L}:{v['gain_bits']:+.3f}±{v['se']:.3f}" for L, v in r.items()), flush=True)
    out = Path(a.out) if a.out else RES / f"recall_{time.strftime('%Y%m%d_%H%M')}.json"
    out.write_text(json.dumps({"args": vars(a), "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
