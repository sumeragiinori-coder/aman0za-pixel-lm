"""案24: superposed characters. When the model hesitates between several next
characters, do not commit to one: feed the NEXT step a mix of the candidates'
input vectors, weighted by their probabilities (the character stays "in
superposition" for one step), and commit only to the character that is actually
written out. When the model is sure (low entropy) it behaves exactly like normal
sampling. Works with any trained AmaN0zA model (no retraining).

Run: python experiments/superpose_gen.py --model aman0za-chat --prompt "日本の首都は" [--k 4]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from pixellm import codec  # noqa: E402
from pixellm.model import PixelLM, rope_cache  # noqa: E402


def hidden_from_vectors(m, x0, caches, start):
    """PixelLM.hidden, but starting from input vectors instead of pixels."""
    T = x0.shape[1]
    cos, sin = rope_cache(start + T, m.cfg.d_model // m.cfg.n_head, m.cfg.rope_theta, x0.device)
    cos, sin = cos[start:], sin[start:]
    x = x0
    for i, blk in enumerate(m.blocks):
        x = blk(x, cos, sin, caches[i])
    return m.norm(x)


def candidates(m, h, k):
    """top-k whole pixels by joint probability p(R) p(G|R) p(B|R,G) (greedy beam)."""
    beams = [(0.0, [])]
    for c in range(3):
        nxt = []
        for lp, pre in beams:
            prev = torch.tensor([pre + [0] * (3 - len(pre))], device=h.device)
            logp = F.log_softmax(m.decoder.channel_logits(h, c, prev).float(), -1)[0]
            v, i = logp.topk(k)
            nxt += [(lp + float(a), pre + [int(b)]) for a, b in zip(v, i)]
        beams = sorted(nxt, key=lambda t: -t[0])[:k]
    lp = torch.tensor([b[0] for b in beams])
    return [b[1] for b in beams], torch.softmax(lp, 0)


@torch.no_grad()
def generate(m, prompt, n=80, k=4, threshold=0.5, temperature=0.8, superpose=True):
    dev = next(m.parameters()).device
    ctx = torch.as_tensor(codec.pack_text(prompt), dtype=torch.long, device=dev)[None]
    caches = [dict() for _ in m.blocks]
    off = torch.arange(3, device=dev) * 256
    h = hidden_from_vectors(m, m.embed(ctx + off).sum(2), caches, 0)[:, -1]
    pos, out, mixed_steps = ctx.shape[1], [], 0
    for _ in range(n):
        cands, p = candidates(m, h, k)
        p = p ** (1 / temperature)
        p = p / p.sum()
        pick = int(torch.multinomial(p, 1))
        px = cands[pick]
        if tuple(px) == codec.EOT:
            break
        out.append(px)
        ent = float(-(p * p.clamp(min=1e-9).log()).sum())
        vecs = torch.stack([m.embed(torch.tensor(c, device=dev) + off).sum(0) for c in cands])
        if superpose and ent > threshold:            # hesitating: carry the mix
            x0 = (p[:, None].to(vecs) * vecs).sum(0)
            mixed_steps += 1
        else:                                         # sure: the written character
            x0 = vecs[pick]
        h = hidden_from_vectors(m, x0[None, None], caches, pos)[:, -1]
        pos += 1
        if pos >= m.cfg.max_pixels:
            break
    import numpy as np
    return codec.unpack_pixels(np.array(out, dtype=np.uint8)) if out else "", mixed_steps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="aman0za-chat")
    ap.add_argument("--prompt", default="日本の首都は")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    m = PixelLM.load(APP.parent / "models" / a.model, device=a.device, dtype=torch.float32)
    torch.manual_seed(0)
    for sp in (False, True):
        text, mixed = generate(m, a.prompt, n=a.n, k=a.k, superpose=sp)
        print(f"[{'superposed' if sp else 'normal    '}] mixed steps {mixed:3d}: {a.prompt}{text}")
