"""Turn Qwen3.5 into a Pixel model (the plan decided on 2026-12-10).

The body of Qwen3.5 (24 layers) is kept frozen; only the two ends change:
  input   PixelLM's byte embeddings (3 x 256 vectors, one per channel and byte
          value), started from the superposition of the Qwen token vectors that
          contain each byte (案50); optionally per-layer R/G/B inputs (案52)
  output  PixelLM's conditional channel decoder (R, then G|R, then B|R,G); the
          three 256-way heads start from the token vectors grouped by their
          first / second / third byte (the output analogue of 案50)
Training loss = next-pixel loss (bits/byte) + lambda * (1 - cosine similarity)
between the Pixel model's state at the END of every character and the original
token model's state at the end of the same character (案51, teacher = the same
frozen Qwen reading tokens). Runs in the night window like the comparisons.

  python convert/pixel_qwen.py --steps 3000 --window 23-7          (GPU, night)
  python convert/pixel_qwen.py --selftest                           (CPU, minutes)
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
import torch.nn as nn
import torch.nn.functional as F

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "convert"))
from pixellm import codec  # noqa: E402
from pixellm.model import ChannelDecoder  # noqa: E402
from qwen35 import HF, Qwen35, Tokenizer  # noqa: E402
from rgb_ple import RGBLayerEmbed  # noqa: E402

ROOT = APP.parent
OUT = ROOT / "models" / "aman0za-qwen08-pixel"


def token_bytes(tok):
    out = []
    for i in range(len(tok.vocab)):
        s = tok.inv.get(i, "")
        out.append(bytes(tok.u2b[c] for c in s if c in tok.u2b))
    return out


@torch.no_grad()
def token_freq(tok, data, n_px=200_000, seed=0):
    rng = np.random.default_rng(seed)
    st = int(rng.integers(0, len(data) - n_px))
    text = codec.unpack_pixels(data[st:st + n_px], stop_at_eot=False)
    cnt = torch.zeros(len(tok.vocab))
    for i in tok.encode(text):
        if i < len(cnt):
            cnt[i] += 1
    return cnt + 0.1                       # unseen tokens keep a small weight


class PixelQwen(nn.Module):
    def __init__(self, qwen: Qwen35, rgb_ple=False):
        super().__init__()
        self.q = qwen
        d = qwen.cfg["hidden_size"]
        self.d = d
        self.embed = nn.Embedding(3 * 256, d)
        self.decoder = ChannelDecoder(d)
        self.ple = RGBLayerEmbed(len(qwen.types), d, rank=64) if rgb_ple else None
        nn.init.normal_(self.embed.weight, std=0.02)

    @torch.no_grad()
    def init_from_tokens(self, tb, freq):
        """案50 for the input and its mirror image for the output heads."""
        E = self.q.w("embed_tokens.weight").float()                    # (V, d), tied with the output
        V = min(E.shape[0], len(tb))
        acc_in = torch.zeros(3 * 256, self.d)
        cnt_in = torch.zeros(3 * 256)
        acc_out = torch.zeros(3, 256, self.d)
        cnt_out = torch.zeros(3, 256)
        for v in range(V):
            bs, w = tb[v], float(freq[v])
            if not bs:
                continue
            for i, b in enumerate(bs):
                acc_in[(i % 3) * 256 + b] += w * E[v]
                cnt_in[(i % 3) * 256 + b] += w
            for c in range(min(3, len(bs))):           # output: the byte in channel c of the first pixel
                acc_out[c, bs[c]] += w * E[v]
                cnt_out[c, bs[c]] += w
        seen = cnt_in > 0
        self.embed.weight[seen] = (acc_in[seen] / cnt_in[seen, None]) / 3
        for c in range(3):
            ok = cnt_out[c] > 0
            head = self.decoder.heads[c].weight                          # (256, d)
            head[ok] = (acc_out[c][ok] / cnt_out[c][ok, None]).to(head.dtype)
        return int(seen.sum()), int((cnt_out > 0).sum())

    def trainable(self):
        ps = list(self.embed.parameters()) + list(self.decoder.parameters())
        if self.ple is not None:
            ps += list(self.ple.parameters())
        return ps

    def hidden(self, pixels):
        off = torch.arange(3, device=pixels.device) * 256
        x0 = self.embed(pixels.long() + off).sum(2)
        extra = self.ple(pixels) if self.ple is not None else None
        return self.q.hidden(x=x0.to(self.dt()), layer_extra=extra)

    def dt(self):
        return self.q.w("embed_tokens.weight").dtype

    def forward(self, pixels):
        h = self.hidden(pixels[:, :-1])
        target = pixels[:, 1:].long()
        logits = self.decoder(h.float(), target)
        return F.cross_entropy(logits.reshape(-1, 256), target.reshape(-1))


def char_token_map(pixels_np, ids, tok_lens):
    """for every pixel: the index of the token that ends exactly where the pixel's
    character ends (-1 if the character ends inside a token or is a control pixel)."""
    ends_tok = np.cumsum(tok_lens)
    pos = {int(e): i for i, e in enumerate(ends_tok)}
    out, acc = [], 0
    for px in pixels_np:
        if px[0] == codec.CTRL:
            out.append(-1)
            continue
        n = int(sum(1 for b in px if b != codec.PAD))
        acc += n
        out.append(pos.get(acc, -1) if n else -1)
    return out


def batch(data, n_train, B, T, rng, tok, tb, dev):
    px, maps, toks = [], [], []
    for _ in range(B):
        st = int(rng.integers(0, n_train - T - 2))
        w = data[st:st + T + 1]
        text = b"".join(bytes(b for b in p if b != codec.PAD) for p in w[:-1] if p[0] != codec.CTRL)
        ids = tok.encode(text.decode("utf-8", errors="ignore"))
        lens = [len(tb[i]) if i < len(tb) else 0 for i in ids]
        if sum(lens) != len(text):                      # undecodable bytes: skip distillation for it
            maps.append([-1] * T)
        else:
            maps.append(char_token_map(w[:-1], ids, lens))
        px.append(w)
        toks.append(ids)
    L = max(1, max(len(t) for t in toks))
    ids = torch.full((B, L), 0, dtype=torch.long)
    for i, t in enumerate(toks):
        ids[i, :len(t)] = torch.tensor(t[:L], dtype=torch.long)
    return (torch.from_numpy(np.stack(px).astype(np.int64)).to(dev), ids.to(dev),
            torch.tensor(maps, dtype=torch.long).to(dev))


def step_loss(m, px, ids, cmap, lam):
    hp = m.hidden(px[:, :-1])                                           # student: pixels (one pass)
    target = px[:, 1:].long()
    lm = F.cross_entropy(m.decoder(hp.float(), target).reshape(-1, 256), target.reshape(-1))
    with torch.no_grad():
        ht = m.q.hidden(ids)                                            # teacher: tokens
    ok = cmap >= 0
    if ok.any() and lam > 0:
        tgt = torch.gather(ht, 1, cmap.clamp(min=0)[..., None].expand(-1, -1, ht.shape[-1]))
        cos = F.cosine_similarity(hp.float(), tgt.float(), dim=-1)
        dist = ((1 - cos) * ok).sum() / ok.sum()
        fid = (cos * ok).sum() / ok.sum()
    else:
        dist = torch.zeros((), device=px.device)
        fid = torch.zeros((), device=px.device)
    return lm + lam * dist, lm, fid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--rgb-ple", action="store_true")
    ap.add_argument("--window", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    dev = "cpu" if a.selftest or not torch.cuda.is_available() else "cuda"
    if sys.platform == "win32":                       # one step below normal priority, like the comparisons
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)          # BELOW_NORMAL_PRIORITY_CLASS
    folder = HF / "Qwen3.5-0.8B-Base"
    tok = Tokenizer(folder)
    data = np.fromfile(ROOT / "datasets/main/pretrain.bin", dtype=np.uint8).reshape(-1, 3)
    n_train = int(len(data) * 0.99)
    tb = token_bytes(tok)
    q = Qwen35(folder, dtype=torch.float32 if dev == "cpu" else torch.bfloat16).to(dev)
    m = PixelQwen(q, rgb_ple=a.rgb_ple).to(dev)
    rng = np.random.default_rng(0)
    if a.selftest:
        a.batch, a.ctx = 1, 48
        px, ids, cmap = batch(data, n_train, 1, a.ctx, rng, tok, tb, dev)
        with torch.no_grad():
            l_rand = m(px).item()
        freq = token_freq(tok, data, n_px=20_000)
        k_in, k_out = m.init_from_tokens(tb, freq)
        with torch.no_grad():
            l_init = m(px).item()
        print(f"案50 init: {k_in} input rows and {k_out} output rows from token vectors; "
              f"pixel loss {l_rand / math.log(2):.3f} -> {l_init / math.log(2):.3f} bits/byte (random -> initialised)")
        opt = torch.optim.AdamW(m.trainable(), lr=a.lr)
        for s in range(4):
            loss, lm, fid = step_loss(m, px, ids, cmap, a.lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
            print(f"step {s}: loss {loss.item():.3f}  pixel {lm.item() / math.log(2):.3f} bits/byte  fidelity {fid.item():.3f}  "
                  f"char-token matches {(cmap >= 0).sum().item()}/{cmap.numel()}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / "trainable.pt"
    start = 0
    opt = torch.optim.AdamW(m.trainable(), lr=a.lr, weight_decay=0.0)
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=True)
        m.embed.load_state_dict(st["embed"])
        m.decoder.load_state_dict(st["decoder"])
        if m.ple is not None and "ple" in st:
            m.ple.load_state_dict(st["ple"])
        start = st["step"]
        print(f"resumed at step {start}")
    else:
        m.init_from_tokens(tb, token_freq(tok, data))
    sys.path.insert(0, str(APP / "experiments"))
    from blend_compare import in_window, seconds_left
    win = tuple(int(x) for x in a.window.split("-")) if a.window else None
    log = open(OUT / "train_log.jsonl", "a", encoding="utf-8")
    t0 = time.time()
    for s in range(start, a.steps):
        if win and (not in_window(win) or seconds_left(win) < 300):
            break
        px, ids, cmap = batch(data, n_train, a.batch, a.ctx, rng, tok, tb, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss, lm, fid = step_loss(m, px, ids, cmap, a.lam)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.trainable(), 1.0)
        opt.step()
        if s % 50 == 0 or s == a.steps - 1:
            rec = {"step": s, "loss": round(loss.item(), 4), "bpb": round(lm.item() / math.log(2), 4),
                   "fidelity": round(fid.item(), 4), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "sec": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if s % 500 == 0 or s == a.steps - 1:
            st = {"embed": m.embed.state_dict(), "decoder": m.decoder.state_dict(), "step": s + 1}
            if m.ple is not None:
                st["ple"] = m.ple.state_dict()
            torch.save(st, ck)
    st = {"embed": m.embed.state_dict(), "decoder": m.decoder.state_dict(), "step": s + 1}
    if m.ple is not None:
        st["ple"] = m.ple.state_dict()
    torch.save(st, ck)
    (OUT / "card.json").write_text(json.dumps({"name": OUT.name, "base": "Qwen/Qwen3.5-0.8B-Base (frozen)",
                                               "step_done": s + 1, "steps": a.steps, "finished": s + 1 >= a.steps,
                                               "args": vars(a)}, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.exit(0 if s + 1 >= a.steps else 3)


if __name__ == "__main__":
    main()
