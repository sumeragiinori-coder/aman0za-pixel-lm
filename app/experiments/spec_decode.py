"""Idea 176: speculative decoding for PixelLM (draft heads + one-pass verification).

A small set of draft heads (Medusa-style residual blocks) maps the hidden state at the last
committed position t to hidden states for pixels t+2 .. t+M; the model's own channel decoder
(whatever exit it has: plain, qbyte, ...) reads them, so a head costs one d x d block. Each
step the model checks the pending pixel and the M-1 drafts in ONE forward over M positions
after the KV cache (this needs the multi-position Attention fix, commit b607c50) and keeps the
drafts up to the first rejection.

Exactness: each colour channel is one token. A drafted channel x with draft probability q(x)
is kept with probability min(1, p(x)/q(x)), where p is the model's own probability after the
same temperature / top-k / top-p (and the control-pixel rule of PixelLM._next_pixel); on a
rejection the channel is drawn from max(0, p - q) renormalised and the rest of that pixel from
p. So the output has the same distribution as PixelLM.stream; only the number of forward
passes changes (Leviathan, Kalman, Matias, ICML 2023, arXiv:2211.17192; heads as in Medusa,
Cai et al., arXiv:2401.10774). With temperature 0 it gives the same pixels as stream.

Rejected drafts are taken back out of the cache: by cutting k/v when every block keeps the
plain Attention, otherwise (recurrent mixers, two-pass parts, ...) by restoring a copy of the
caches made before the check and re-running the kept pixels.

Training: `train_draft_heads` fits the heads with the model frozen, on given pixels (data, or
the model's own generations as Neutrino-2 does: `self_distill_pixels`).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pixellm import codec  # noqa: E402
from pixellm.model import Attention  # noqa: E402


class DraftHeads(nn.Module):
    """n heads; head j turns h_t into a hidden state for pixel t+2+j: g = h + W2 silu(W1 h).
    W2 starts at zero, so an untrained head guesses that pixel t+2+j looks like pixel t+1."""

    def __init__(self, d: int, n: int = 3):
        super().__init__()
        self.d, self.n = d, n
        self.w1 = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n)])
        self.w2 = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n)])
        for w in self.w1:
            nn.init.normal_(w.weight, 0.0, 0.02)
        for w in self.w2:
            nn.init.zeros_(w.weight)

    def forward(self, h):
        """h: (..., d) -> (..., n, d)."""
        h = h.float()
        return torch.stack([h + w2(F.silu(w1(h))) for w1, w2 in zip(self.w1, self.w2)], dim=-2)

    def save(self, path):
        torch.save({"d": self.d, "n": self.n, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=True)
        m = cls(ck["d"], ck["n"]).to(device)
        m.load_state_dict(ck["state"])
        return m


# --------------------------------------------------------------- the model's own distribution
def _probs(logits, temperature, top_k, top_p):
    """The distribution PixelLM._sample draws from (one-hot argmax at temperature <= 0)."""
    if temperature <= 0:
        return F.one_hot(logits.argmax(-1), logits.size(-1)).float()
    logits = logits.float() / temperature
    if top_k and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p and top_p < 1.0:
        sp, si = torch.sort(probs, descending=True, dim=-1)
        drop = sp.cumsum(-1) - sp > top_p
        sp = sp.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
        probs = probs / probs.sum(-1, keepdim=True)
    return probs


def channel_probs(model, h, c, prev, temperature, top_k, top_p):
    """p(channel c | h, earlier channels) as PixelLM._next_pixel samples it. h: (n, d), prev: (n, c)."""
    logits = model.decoder.channel_logits(h.to(next(model.parameters()).dtype), c, prev)
    if c == 1:  # control pixels are always (0xFE, 0x00, id)
        is_ctrl = prev[:, 0] == codec.CTRL
        if is_ctrl.any():
            forced = torch.full_like(logits, float("-inf"))
            forced[:, 0] = 0.0
            logits = torch.where(is_ctrl[:, None], forced, logits)
    return _probs(logits, temperature, top_k, top_p)


def _draw(probs, gen):
    return torch.multinomial(probs, 1, generator=gen).squeeze(-1)


def sample_pixels(model, h, temperature, top_k, top_p, gen=None, prev=None):
    """Draw whole pixels from the model: h (n, d) -> (n, 3); `prev` fixes the first channels."""
    px = torch.zeros(h.shape[0], 3, dtype=torch.long, device=h.device)
    c0 = 0 if prev is None else prev.shape[1]
    if c0:
        px[:, :c0] = prev
    for c in range(c0, 3):
        px[:, c] = _draw(channel_probs(model, h, c, px[:, :c], temperature, top_k, top_p), gen)
    return px


def accept_channel(p, q, x, u):
    """Speculative rule for one token: keep x if u < p(x)/q(x). Returns (kept, residual)."""
    kept = bool(u * q[x] < p[x])
    res = (p - q).clamp(min=0.0)
    s = res.sum()
    res = res / s if s > 0 else p          # s == 0 only when p == q, where kept is always True
    return kept, res


# --------------------------------------------------------------------------- cache handling
def _plain_kv(model, caches):
    """True when the caches are only plain Attention k/v (so rejected positions can be cut)."""
    return (all(type(b.attn) is Attention for b in model.blocks)
            and all(set(c) <= {"k", "v"} for c in caches))


def _cut(caches, L):
    for c in caches:
        for key in ("k", "v"):
            if key in c:
                c[key] = c[key][:, :, :L]


# ------------------------------------------------------------------------------- generation
@torch.no_grad()
def spec_stream(model, heads, prompt_pixels, max_new_pixels=256, temperature=0.8,
                top_k=40, top_p=0.95, stop=(codec.EOT,), stats=None, generator=None):
    """Like PixelLM.stream (same output distribution), M = heads.n + 1 pixels per check.
    `stats`, if a dict, gets: steps (forward passes after the prompt), checks, drafted, kept."""
    model.eval()
    heads.eval()
    dev = next(model.parameters()).device
    gen = generator
    st = stats if stats is not None else {}
    for k in ("steps", "checks", "drafted", "kept"):
        st.setdefault(k, 0)
    n, maxp = heads.n, model.cfg.max_pixels
    ctx = torch.as_tensor(prompt_pixels, dtype=torch.long, device=dev)[None]
    ctx = ctx[:, -(maxp - 1):]
    caches = [dict() for _ in model.blocks]
    h = model.hidden(ctx, caches, 0)[:, -1]                    # (1, d): predicts pixel at pos
    pos = ctx.shape[1]
    stop = {tuple(s) for s in stop}
    made = 0
    pend = sample_pixels(model, h, temperature, top_k, top_p, gen)      # (1, 3), final

    def emit(px):
        nonlocal made
        t = tuple(int(v) for v in px)
        if t in stop:
            return None
        made += 1
        return px.to(torch.uint8).cpu().numpy()

    while True:
        out = emit(pend[0])
        if out is None:
            return
        yield out
        if made >= max_new_pixels:
            return
        if pos >= maxp:                                        # context full: as stream does
            ctx = torch.cat([ctx, pend[:, None]], dim=1)[:, -(maxp // 2):]
            caches = [dict() for _ in model.blocks]
            h = model.hidden(ctx, caches, 0)[:, -1]
            st["steps"] += 1
            pos = ctx.shape[1]
            pend = sample_pixels(model, h, temperature, top_k, top_p, gen)
            continue
        if n == 0 or pos + n + 1 > maxp:                       # no room for a check: one step
            ctx = torch.cat([ctx, pend[:, None]], dim=1)
            h = model.hidden(pend[:, None], caches, pos)[:, -1]
            st["steps"] += 1
            pos += 1
            pend = sample_pixels(model, h, temperature, top_k, top_p, gen)
            continue

        # draft n pixels from the heads (each channel's draft distribution q is kept)
        g = heads(h)[0]                                        # (n, d)
        drafts = torch.zeros(n, 3, dtype=torch.long, device=dev)
        qs = []
        for c in range(3):
            q = channel_probs(model, g, c, drafts[:, :c], temperature, top_k, top_p)
            drafts[:, c] = _draw(q, gen)
            qs.append(q)
        seq = torch.cat([pend, drafts], 0)[None]               # (1, n + 1, 3)
        plain = _plain_kv(model, caches)
        snap = None if plain else copy.deepcopy(caches)
        H = model.hidden(seq, caches, pos)[0]                  # (n + 1, d); H[j] predicts seq[j+1]
        st["steps"] += 1
        st["checks"] += 1
        st["drafted"] += n
        ps = []
        for c in range(3):
            ps.append(channel_probs(model, H[:n], c, drafts[:, :c], temperature, top_k, top_p))

        acc, fixed = n, None
        for j in range(n):
            for c in range(3):
                x = int(drafts[j, c])
                u = float(torch.rand((), generator=gen, device=dev))
                kept, res = accept_channel(ps[c][j], qs[c][j], x, u)
                if not kept:
                    first = torch.cat([drafts[j, :c], _draw(res[None], gen)])[None]
                    fixed = sample_pixels(model, H[j:j + 1], temperature, top_k, top_p, gen, prev=first)
                    break
            if fixed is not None:
                acc = j
                break
        st["kept"] += acc

        keep = 1 + acc                                         # pend + kept drafts are in the cache
        if acc < n:
            if plain:
                _cut(caches, pos + keep)
            else:
                caches[:] = snap
                model.hidden(seq[:, :keep], caches, pos)
                st["steps"] += 1
        ctx = torch.cat([ctx, seq[:, :keep]], dim=1)
        pos += keep
        h = H[acc:acc + 1]
        for j in range(acc):
            out = emit(drafts[j])
            if out is None:
                return
            yield out
            if made >= max_new_pixels:
                return
        pend = fixed if fixed is not None else sample_pixels(model, h, temperature, top_k, top_p, gen)


# --------------------------------------------------------------------------------- training
def draft_loss(model, heads, pixels):
    """Mean cross-entropy of every head on pixels (B, T, 3), the model frozen."""
    with torch.no_grad():
        h = model.hidden(pixels).float()                       # (B, T, d)
    g = heads(h)                                               # (B, T, n, d)
    tot, cnt = 0.0, 0
    for j in range(heads.n):
        k = j + 2
        if pixels.shape[1] <= k:
            break
        gj, tgt = g[:, :-k, j], pixels[:, k:].long()
        for c in range(3):
            lg = model.decoder.channel_logits(gj, c, tgt[..., :c])
            tot = tot + F.cross_entropy(lg.float().reshape(-1, 256), tgt[..., c].reshape(-1))
            cnt += 1
    return tot / max(cnt, 1)


def train_draft_heads(model, heads, batches, steps=200, lr=3e-3):
    """Fit the heads on an iterable of (B, T, 3) pixel batches; the model's weights are untouched."""
    was = [p.requires_grad for p in model.parameters()]
    model.requires_grad_(False)
    model.eval()
    heads.train()
    opt = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    it = iter(batches)
    try:
        for _ in range(steps):
            try:
                px = next(it)
            except StopIteration:
                it = iter(batches)
                px = next(it)
            loss = draft_loss(model, heads, px)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss))
    finally:
        for p, r in zip(model.parameters(), was):
            p.requires_grad_(r)
    return losses


@torch.no_grad()
def self_distill_pixels(model, prompts, n_new=64, temperature=0.0):
    """The model's own continuations of each prompt (Neutrino-2 trains its head this way)."""
    out = []
    for pr in prompts:
        new = list(model.stream(pr, max_new_pixels=n_new, temperature=temperature, stop=()))
        px = torch.as_tensor(list(pr) + [list(p) for p in new], dtype=torch.long)
        out.append(px)
    T = min(len(p) for p in out)
    return torch.stack([p[:T] for p in out])
