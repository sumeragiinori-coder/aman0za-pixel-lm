"""Parts for turning a large public model (Qwen3.5) into a Pixel model, written
so they work on any torch model and can be tested now (the base model itself is
used after the comparison runs).

  RotaryInsert          案45  mix the original output and a new part as
                              cos(t) * old + sin(t) * new, t starts at 0
  ternarize_weights     案44  -1 / 0 / +1 weights (one scale per row) for inference
  quantize_mixed        案49  per layer 16 states (4 bit) or 3 states (ternary),
                              chosen by how much the loss reacts to that layer
  init_pixel_embedding  案50  the Pixel input table (3 x 256 byte vectors) started
                              from the superposition of the token vectors that
                              contain each byte value
  char_aligned_distill  案51  the original (token) model as teacher: compare hidden
                              states at the END of every character (no-cloning:
                              we cannot copy the state, we make it similar)
  StateEntropyGate      案53  read a linear-attention memory matrix like a density
                              matrix: the entropy of its symmetric part (how
                              "undecided" the memory is) sets a gate in [0, 1]
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ 案45
class RotaryInsert(nn.Module):
    def __init__(self, old: nn.Module, new: nn.Module):
        super().__init__()
        self.old, self.new = old, new
        self.theta = nn.Parameter(torch.zeros(()))

    def forward(self, *a, **k):
        return torch.cos(self.theta) * self.old(*a, **k) + torch.sin(self.theta) * self.new(*a, **k)


# ------------------------------------------------------------------ 案44
@torch.no_grad()
def ternary_(w: torch.Tensor):
    scale = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-8)
    return (w / scale).round().clamp(-1, 1) * scale


@torch.no_grad()
def ternarize_weights(model: nn.Module, skip=("embed", "head", "decoder")):
    """replace the weights of every nn.Linear (except names containing `skip`) by
    their ternary version; returns (n_layers, estimated MB at 1.58 bit/weight)."""
    n, bits = 0, 0.0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not any(s in name for s in skip):
            mod.weight.copy_(ternary_(mod.weight))
            n += 1
            bits += mod.weight.numel() * math.log2(3) + mod.weight.shape[0] * 16
    return n, bits / 8 / 2**20


# ------------------------------------------------------------------ 案49
@torch.no_grad()
def quantize_levels_(w: torch.Tensor, levels: int):
    """symmetric uniform quantization of each row to `levels` values (3 = ternary)."""
    if levels == 3:
        return ternary_(w)
    q = (levels - 1) / 2
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / q
    return (w / scale).round().clamp(-q, q) * scale


def quantize_mixed(model: nn.Module, loss_fn, batch, share_hi=0.3, hi=16, lo=3,
                   skip=("embed", "head", "decoder")):
    """measure each Linear's sensitivity |grad * weight| on one batch, give the
    most sensitive `share_hi` of layers `hi` states and the rest `lo` states."""
    model.zero_grad()
    loss_fn(model, batch).backward()
    sens = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not any(s in name for s in skip) and mod.weight.grad is not None:
            sens.append((float((mod.weight.grad * mod.weight).abs().mean()), name, mod))
    sens.sort(reverse=True)
    k = max(1, int(round(share_hi * len(sens))))
    plan = {}
    with torch.no_grad():
        for i, (s, name, mod) in enumerate(sens):
            L = hi if i < k else lo
            mod.weight.copy_(quantize_levels_(mod.weight, L))
            plan[name] = L
    model.zero_grad()
    return plan


# ------------------------------------------------------------------ 案50
@torch.no_grad()
def init_pixel_embedding(embed: nn.Embedding, token_vecs: torch.Tensor, token_bytes, token_freq=None):
    """embed: nn.Embedding(3*256, d) of PixelLM (row = channel*256 + byte value).
    token_vecs: (V, d) token input vectors of the teacher (already projected to d).
    Every byte value b seen in channel c (= byte position mod 3 after character-
    aligned packing is approximated by position mod 3) starts as the frequency-
    weighted mean of the vectors of the tokens containing it, divided by 3 so that
    the sum of the three channels has the scale of one token vector."""
    V, d = token_vecs.shape
    w = torch.ones(V) if token_freq is None else token_freq.float()
    acc = torch.zeros(3 * 256, d)
    cnt = torch.zeros(3 * 256)
    for v, bs in enumerate(token_bytes):
        for i, b in enumerate(bs):
            row = (i % 3) * 256 + b
            acc[row] += w[v] * token_vecs[v]
            cnt[row] += w[v]
    seen = cnt > 0
    embed.weight[seen] = (acc[seen] / cnt[seen, None]) / 3
    return int(seen.sum())


# ------------------------------------------------------------------ 案51
def char_aligned_distill(h_pixel, h_token, char_end_token, proj: nn.Module):
    """h_pixel: (B, Tc, d_p) one state per character (pixel); h_token: (B, Tt, d_t);
    char_end_token: (B, Tc) index of the token that ends each character (-1 = the
    character ends inside a token, skip). Returns the mean squared distance between
    proj(h_pixel) and the teacher state at the same text position, and the cosine
    similarity ('fidelity') for reporting."""
    ok = char_end_token >= 0
    idx = char_end_token.clamp(min=0)
    tgt = torch.gather(h_token, 1, idx[..., None].expand(-1, -1, h_token.shape[-1]))
    pred = proj(h_pixel)
    mse = ((pred - tgt.detach()) ** 2).mean(-1)
    fid = F.cosine_similarity(pred, tgt.detach(), dim=-1)
    m = ok.float()
    return (mse * m).sum() / m.sum().clamp(min=1), (fid * m).sum() / m.sum().clamp(min=1)


# ------------------------------------------------------------------ 案53
class StateEntropyGate(nn.Module):
    """S: (..., dk, dv) memory matrix of a linear-attention layer (Gated DeltaNet
    keeps one per head). Its symmetric part is projected to r x r, normalised to
    trace 1 after making it positive (rho = A A^T / tr), and the von Neumann
    entropy S(rho) / log2(r) in [0, 1] says how mixed ('undecided') the memory is.
    gate = sigmoid(a * entropy + b); a, b start at 0 (gate 0.5 for everything)."""

    def __init__(self, dk, r=16):
        super().__init__()
        self.r = r
        self.P = nn.Parameter(torch.randn(dk, r) / math.sqrt(dk))
        self.a = nn.Parameter(torch.zeros(()))
        self.b = nn.Parameter(torch.zeros(()))

    def entropy(self, S):
        A = self.P.T @ S                                              # (..., r, dv)
        rho = A @ A.transpose(-1, -2)
        rho = rho / rho.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None].clamp(min=1e-9)
        ev = torch.linalg.eigvalsh(rho).clamp(min=1e-12)
        return -(ev * torch.log2(ev)).sum(-1) / math.log2(self.r)

    def forward(self, S):
        return torch.sigmoid(self.a * self.entropy(S) + self.b)


def _selftest():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pixellm.model import PRESETS, PixelLM, PixelLMConfig
    torch.manual_seed(0)
    # 45
    old, new = nn.Linear(8, 8), nn.Linear(8, 8)
    ri = RotaryInsert(old, new)
    x = torch.randn(3, 8)
    assert torch.allclose(ri(x), old(x)), "theta=0 must give the original"
    # 44 / 49 on a tiny PixelLM
    cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192})
    m = PixelLM(cfg)
    px = torch.randint(0, 256, (2, 30, 3))
    base = m(px).item()
    n, mb = ternarize_weights(PixelLM(cfg))
    m2 = PixelLM(cfg)
    m2.load_state_dict(m.state_dict())
    plan = quantize_mixed(m2, lambda mod, b: mod(b), px, share_hi=0.3)
    vals = sorted(set(plan.values()))
    lv = {k: len(torch.unique(dict(m2.named_modules())[k].weight[0])) for k in list(plan)[:3]}
    print(f"案44 ternarized {n} layers ({mb:.2f} MB at 1.58 bit); 案49 levels used {vals}, "
          f"distinct values in first rows {lv}; loss {base:.3f} -> {m2(px).item():.3f}")
    # 50
    emb = nn.Embedding(768, 96)
    tv = torch.randn(3, 96)
    k = init_pixel_embedding(emb, tv, ["あ".encode(), "あい".encode(), b"ab"])
    a = "あ".encode()
    assert torch.allclose(emb.weight[a[0]], (tv[0] + 2 * tv[1]) / 3 / 3, atol=1e-6)
    print(f"案50 rows initialised from tokens: {k}")
    # 51
    proj = nn.Linear(96, 64)
    hp, ht = torch.randn(2, 5, 96), torch.randn(2, 7, 64)
    ce = torch.tensor([[0, 1, -1, 3, 6], [1, 2, 3, -1, 5]])
    mse, fid = char_aligned_distill(hp, ht, ce, proj)
    mse.backward()
    print(f"案51 distill mse {mse.item():.3f}, fidelity {fid.item():.3f}, grad ok {proj.weight.grad is not None}")
    # 53
    g = StateEntropyGate(32)
    pure = torch.randn(32, 1) @ torch.randn(1, 32)                 # rank 1 memory
    mixed = torch.randn(32, 32)
    print(f"案53 entropy of rank-1 memory {g.entropy(pure).item():.3f}, of full memory {g.entropy(mixed).item():.3f}")


if __name__ == "__main__":
    _selftest()
