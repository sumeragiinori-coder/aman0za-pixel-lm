"""More ideas from the ledger (案1, 2, 7, 8, 9, 11, 12, 15, 19, 21, 23, 26, 28, 31,
33, 34, 37, 39, 41, 46, 47, 48, 54, 56). Same rules as blend_ffn.py: every part
is causal (no pixel sees a later pixel), token-by-token decoding gives the same
numbers as the full pass, and most parts start as the plain model (zero gates).

Hooked into blend_ffn.swap_ffn through `more_base`, `more_blend` and `more_wraps`.
"""
from __future__ import annotations

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixellm.model import apply_rope


def _st_sign(x):
    s = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return x + (s - x).detach()                      # straight-through


def _hash_signs(idx, m, salt):
    """deterministic +-1 vectors for integer positions idx (any shape) -> (..., m)."""
    k = torch.arange(m, device=idx.device)
    h = (idx[..., None] * 2654435761 + k * 40503 + salt * 97) % 2147483647
    h = (h * 1103515245 + 12345) % 2147483647
    return torch.where((h >> 7) & 1 == 1, 1.0, -1.0)


# =========================================================================== attention
class MoreAttention(nn.Module):
    """案1 (diff): interfering attention - two attention maps, the second one is
    SUBTRACTED with a learned weight lambda (starts at 0), so attention weights can
    cancel like amplitudes.  w = softmax(s1) - lambda * softmax(s2)
    案12 (born): attention weights from SQUARED scores (Born-rule-like sampling):
    w = (1-beta) softmax(s) + beta * s^2 / sum s^2, beta starts at 0.
    Written out by hand (no SDPA) so both work with the KV cache; the causal mask
    is aligned to the end, so prefill after a cache is also correct."""

    def __init__(self, base, mode):
        super().__init__()
        self.mode, self.h, self.hd = mode, base.h, base.hd
        self.qkv, self.o = base.qkv, base.o
        d = self.h * self.hd
        if mode == "diff":
            self.qk2 = nn.Linear(d, 2 * d, bias=False)
            nn.init.normal_(self.qk2.weight, std=0.02)
            self.lam = nn.Parameter(torch.zeros(self.h))
        else:
            self.beta = nn.Parameter(torch.zeros(self.h))

    def _scores(self, q, k):
        s = q @ k.transpose(-1, -2) / math.sqrt(self.hd)
        Tq, Tk = q.shape[-2], k.shape[-2]
        mask = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).tril(Tk - Tq)
        return s, mask

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.mode == "diff":
            q2, k2 = self.qk2(x).view(B, T, 2, self.h, self.hd).permute(2, 0, 3, 1, 4)
            q2, k2 = apply_rope(q2, cos, sin), apply_rope(k2, cos, sin)
        if cache is not None:
            if cache.get("k") is not None:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
                if self.mode == "diff":
                    k2 = torch.cat([cache["k2"], k2], 2)
            cache["k"], cache["v"] = k, v
            if self.mode == "diff":
                cache["k2"] = k2
        s, mask = self._scores(q.float(), k.float())
        w = F.softmax(s.masked_fill(~mask, float("-inf")), -1)
        if self.mode == "diff":
            s2, _ = self._scores(q2.float(), k2.float())
            w2 = F.softmax(s2.masked_fill(~mask, float("-inf")), -1)
            w = w - self.lam.view(1, -1, 1, 1) * w2
        else:
            b = self.beta.clamp(0, 1).view(1, -1, 1, 1)
            sq = (s * s) * mask
            w = (1 - b) * w + b * sq / sq.sum(-1, keepdim=True).clamp(min=1e-9)
        y = (w.to(v.dtype) @ v).transpose(1, 2).reshape(B, T, C)
        return self.o(y)

    def attn_report(self):
        if self.mode == "diff":
            return {"lambda": [round(v, 3) for v in self.lam.tolist()]}
        return {"beta": [round(v, 3) for v in self.beta.clamp(0, 1).tolist()]}


# =========================================================================== FFN bases
def _factor4(n):
    """split n into 4 factors as equal as possible (256 -> 4,4,4,4)."""
    primes, m, p = [], n, 2
    while m > 1:
        while m % p == 0:
            primes.append(p); m //= p
        p += 1
    bins = [1, 1, 1, 1]
    for q in sorted(primes, reverse=True):
        bins[bins.index(min(bins))] *= q
    return sorted(bins, reverse=True)


class TTLinear(nn.Module):
    """a d x d weight stored as a tensor train (matrix product operator) with 4 cores."""

    def __init__(self, d, rank=8):
        super().__init__()
        self.n = n = _factor4(d)
        r = [1, rank, rank, rank, 1]
        self.cores = nn.ParameterList([
            nn.Parameter(torch.randn(r[k], n[k], n[k], r[k + 1]) / math.sqrt(n[k] * math.sqrt(r[k] * r[k + 1])))
            for k in range(4)])

    def forward(self, x):
        n = self.n
        t = x.reshape(-1, *n)
        c1, c2, c3, c4 = [c for c in self.cores]
        y = torch.einsum("Bijkl,xiaP,PjbQ,QkcR,Rldy->Babcd", t, c1, c2, c3, c4)
        return y.reshape(x.shape)


class TTFFN(nn.Module):
    """案2: the FFN as a tensor network (two matrix product operators)."""

    def __init__(self, d, rank=8):
        super().__init__()
        self.a, self.b = TTLinear(d, rank), TTLinear(d, rank)
        self.out_scale = nn.Parameter(torch.full((d,), 0.1))

    def forward(self, x):
        xf = x.float()
        return (self.b(F.silu(self.a(xf))) * self.out_scale).to(x.dtype)


class RevFFN(nn.Module):
    """案7: a reversible ("can be undone", like a quantum gate) FFN: additive
    coupling y1 = x1 + F(x2), y2 = x2 + G(y1). The map x -> y is exactly
    invertible; the block returns y - x as its residual update."""

    def __init__(self, d, hidden_mult=2):
        super().__init__()
        h = d // 2
        self.h = h
        self.f = nn.Sequential(nn.Linear(d - h, hidden_mult * h, bias=False), nn.SiLU(), nn.Linear(hidden_mult * h, h, bias=False))
        self.g = nn.Sequential(nn.Linear(h, hidden_mult * (d - h), bias=False), nn.SiLU(), nn.Linear(hidden_mult * (d - h), d - h, bias=False))

    def forward(self, x):
        x1, x2 = x[..., :self.h], x[..., self.h:]
        y1 = x1 + self.f(x2)
        y2 = x2 + self.g(y1)
        return torch.cat([y1, y2], -1) - x

    def inverse(self, y):
        y1, y2 = y[..., :self.h], y[..., self.h:]
        x2 = y2 - self.g(y1)
        return torch.cat([y1 - self.f(x2), x2], -1)


def more_base(base, d):
    if base == "tt":
        return TTFFN(d)
    if base == "rev":
        return RevFFN(d)
    if base == "qffn":
        from experiments.arch_mixers import QFFN
        return QFFN(d)
    return None


# =========================================================================== blend options
def more_blend(ffn, opts):
    """案8 amp / 案26 anneal on a StateBlendFFN (needs bin / tri / quad)."""
    if "anneal" in opts:
        # 案26 quantum annealing: start fully undecided (soft), decide more and more:
        # the decided share r grows 0 -> 1 over ANNEAL training steps (not learned)
        ffn.half = True
        ffn.decided_logit = nn.Parameter(torch.full_like(ffn.opacity, -6.0), requires_grad=False)
        ffn.register_buffer("anneal_step", torch.zeros(()), persistent=True)
        ffn.ANNEAL = 2400

        def pre(mod, args):
            if mod.training:
                mod.anneal_step += 1
            r = (mod.anneal_step / mod.ANNEAL).clamp(1e-3, 1 - 1e-3)
            mod.decided_logit.data.fill_(float(torch.log(r / (1 - r))))
        ffn.register_forward_pre_hook(pre)
    if "amp" in opts:
        # 案8: the states are carried as signed AMPLITUDES (L2-normalised), not as
        # probabilities: a state can enter with a minus sign, so states can cancel
        def apply_opacity(self, p, a, out):
            logits = torch.einsum("...k,kds->...ds", p, self.state_logits)
            s = logits / logits.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            with torch.no_grad():
                self.state_usage.mul_(0.99).add_(0.01 * (s * s).mean(dim=tuple(range(s.dim() - 1))))
            upd = s[..., 1] * (out - a)
            if self.states >= 3:
                upd = upd + s[..., 2] * (0.0 - a)
            return upd
        ffn.apply_opacity = types.MethodType(apply_opacity, ffn)
    return ffn


# =========================================================================== wrappers
class _Wrap(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.blk = blk


class MidObsBlock(_Wrap):
    """案9: observe in the MIDDLE of the stack only: a learned share of channels is
    pulled toward +-scale (decided) with a learned strength (gate starts at 0)."""

    def __init__(self, blk, d):
        super().__init__(blk)
        self.sel = nn.Parameter(torch.zeros(d))
        self.g = nn.Parameter(torch.zeros(d))
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        m = torch.sigmoid(self.sel)
        x = x + (self.g * m * (_st_sign(xf) * self.scale.abs() - xf)).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def midobs_report(self):
        return {"gate": round(self.g.abs().mean().item(), 4)}


class BeamSplitBlock(_Wrap):
    """案11: a beam splitter. Each channel is split into two paths by angle theta
    (starts at 45 deg); path A goes through a small transform, path B gets a phase
    (channel pairs turned by phi); the paths are recombined by the inverse splitter,
    so they interfere. With the transform at 0 and phi = 0 it is the identity."""

    def __init__(self, blk, d):
        super().__init__(blk)
        self.theta = nn.Parameter(torch.full((d,), math.pi / 4))
        self.fa = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.fa.weight)
        self.phi = nn.Parameter(torch.zeros(d // 2))

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        c, s_ = self.theta.cos(), self.theta.sin()
        a, b = c * xf, s_ * xf
        a = a + torch.tanh(self.fa(a))
        pc, ps = self.phi.cos(), self.phi.sin()
        b1, b2 = b[..., 0::2], b[..., 1::2]
        b = torch.stack((b1 * pc - b2 * ps, b1 * ps + b2 * pc), -1).flatten(-2)
        x = (c * a + s_ * b).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def bsplit_report(self):
        return {"theta_deg": round(math.degrees(self.theta.mean().item()), 2),
                "phi_abs_deg": round(math.degrees(self.phi.abs().mean().item()), 2),
                "path_a_gain": round(self.fa.weight.abs().mean().item(), 5)}


class QECBlock(_Wrap):
    """案28: a repetition code. m measured bits are stored three times; during
    training each copy is flipped with probability p (noise); the bit is read
    back by majority vote, which corrects any single flip. The corrected bits are
    fed in through a gate that starts at 0. No noise at evaluation."""

    def __init__(self, blk, d, p=0.1):
        super().__init__(blk)
        self.m, self.p = max(2, d // 16), p
        self.P = nn.Linear(d, self.m, bias=False)
        self.W = nn.Linear(self.m, d, bias=False)
        nn.init.zeros_(self.W.weight)
        self.register_buffer("err", torch.zeros(2), persistent=False)   # single copy, decoded

    def forward(self, x, cos, sin, cache=None):
        bits = _st_sign(self.P(x.float()))
        copies = bits.unsqueeze(-1).expand(*bits.shape, 3)
        if self.training:
            flip = torch.where(torch.rand_like(copies) < self.p, -1.0, 1.0)
            noisy = copies * flip
        else:
            noisy = copies
        dec = _st_sign(noisy.sum(-1))
        with torch.no_grad():
            self.err.mul_(0.99).add_(0.01 * torch.stack([(noisy[..., 0] != bits).float().mean(),
                                                          (dec != bits).float().mean()]))
        x = x + self.W(dec).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def qec_report(self):
        return {"bit_error_one_copy": round(self.err[0].item(), 4),
                "bit_error_after_majority": round(self.err[1].item(), 4),
                "gate": round(self.W.weight.abs().mean().item(), 5)}


class ShadowSnapBlock(_Wrap):
    """案41: classical shadows. The state is 'photographed' along K fixed random
    directions (only the sign is kept: a one-bit snapshot), and an estimate of
    the state is rebuilt from the snapshots (sum of sign * direction). The
    estimate enters through a gate that starts at 0."""

    def __init__(self, blk, d, layer, K=64):
        super().__init__(blk)
        g = torch.Generator().manual_seed(4100 + layer)
        U = torch.randn(K, d, generator=g)
        self.register_buffer("U", U / U.norm(dim=-1, keepdim=True))
        self.W = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.W.weight)

    def forward(self, x, cos, sin, cache=None):
        snap = _st_sign(x.float() @ self.U.T)                   # (..., K) one-bit photos
        est = snap @ self.U * (self.U.shape[1] / self.U.shape[0])
        x = x + self.W(est).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def cshadow_report(self):
        return {"gate": round(self.W.weight.abs().mean().item(), 5)}


class KickBlock(_Wrap):
    """案46: phase kickback. The channel pairs of the first half are turned by an
    angle computed from the SECOND half; the second half (the 'target') is left
    exactly as it is. Speeds start at 0."""

    def __init__(self, blk, d):
        super().__init__(blk)
        self.h = h = (d // 2) // 2 * 2
        self.speed = nn.Linear(d - h, h // 2, bias=False)
        nn.init.zeros_(self.speed.weight)

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        a, t = xf[..., :self.h], xf[..., self.h:]
        ang = math.pi * torch.tanh(self.speed(t))
        c, s_ = ang.cos(), ang.sin()
        a1, a2 = a[..., 0::2], a[..., 1::2]
        a = torch.stack((a1 * c - a2 * s_, a1 * s_ + a2 * c), -1).flatten(-2)
        x = torch.cat([a, t], -1).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def kick_report(self):
        return {"speed": round(self.speed.weight.abs().mean().item(), 5)}


class _PrevMixin:
    """keeps the last few inputs of a block in the cache for token-by-token decoding."""

    def with_history(self, x, cache, key, n):
        if cache is None:
            pad = torch.zeros(x.shape[0], n, *x.shape[2:], dtype=x.dtype, device=x.device)
            return torch.cat([pad, x], 1)
        prev = cache.get(key)
        if prev is None:
            prev = torch.zeros(x.shape[0], n, *x.shape[2:], dtype=x.dtype, device=x.device)
        full = torch.cat([prev, x], 1)
        cache[key] = full[:, -n:].detach()
        return full


class SwapBlock(_Wrap, _PrevMixin):
    """案34: entanglement swapping (classical shadow of it). Pixel t receives
    information about pixel t-2 ONLY through what is measured at pixel t-1 in
    between (the sign pattern of t-1 gates the t-2 content). Gate starts at 0."""

    def __init__(self, blk, d):
        super().__init__(blk)
        m = max(2, d // 8)
        self.Pm = nn.Linear(d, m, bias=False)
        self.Q = nn.Linear(d, m, bias=False)
        self.W = nn.Linear(m, d, bias=False)
        nn.init.zeros_(self.W.weight)

    def forward(self, x, cos, sin, cache=None):
        T = x.shape[1]
        full = self.with_history(x.float(), cache, "swap_prev", 2)
        mid = _st_sign(self.Pm(full[:, 1:1 + T]))       # pixel t-1, measured
        far = self.Q(full[:, 0:T])                       # pixel t-2
        x = x + self.W(mid * far).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def swap_report(self):
        return {"gate": round(self.W.weight.abs().mean().item(), 5)}


class EPRBlock(_Wrap):
    """案15: borrow only the CORRELATION of entanglement. Pixels 2j and 2j+1 form a
    pair and share the same random +-1 key (like the perfectly correlated results
    of an entangled pair); each pixel multiplies a projection of itself by the
    key. Nothing is sent between the pixels; the pair is correlated by the key.
    The position counter lives in the cache. Gate starts at 0."""

    def __init__(self, blk, d, layer):
        super().__init__(blk)
        self.m, self.salt = max(2, d // 8), layer
        g = torch.Generator().manual_seed(1500 + layer)
        self.register_buffer("keys", torch.where(torch.rand(4096, self.m, generator=g) < 0.5, -1.0, 1.0))
        self.P = nn.Linear(d, self.m, bias=False)
        self.W = nn.Linear(self.m, d, bias=False)
        nn.init.zeros_(self.W.weight)

    def forward(self, x, cos, sin, cache=None):
        T = x.shape[1]
        p0 = 0 if cache is None else cache.get("epr_pos", 0)
        if cache is not None:
            cache["epr_pos"] = p0 + T
        pos = torch.arange(p0, p0 + T, device=x.device)
        key = self.keys[(pos // 2) % self.keys.shape[0]]            # (T, m), same within a pair
        x = x + self.W(key * self.P(x.float())).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def epr_report(self):
        return {"gate": round(self.W.weight.abs().mean().item(), 5)}


class QWalkBlock(_Wrap, _PrevMixin):
    """案19: a quantum walk along the text. Each pixel holds m walkers with a
    two-component coin (L, R). Every step: turn the coin by a learned angle, then
    the R component hops to the NEXT pixel (only forward: the text is written
    left to right), L stays. After S steps the occupation |L|^2 + |R|^2 and the
    interference term L*R are read through a gate that starts at 0."""

    def __init__(self, blk, d, steps=3):
        super().__init__(blk)
        self.m, self.S = max(2, d // 16), steps
        self.P = nn.Linear(d, 2 * self.m, bias=False)
        self.theta = nn.Parameter(torch.full((steps, self.m), math.pi / 4))
        self.W = nn.Linear(2 * self.m, d, bias=False)
        nn.init.zeros_(self.W.weight)

    def forward(self, x, cos, sin, cache=None):
        T = x.shape[1]
        full = self.with_history(x.float(), cache, "walk_prev", self.S)
        L, R = self.P(full).chunk(2, -1)
        for s in range(self.S):
            c, s_ = self.theta[s].cos(), self.theta[s].sin()
            L, R = c * L - s_ * R, s_ * L + c * R
            R = torch.cat([torch.zeros_like(R[:, :1]), R[:, :-1]], 1)     # hop forward
        feat = torch.cat([L * L + R * R, L * R], -1)[:, -T:]
        x = x + self.W(feat).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def walk_report(self):
        return {"coin_deg": [round(math.degrees(v), 1) for v in self.theta.mean(1).tolist()],
                "gate": round(self.W.weight.abs().mean().item(), 5)}


class WrapKeyBlock(_Wrap):
    """案39: pass the key to a later layer and open the wrap (teleportation-like).
    The layer that wraps (案38, WrapBlock) stores its key; the LAST layer multiplies
    the measured channels by the same key again (key * key = 1), with a learned
    strength that starts at 0."""

    def __init__(self, blk, d, holder):
        super().__init__(blk)
        self._h = holder
        self.u = nn.Parameter(torch.zeros(d))

    def forward(self, x, cos, sin, cache=None):
        keys = self._h.get("keys")
        if keys:
            k, m = keys[-1]
            xf = x.float()
            x = x + (self.u * m * (xf * k - xf)).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def wrapkey_report(self):
        return {"unwrap_strength": round(self.u.abs().mean().item(), 4)}


class CkptFFN(nn.Module):
    """案48: do not keep the intermediate values of the FFN; recompute them in the
    backward pass (gradient checkpointing). Same numbers, less memory."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self.inner, x, use_reentrant=False)
        return self.inner(x)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["inner"], name)


class BornResHead(nn.Module):
    """案54: the Born rule as a CORRECTION: logits = W z + g * log(a(z)^2 + eps),
    with its own signed amplitudes a(z); g starts at 0."""

    def __init__(self, lin, d):
        super().__init__()
        self.lin = lin
        self.amp = nn.Linear(d, 256, bias=False)
        nn.init.normal_(self.amp.weight, std=0.02)
        self.g = nn.Parameter(torch.zeros(()))

    def forward(self, z):
        a = self.amp(z).float()
        return (self.lin(z).float() + self.g * torch.log(a * a + 1e-6)).to(z.dtype)


class ThickQFold(nn.Module):
    """案37: mountain or valley fold as a qubit. Like 'thick' (案36), but the
    direction of every fold (+1 mountain / -1 valley) is decided by the pixel
    itself (straight-through sign of a learned projection)."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        d = base.d
        self.dir = nn.Linear(d, base.n, bias=True)
        nn.init.zeros_(self.dir.weight)
        nn.init.constant_(self.dir.bias, 0.1)
        self.register_buffer("mountain", torch.zeros(base.n), persistent=False)

    def forward(self, x):
        b = self.base
        xf = x.float()
        sgn = _st_sign(self.dir(xf))                                 # (..., n)
        with torch.no_grad():
            self.mountain.mul_(0.99).add_(0.01 * (sgn > 0).float().reshape(-1, b.n).mean(0))
        sh = xf.unsqueeze(-2)
        for k in range(b.n):
            W = sh.shape[-1] // 2
            l, r = sh[..., :W], sh[..., W:].flip(-1)
            r = torch.tanh(b.bend[k] * r) * b.sign[k].abs() * sgn[..., k, None, None]
            sh = torch.cat([l, r], dim=-2)
        sh = F.silu(torch.einsum("st,...tw->...sw", b.through, sh))
        return x + (b.g * b.out(sh.flatten(-2))).to(x.dtype)

    def report(self):
        rep = self.base.report()
        rep["mode"] = "thickq"
        rep["mountain_share_by_fold"] = [round(v, 3) for v in self.mountain.tolist()]
        return rep


class TwistDiffBlock(_Wrap):
    """案47: compare phases. After the last layer, the twist angle of this pixel is
    compared with that of the previous pixel; cos/sin of the DIFFERENCE (which
    one turned further, i.e. order / distance information) enter through a gate
    that starts at 0. The previous angle lives in the cache."""

    def __init__(self, blk, twist, width, d):
        super().__init__(blk)
        self._t = [twist]
        self.W = nn.Linear(2 * width, d, bias=False)
        nn.init.zeros_(self.W.weight)

    def forward(self, x, cos, sin, cache=None):
        y = self.blk(x, cos, sin, cache)
        phi = self._t[0].phi.float()
        if cache is None:
            prev = torch.cat([torch.zeros_like(phi[:, :1]), phi[:, :-1]], 1)
        else:
            p0 = cache.get("tw_prev")
            p0 = torch.zeros_like(phi[:, :1]) if p0 is None else p0
            prev = torch.cat([p0, phi[:, :-1]], 1)
            cache["tw_prev"] = phi[:, -1:].detach()
        dphi = phi - prev
        return y + self.W(torch.cat([dphi.cos(), dphi.sin()], -1)).to(y.dtype)

    def twdiff_report(self):
        return {"gate": round(self.W.weight.abs().mean().item(), 5)}


def make_twist_pe(model):
    """案31: like phase estimation, the rotation speed doubles from layer to layer
    (layer i turns up to pi * 2**(i-(n-1)): the top layer is the fastest, the bottom
    one reads the finest digit). Angle and depth are both read."""
    from experiments.blend_ffn import add_twist
    add_twist(model, True, True)
    f = model.twist
    n = len(f.speed)
    scales = [2.0 ** (i - (n - 1)) for i in range(n)]
    orig = f.twist

    def twist(i, x):
        xf = x.float()
        ang = f.OMEGA_MAX * scales[i] * torch.tanh(f.speed[i](xf))
        f.phi = ang if i == 0 else f.phi + ang
        c, s_ = ang.cos(), ang.sin()
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        return torch.stack((x1 * c - x2 * s_, x1 * s_ + x2 * c), -1).flatten(-2).to(x.dtype)
    f.twist = twist
    f.pe_scales = scales
    return model


def horizon(field, d):
    """案21: event horizon. What a gravity point has pulled in is scrambled (a
    fixed random rotation and a squashing nonlinearity) before anything can come
    out: the pixels after the well receive information that cannot simply be
    read back."""
    g = torch.Generator().manual_seed(2121)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    field.register_buffer("scramble", Q)
    orig = field.make_wells

    def make_wells(idx):
        orig(idx)
        if field.state.get("W") is not None:
            field.state["W"] = torch.tanh(field.state["W"] @ field.scramble)
    field.make_wells = make_wells


def wormhole(model, d):
    """案23: wormhole. The information a gravity point pulled in comes out FAR away:
    one well period later, through an extra field one layer above the gravity
    point, pushed outward like a repulsion point. No drain at the exit."""
    from experiments.blend_ffn import GravityBlock, GravityField
    grav = model.gravity[0]
    n = len(model.blocks)
    worm = GravityField(d, n, layer=min(n - 1, grav.layer + 1), v_range=grav.Kv, repel=True)

    def begin():
        worm.state = {"off": grav.state.get("off", 0), "hist": {}, "W": None}

    def make_wells(idx):
        Wg = grav.state.get("W")
        if Wg is None:
            return
        shifted = torch.cat([torch.zeros_like(Wg[:, :1]), Wg[:, :-1]], 1)  # well k exits at well k+1
        worm.state["W"], worm.state["nW"] = shifted, grav.state["nW"]

    worm.begin, worm.make_wells = begin, make_wells
    worm.drain_of = lambda x, T, Lh: torch.zeros_like(x, dtype=torch.float32)
    model.gravity.append(worm)
    for b in model.blocks:
        blk = b
        while not isinstance(blk, GravityBlock):
            blk = blk.blk
        blk._f.append(worm)
    return model


class TwinAux(nn.Module):
    """案33: a twin that reads from the future. A frozen random recurrent network
    reads the text BACKWARD and summarises everything after each pixel; the
    forward model learns (training loss only, weight 0.1) to predict that summary
    from its own state. The future is never an input."""

    def __init__(self, d, k=64):
        super().__init__()
        self.back = nn.GRU(d, k, batch_first=True)
        for p in self.back.parameters():
            p.requires_grad_(False)
        self.pred = nn.Linear(d, k, bias=False)
        self.register_buffer("last", torch.zeros(()), persistent=False)


def add_twin(model):
    d = model.cfg.d_model
    tw = TwinAux(d)
    model.twin = tw
    base_forward = model.forward
    off = torch.arange(3) * 256

    def forward(self, pixels, loss_mask=None):
        loss = base_forward(pixels, loss_mask)
        if self.training:
            with torch.no_grad():
                emb = self.embed(pixels.long() + off.to(pixels.device)).sum(2).float()   # (B, T, d)
                fut, _ = tw.back(emb.flip(1))
                fut = fut.flip(1)                    # fut[:, t] summarises pixels t..T-1
                target = fut[:, 2:]                  # for input position t: pixels t+2.. (past the target pixel)
            h = self.norm_out_cache[:, :target.shape[1]]
            aux = F.mse_loss(tw.pred(h.float()), target)
            tw.last.fill_(aux.detach())
            loss = loss + 0.1 * aux
        return loss

    orig_hidden = model.hidden

    def hidden(self, pixels, caches=None, start=0):
        h = orig_hidden(pixels, caches, start)
        self.norm_out_cache = h
        return h

    model.hidden = types.MethodType(hidden, model)
    model.forward = types.MethodType(forward, model)
    return model


class TunnelBlock(_Wrap, _PrevMixin):
    """案74 (idea by 皇杞 禱璃): tunnelling. Information passes THROUGH a barrier it could
    not cross classically, with the WKB probability T = exp(-2 k sqrt(max(0, V - E))):
      horizontal - pixel t receives information from pixel t-2, passing through the
                   pixel in between: the barrier height V comes from pixel t-1, the
                   energy E from the carried pixel t-2 (a high pixel in the middle
                   lets little through, a low one lets much through)
      vertical   - the input of this layer climbs over the layer below it: the input of
                   layer i-2 arrives at layer i, through the barrier of layer i-1
                   (a learned height per layer; energy from the carried state)
    Both start closed (gates at 0). The amplitude sqrt(T) multiplies what is sent."""

    def __init__(self, blk, d, layer, holder):
        super().__init__(blk)
        self.layer, self._h = layer, holder
        m = max(2, d // 8)
        self.Vp = nn.Linear(d, 1)                  # barrier of the middle pixel
        self.Ep = nn.Linear(d, 1)                  # energy of the carried pixel
        self.kappa = nn.Parameter(torch.tensor(1.0))
        self.P = nn.Linear(d, m, bias=False)
        self.Wh = nn.Linear(m, d, bias=False)
        nn.init.zeros_(self.Wh.weight)
        self.Vl = nn.Parameter(torch.tensor(1.0))  # barrier of the layer below
        self.El = nn.Linear(d, 1)
        self.Wv = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.Wv.weight)
        self.register_buffer("Tmean", torch.zeros(2), persistent=False)

    def T(self, V, E):
        return torch.exp(-2 * F.softplus(self.kappa) * torch.sqrt(F.relu(V - E) + 1e-6))

    def open_h(self, mid, far):
        return self.T(self.Vp(mid), self.Ep(far))

    def open_v(self, src):
        return self.T(self.Vl, self.El(src))

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        T_ = x.shape[1]
        full = self.with_history(xf, cache, "tun_prev", 2)
        far, mid = full[:, 0:T_], full[:, 1:1 + T_]                      # pixel t-2, pixel t-1
        Th = self.open_h(mid, far)                                       # (B, T, 1)
        upd = self.Wh(torch.sqrt(Th) * self.P(far))
        hist = self._h.setdefault("inputs", {})
        if self.layer == 0:
            hist.clear()
        hist[self.layer] = xf
        if self.layer >= 2 and (self.layer - 2) in hist:
            src = hist[self.layer - 2]
            Tv = self.open_v(src)
            upd = upd + self.Wv(torch.sqrt(Tv) * src)
            with torch.no_grad():
                self.Tmean[1].mul_(0.99).add_(0.01 * Tv.mean())
        with torch.no_grad():
            self.Tmean[0].mul_(0.99).add_(0.01 * Th.mean())
        x = x + upd.to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def tunnel_report(self):
        return {"T_horizontal": round(float(self.Tmean[0]), 4), "T_vertical": round(float(self.Tmean[1]), 4),
                "gate_h": round(self.Wh.weight.abs().mean().item(), 5), "gate_v": round(self.Wv.weight.abs().mean().item(), 5)}


# =========================================================================== plain controls
class OpenTunnelBlock(TunnelBlock):
    """Control for 案74: the same two paths (pixel t-2 -> t, layer i-2 -> i) with NO barrier,
    i.e. a plain fixed-lag projection and a plain skip connection. Same initial values and
    all but 0.07 % of the parameters; only the WKB factor is gone."""

    def __init__(self, blk, d, layer, holder):
        super().__init__(blk, d, layer, holder)
        del self.Vp, self.Ep, self.El, self.kappa, self.Vl

    def open_h(self, mid, far):
        return torch.ones_like(far[..., :1])

    def open_v(self, src):
        return torch.ones_like(src[..., :1])


class ConvBlock(_Wrap, _PrevMixin):
    """Control for 案19: an ordinary causal depthwise convolution. It sees the same pixels as
    the walk (t-3 ... t), through the same two projections (d -> d/8 -> d) and a gate that
    starts at 0, but has no coin, no hopping and no interference term (16,512 parameters
    per layer instead of 16,432 at d = 256)."""

    def __init__(self, blk, d, kernel=4):
        super().__init__(blk)
        m = 2 * max(2, d // 16)
        self.K = kernel
        self.P = nn.Linear(d, m, bias=False)
        self.conv = nn.Conv1d(m, m, kernel, groups=m, bias=False)
        self.W = nn.Linear(m, d, bias=False)
        nn.init.zeros_(self.W.weight)

    def forward(self, x, cos, sin, cache=None):
        full = self.with_history(x.float(), cache, "conv_prev", self.K - 1)
        h = self.conv(self.P(full).transpose(1, 2)).transpose(1, 2)        # (B, T, m), past only
        x = x + self.W(F.silu(h)).to(x.dtype)
        return self.blk(x, cos, sin, cache)


# =========================================================================== ripple cone
def make_ripple_cone(RippleBlock):
    class RippleConeBlock(RippleBlock):
        """案56: a light cone for the ripple of 案55. In layer l a fluctuation reaches
        at most V = reach * (l + 1) pixels ahead; deeper layers reach farther.
        Decoding keeps the last V inputs (not the infinite recurrent state)."""

        def __init__(self, blk, d, layer, reach=16):
            super().__init__(blk, d)
            self.V = reach * (layer + 1)

        def forward(self, x, cos, sin, cache=None):
            xf = x.float()
            B, T, _ = xf.shape
            o = self.obs(xf)
            delta = _st_sign(o) * self.scale.abs() - o
            amp = torch.sigmoid(self.where(xf)) * delta
            th = math.pi * torch.tanh(self.phase(xf))
            inp = torch.stack([amp, th], -1)                                  # (B, T, k, 2)
            if cache is not None:
                prev = cache.get("cone")
                full = inp if prev is None else torch.cat([prev, inp], 1)
                cache["cone"] = full[:, -self.V:].detach()
            else:
                full = inp
            Tf = full.shape[1]
            a_, t_ = full[..., 0], full[..., 1]
            zr, zi = a_ * t_.cos(), a_ * t_.sin()
            Kc, Ks, Kd, rho = self._kernels(Tf, xf.device)
            n = torch.arange(Tf, device=xf.device)
            win = ((n[:, None] - n[None, :]) <= self.V).float()
            Kc, Ks, Kd = Kc * win, Ks * win, Kd * win
            ein = lambda K, z: torch.einsum("kts,bsk->btk", K, z)
            wr = (ein(Kc, zr) - ein(Ks, zi))[:, -T:]
            wi = (ein(Ks, zr) + ein(Kc, zi))[:, -T:]
            u = ein(Kd, a_.abs())[:, -T:]
            pm = F.softmax(self.mode(xf).unflatten(-1, (self.k, 3)), dim=-1)
            feats = torch.cat([pm[..., 0] * wr, pm[..., 1] * u, pm[..., 2] * wr, pm[..., 2] * wi], -1)
            with torch.no_grad():
                self.mode_mean.mul_(0.99).add_(0.01 * pm.mean(dim=(0, 1, 2)))
            x = x + self.out(feats).to(x.dtype)
            return self.blk(x, cos, sin, cache)

        def ripple_report(self):
            rep = super().ripple_report()
            rep["reach"] = self.V
            return rep
    return RippleConeBlock


# =========================================================================== hook
MORE_WRAPS = ("diffattn", "bornattn", "midobs", "bsplit", "qec", "cshadow", "kick",
              "eswap", "epr", "qwalk", "wrapkey", "ckpt", "born_res", "thickq",
              "twist_pe", "twist_diff", "horizon", "worm", "twin", "ripplecone",
              "arch_retnet", "arch_deltanet", "arch_mamba", "arch_rwkv", "arch_hyena",
              "arch_qsann", "arch_qrnn", "arch_mingru", "arch_griffin", "arch_mamba2",
              "arch_xlstm", "arch_ttt", "arch_fnet", "hyb", "tunnel", "conv", "tunopen",
              "fmt_phase", "fmt_unit", "fmt_cmul", "fmt_vq", "fmt_vqn",
              # ideas_obs.py (案78-84, prepared 2026-12-23, not queued)
              "shave", "wall", "afterimage", "afterimage_fast", "afterimage_shuf",
              "entburst", "entburst_keep", "worlds", "worlds_mean",
              "unitop", "unitop_fixed", "unitop_mean", "unitlib", "entburst_noise", "mps", "mps_diag")


# arch_mixers2 parts (ideas 114-175): the names live in arch_mixers2.py (registered 2026-12-29 by register_arch2.py)
from experiments.arch_mixers2 import ARCHS2 as _ARCHS2, FFNS2 as _FFNS2, WRAPS2 as _WRAPS2  # noqa: E402
from experiments.arch_model2 import MODEL2 as _MODEL2  # noqa: E402

MORE_WRAPS = MORE_WRAPS + _ARCHS2 + _FFNS2 + _WRAPS2 + _MODEL2


def more_wraps(model, o, d, n, stage):
    """stage 'inner': attention swaps, ckpt, born_res (before any block wrapper);
    stage 'mid': twist_pe, horizon, worm (after gravity / twist exist);
    stage 'outer': the remaining wrappers (after blend_ffn's own wrappers)."""
    from experiments import blend_ffn as bf
    if stage == "inner":
        from experiments.arch_mixers import apply_arch
        apply_arch(model, o)
        for blk in model.blocks:
            if "diffattn" in o:
                blk.attn = MoreAttention(blk.attn, "diff")
            if "bornattn" in o:
                blk.attn = MoreAttention(blk.attn, "born")
            if "ckpt" in o:
                blk.mlp = CkptFFN(blk.mlp)
        if "born_res" in o:
            for c in range(3):
                model.decoder.heads[c] = BornResHead(model.decoder.heads[c], d)
        return model
    if stage == "mid":
        if "twist_pe" in o:
            make_twist_pe(model)
        if "horizon" in o:
            if not hasattr(model, "gravity"):
                raise ValueError("horizon needs grav")
            horizon(model.gravity[0], d)
        if "worm" in o:
            if not hasattr(model, "gravity"):
                raise ValueError("worm needs grav")
            wormhole(model, d)
        return model
    # outer
    if "thickq" in o:
        for i in range(n):
            model.blocks[i] = bf.FoldBlock(model.blocks[i], [ThickQFold(bf.FoldMix(d, "thick"))])
    if "ripplecone" in o:
        Cone = make_ripple_cone(bf.RippleBlock)
        for i in range(n):
            model.blocks[i] = Cone(model.blocks[i], d, i)
    for i in range(n):
        if "midobs" in o and i == n // 2:
            model.blocks[i] = MidObsBlock(model.blocks[i], d)
        if "bsplit" in o:
            model.blocks[i] = BeamSplitBlock(model.blocks[i], d)
        if "qec" in o:
            model.blocks[i] = QECBlock(model.blocks[i], d)
        if "cshadow" in o:
            model.blocks[i] = ShadowSnapBlock(model.blocks[i], d, i)
        if "kick" in o:
            model.blocks[i] = KickBlock(model.blocks[i], d)
        if "eswap" in o:
            model.blocks[i] = SwapBlock(model.blocks[i], d)
        if "epr" in o:
            model.blocks[i] = EPRBlock(model.blocks[i], d, i)
        if "qwalk" in o:
            model.blocks[i] = QWalkBlock(model.blocks[i], d)
        if "conv" in o:
            model.blocks[i] = ConvBlock(model.blocks[i], d)
    for name, cls in (("tunnel", TunnelBlock), ("tunopen", OpenTunnelBlock)):
        if name in o:
            holder = {}
            for i in range(n):
                model.blocks[i] = cls(model.blocks[i], d, i, holder)
    if "wrapkey" in o:
        # 案38's wrap at every layer but the last stores its key; the last layer opens it
        holder = {"keys": []}
        for i in range(n - 1):
            wb = bf.WrapBlock(model.blocks[i], d)
            orig = wb.forward

            def fwd(x, cos, sin, cache=None, _wb=wb):
                xf = x.float()
                m = torch.sigmoid(_wb.mask_logit)
                m = (m > 0.5).to(m.dtype) + m - m.detach()
                q = 0.5 * torch.sigmoid(_wb.shell(xf * (1 - m)))
                if _wb.training:
                    flip = (torch.rand_like(q) < q).float()
                    key = 1 - 2 * flip
                    key = key + (1 - 2 * q) - (1 - 2 * q).detach()
                else:
                    key = 1 - 2 * q
                if _wb is wraps[0]:
                    holder["keys"].clear()
                holder["keys"].append((key, m))
                bit = bf._STSign.apply(xf)
                x2 = (m * bit * key * _wb.scale + (1 - m) * xf).to(x.dtype)
                return _wb.blk(x2, cos, sin, cache)
            wb.forward = fwd
            model.blocks[i] = wb
        wraps = [model.blocks[i] for i in range(n - 1)]
        model.blocks[n - 1] = WrapKeyBlock(model.blocks[n - 1], d, holder)
    if "twist_diff" in o:
        if not hasattr(model, "twist"):
            raise ValueError("twist_diff needs a twist part")
        width = model.twist.speed[0].out_features
        model.blocks[n - 1] = TwistDiffBlock(model.blocks[n - 1], model.twist, width, d)
    if "twin" in o:
        add_twin(model)
    from experiments import ideas_obs
    if set(o) & set(ideas_obs.OBS_WRAPS):
        ideas_obs.apply_obs(model, o, d, n)
    from experiments.formats import apply_formats
    apply_formats(model, o, d, n)          # outermost: the format of what flows between layers
    return model



# arch_mixers2 parts (ideas 114-175): whole-model parts (arch_model2.py) go last, after qbyte and every wrapper
_more_wraps_before_model2 = more_wraps


def more_wraps(model, o, d, n, stage):  # noqa: F811
    _more_wraps_before_model2(model, o, d, n, stage)
    if stage == "outer":
        from experiments.arch_model2 import apply_model2
        apply_model2(model, o)
