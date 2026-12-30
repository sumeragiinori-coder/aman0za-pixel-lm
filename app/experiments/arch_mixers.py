"""Architectures without (or with less) attention, as drop-in replacements for the
attention of every block, so they combine with every other part (quantum parts
included): "swiglu+arch_mamba+qbyte", "blend+arch_retnet+twist_depth", ...

  arch_retnet    RetNet multi-scale retention: o_t = sum_s gamma_h^(t-s) (q_t . k_s) v_s,
                 a fixed decay gamma per head; parallel form for training, a matrix
                 state for generation
  arch_deltanet  Gated DeltaNet (the linear attention of Qwen3.5): short causal conv,
                 L2-normalised q/k, gated delta rule (chunked form), gated RMSNorm
  arch_mamba     Mamba (selective state space, S6): input-dependent step dt, B, C;
                 diagonal A; h_t = exp(dt A) h_{t-1} + dt B x_t, y = C h + D x;
                 scan in chunks of 8 in log space
  arch_rwkv      RWKV-5 style time mixing: token shift, per-channel decay w and bonus u,
                 matrix state S_t = diag(w) S_{t-1} + k^T v, o = r (S_{t-1} + diag(u) k^T v)
  arch_hyena     Hyena (order 2): long implicit convolutions (filters = small MLP of the
                 position times an exponential window) gated by projections; the
                 convolution is computed exactly (Toeplitz product), not by FFT
  arch_qsann     quantum self-attention (QSANN, Li et al. 2022): weights from a Gaussian
                 kernel of query/key circuit expectations, values = circuit distributions
  arch_qrnn      quantum recurrent memory (made here): an n-qubit memory per head changed
                 only by unitary gates driven by each pixel, read by measurement
  base qffn      (in ideas_more) the FFN as an exact 8-qubit circuit
  hyb            keep real attention in every 4th layer (3 : 1, like Qwen3.5)
All are causal and give the same numbers token by token (state / history in the cache).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixellm.model import apply_rope

ARCHS = ("arch_retnet", "arch_deltanet", "arch_mamba", "arch_rwkv", "arch_hyena",
         "arch_qsann", "arch_qrnn", "arch_mingru", "arch_griffin", "arch_mamba2",
         "arch_xlstm", "arch_ttt", "arch_fnet", "hyb")


def _rmsn(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _short_conv(x, w, cache, key):
    """causal depthwise conv over time. x: (B, T, C), w: (C, 1, K)."""
    K = w.shape[-1]
    xt = x.transpose(1, 2)
    prev = None if cache is None else cache.get(key)
    if prev is None:
        prev = torch.zeros(x.shape[0], x.shape[2], K - 1, dtype=x.dtype, device=x.device)
    full = torch.cat([prev, xt], -1)
    if cache is not None:
        cache[key] = full[..., -(K - 1):].detach()
    return F.conv1d(full, w, groups=w.shape[0]).transpose(1, 2)


# =========================================================================== RetNet
class Retention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.g = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        gam = 1 - torch.exp(torch.linspace(math.log(1 / 32), math.log(1 / 512), h))
        self.register_buffer("gamma", gam)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin).float() / math.sqrt(self.hd), apply_rope(k, cos, sin).float()
        v = v.float()
        lg = torch.log(self.gamma)[None, :, None, None]                    # (1, H, 1, 1)
        t = torch.arange(T, device=x.device).float()
        D = torch.exp((t[:, None] - t[None, :]).clamp(min=0) * lg) * (t[:, None] >= t[None, :])
        o = (q @ k.transpose(-1, -2) * D) @ v
        S0 = None if cache is None else cache.get("ret")
        if S0 is not None:
            o = o + torch.exp((t + 1)[None, None, :, None] * lg) * (q @ S0)
        if cache is not None:
            dec = torch.exp((T - 1 - t)[None, None, :, None] * lg)          # (1, H, T, 1)
            S = (k * dec).transpose(-1, -2) @ v
            if S0 is not None:
                S = S + torch.exp(T * lg) * S0
            cache["ret"] = S.detach()
        o = _rmsn(o).transpose(1, 2).reshape(B, T, C)
        return self.o((o * F.silu(self.g(x).float())).to(x.dtype))


# =========================================================================== Gated DeltaNet
class DeltaNet(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        from convert.qwen35 import delta_rule_chunked
        self._rule = delta_rule_chunked
        self.h, self.hd = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Parameter(torch.randn(3 * d, 1, 4) * 0.2)
        self.z = nn.Linear(d, d, bias=False)
        self.b = nn.Linear(d, h, bias=False)
        self.a = nn.Linear(d, h, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1, 16, h)))
        self.dt_bias = nn.Parameter(torch.zeros(h))
        self.norm = nn.Parameter(torch.ones(self.hd))
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        qkv = F.silu(_short_conv(self.qkv(x), self.conv.to(x.dtype), cache, "dn_conv"))
        q, k, v = qkv.view(B, T, 3, self.h, self.hd).unbind(2)
        q = F.normalize(q.float(), dim=-1) / math.sqrt(self.hd)
        k = F.normalize(k.float(), dim=-1)
        beta = torch.sigmoid(self.b(x).float())
        g = -self.A_log.exp() * F.softplus(self.a(x).float() + self.dt_bias)
        S0 = None if cache is None else cache.get("dn_S")
        o, S = self._rule(q, k, v.float(), g, beta, S0, chunk=32)
        if cache is not None:
            cache["dn_S"] = S.detach()
        o = _rmsn(o) * self.norm * F.silu(self.z(x).float().view(B, T, self.h, self.hd))
        return self.o(o.reshape(B, T, C).to(x.dtype))


# =========================================================================== Mamba (S6)
class Mamba(nn.Module):
    def __init__(self, d, d_state=16, expand=1, chunk=8):
        super().__init__()
        di = expand * d
        self.di, self.ds, self.L = di, d_state, chunk
        self.r = max(1, d // 16)
        self.inp = nn.Linear(d, 2 * di, bias=False)
        self.conv = nn.Parameter(torch.randn(di, 1, 4) * 0.2)
        self.xproj = nn.Linear(di, self.r + 2 * d_state, bias=False)
        self.dt = nn.Linear(self.r, di, bias=True)
        dt0 = torch.exp(torch.rand(di) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        with torch.no_grad():
            self.dt.bias.copy_(dt0 + torch.log(-torch.expm1(-dt0)))      # softplus^-1
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(di, 1))
        self.Dp = nn.Parameter(torch.ones(di))
        self.out = nn.Linear(di, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        xi, z = self.inp(x).chunk(2, -1)
        xi = F.silu(_short_conv(xi, self.conv.to(x.dtype), cache, "mb_conv")).float()
        dbc = self.xproj(xi.to(x.dtype)).float()
        dt = F.softplus(self.dt(dbc[..., :self.r].to(x.dtype)).float())         # (B, T, di)
        Bm, Cm = dbc[..., self.r:self.r + self.ds], dbc[..., self.r + self.ds:]
        A = -self.A_log.exp()                                                    # (di, ds)
        la = (dt[..., None] * A).clamp(min=-10.0)                                # log decay per step
        b = (dt * xi)[..., None] * Bm[:, :, None, :]                             # (B, T, di, ds)
        h = None if cache is None else cache.get("mb_h")
        h = torch.zeros(B, self.di, self.ds, device=x.device) if h is None else h
        ys = []
        for c0 in range(0, T, self.L):
            lc = la[:, c0:c0 + self.L].cumsum(1)                                 # (B, L, di, ds)
            w = (torch.exp(-lc) * b[:, c0:c0 + self.L]).cumsum(1)
            hs = torch.exp(lc) * (h[:, None] + w)
            ys.append((hs * Cm[:, c0:c0 + self.L, None, :]).sum(-1))
            h = hs[:, -1]
        if cache is not None:
            cache["mb_h"] = h.detach()
        y = torch.cat(ys, 1) + self.Dp * xi
        return self.out((y * F.silu(z.float())).to(x.dtype))


# =========================================================================== RWKV-5 style
class RWKVMix(nn.Module):
    def __init__(self, d, h, chunk=16):
        super().__init__()
        self.h, self.hd, self.L = h, d // h, chunk
        self.mu = nn.Parameter(torch.full((4, d), 0.5))
        self.r, self.k, self.v, self.g = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.w = nn.Parameter(torch.linspace(-6, -1, d).view(h, self.hd))       # decay = exp(-exp(w))
        self.u = nn.Parameter(torch.zeros(h, self.hd))
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        prev = None if cache is None else cache.get("rw_x")
        prev = torch.zeros_like(x[:, :1]) if prev is None else prev
        xs = torch.cat([prev, x[:, :-1]], 1)                                     # token shift
        if cache is not None:
            cache["rw_x"] = x[:, -1:].detach()
        mix = lambda i: x + (xs - x) * self.mu[i]
        H, hd = self.h, self.hd
        r = self.r(mix(0)).float().view(B, T, H, hd).transpose(1, 2)
        k = self.k(mix(1)).float().view(B, T, H, hd).transpose(1, 2)
        v = self.v(mix(2)).float().view(B, T, H, hd).transpose(1, 2)
        g = F.silu(self.g(mix(3)).float())
        ld = (-self.w.exp()).clamp(min=-4.0)[None, :, None, :]                   # log decay (1, H, 1, hd)
        u = self.u[None, :, None, :]
        S = None if cache is None else cache.get("rw_S")
        S = torch.zeros(B, H, hd, hd, device=x.device) if S is None else S
        outs = []
        for c0 in range(0, T, self.L):
            rc, kc, vc = r[:, :, c0:c0 + self.L], k[:, :, c0:c0 + self.L], v[:, :, c0:c0 + self.L]
            L = rc.shape[2]
            t = torch.arange(L, device=x.device).float()[None, None, :, None]
            rt = rc * torch.exp(t * ld)                                          # r_t w^t
            ks = kc * torch.exp(-(t + 1) * ld)                                   # k_s w^-(s+1)
            att = (rt @ ks.transpose(-1, -2)).tril(-1)                            # s < t
            diag = ((rc * u * kc).sum(-1, keepdim=True)) * vc                    # bonus for s = t
            outs.append(att @ vc + diag + rt @ S)
            kd = kc * torch.exp((L - 1 - t) * ld)
            S = torch.exp(L * ld).transpose(-1, -2) * S + kd.transpose(-1, -2) @ vc
        if cache is not None:
            cache["rw_S"] = S.detach()
        o = _rmsn(torch.cat(outs, 2)).transpose(1, 2).reshape(B, T, C)
        return self.o((o * g).to(x.dtype))


# =========================================================================== Hyena
class Hyena(nn.Module):
    def __init__(self, d, max_len, order=2, fdim=16):
        super().__init__()
        self.d, self.N, self.order = d, max_len, order
        self.proj = nn.Linear(d, (order + 1) * d, bias=False)
        self.sconv = nn.Parameter(torch.randn((order + 1) * d, 1, 3) * 0.3)
        t = torch.arange(max_len).float()[:, None]
        freqs = torch.arange(1, fdim // 2 + 1).float()[None]
        self.register_buffer("pos", torch.cat([t / max_len, torch.sin(t * freqs * 2 * math.pi / max_len),
                                               torch.cos(t * freqs * 2 * math.pi / max_len)], -1))
        self.filt = nn.ModuleList([nn.Sequential(nn.Linear(self.pos.shape[1], 32), nn.SiLU(),
                                                 nn.Linear(32, d)) for _ in range(order)])
        self.alpha = nn.Parameter(torch.linspace(math.log(0.3), math.log(3.0), d)[None].repeat(order, 1))
        self.o = nn.Linear(d, d, bias=False)

    def filters(self):
        t = torch.arange(self.N, device=self.pos.device).float()[:, None] / self.N
        return [f(self.pos) * torch.exp(-self.alpha[i].exp() * t * 8) for i, f in enumerate(self.filt)]

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        u = _short_conv(self.proj(x), self.sconv.to(x.dtype), cache, "hy_conv").float()
        parts = u.split(C, -1)
        z, gates = parts[0], parts[1:]
        hs = self.filters()
        for i in range(self.order):
            key = f"hy_hist{i}"
            hist = None if cache is None else cache.get(key)
            full = z if hist is None else torch.cat([hist, z], 1)
            if cache is not None:
                cache[key] = full.detach()
            Tf = full.shape[1]
            # exact causal convolution (a Toeplitz product; an FFT would let rounding
            # errors of later pixels leak into earlier ones)
            tq = torch.arange(Tf - T, Tf, device=x.device)
            ts = torch.arange(Tf, device=x.device)
            lag = tq[:, None] - ts[None, :]
            Hm = hs[i][lag.clamp(min=0)] * (lag >= 0)[..., None]                # (T, Tf, C)
            y = torch.einsum("tsc,bsc->btc", Hm, full)
            z = gates[i] * y
        return self.o(z.to(x.dtype))


# =========================================================================== hook
def apply_arch(model, o):
    # arch_mixers2 parts (ideas 114-175): apply_arch2 also handles their arch_*, ffn_* and swapgate
    from experiments.arch_mixers2 import ARCHS2, FFNS2, WRAPS2, apply_arch2
    kinds = [a for a in ARCHS if a in o and a != "hyb"]
    kinds2 = [a for a in ARCHS2 if a in o]
    if len(kinds) + len(kinds2) > 1:
        raise ValueError(f"pick one architecture: {kinds + kinds2}")
    if not kinds:
        if "hyb" in o and not kinds2:
            raise ValueError("hyb needs an arch_* part")
        if kinds2 or any(p in o for p in FFNS2 + WRAPS2):
            apply_arch2(model, o)
        return model
    a = kinds[0]
    cfg = model.cfg
    d, h = cfg.d_model, cfg.n_head
    n = len(model.blocks)
    for i, blk in enumerate(model.blocks):
        if "hyb" in o and (i + 1) % 4 == 0:
            continue                                   # keep real attention here (3 : 1)
        if a == "arch_retnet":
            blk.attn = Retention(d, h)
        elif a == "arch_deltanet":
            blk.attn = DeltaNet(d, h)
        elif a == "arch_mamba":
            blk.attn = Mamba(d)
        elif a == "arch_rwkv":
            blk.attn = RWKVMix(d, h)
        elif a == "arch_hyena":
            blk.attn = Hyena(d, cfg.max_pixels)
        elif a == "arch_qsann":
            blk.attn = QSANN(d, h)
        elif a == "arch_qrnn":
            blk.attn = QRNN(d, h)
        elif a == "arch_mingru":
            blk.attn = MinGRU(d)
        elif a == "arch_griffin":
            blk.attn = Griffin(d)
        elif a == "arch_mamba2":
            blk.attn = Mamba2(d, h)
        elif a == "arch_xlstm":
            blk.attn = MLSTM(d, h)
        elif a == "arch_ttt":
            blk.attn = TTTLinear(d, h)
        elif a == "arch_fnet":
            blk.attn = CausalFNet(d)
    from experiments.arch_mixers2 import apply_arch2
    apply_arch2(model, o)                # ffn_* and swapgate on top of an arch_* of this file
    return model


# =========================================================================== quantum-specialised
def _qrot(psi, n, q, a, b):
    """RZ(b) RY(a) on qubit q of psi (..., 2**n); a, b broadcast to psi[..., 0]."""
    ca, sa = torch.cos(a / 2), torch.sin(a / 2)
    em, ep = torch.polar(torch.ones_like(b), -b / 2), torch.polar(torch.ones_like(b), b / 2)
    s = psi.reshape(*psi.shape[:-1], 2 ** q, 2, 2 ** (n - 1 - q))
    s0, s1 = s[..., 0, :], s[..., 1, :]
    a0 = (ca * em)[..., None, None] * s0 - (sa * em)[..., None, None] * s1
    a1 = (sa * ep)[..., None, None] * s0 + (ca * ep)[..., None, None] * s1
    return torch.stack([a0, a1], -2).reshape(psi.shape)


def _bits(n, device):
    idx = torch.arange(2 ** n, device=device)
    return ((idx[:, None] >> (n - 1 - torch.arange(n, device=device))) & 1).float()


def _qlayer(psi, n, ang, cph, pairs):
    """one re-uploading layer: rotations ang (..., n, 2) then ring controlled-phases."""
    for q in range(n):
        psi = _qrot(psi, n, q, ang[..., q, 0], ang[..., q, 1])
    ph = pairs @ cph
    return psi * torch.polar(torch.ones_like(ph), ph)


def _qmix_default():
    """speed-up of the quantum mixers (prepared 2026-12-23 evening, OFF unless asked):
    N0A_QMIX or a line "mix=kron" in qfast_mode.txt; see _fused_layer."""
    v = os.environ.get("N0A_QMIX")
    if v is None:
        f = Path(__file__).with_name("qfast_mode.txt")
        lines = f.read_text(encoding="utf-8").split() if f.exists() else []
        v = next((x[4:] for x in lines if x.startswith("mix=")), "")
    return v if v == "kron" else False


def _mode_line(env, key, allowed):
    """value of env, else of a line "key=value" in qfast_mode.txt; False unless in allowed."""
    v = os.environ.get(env)
    if v is None:
        f = Path(__file__).with_name("qfast_mode.txt")
        lines = f.read_text(encoding="utf-8").split() if f.exists() else []
        v = next((x[len(key) + 1:] for x in lines if x.startswith(key + "=")), "")
    return v if v in allowed else False


def _ry_kron(a):
    """a (..., k) -> (..., 2**k, 2**k) real: RY(a_0) x ... x RY(a_k-1), qubit 0 most significant."""
    c, s = torch.cos(a / 2), torch.sin(a / 2)
    ry = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)    # (..., k, 2, 2)
    K = ry[..., 0, :, :]
    for q in range(1, a.shape[-1]):
        K = torch.einsum("...ij,...kl->...ikjl", K, ry[..., q, :, :]).reshape(
            *K.shape[:-2], K.shape[-2] * 2, K.shape[-1] * 2)
    return K


def _fused_layer(psi, n, ang, ph, bits, first=False, group=4):
    """The same layer as _qlayer: RZ(b) RY(a) on every qubit, then the diagonal phase ph.
    Gates on different qubits commute, so all RY go first, as real 2**k x 2**k Kronecker
    blocks of up to 4 qubits (2 products for 8 qubits instead of 8 gates), and every RZ joins
    ph in one diagonal (RZ(b) gives e^{-ib/2} to bit 0, e^{+ib/2} to bit 1).
    first: psi is |0...0>, so the rotated state is the product state (x)_q RY(a_q)|0>, built
    directly. (Gate fusion: Haener & Steiger, SC17.)
    group: qubits per real RY block (4 = 16x16 blocks; 1 = one real 2x2 per qubit, "lite")."""
    a, b = ang[..., 0], ang[..., 1]
    if first:
        v = torch.stack([torch.cos(a / 2), torch.sin(a / 2)], -1)                 # (..., n, 2)
        out = v[..., 0, :]
        for q in range(1, n):
            out = (out[..., :, None] * v[..., q, None, :]).flatten(-2)
        psi = out.to(torch.complex64)
    else:
        v = torch.view_as_real(psi)
        lead = v.shape[:-2]
        for g0 in range(0, n, group):
            k = min(group, n - g0)
            v = v.reshape(*lead, 2 ** g0, 2 ** k, 2 ** (n - g0 - k), 2)
            v = torch.einsum("...ij,...ajrc->...airc", _ry_kron(a[..., g0:g0 + k]), v)
        psi = torch.view_as_complex(v.reshape(*lead, 2 ** n, 2).contiguous())
    phase = b @ (bits - 0.5).T + ph
    return psi * torch.polar(torch.ones_like(phase), phase)


class QSANN(nn.Module):
    """Quantum self-attention (after Li et al., QSANN 2022), simulated exactly.
    Every pixel runs three small circuits per head (n qubits, data re-uploading):
    the query and key circuits give Pauli-Z expectation vectors, the value circuit
    gives its measurement distribution (2**n numbers). The attention weight is a
    Gaussian kernel of the distance between query and key expectations,
    softmax_s(-|<Z>_q,t - <Z>_k,s|^2 / tau) over earlier pixels s <= t."""

    def __init__(self, d, h, n=4, layers=2):
        super().__init__()
        self.h, self.n, self.L = h, n, layers
        self.enc = nn.Linear(d, 3 * h * layers * n * 2)
        nn.init.normal_(self.enc.weight, std=0.02)
        nn.init.uniform_(self.enc.bias, -math.pi, math.pi)
        self.cph = nn.Parameter(torch.full((3, h, layers, n), math.pi / 2))
        self.logtau = nn.Parameter(torch.zeros(h))
        self.o = nn.Linear(h * 2 ** n, d, bias=False)
        self.register_buffer("bits", _bits(n, "cpu"), persistent=False)
        # "kron" is off for good (2026-12-23 22:00, 16x512 on a free GPU): with 4 qubits the 16x16
        # blocks made training 0.84x (slower). Prepared instead (OFF unless asked; N0A_QSANN or
        # "qsann=lite" / "qsann=lite2" in qfast_mode.txt): the first layer as the product state,
        # RY as real 2x2 ("lite") or 4x4 ("lite2") blocks, RZ folded into the phase diagonal
        self.fast_mix = _mode_line("N0A_QSANN", "qsann", ("lite", "lite2"))

    def circuits(self, x):
        # the complex circuit runs in fp32: under the bf16 autocast of training, the Linear /
        # einsum outputs became bfloat16 and torch.polar refused them (found 2026-12-23)
        with torch.autocast(x.device.type, enabled=False):
            return self._circuits(x)

    def _circuits(self, x):
        B, T, _ = x.shape
        ang = self.enc(x.float()).view(B, T, 3, self.h, self.L, self.n, 2)
        psi = torch.zeros(B, T, 3, self.h, 2 ** self.n, dtype=torch.complex64, device=x.device)
        psi[..., 0] = 1
        pairs = self.bits * self.bits.roll(-1, dims=1)
        for l in range(self.L):
            if self.fast_mix:
                ph = torch.einsum("xn,chn->chx", pairs, self.cph[:, :, l])
                psi = _fused_layer(psi, self.n, ang[..., l, :, :], ph, self.bits, first=l == 0,
                                   group=2 if self.fast_mix == "lite2" else 1)
            else:
                psi = self._layer(psi, ang[..., l, :, :], l, pairs)
        return (psi.real ** 2 + psi.imag ** 2)                              # (B, T, 3, H, 2**n)

    def _layer(self, psi, ang, l, pairs):
        for q in range(self.n):
            psi = _qrot(psi, self.n, q, ang[..., q, 0], ang[..., q, 1])
        ph = torch.einsum("xn,chn->chx", pairs, self.cph[:, :, l])          # (3, H, 2**n)
        return psi * torch.polar(torch.ones_like(ph), ph)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        p = self.circuits(x)
        zsign = 1 - 2 * self.bits                                            # (2**n, n)
        zq = p[:, :, 0] @ zsign                                              # (B, T, H, n)
        zk = p[:, :, 1] @ zsign
        pv = p[:, :, 2]                                                      # (B, T, H, 2**n)
        if cache is not None:
            if cache.get("qs_k") is not None:
                zk = torch.cat([cache["qs_k"], zk], 1)
                pv = torch.cat([cache["qs_v"], pv], 1)
            cache["qs_k"], cache["qs_v"] = zk.detach(), pv.detach()
        Tk = zk.shape[1]
        d2 = ((zq[:, :, None] - zk[:, None]) ** 2).sum(-1)                    # (B, T, Tk, H)
        s = -d2 / self.logtau.exp()
        mask = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(Tk - T)
        w = F.softmax(s.masked_fill(~mask[None, :, :, None], float("-inf")), dim=2)
        out = torch.einsum("btsh,bshv->bthv", w, pv)
        return self.o(out.reshape(B, T, -1).to(x.dtype))


class QRNN(nn.Module):
    """Quantum recurrent memory (created for this project). Each head keeps an
    n-qubit memory |m> (2**n complex amplitudes) that runs along the text and is
    only ever changed by unitary gates: at pixel t the memory is turned by
    rotations whose angles come from the pixel (data re-uploading) and entangled
    by ring controlled-phases; nothing is ever lost (the evolution is reversible
    and norm-preserving, so no vanishing / exploding state). The pixel reads the
    memory by measuring it (Born rule, 2**n probabilities per head). The memory is
    carried in the cache for generation."""

    def __init__(self, d, h, n=5, layers=2):
        super().__init__()
        self.h, self.n, self.L = h, n, layers
        self.enc = nn.Linear(d, h * layers * n * 2)
        nn.init.normal_(self.enc.weight, std=0.02)
        nn.init.uniform_(self.enc.bias, -0.5, 0.5)
        self.cph = nn.Parameter(torch.full((h, layers, n), math.pi / 4))
        self.o = nn.Linear(h * 2 ** n, d, bias=False)
        self.register_buffer("bits", _bits(n, "cpu"), persistent=False)
        # prepared 2026-12-23 22:00 (OFF unless asked; N0A_QRNN or "rnn=scan" in qfast_mode.txt):
        # without a cache the memory psi_t = U_t ... U_1 |0> is computed by a chunked parallel
        # prefix product (products of unitaries are associative), see _scan_states
        self.fast_mix = _mode_line("N0A_QRNN", "rnn", ("scan",))

    def step_unitaries(self, x):
        # the complex circuit runs in fp32: under the bf16 autocast of training, the Linear /
        # einsum outputs became bfloat16 and torch.polar refused them (found 2026-12-23)
        with torch.autocast(x.device.type, enabled=False):
            return self._step_unitaries(x)

    def _step_unitaries(self, x):
        """U_t for every pixel and head: the whole layer stack of pixel t as one
        2**n x 2**n unitary (Kronecker product of the single-qubit rotations, then
        the diagonal controlled-phases), so the memory needs one product per pixel."""
        B, T, _ = x.shape
        ang = self.enc(x.float()).view(B, T, self.h, self.L, self.n, 2)
        a, b = ang[..., 0], ang[..., 1]
        ca, sa = torch.cos(a / 2), torch.sin(a / 2)
        em, ep = torch.polar(torch.ones_like(b), -b / 2), torch.polar(torch.ones_like(b), b / 2)
        R = torch.stack([torch.stack([ca * em, -sa * em], -1), torch.stack([sa * ep, ca * ep], -1)], -2)
        pairs = self.bits * self.bits.roll(-1, dims=1)
        ph = torch.einsum("xn,hln->hlx", pairs, self.cph)                    # (H, L, 2**n)
        phase = torch.polar(torch.ones_like(ph), ph)
        U = None
        for l in range(self.L):
            K = R[..., l, 0, :, :]
            for q in range(1, self.n):
                K = torch.einsum("...ij,...kl->...ikjl", K, R[..., l, q, :, :]).reshape(*K.shape[:-2], K.shape[-2] * 2, K.shape[-1] * 2)
            K = phase[:, l, :, None] * K                                     # diag(phase) @ K
            U = K if U is None else K @ U
        return U                                                             # (B, T, H, 2**n, 2**n)

    @staticmethod
    def _scan_states(U, psi0, C=16):
        """psi_t = U_t ... U_1 psi0 for all t. U: (B, T, H, D, D). Inside chunks of C pixels the
        prefix products come from log2(C) batched matrix products (Hillis-Steele); only the
        T / C chunk boundaries are carried one after another. Same products, regrouped."""
        B, T, H, D, _ = U.shape
        pad = (-T) % C
        if pad:
            eye = torch.eye(D, dtype=U.dtype, device=U.device).expand(B, pad, H, D, D)
            U = torch.cat([U, eye], 1)
        P = U.reshape(B, -1, C, H, D, D)
        s = 1
        while s < C:                                   # P_t <- P_t @ P_{t-s} (later pixel on the left)
            P = torch.cat([P[:, :, :s], P[:, :, s:] @ P[:, :, :-s]], 2)
            s *= 2
        out, psi = [], psi0                            # psi0: (B, H, D)
        for c in range(P.shape[1]):
            st = (P[:, c] @ psi[:, None, :, :, None]).squeeze(-1)    # (B, C, H, D)
            out.append(st)
            psi = st[:, -1]
        return torch.cat(out, 1)[:, :T], psi

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        U = self.step_unitaries(x)
        if self.fast_mix == "scan" and cache is None:
            psi0 = torch.zeros(B, self.h, 2 ** self.n, dtype=torch.complex64, device=x.device)
            psi0[..., 0] = 1
            st, _ = self._scan_states(U, psi0)
            p = st.real ** 2 + st.imag ** 2                                  # (B, T, H, 2**n)
            return self.o(p.reshape(B, T, -1).to(x.dtype))
        psi = None if cache is None else cache.get("qr_psi")
        if psi is None:
            psi = torch.zeros(B, self.h, 2 ** self.n, dtype=torch.complex64, device=x.device)
            psi[..., 0] = 1
        probs = []
        for t in range(T):
            psi = (U[:, t] @ psi[..., None]).squeeze(-1)
            probs.append(psi.real ** 2 + psi.imag ** 2)
        if cache is not None:
            cache["qr_psi"] = psi.detach()
        p = torch.stack(probs, 1)                                            # (B, T, H, 2**n)
        return self.o(p.reshape(B, T, -1).to(x.dtype))


class QFFN(nn.Module):
    """A per-pixel FFN made of an exact 8-qubit circuit (data re-uploading, 3
    layers, ring controlled-phases); its 256 measurement probabilities are mapped
    back to the model width. Every pixel is processed on its own."""

    def __init__(self, d, n=8, layers=3):
        super().__init__()
        self.n, self.L = n, layers
        self.enc = nn.Linear(d, layers * n * 2)
        nn.init.normal_(self.enc.weight, std=0.02)
        nn.init.uniform_(self.enc.bias, -math.pi, math.pi)
        self.cph = nn.Parameter(torch.full((layers, n), math.pi / 2))
        self.o = nn.Linear(2 ** n, d, bias=False)
        nn.init.normal_(self.o.weight, std=0.02)
        self.register_buffer("bits", _bits(n, "cpu"), persistent=False)
        self.fast_mix = _qmix_default()

    def forward(self, x):
        # the complex circuit runs in fp32: under the bf16 autocast of training, the Linear /
        # einsum outputs became bfloat16 and torch.polar refused them (found 2026-12-23)
        with torch.autocast(x.device.type, enabled=False):
            return self._forward(x)

    def _forward(self, x):
        shp = x.shape
        ang = self.enc(x.float()).view(*shp[:-1], self.L, self.n, 2)
        psi = torch.zeros(*shp[:-1], 2 ** self.n, dtype=torch.complex64, device=x.device)
        psi[..., 0] = 1
        pairs = self.bits * self.bits.roll(-1, dims=1)
        for l in range(self.L):
            if self.fast_mix:
                psi = _fused_layer(psi, self.n, ang[..., l, :, :], pairs @ self.cph[l], self.bits, first=l == 0)
            else:
                psi = _qlayer(psi, self.n, ang[..., l, :, :], self.cph[l], pairs)
        return self.o((psi.real ** 2 + psi.imag ** 2).to(x.dtype) * 16)


# =========================================================================== selected 2026-12-11
def _scan(la, b, h0, L=16):
    """h_t = exp(la_t) * h_{t-1} + b_t (elementwise), chunked in log space.
    la, b: (B, T, ...); h0: (B, ...). Returns all h (B, T, ...) and the last one."""
    hs = []
    h = h0
    for c0 in range(0, la.shape[1], L):
        lc = la[:, c0:c0 + L].clamp(min=-10.0).cumsum(1)
        w = (torch.exp(-lc) * b[:, c0:c0 + L]).cumsum(1)
        hc = torch.exp(lc) * (h[:, None] + w)
        hs.append(hc)
        h = hc[:, -1]
    return torch.cat(hs, 1), h


def _scan_stable(la, b, h0, L=16):
    """The same recurrence as _scan, h_t = exp(la_t) * h_{t-1} + b_t, without its fp32 overflow.
    _scan forms exp(-cumsum) and exp(+cumsum) separately; once the decay averages below
    about -5.55 per step, exp(16 * 5.55) passes the fp32 limit and inf * 0 gives nan
    (the arch_mingru runs diverged this way: z -> 1 gives log(1 - z) -> -10).
    Here each chunk uses exp(cumsum_t - cumsum_s) for s <= t, whose exponent is never
    positive, as an L x L lower-triangular kernel (2026-12-28). Memory per chunk: L times b."""
    hs = []
    h = h0
    for c0 in range(0, la.shape[1], L):
        lc = la[:, c0:c0 + L].clamp(min=-10.0).cumsum(1)
        n = lc.shape[1]
        diff = lc[:, :, None] - lc[:, None, :]                          # (B, t, s, ...)
        keep = torch.ones(n, n, dtype=torch.bool, device=la.device).tril()
        keep = keep.view(1, n, n, *([1] * (lc.dim() - 2)))
        k = torch.exp(diff.masked_fill(~keep, float("-inf")))
        hc = torch.exp(lc) * h[:, None] + torch.einsum("bts...,bs...->bt...", k, b[:, c0:c0 + L])
        hs.append(hc)
        h = hc[:, -1]
    return torch.cat(hs, 1), h


class MinGRU(nn.Module):
    """minGRU (Feng et al. 2024, "Were RNNs all we needed?"): the gate and the
    candidate depend only on the current input, so the recurrence
    h_t = (1 - z_t) h_{t-1} + z_t h~_t is a plain linear scan."""

    def __init__(self, d):
        super().__init__()
        self.zh = nn.Linear(d, 2 * d, bias=True)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        z, hc = self.zh(x).float().chunk(2, -1)
        z = torch.sigmoid(z)
        h0 = None if cache is None else cache.get("mg_h")
        h0 = torch.zeros_like(z[:, 0]) if h0 is None else h0
        hs, h = _scan_stable(torch.log1p(-z.clamp(max=1 - 1e-6)), z * hc, h0)   # _scan overflowed (2026-12-28)
        if cache is not None:
            cache["mg_h"] = h.detach()
        return self.o(hs.to(x.dtype))


class Griffin(nn.Module):
    """Griffin / Hawk recurrent block (De et al. 2024): a GeLU branch times a
    branch with a short conv and the RG-LRU: a_t = sigma(L)^(c r_t),
    h_t = a_t h_{t-1} + sqrt(1 - a_t^2) (i_t * x_t), c = 8."""

    def __init__(self, d):
        super().__init__()
        self.gate = nn.Linear(d, d, bias=False)
        self.inp = nn.Linear(d, d, bias=False)
        self.conv = nn.Parameter(torch.randn(d, 1, 4) * 0.2)
        self.wr = nn.Linear(d, d)
        self.wi = nn.Linear(d, d)
        a0 = torch.rand(d) * (0.999 - 0.9) + 0.9                       # a in (0.9, 0.999)
        self.lam = nn.Parameter(torch.log(a0 / (1 - a0)))
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        g = F.gelu(self.gate(x).float())
        u = _short_conv(self.inp(x), self.conv.to(x.dtype), cache, "gf_conv").float()
        r, i = torch.sigmoid(self.wr(u.to(x.dtype)).float()), torch.sigmoid(self.wi(u.to(x.dtype)).float())
        la = 8.0 * r * F.logsigmoid(self.lam)                           # log a_t
        b = torch.sqrt((1 - torch.exp(2 * la)).clamp(min=1e-9)) * (i * u)
        h0 = None if cache is None else cache.get("gf_h")
        h0 = torch.zeros_like(u[:, 0]) if h0 is None else h0
        hs, h = _scan(la, b, h0)
        if cache is not None:
            cache["gf_h"] = h.detach()
        return self.o((g * hs).to(x.dtype))


class Mamba2(nn.Module):
    """Mamba-2 (SSD, Dao & Gu 2024): a SCALAR decay per head and step,
    h_t = exp(dt_t A_h) h_{t-1} + dt_t B_t x_t^T, y_t = C_t h_t + D x_t; computed in the
    'dual' quadratic form (like masked linear attention) for training and as a
    state recurrence for generation; gated RMSNorm output."""

    def __init__(self, d, h, ds=16):
        super().__init__()
        self.h, self.hd, self.ds = h, d // h, ds
        self.inp = nn.Linear(d, 2 * d + 2 * ds + h, bias=False)
        self.conv = nn.Parameter(torch.randn(d + 2 * ds, 1, 4) * 0.2)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1, 16, h)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.full((h,), 0.05))))
        self.Dp = nn.Parameter(torch.ones(h))
        self.norm = nn.Parameter(torch.ones(d))
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, hd, ds = self.h, self.hd, self.ds
        zxbcdt = self.inp(x)
        z, xbc, dt = zxbcdt[..., :C], zxbcdt[..., C:2 * C + 2 * ds], zxbcdt[..., -H:]
        xbc = F.silu(_short_conv(xbc, self.conv.to(x.dtype), cache, "m2_conv")).float()
        xs, Bm, Cm = xbc[..., :C].view(B, T, H, hd), xbc[..., C:C + ds], xbc[..., C + ds:]
        dt = F.softplus(dt.float() + self.dt_bias)                     # (B, T, H)
        la = dt * -self.A_log.exp()                                     # log decay
        g = la.cumsum(1)                                                # (B, T, H)
        gt = g.permute(0, 2, 1)                                         # (B, H, T)
        Lm = torch.exp((gt[..., :, None] - gt[..., None, :]).clamp(max=0)) * \
            torch.ones(T, T, device=x.device).tril()                     # (B, H, T, T)
        sc = (Cm @ Bm.transpose(-1, -2))[:, None] * Lm * dt.permute(0, 2, 1)[:, :, None, :]
        y = sc @ xs.permute(0, 2, 1, 3)                                 # (B, H, T, hd)
        S0 = None if cache is None else cache.get("m2_S")
        if S0 is not None:
            y = y + torch.exp(gt)[..., None] * (Cm[:, None] @ S0)
        if cache is not None:
            dec = torch.exp(gt[..., -1:] - gt) * dt.permute(0, 2, 1)    # (B, H, T)
            S = (Bm[:, None] * dec[..., None]).transpose(-1, -2) @ xs.permute(0, 2, 1, 3)   # (B, H, ds, hd)
            if S0 is not None:
                S = S + torch.exp(gt[..., -1])[..., None, None] * S0
            cache["m2_S"] = S.detach()
        y = y.permute(0, 2, 1, 3) + self.Dp[None, None, :, None] * xs
        y = _rmsn(y.reshape(B, T, C)) * self.norm * F.silu(z.float())
        return self.o(y.to(x.dtype))


class MLSTM(nn.Module):
    """xLSTM's mLSTM (Beck et al. 2024): a matrix memory C_t = f_t C_{t-1} + i_t v_t k_t^T
    with an exponential input gate and a normaliser n_t = f_t n_{t-1} + i_t k_t;
    h_t = o_t * (C_t q_t) / max(|n_t . q_t|, 1), stabilised in log space (m_t).
    Parallel (stabilised) form for training, the recurrence for generation."""

    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.ig = nn.Linear(d, h)
        self.fg = nn.Linear(d, h)
        nn.init.constant_(self.fg.bias, 3.0)
        self.og = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, hd = self.h, self.hd
        q, k, v = self.qkv(x).float().view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)   # (B, H, T, hd)
        k = k / math.sqrt(hd)
        it = self.ig(x).float().permute(0, 2, 1)                        # (B, H, T) log input gate
        lf = F.logsigmoid(self.fg(x).float()).permute(0, 2, 1)          # (B, H, T) log forget gate
        st = None if cache is None else cache.get("ml")
        if st is None:
            Fc = lf.cumsum(-1)
            logD = Fc[..., :, None] - Fc[..., None, :] + it[..., None, :]
            logD = logD.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=x.device).tril(), float("-inf"))
            m = logD.amax(-1, keepdim=True)                             # (B, H, T, 1)
            Cm = (q @ k.transpose(-1, -2)) * torch.exp(logD - m)
            n = torch.maximum(Cm.sum(-1, keepdim=True).abs(), torch.exp(-m))
            h = (Cm / n) @ v
            if cache is not None:                                       # final recurrent state
                wl = Fc[..., -1:] - Fc + it                             # (B, H, T)
                mT = wl.amax(-1, keepdim=True)
                w = torch.exp(wl - mT)
                cache["ml"] = ((v * w[..., None]).transpose(-1, -2) @ k,  # C: (B, H, hd_v, hd_k)
                               (k * w[..., None]).sum(2), mT[..., 0])   # n: (B, H, hd), m: (B, H)
        else:
            Cs, ns, ms = st
            outs = []
            for t in range(T):
                mt = torch.maximum(lf[..., t] + ms, it[..., t])
                fi, ii = torch.exp(lf[..., t] + ms - mt), torch.exp(it[..., t] - mt)
                Cs = fi[..., None, None] * Cs + ii[..., None, None] * (v[:, :, t, :, None] @ k[:, :, t, None, :])
                ns = fi[..., None] * ns + ii[..., None] * k[:, :, t]
                num = (Cs @ q[:, :, t, :, None]).squeeze(-1)
                den = torch.maximum((ns * q[:, :, t]).sum(-1, keepdim=True).abs(), torch.exp(-mt)[..., None])
                outs.append(num / den)
                ms = mt
            h = torch.stack(outs, 2)
            cache["ml"] = (Cs.detach(), ns.detach(), ms.detach())
        h = _rmsn(h).permute(0, 2, 1, 3).reshape(B, T, C)
        return self.o((h * torch.sigmoid(self.og(x).float())).to(x.dtype))


class TTTLinear(nn.Module):
    """TTT-Linear (Sun et al. 2024): the hidden state is the weight W of a small
    linear model, trained WHILE reading by one gradient step per token on
    |W k_t - v_t|^2 (learned per-token rate eta_t); the output is W q_t. Tokens are
    handled in mini-batches of b (all gradients of a mini-batch use the W from
    its start), which makes training parallel inside a mini-batch; generation
    keeps W, the partial update and the position in the cache."""

    def __init__(self, d, h, b=16):
        super().__init__()
        self.h, self.hd, self.b = h, d // h, b
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.eta = nn.Linear(d, h)
        nn.init.constant_(self.eta.bias, -2.0)
        self.W0 = nn.Parameter(torch.zeros(h, self.hd, self.hd))
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, hd, bs = self.h, self.hd, self.b
        q, k, v = self.qkv(x).float().view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        eta = torch.sigmoid(self.eta(x).float()).permute(0, 2, 1)       # (B, H, T)
        st = None if cache is None else cache.get("ttt")
        if st is None:
            W, G, pos = self.W0.expand(B, H, hd, hd).clone(), torch.zeros(B, H, hd, hd, device=x.device), 0
        else:
            W, G, pos = st
        outs, t = [], 0
        while t < T:
            r = pos % bs                                                # place inside the mini-batch
            n = min(bs - r, T - t)
            qc, kc, vc, ec = q[:, :, t:t + n], k[:, :, t:t + n], v[:, :, t:t + n], eta[:, :, t:t + n]
            err = (kc @ W.transpose(-1, -2) - vc) * ec[..., None]       # eta_s (W k_s - v_s), W of batch start
            att = (qc @ kc.transpose(-1, -2)).tril()                    # k_s . q_t for s <= t
            out = qc @ W.transpose(-1, -2) - (att @ err) - (qc @ G.transpose(-1, -2))
            outs.append(out)
            G = G + err.transpose(-1, -2) @ kc                          # sum eta (W k - v) k^T
            pos, t = pos + n, t + n
            if pos % bs == 0:                                           # mini-batch complete
                W, G = W - G, torch.zeros_like(G)
        if cache is not None:
            cache["ttt"] = (W.detach(), G.detach(), pos)
        hcat = torch.cat(outs, 2)
        return self.o(_rmsn(hcat).permute(0, 2, 1, 3).reshape(B, T, C).to(x.dtype))


class CausalFNet(nn.Module):
    """FNet (Lee-Thorp et al. 2021) mixes tokens with a fixed Fourier transform; the
    original is bidirectional, so for a language model it is made CAUSAL here:
    channel c accumulates its past with its own fixed frequency w_c,
    F_t = sum_{s<=t} exp(-i w_c (t-s)) x_s (exact: a phase times a cumulative sum),
    divided by sqrt(t+1); then a fixed DFT over the channels, real part.
    No learned mixing weights (only an output scale), like FNet."""

    def __init__(self, d):
        super().__init__()
        self.register_buffer("w", math.pi * torch.arange(d).float() / d)
        self.scale = nn.Parameter(torch.ones(d) * 0.5)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        st = None if cache is None else cache.get("fn")
        S0, p0 = (torch.zeros(B, C, dtype=torch.complex64, device=x.device), 0) if st is None else st
        t = torch.arange(p0, p0 + T, device=x.device).float()[:, None]
        rot = torch.polar(torch.ones_like(t * self.w), t * self.w)          # e^{i w s}
        acc = S0[:, None] + torch.cumsum(rot[None] * x.float(), 1)          # sum e^{i w s} x_s
        Ft = torch.conj(rot)[None] * acc / torch.sqrt(t + 1)[None]
        if cache is not None:
            cache["fn"] = (acc[:, -1].detach(), p0 + T)
        y = torch.fft.fft(Ft, dim=-1, norm="ortho").real
        return (y * self.scale).to(x.dtype)
