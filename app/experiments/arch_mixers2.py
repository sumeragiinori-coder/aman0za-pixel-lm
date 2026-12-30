"""Quantum-flavoured token mixers and FFNs, ideas 114-175 (2026-12-28/29 night).

They live in their own file so that the night queue, which imports arch_mixers.py,
is not touched while it runs. Each class has the same interface as the mixers in
arch_mixers.py (forward(x, cos, sin, cache) -> (B, T, d)) and replaces blk.attn.

  arch_bornmem  BornMemory  (idea 114) the past keys form a mixed state; a query reads it
                             with the Born rule |<q|k>|^2. Fixed-size state for decoding.
  arch_phasemem PhaseMemory (idea 115) keys and queries are phases; values are recalled by
                             interference, sum_j cos(phi_q - phi_k) / m, with decay.
  arch_bloch    BlochLRU    (idea 116) each channel is the coherence of a two-level system:
                             precession (phase theta) and T2 dephasing, driven by the input.
  arch_bornmem2 BornMemory p=2 (idea 117) two copies measured: weight <q|k>^4, sharper.
  swapgate      SwapGate    (idea 118) wraps any mixer; scales the readout by the swap-test
                             probability (1 + <a|b>^2) / 2 between pixel and readout.
  arch_bloch_sel SelectiveBloch (idea 119) the dephasing rate (measurement strength) is chosen
                             from the input: strong = rewrite, weak = keep.
  arch_decohere Decohere    (idea 120) recent memory interferes (quantum), older memory turns
                             into a Born-rule mixture (classical): T2 kills coherences only.
  arch_echo     SpinEcho    (idea 121) spread precession rates dephase the memory; an
                             input-driven pi pulse conjugates it and the content refocuses.
  arch_rabi     RabiDrive   (idea 122) the input sets each step's rotation angle and damping.
  arch_collapse Collapse    (idea 123) Born-rule reads with back-action: a key that has been
                             read loses weight (1 - beta P), so an item is used up once read.
  arch_photon   HierMemory  (idea 126, memo PHOTON) own chunk of 16 pixels + one summary per
                             completed earlier chunk, in one softmax.
  arch_qres     QReservoir  (idea 127, memo reservoir) small 3-qubit reservoirs with a fixed
                             random unitary; only the input coding and the readout learn.
  FFN parts (replace blk.mlp; the weights match SwiGLU's):
  ffn_mzi       InterferenceFFN n=2 (idea 124, memo "FFN as interference") Mach-Zehnder units
  ffn_tritter   InterferenceFFN n=3 (idea 125) three-port (qutrit) interferometer units
  ffn_ising     IsingFFN    (idea 128, memo Ising machine) mean-field spins relax 3 steps
  ffn_ptrace    PartialTraceFFN (idea 129) reduced density matrix of an entangled pair
  ffn_unitary   UnitaryFFN  (idea 130) learned m-mode interferometer exp(iH), interference only
  ffn_imagtime  ImagTimeFFN (idea 131) cool towards the ground state of H0 + diag(W x)
  arch_abphase  ABPhaseMemory (idea 132, user's idea 73) phase memory whose position phase is a
                             flux summed from the content (Aharonov-Bohm)
  ffn_spike     SpikeFFN    (idea 133, memo neuromorphic) leaky integrate-and-fire rates
  ffn_crossbar  CrossbarFFN (idea 134, memo in-memory) SwiGLU on 16-level noisy conductances
  ffn_hom       HOMFFN      (idea 135) two-photon (Hong-Ou-Mandel) detection probabilities
  ffn_ring / ffn_sphere EnclosedFFN (ideas 136/137, the user's idea) compute elements on a
                             circle / sphere around the observer, neighbours exchange once,
                             the observer at the centre reads the multipole moments
  ffn_mobius    MobiusFFN   (idea 138, the user's idea) the ring is twisted like a Mobius band
                             (inner face +, back face -, no seam); the observer goes once around
  ffn_mobius2/3 MobiusFFN rings=2/3 (idea 139, the user's idea) more rings, axes fanned out
  ffn_gravdark  GravDarkFFN (idea 140, the user's idea) bodies bound by graviton exchange
                             (attractive only) and an invisible dark-matter halo, read through
                             the visible states and their lensing shifts
  arch_gravdark GravDarkMixer (idea 141) pixels as bodies in a latent spacetime, gathered by
                             their pull, plus a dark-matter halo per head
  ffn_fock      FockFFN     (idea 142) photon-number (Poisson) distributions of coherent states
  ffn_berry     BerryFFN    (idea 143, user's idea 71) Pancharatnam-Berry phase of qubit loops
  ffn_fermi     FermiFFN    (idea 144) two fermions: Pauli anti-bunching (twin of ffn_hom)
  arch_hawking  HawkingMemory (idea 145) scrambling black holes read only through radiation
  arch_shor     ShorMixer   (idea 146) causal windowed Fourier magnitudes: period finding
  ffn_tunnel    TunnelFFN   (idea 147, user's idea 74) exact rectangular-barrier transmission
  arch_neutrino NeutrinoMixer (idea 148, the user's idea) pixels emit neutrinos that cross the
                             sequence nearly unattenuated, oscillate in flavour (3x3 density
                             matrices, PMNS mixing) and are detected weakly later
  ffn_neutralino NeutralinoFFN (idea 149, the user's idea) the lightest state of a 4x4
                             bino-wino-higgsino mass matrix: mass and composition (Majorana)
  ffn_skyrmion  SkyrmionFFN (idea 150, the user's idea) 4x4 spin tori: topological charge
                             density, the integer winding Q and the exchange energy
  arch_dicke    DickeMixer  (idea 151) superradiance: coherent |S|^2 minus incoherent N
  ffn_bcs       BCSFFN      (idea 152) each unit solves its BCS gap equation
  ffn_qaoa      QAOAFFN     (idea 153) one exact QAOA layer on 4 qubits
  ffn_anyon     AnyonFFN    (idea 154, user's idea 71) soft braids of Fibonacci anyons
  ffn_grover    GroverFFN   (idea 155) amplitude amplification over 16 soft-marked items
  ffn_hadron    HadronFFN   (idea 156, the user's idea) colour-singlet probabilities of ordinary
                             and exotic hadrons (tetra/pentaquark, hybrid, glueballs)
  arch_baryon   BaryonMixer (idea 157) pixels as quarks: three-pixel colour singlets
                             det(q_s, q_u, q_t) plus a meson channel
  ffn_polariton PolaritonFFN (idea 158, the user's idea) exciton-photon anticrossing branches
  arch_magnon   MagnonMixer (idea 159) the past arrives as a spin-wave packet (quantum-walk
                             amplitudes on a chain, light-cone front)
  ffn_exciton   ExcitonFFN  (idea 160) electron-hole bound state: distance distribution, energy
  arch_mipt     MIPTMixer   (idea 163) scramble + measure with learned rate p (averaged channel)
  ffn_mbl       MBLFFN      (idea 164) disordered chains: learned W chooses memory or mixing
  ffn_darwin    DarwinFFN   (idea 165) only what many environment fragments agree on is read
  arch_tcrystal TimeCrystalMixer (idea 166) subharmonic beats (period 2, 3, 4) along the sequence
  arch_ctime    ComplexTimeAttention (idea 169) weights e^{(eps + i) q.k}, keys can cancel
  ffn_superpose SuperposeFFN (idea 172) SwiGLU branches with signed Born-normalised amplitudes
  arch_pathint  PathIntegralMixer (idea 175) sum over all walker paths through the pixels between

Check: python experiments/test_arch2.py
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from experiments.arch_mixers import _rmsn, _short_conv
from pixellm.model import apply_rope

ARCHS2 = ("arch_bornmem", "arch_phasemem", "arch_bloch", "arch_bornmem2", "arch_bloch_sel",
          "arch_decohere", "arch_echo", "arch_rabi", "arch_collapse", "arch_photon", "arch_qres", "arch_abphase",
          "arch_gravdark", "arch_hawking", "arch_shor", "arch_neutrino", "arch_dicke", "arch_baryon",
          "arch_magnon", "arch_mipt", "arch_tcrystal", "arch_ctime", "arch_pathint")
WRAPS2 = ("swapgate",)


def _ckpt(mod, fn, *args):
    """fn(*args), recomputed in backward while training (the iterative parts keep every
    step's tensors otherwise: GBs at batch 16 x 512, mem_arch2.py)."""
    if mod.training and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _causal(T, device):
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()


def _tpow(x, p):
    """x^(x)2p flattened: <_tpow(q), _tpow(k)> = <q, k>^(2p)."""
    g = (x[..., :, None] * x[..., None, :]).flatten(-2)
    f = g
    for _ in range(p - 1):
        f = (f[..., :, None] * g[..., None, :]).flatten(-2)
    return f


class BornMemory(nn.Module):
    """Idea 114. Each past key k_s is a state |k^_s> with weight |k_s|^2, so the memory is
    the mixed state rho_t = sum_{s<=t} |k_s|^2 |k^_s><k^_s| (tied to the values). The query
    is a unit vector |q_t>, and every value is read with the Born-rule probability
    <q_t|k_s>^2 (the overlap squared), normalised over the past:
        y_t = sum_s <q_t|k_s>^2 v_s / sum_s <q_t|k_s>^2.
    <q|k>^2 = <q (x) q, k (x) k>, so it is linear attention with the feature k (x) k:
    decoding keeps S = sum (k (x) k) v^T and z = sum k (x) k (dk^2 x hd per head), whatever
    the length. The full pass uses the same weights in the quadratic form (exact)."""

    def __init__(self, d, h, dk=16, p=1):
        super().__init__()
        self.h, self.hd, self.dk, self.p = h, d // h, dk, p          # p copies (idea 117)
        self.conv = nn.Parameter(torch.randn(d, 1, 4) * 0.2)
        self.q = nn.Linear(d, h * dk, bias=False)
        self.k = nn.Linear(d, h * dk, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, dk = self.h, self.dk
        u = _short_conv(x, self.conv.to(x.dtype), cache, "bm_conv")
        q = F.normalize(self.q(u).float().view(B, T, H, dk), dim=-1).transpose(1, 2)   # |q>
        k = (self.k(u).float() / math.sqrt(dk)).view(B, T, H, dk).transpose(1, 2)
        v = self.v(x).float().view(B, T, H, self.hd).transpose(1, 2)
        w = (q @ k.transpose(-1, -2)).pow(2 * self.p) * _causal(T, x.device)          # Born weights
        num, den = w @ v, w.sum(-1, keepdim=True)
        st = None if cache is None else cache.get("bm")
        dt = torch.float64 if self.p > 1 else torch.float32       # dk^(2p) terms: sum in fp64
        if st is not None:
            S, z = st
            fq = _tpow(q.to(dt), self.p)                                               # q^(x)2p
            num = num + (fq @ S).float()
            den = den + (fq @ z[..., None]).float()
        if cache is not None:
            fk = _tpow(k.to(dt), self.p)
            S1, z1 = fk.transpose(-1, -2) @ v.to(dt), fk.sum(2)
            cache["bm"] = ((S1, z1) if st is None else (st[0] + S1, st[1] + z1))
            cache["bm"] = tuple(a.detach() for a in cache["bm"])
        o = num / (den + 1e-6)
        o = _rmsn(o).transpose(1, 2).reshape(B, T, C)
        return self.o((o * F.silu(self.g(x).float())).to(x.dtype))


class PhaseMemory(nn.Module):
    """Idea 115. Keys and queries are m phases per head, phi = W x + omega * t (omega fixed,
    geometric like RoPE, so the same memory can be asked by content and by position).
    A value is recalled by interference: the weight is
        w_ts = gamma^(t-s) * (1/m) sum_j cos(phi_q[t,j] - phi_k[s,j]),
    which is 1 when all phases agree and averages to about 0 for unrelated phases
    (holographic memory). With the feature [cos phi, sin phi] / sqrt(m) it is a linear
    attention with a decay gamma per head, as in RetNet, so decoding keeps a fixed state."""

    def __init__(self, d, h, m=32):
        super().__init__()
        self.h, self.hd, self.m = h, d // h, m
        self.q = nn.Linear(d, h * m, bias=False)
        self.k = nn.Linear(d, h * m, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.register_buffer("omega", 1.0 / (10000 ** (torch.arange(m).float() / m)))
        gam = 1 - torch.exp(torch.linspace(math.log(1 / 32), math.log(1 / 512), h))
        self.register_buffer("gamma", gam)

    def _feat(self, phi):
        return torch.cat([torch.cos(phi), torch.sin(phi)], -1) / math.sqrt(self.m)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, m = self.h, self.m
        p0 = 0 if cache is None else cache.get("pm_t", 0)
        t = torch.arange(p0, p0 + T, device=x.device).float()
        pos = (t[:, None] * self.omega)[None, None]                                  # (1,1,T,m)
        fq = self._feat(self.q(x).float().view(B, T, H, m).transpose(1, 2) + pos)
        fk = self._feat(self.k(x).float().view(B, T, H, m).transpose(1, 2) + pos)
        v = self.v(x).float().view(B, T, H, self.hd).transpose(1, 2)
        lg = torch.log(self.gamma)[None, :, None, None]
        r = torch.arange(T, device=x.device).float()
        D = torch.exp((r[:, None] - r[None, :]).clamp(min=0) * lg) * _causal(T, x.device)
        o = (fq @ fk.transpose(-1, -2) * D) @ v
        S0 = None if cache is None else cache.get("pm")
        if S0 is not None:
            o = o + torch.exp((r + 1)[None, None, :, None] * lg) * (fq @ S0)
        if cache is not None:
            S = (fk * torch.exp((T - 1 - r)[None, None, :, None] * lg)).transpose(-1, -2) @ v
            if S0 is not None:
                S = S + torch.exp(T * lg) * S0
            cache["pm"], cache["pm_t"] = S.detach(), p0 + T
        o = _rmsn(o).transpose(1, 2).reshape(B, T, C)
        return self.o((o * F.silu(self.g(x).float())).to(x.dtype))


def _lti_scan(loglam, b, h0, L=32):
    """h_t = lam * h_{t-1} + b_t with a fixed complex lam per channel (|lam| < 1).
    loglam: (n,) complex; b: (B, T, n) complex; h0: (B, n). Each chunk uses the kernel
    lam^(t-s) for s <= t, whose exponent has a real part <= 0 (no overflow)."""
    hs = []
    h = h0
    for c0 in range(0, b.shape[1], L):
        bc = b[:, c0:c0 + L]
        n = bc.shape[1]
        r = torch.arange(n, device=b.device)
        dt = r[:, None] - r[None, :]
        K = torch.exp(dt.clamp(min=0)[..., None] * loglam) * (dt >= 0)[..., None]     # (t, s, n)
        hc = torch.einsum("tsn,bsn->btn", K, bc) + torch.exp((r + 1)[:, None] * loglam)[None] * h[:, None]
        hs.append(hc)
        h = hc[:, -1]
    return torch.cat(hs, 1), h


class BlochLRU(nn.Module):
    """Idea 116. Channel c is the coherence rho_01 of a two-level system under the Bloch
    equations: it precesses with the phase theta_c per step (H = theta sigma_z / 2) and
    dephases with the rate nu_c (T2), and the input drives it:
        h_t = exp(-nu + i theta) h_{t-1} + sqrt(1 - |lam|^2) * (B x_t),   y = W [Re h, Im h]
    (Re h, Im h ~ <sigma_x>, <sigma_y>). The same recurrence as the LRU of Orvieto et al.
    2023 (complex diagonal, |lam| in [0.9, 0.999], theta in [0, pi/10] at the start).
    A short conv and an output gate as in the other mixers."""

    def __init__(self, d, n=None):
        super().__init__()
        n = n or d
        self.conv = nn.Parameter(torch.randn(d, 1, 4) * 0.2)
        self.inp = nn.Linear(d, 2 * n, bias=False)
        r = torch.rand(n) * (0.999 ** 2 - 0.9 ** 2) + 0.9 ** 2                       # |lam|^2
        self.nu_log = nn.Parameter(torch.log(-0.5 * torch.log(r)))                    # nu = exp(nu_log)
        self.theta = nn.Parameter(torch.rand(n) * math.pi / 10)
        self.out = nn.Linear(2 * n, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        u = _short_conv(x, self.conv.to(x.dtype), cache, "bl_conv")
        br, bi = self.inp(u).float().chunk(2, -1)
        nu = torch.exp(self.nu_log)
        loglam = torch.complex(-nu, self.theta)
        norm = torch.sqrt((1 - torch.exp(-2 * nu)).clamp(min=1e-9))
        b = torch.complex(br, bi) * norm
        h0 = None if cache is None else cache.get("bl_h")
        h0 = torch.zeros_like(b[:, 0]) if h0 is None else h0
        hs, h = _lti_scan(loglam, b, h0)
        if cache is not None:
            cache["bl_h"] = h.detach()
        y = self.out(torch.cat([hs.real, hs.imag], -1))
        return (y * F.silu(self.g(x).float())).to(x.dtype)


def _sel_scan(nu, theta, b, h, L=16):
    """h_t = exp(-nu_t + i theta) h_{t-1} + b_t. nu: (B, T, n) >= 0, theta: (n,), b: (B, T, n)
    complex, h: (B, n). Chunks use exp(c_t - c_s) e^{i theta (t - s)} for s <= t, c = cumsum(-nu)."""
    hs = []
    for c0 in range(0, b.shape[1], L):
        c = (-nu[:, c0:c0 + L]).cumsum(1)
        n = c.shape[1]
        r = torch.arange(n, device=b.device)
        dt = r[:, None] - r[None, :]
        keep = (dt >= 0)[None, :, :, None]
        mag = torch.exp((c[:, :, None] - c[:, None, :]).masked_fill(~keep, float("-inf")))
        K = torch.polar(mag, (dt.clamp(min=0)[..., None] * theta).expand_as(mag))
        carry = torch.polar(torch.exp(c), ((r + 1)[:, None] * theta).expand_as(c))
        hc = torch.einsum("btsn,bsn->btn", K, b[:, c0:c0 + L]) + carry * h[:, None]
        hs.append(hc)
        h = hc[:, -1]
    return torch.cat(hs, 1), h


class SelectiveBloch(nn.Module):
    """Idea 119. BlochLRU whose dephasing rate depends on the input, nu_t = softplus(W x_t + b):
    a strong measurement dephases fast and wipes the coherence (rewrite), a weak one lets the
    channel keep precessing (keep). The phase theta stays fixed per channel, so
        h_t = exp(-nu_t + i theta) h_{t-1} + sqrt(1 - exp(-2 nu_t)) (B x_t).
    Chunks of 16 use exp(c_t - c_s) e^{i theta (t - s)} for s <= t (c = cumsum(-nu)), whose
    real exponent is never positive."""

    def __init__(self, d, n=None):
        super().__init__()
        n = n or d
        self.conv = nn.Parameter(torch.randn(d, 1, 4) * 0.2)
        self.inp = nn.Linear(d, 2 * n, bias=False)
        self.wnu = nn.Linear(d, n, bias=False)
        nn.init.normal_(self.wnu.weight, std=0.02)
        r = torch.rand(n) * (0.999 - 0.9) + 0.9                                      # |lam| at start
        self.bnu = nn.Parameter(torch.log(torch.expm1(-torch.log(r))))               # softplus^-1(nu0)
        self.theta = nn.Parameter(torch.rand(n) * math.pi / 10)
        self.out = nn.Linear(2 * n, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        u = _short_conv(x, self.conv.to(x.dtype), cache, "bs_conv")
        br, bi = self.inp(u).float().chunk(2, -1)
        nu = F.softplus(self.wnu(u).float() + self.bnu)                              # (B, T, n)
        b = torch.complex(br, bi) * torch.sqrt((1 - torch.exp(-2 * nu)).clamp(min=1e-9))
        h = None if cache is None else cache.get("bs_h")
        h = torch.zeros_like(b[:, 0]) if h is None else h
        hs, h = _ckpt(self, _sel_scan, nu, self.theta, b, h)          # 5.6 GB kept otherwise
        if cache is not None:
            cache["bs_h"] = h.detach()
        y = self.out(torch.cat([hs.real, hs.imag], -1))
        return (y * F.silu(self.g(x).float())).to(x.dtype)


class SwapGate(nn.Module):
    """Idea 118. Wraps any mixer. The swap test on two states |a>, |b> leaves the ancilla in
    0 with probability (1 + <a|b>^2) / 2. Here |a> comes from the pixel's own input and |b>
    from what the mixer read out (per head, unit vectors of size 16); the readout is scaled
    by that probability, so a readout that agrees with the pixel passes in full and one that
    does not is halved (never shut). Purely per position: causality is the inner mixer's."""

    def __init__(self, inner, d, h, dg=16):
        super().__init__()
        self.inner, self.h, self.dg = inner, h, dg
        self.a = nn.Linear(d, h * dg, bias=False)
        self.b = nn.Linear(d, h * dg, bias=False)

    def forward(self, x, cos, sin, cache=None):
        m = self.inner(x, cos, sin, cache)
        B, T, C = m.shape
        a = F.normalize(self.a(x).float().view(B, T, self.h, self.dg), dim=-1)
        b = F.normalize(self.b(m).float().view(B, T, self.h, self.dg), dim=-1)
        p = (1 + (a * b).sum(-1).pow(2)) / 2                                          # (B, T, h)
        return (m.float().view(B, T, self.h, -1) * p[..., None]).view(B, T, C).to(x.dtype)


class Decohere(nn.Module):
    """Idea 120 (no prior work known). A memory that is quantum while recent and turns
    classical as it ages, as a qubit's coherences (off-diagonal) die with T2 while its
    populations (diagonal) stay. The weight of a past value is
        w_ts = gamma^(t-s) C_ts + (1 - gamma^(t-s)) P_ts,
    C = (1/m) sum cos(phi_q - phi_k) (interference, can cancel; as PhaseMemory) and
    P = <q^|k>^2 (Born rule, never negative; as BornMemory). Every term is a linear attention,
    so decoding keeps three fixed-size states (C decayed, P whole, P decayed)."""

    def __init__(self, d, h, m=32, dk=16):
        super().__init__()
        self.h, self.hd, self.m, self.dk = h, d // h, m, dk
        self.pq = nn.Linear(d, h * m, bias=False)
        self.pk = nn.Linear(d, h * m, bias=False)
        self.q = nn.Linear(d, h * dk, bias=False)
        self.k = nn.Linear(d, h * dk, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.register_buffer("omega", 1.0 / (10000 ** (torch.arange(m).float() / m)))
        gam = 1 - torch.exp(torch.linspace(math.log(1 / 16), math.log(1 / 256), h))
        self.register_buffer("gamma", gam)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, m, dk = self.h, self.m, self.dk
        p0 = 0 if cache is None else cache.get("dc_t", 0)
        t = torch.arange(p0, p0 + T, device=x.device).float()
        pos = (t[:, None] * self.omega)[None, None]
        feat = lambda phi: torch.cat([torch.cos(phi), torch.sin(phi)], -1) / math.sqrt(m)  # noqa: E731
        cq = feat(self.pq(x).float().view(B, T, H, m).transpose(1, 2) + pos)
        ck = feat(self.pk(x).float().view(B, T, H, m).transpose(1, 2) + pos)
        q = F.normalize(self.q(x).float().view(B, T, H, dk), dim=-1).transpose(1, 2)
        k = (self.k(x).float() / math.sqrt(dk)).view(B, T, H, dk).transpose(1, 2)
        v = self.v(x).float().view(B, T, H, self.hd).transpose(1, 2)
        lg = torch.log(self.gamma)[None, :, None, None]
        r = torch.arange(T, device=x.device).float()
        mask = _causal(T, x.device)
        D = torch.exp((r[:, None] - r[None, :]).clamp(min=0) * lg) * mask
        P = (q @ k.transpose(-1, -2)).pow(2) * mask
        w = D * (cq @ ck.transpose(-1, -2)) + (mask.float() - D) * P
        o = w @ v
        st = None if cache is None else cache.get("dc")
        fq = _tpow(q, 1)
        if st is not None:
            Sc, Sp, Spd = st
            carry = torch.exp((r + 1)[None, None, :, None] * lg)
            o = o + carry * (cq @ Sc) + fq @ Sp - carry * (fq @ Spd)
        if cache is not None:
            dec = torch.exp((T - 1 - r)[None, None, :, None] * lg)
            fk = _tpow(k, 1)
            Sc, Sp, Spd = (ck * dec).transpose(-1, -2) @ v, fk.transpose(-1, -2) @ v, (fk * dec).transpose(-1, -2) @ v
            if st is not None:
                g = torch.exp(T * lg)
                Sc, Sp, Spd = Sc + g * st[0], Sp + st[1], Spd + g * st[2]
            cache["dc"], cache["dc_t"] = (Sc.detach(), Sp.detach(), Spd.detach()), p0 + T
        o = _rmsn(o).transpose(1, 2).reshape(B, T, C)
        return self.o((o * F.silu(self.g(x).float())).to(x.dtype))


def _affine2_scan(A, b, h0, L=32):
    """h_t = A_t h_{t-1} + b_t with a 2x2 real matrix per channel.
    A: (B, T, n, 2, 2), b: (B, T, n, 2), h0: (B, n, 2). Inside each chunk of L steps the maps
    are composed by doubling (Hillis-Steele, log2 L rounds); chunks are chained in order."""
    hs = []
    h = h0
    for c0 in range(0, b.shape[1], L):
        Ac, bc = A[:, c0:c0 + L], b[:, c0:c0 + L]
        n = bc.shape[1]
        k = 1
        while k < n:
            bc = torch.cat([bc[:, :k], (Ac[:, k:] @ bc[:, :-k, ..., None])[..., 0] + bc[:, k:]], 1)
            Ac = torch.cat([Ac[:, :k], Ac[:, k:] @ Ac[:, :-k]], 1)
            k *= 2
        hc = (Ac @ h[:, None, ..., None])[..., 0] + bc
        hs.append(hc)
        h = hc[:, -1]
    return torch.cat(hs, 1), h


class SpinEcho(nn.Module):
    """Idea 121 (no prior work known in sequence models). Channels are coherences with
    spread-out precession rates theta_c (inhomogeneous broadening, as in a spin ensemble):
    their sum dephases, which looks like forgetting. An input-driven pi pulse of strength
    p_t in [0, 1] mixes the state with its complex conjugate, z -> (1 - p) z + p conj(z);
    a full pulse reverses every channel's phase, so the dephased sum refocuses (an echo)
    as many steps after the pulse as it had dephased before it: a way to bring back old
    content at a predictable later time. In real form z = (x, y), conj = diag(1, -1), so
    h_t = e^{-nu} R(theta) diag(1, 1 - 2 p_t) h_{t-1} + sqrt(1 - e^{-2 nu}) (B x_t),
    an affine recurrence with 2x2 maps, scanned exactly by _affine2_scan.
    p starts near 0 (bias -4), so it starts as BlochLRU with theta spread over [0, pi]."""

    def __init__(self, d, n=None):
        super().__init__()
        n = n or d // 2
        self.conv = nn.Parameter(torch.randn(d, 1, 4) * 0.2)
        self.inp = nn.Linear(d, 2 * n, bias=False)
        self.pulse = nn.Linear(d, n)
        nn.init.normal_(self.pulse.weight, std=0.02)
        nn.init.constant_(self.pulse.bias, -4.0)
        r = torch.rand(n) * (0.999 ** 2 - 0.95 ** 2) + 0.95 ** 2
        self.nu_log = nn.Parameter(torch.log(-0.5 * torch.log(r)))
        self.theta = nn.Parameter(torch.rand(n) * math.pi)                          # broad spread
        self.out = nn.Linear(2 * n, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        u = _short_conv(x, self.conv.to(x.dtype), cache, "se_conv")
        bxy = self.inp(u).float()
        B, T, _ = bxy.shape
        nu = torch.exp(self.nu_log)
        b = torch.stack(bxy.chunk(2, -1), -1) * torch.sqrt((1 - torch.exp(-2 * nu)).clamp(min=1e-9))[:, None]
        s = 1 - 2 * torch.sigmoid(self.pulse(u).float())                              # 1 - 2p, (B, T, n)
        e, c, sn = torch.exp(-nu), torch.cos(self.theta), torch.sin(self.theta)
        A = torch.stack([torch.stack([e * c + 0 * s, -e * sn * s], -1),
                         torch.stack([e * sn + 0 * s, e * c * s], -1)], -2)          # (B, T, n, 2, 2)
        h = None if cache is None else cache.get("se_h")
        h = torch.zeros(B, b.shape[2], 2, device=x.device) if h is None else h
        hs, h = _affine2_scan(A, b, h)
        if cache is not None:
            cache["se_h"] = h.detach()
        y = self.out(hs.transpose(-1, -2).reshape(B, T, -1))
        return (y * F.silu(self.g(x).float())).to(x.dtype)


class RabiDrive(nn.Module):
    """Idea 122 (no prior work known in this form). As SpinEcho's channels, but the input
    drives both the rotation and the damping of each step, as a detuned Rabi drive sets how
    fast a two-level system turns: phi_t = theta_c + (pi/4) tanh(W_phi x_t) and
    nu_t = softplus(W_nu x_t + b). h_t = e^{-nu_t} R(phi_t) h_{t-1} + sqrt(1 - e^{-2 nu_t}) B x_t
    (idea 119 chooses only the damping; this also chooses the angle)."""

    def __init__(self, d, n=None):
        super().__init__()
        n = n or d // 2
        self.conv = nn.Parameter(torch.randn(d, 1, 4) * 0.2)
        self.inp = nn.Linear(d, 2 * n, bias=False)
        self.wphi = nn.Linear(d, n, bias=False)
        self.wnu = nn.Linear(d, n, bias=False)
        for w in (self.wphi, self.wnu):
            nn.init.normal_(w.weight, std=0.02)
        r = torch.rand(n) * (0.999 - 0.9) + 0.9
        self.bnu = nn.Parameter(torch.log(torch.expm1(-torch.log(r))))
        self.theta = nn.Parameter(torch.rand(n) * math.pi / 4)
        self.out = nn.Linear(2 * n, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        u = _short_conv(x, self.conv.to(x.dtype), cache, "rb_conv")
        bxy = self.inp(u).float()
        B, T, _ = bxy.shape
        nu = F.softplus(self.wnu(u).float() + self.bnu)
        phi = self.theta + (math.pi / 4) * torch.tanh(self.wphi(u).float())
        e = torch.exp(-nu)
        A = torch.stack([torch.stack([e * phi.cos(), -e * phi.sin()], -1),
                         torch.stack([e * phi.sin(), e * phi.cos()], -1)], -2)
        b = torch.stack(bxy.chunk(2, -1), -1) * torch.sqrt((1 - e * e).clamp(min=1e-9))[..., None]
        h = None if cache is None else cache.get("rb_h")
        h = torch.zeros(B, b.shape[2], 2, device=x.device) if h is None else h
        hs, h = _affine2_scan(A, b, h)
        if cache is not None:
            cache["rb_h"] = h.detach()
        y = self.out(hs.transpose(-1, -2).reshape(B, T, -1))
        return (y * F.silu(self.g(x).float())).to(x.dtype)


class Collapse(nn.Module):
    """Idea 123 (no prior work known). A Born-rule memory whose reads have back-action, as a
    weak measurement (Lueders rule) disturbs the state it reads. Keys are pure states |k^_s>;
    a query at time u reads key s with P_us = <q^_u|k^_s>^2 and leaves it with the share
    (1 - beta P_us) of its weight. So at time t key s weighs
        a_ts = prod_{s < u < t} (1 - beta P_us),   y_t = sum a_ts P_ts v_s / sum a_ts P_ts,
    and an item that has been read is used up (good for reading a list out once, in order).
    beta in (0, 1) per head, learned. Quadratic like attention; the decode cache keeps the
    keys, the values and each key's log a."""

    def __init__(self, d, h, dk=16):
        super().__init__()
        self.h, self.hd, self.dk = h, d // h, dk
        self.q = nn.Linear(d, h * dk, bias=False)
        self.k = nn.Linear(d, h * dk, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.beta_logit = nn.Parameter(torch.linspace(-3.0, 0.0, h))

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, dk = self.h, self.dk
        q = F.normalize(self.q(x).float().view(B, T, H, dk), dim=-1).transpose(1, 2)
        k = F.normalize(self.k(x).float().view(B, T, H, dk), dim=-1).transpose(1, 2)
        v = self.v(x).float().view(B, T, H, self.hd).transpose(1, 2)
        beta = torch.sigmoid(self.beta_logit)[None, :, None, None]
        st = None if cache is None else cache.get("cl")
        if st is not None:                                         # past keys first, then these
            k0, v0, la0 = st
            k, v = torch.cat([k0, k], 2), torch.cat([v0, v], 2)
        S, P0 = k.shape[2], k.shape[2] - T
        P = (q @ k.transpose(-1, -2)).pow(2)                       # (B, H, T, S)
        qi = torch.arange(P0, P0 + T, device=x.device)[:, None]
        ki = torch.arange(S, device=x.device)[None, :]
        past = ki <= qi
        M = torch.log1p(-beta * P) * (ki < qi)                     # back-action of query u on key s
        la = M.cumsum(2) - M                                       # sum over earlier queries of this call
        if st is not None:
            la = la + F.pad(la0, (0, T))[:, :, None, :]
        w = torch.exp(la) * P * past
        o = (w @ v) / (w.sum(-1, keepdim=True) + 1e-6)
        if cache is not None:
            la_end = M.sum(2) + (F.pad(la0, (0, T)) if st is not None else 0)
            cache["cl"] = (k.detach(), v.detach(), la_end.detach())
        o = _rmsn(o).transpose(1, 2).reshape(B, T, C)
        return self.o((o * F.silu(self.g(x).float())).to(x.dtype))


# =========================================================================== FFN parts (ideas 124-129)
class InterferenceFFN(nn.Module):
    """Ideas 124 (n=2) and 125 (n=3), from the user's memo of 2026-12-15: "make the FFN a place
    where pieces of information interfere and create new features" instead of SwiGLU.
    Each of m units is an n-port interferometer: the input sets the amplitudes a_k and the
    phases phi_k (phi_0 = 0) of n paths, z_k = a_k e^{i phi_k}; a balanced multiport beam
    splitter (the n x n DFT: a 50/50 splitter for n = 2, a tritter for n = 3) mixes them and
    each port's intensity |sum_k F_jk z_k|^2 is read with the mean over ports taken away
    (balanced detection), which leaves only the interference terms a_k a_l cos(phi_k - phi_l
    + const). The features are products made by interference, not by a gate.
    m is chosen so the weights match SwiGLU's 3 d d_ff."""

    def __init__(self, d, d_ff, n=2):
        super().__init__()
        self.n = n
        self.m = m = max(1, round(3 * d_ff / (3 * n - 1)))
        self.amp = nn.Linear(d, n * m, bias=False)
        self.phase = nn.Linear(d, (n - 1) * m, bias=False)
        self.out = nn.Linear(n * m, d, bias=False)
        j = torch.arange(n).float()
        ang = 2 * math.pi * j[:, None] * j[None, :] / n
        self.register_buffer("Fr", torch.cos(ang) / math.sqrt(n))
        self.register_buffer("Fi", torch.sin(ang) / math.sqrt(n))

    def forward(self, x):
        sh = x.shape[:-1]
        a = self.amp(x).float().view(*sh, self.n, self.m)
        ph = self.phase(x).float().view(*sh, self.n - 1, self.m)
        ph = torch.cat([torch.zeros_like(ph[..., :1, :]), ph], -2)
        zr, zi = a * torch.cos(ph), a * torch.sin(ph)
        outr = torch.einsum("jk,...km->...jm", self.Fr, zr) - torch.einsum("jk,...km->...jm", self.Fi, zi)
        outi = torch.einsum("jk,...km->...jm", self.Fr, zi) + torch.einsum("jk,...km->...jm", self.Fi, zr)
        inten = outr ** 2 + outi ** 2
        bal = inten - inten.mean(-2, keepdim=True)                 # interference only
        return self.out(bal.flatten(-2).to(x.dtype))


class IsingFFN(nn.Module):
    """Idea 128, from the memo of 2026-12-12 (Ising machine as a compute substrate). Each
    position runs a small mean-field Ising machine: spins s in (-1, 1), fields h = W x, a
    learned symmetric coupling J with zero diagonal, K = 3 relaxation steps
    s <- tanh(beta (h + J s)), starting from s = tanh(beta h); the output reads the settled
    spins. Per position only, so it cannot leak across time. m = -d + sqrt(d^2 + 3 d d_ff)
    makes the weights (2 d m + m^2) match SwiGLU."""

    def __init__(self, d, d_ff, steps=3):
        super().__init__()
        m = max(1, int(-d + math.sqrt(d * d + 3 * d * d_ff)))
        self.steps = steps
        self.h = nn.Linear(d, m, bias=True)
        self.W = nn.Parameter(torch.randn(m, m) * (0.5 / math.sqrt(m)))
        self.beta = nn.Parameter(torch.ones(1))
        self.out = nn.Linear(m, d, bias=False)

    def forward(self, x):
        h = self.h(x).float()
        J = (self.W + self.W.T) / 2
        J = J - torch.diag(torch.diagonal(J))
        s = torch.tanh(self.beta * h)
        for _ in range(self.steps):
            s = torch.tanh(self.beta * (h + s @ J))
        return self.out(s.to(x.dtype))


class PartialTraceFFN(nn.Module):
    """Idea 129 (no prior work known). The input makes a pure state of two subsystems,
    |psi> = sum_ij M_ij |i>_A |j>_B with M = reshape(W x, (a, b)); the output reads the reduced
    density matrix of A, rho_A = Tr_B |psi><psi| = M M^T / b (its upper triangle, a(a+1)/2
    numbers). rho_A only depends on how A is entangled with B: the products of features are
    summed over the traced-out B, a quadratic interaction like SwiGLU's but symmetric and
    basis-free in B."""

    def __init__(self, d, d_ff, a=None, b=None):
        super().__init__()
        if a is None:                                   # match 3 d d_ff: d a b + d a (a+1)/2
            a = max(2, int(math.sqrt(3 * d_ff) * 1.2))
            b = max(2, round((3 * d_ff - a * (a + 1) / 2) / a))
        self.a, self.b = a, b
        self.w = nn.Linear(d, a * b, bias=False)
        iu = torch.triu_indices(a, a)
        self.register_buffer("iu0", iu[0])
        self.register_buffer("iu1", iu[1])
        self.out = nn.Linear(iu.shape[1], d, bias=False)

    def forward(self, x):
        M = self.w(x).float().view(*x.shape[:-1], self.a, self.b)
        rho = M @ M.transpose(-1, -2) / self.b
        return self.out(rho[..., self.iu0, self.iu1].to(x.dtype))


# =========================================================================== more mixers (126, 127)
class HierMemory(nn.Module):
    """Idea 126, from the memo of 2026-12-15 on PHOTON (Ichikawa et al., arXiv:2512.20687):
    the pixels are grouped into chunks of K; a pixel attends to the pixels of its own chunk
    (causally, with RoPE) and to one summary per completed earlier chunk (the mean key and
    value of that chunk, without RoPE), in one softmax. A chunk's summary becomes visible once
    the chunk is complete. The decode cache keeps the past keys and values (exact, not yet
    the compressed form PHOTON uses for speed)."""

    def __init__(self, d, h, K=16):
        super().__init__()
        self.h, self.hd, self.K = h, d // h, K
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, hd, K = self.h, self.hd, self.K
        q, k, v = self.qkv(x).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = q.float(), k.float(), v.float()
        qr, kr = apply_rope(q, cos, sin).float(), apply_rope(k, cos, sin).float()
        st = None if cache is None else cache.get("hm")
        if st is not None:
            kr = torch.cat([st[0], kr], 2)
            k = torch.cat([st[1], k], 2)
            v = torch.cat([st[2], v], 2)
        if cache is not None:
            cache["hm"] = (kr.detach(), k.detach(), v.detach())
        S = k.shape[2]
        p0 = S - T
        ti = torch.arange(p0, p0 + T, device=x.device)
        si = torch.arange(S, device=x.device)
        local = (si[None] <= ti[:, None]) & (si[None] // K == ti[:, None] // K)
        nc = (S + K - 1) // K
        cid = si // K
        cnt = torch.zeros(nc, device=x.device).index_add_(0, cid, torch.ones(S, device=x.device))
        kc = torch.zeros(B, H, nc, hd, device=x.device).index_add_(2, cid, k) / cnt[:, None]
        vc = torch.zeros(B, H, nc, hd, device=x.device).index_add_(2, cid, v) / cnt[:, None]
        coarse = torch.arange(nc, device=x.device)[None] < (ti[:, None] // K)
        sl = (qr @ kr.transpose(-1, -2)) / math.sqrt(hd)
        sc = (q @ kc.transpose(-1, -2)) / math.sqrt(hd)
        sall = torch.cat([sl.masked_fill(~local, float("-inf")), sc.masked_fill(~coarse, float("-inf"))], -1)
        w = torch.softmax(sall, -1)
        o = w[..., :S] @ v + w[..., S:] @ vc
        return self.o(o.transpose(1, 2).reshape(B, T, C).to(x.dtype))


def _haar(n, g, seed):
    gen = torch.Generator().manual_seed(seed)
    z = torch.complex(torch.randn(g, n, n, generator=gen), torch.randn(g, n, n, generator=gen))
    qm, r = torch.linalg.qr(z)
    dg = torch.diagonal(r, dim1=-2, dim2=-1)
    return qm * (dg / dg.abs())[:, None, :]


class QReservoir(nn.Module):
    """Idea 127, from the memo of 2026-12-12 (physical reservoir computing). G small quantum
    reservoirs of nq = 3 qubits (8 amplitudes) with a FIXED random unitary U (Haar, never
    trained). Each step the input writes phases on the basis states and the reservoir evolves:
        h_t = gamma U diag(e^{i phi(x_t)}) h_{t-1} + sqrt(1 - gamma^2) |in(x_t)>,
    gamma fixed per reservoir in [0.8, 0.99] (fading memory), |in> a unit vector made from
    the input. Readout: the probabilities |h|^2 in the computational basis and in the
    Fourier basis (two measurement settings). Only phi, |in> and the readout learn, as in
    reservoir computing. Exact affine scan of 8 x 8 complex maps (_affine2_scan)."""

    def __init__(self, d, nq=3, seed=127):
        super().__init__()
        n = 2 ** nq
        g = max(1, d // 16)
        self.g, self.n = g, n
        self.conv = nn.Parameter(torch.randn(d, 1, 4) * 0.2)
        self.phi = nn.Linear(d, g * n, bias=False)
        self.inr = nn.Linear(d, g * n, bias=False)
        self.ini = nn.Linear(d, g * n, bias=False)
        self.register_buffer("U", _haar(n, g, seed))
        self.register_buffer("gamma", torch.linspace(0.8, 0.99, g))
        j = torch.arange(n).float()
        self.register_buffer("Fdft", torch.polar(torch.ones(n, n) / math.sqrt(n), 2 * math.pi * j[:, None] * j[None, :] / n))
        self.out = nn.Linear(2 * g * n, d, bias=False)
        self.gt = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        g, n = self.g, self.n
        u = _short_conv(x, self.conv.to(x.dtype), cache, "qr_conv")
        ph = self.phi(u).float().view(B, T, g, n)
        A = self.gamma[:, None, None] * self.U * torch.polar(torch.ones_like(ph), ph)[..., None, :]
        zin = torch.complex(self.inr(u).float(), self.ini(u).float()).view(B, T, g, n)
        zin = zin / (zin.abs().pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)
        b = torch.sqrt(1 - self.gamma ** 2)[:, None] * zin
        h = None if cache is None else cache.get("qr_h")
        h = torch.zeros(B, g, n, dtype=torch.complex64, device=x.device) if h is None else h
        hs, h = _ckpt(self, _affine2_scan, A, b, h)                   # 6.4 GB kept otherwise
        if cache is not None:
            cache["qr_h"] = h.detach()
        p1 = hs.abs().pow(2)
        p2 = torch.einsum("jk,btgk->btgj", self.Fdft, hs).abs().pow(2)
        y = self.out(torch.cat([p1, p2], -1).reshape(B, T, -1))
        return (y * F.silu(self.gt(x).float())).to(x.dtype)


# =========================================================================== ideas 130-135
class UnitaryFFN(nn.Module):
    """Idea 130. A learned m-mode interferometer (any unitary, U = exp(iH), H Hermitian and
    learned, as any unitary can be built from beam splitters). The input makes a one-photon
    state psi = (W_r + i W_i) x over the m modes; the output reads, at each mode, the coherent
    intensity |U psi|^2 minus the incoherent one |U|^2 |psi|^2 (what distinguishable,
    non-interfering paths would give), so only interference is left (the m numbers sum to 0).
    The general form of ideas 124/125. m solves 3 d m + 2 m^2 = 3 d d_ff."""

    def __init__(self, d, d_ff):
        super().__init__()
        m = max(2, int((-3 * d + math.sqrt(9 * d * d + 24 * d * d_ff)) / 4))
        self.m = m
        self.wr = nn.Linear(d, m, bias=False)
        self.wi = nn.Linear(d, m, bias=False)
        self.Ar = nn.Parameter(torch.randn(m, m) * (1 / math.sqrt(m)))
        self.Ai = nn.Parameter(torch.randn(m, m) * (1 / math.sqrt(m)))
        self.out = nn.Linear(m + 1, d, bias=False)

    def unitary(self):
        H = torch.complex((self.Ar + self.Ar.T) / 2, (self.Ai - self.Ai.T) / 2)
        return torch.linalg.matrix_exp(1j * H)

    def forward(self, x):
        U = self.unitary()
        psi = torch.complex(self.wr(x).float(), self.wi(x).float())
        # one photon: a unit state (the unnormalised form grew without bound in the stability
        # check, output RMS 14 x the baseline's); its length is kept as one more feature
        nrm = psi.abs().pow(2).sum(-1, keepdim=True).sqrt()
        psi = psi / (nrm + 1e-6)
        coh = (psi @ U.T).abs().pow(2)
        inc = psi.abs().pow(2) @ U.abs().pow(2).T
        return self.out(torch.cat([coh - inc, torch.log1p(nrm)], -1).to(x.dtype))


def _imag_time(H, psi, tau, steps):
    """psi <- normalize((I - tau H) psi), `steps` times: imaginary-time evolution, which
    filters psi towards the ground state of H. H: (..., m, m) or (m, m) + diag part."""
    for _ in range(steps):
        psi = psi - tau * H(psi)
        psi = psi / (psi.norm(dim=-1, keepdim=True) + 1e-6)
    return psi


class ImagTimeFFN(nn.Module):
    """Idea 131 (no prior work known as an FFN). Each position builds a Hamiltonian from its
    input, H(x) = H0 + diag(W x) (H0 symmetric, learned), and cools a state towards its
    ground state by K = 4 steps of imaginary-time evolution from the uniform state. The
    output reads the cooled amplitudes and the energy <psi|H|psi>: "which configuration is
    cheapest for this input". m as in IsingFFN (the weights match SwiGLU)."""

    def __init__(self, d, d_ff, steps=4):
        super().__init__()
        m = max(2, int(-d + math.sqrt(d * d + 3 * d * d_ff)))
        self.m, self.steps = m, steps
        self.w = nn.Linear(d, m, bias=True)
        self.H0 = nn.Parameter(torch.randn(m, m) * (0.5 / math.sqrt(m)))
        self.tau_log = nn.Parameter(torch.tensor(math.log(0.3)))
        self.out = nn.Linear(m + 1, d, bias=False)

    def forward(self, x):
        h = self.w(x).float()
        H0 = (self.H0 + self.H0.T) / 2
        Hf = lambda p: p @ H0 + h * p  # noqa: E731   (H0 + diag(h)) psi
        psi = torch.full_like(h, 1 / math.sqrt(self.m))
        psi = _imag_time(Hf, psi, torch.exp(self.tau_log), self.steps)
        E = (psi * Hf(psi)).sum(-1, keepdim=True)
        return self.out(torch.cat([psi * math.sqrt(self.m), E], -1).to(x.dtype))


class ABPhaseMemory(PhaseMemory):
    """Idea 132, continuing the user's idea 73 (Aharonov-Bohm effect). As PhaseMemory, but the
    position phase is a FLUX that the content adds up: Phi_t = sum_{u<=t} a(x_u),
    a = omega + 0.1 tanh(W_a x). The phase difference between a query at t and a key at s then
    holds Phi_t - Phi_s, the flux enclosed between them, so distance is measured by what
    passed in between (as an electron's phase by the enclosed field), not by the count of
    pixels. W_a starts at 0, so it starts exactly as PhaseMemory."""

    def __init__(self, d, h, m=32):
        super().__init__(d, h, m)
        self.wa = nn.Linear(d, h * m, bias=False)
        nn.init.zeros_(self.wa.weight)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, m = self.h, self.m
        a = self.omega + 0.1 * torch.tanh(self.wa(x).float().view(B, T, H, m))
        P0 = None if cache is None else cache.get("ab_phi")
        flux = a.cumsum(1) - self.omega                            # Phi_0 = 0 as PhaseMemory's t=0
        if P0 is not None:
            flux = flux + P0[:, None]
        if cache is not None:
            cache["ab_phi"] = (flux[:, -1] + self.omega).detach()
        pos = flux.transpose(1, 2)                                   # (B, H, T, m)
        fq = self._feat(self.q(x).float().view(B, T, H, m).transpose(1, 2) + pos)
        fk = self._feat(self.k(x).float().view(B, T, H, m).transpose(1, 2) + pos)
        v = self.v(x).float().view(B, T, H, self.hd).transpose(1, 2)
        lg = torch.log(self.gamma)[None, :, None, None]
        r = torch.arange(T, device=x.device).float()
        D = torch.exp((r[:, None] - r[None, :]).clamp(min=0) * lg) * _causal(T, x.device)
        o = (fq @ fk.transpose(-1, -2) * D) @ v
        S0 = None if cache is None else cache.get("ab")
        if S0 is not None:
            o = o + torch.exp((r + 1)[None, None, :, None] * lg) * (fq @ S0)
        if cache is not None:
            S = (fk * torch.exp((T - 1 - r)[None, None, :, None] * lg)).transpose(-1, -2) @ v
            if S0 is not None:
                S = S + torch.exp(T * lg) * S0
            cache["ab"] = S.detach()
        o = _rmsn(o).transpose(1, 2).reshape(B, T, C)
        return self.o((o * F.silu(self.g(x).float())).to(x.dtype))


class _Spike(torch.autograd.Function):
    """Heaviside forward, fast-sigmoid surrogate gradient 1 / (1 + 10 |v|)^2 backward."""

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 0).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1 + 10 * v.abs()) ** 2


class SpikeFFN(nn.Module):
    """Idea 133, from the memo of 2026-12-12 (neuromorphic computing). m leaky
    integrate-and-fire neurons per position get the current I = W x for K = 4 inner steps:
    v <- beta v + I, spike when v > 1, then v <- v - spike (soft reset). The output reads the
    firing rates (0, 1/4, ..., 1). Trained with a surrogate gradient. Per position only.
    m = 1.5 d_ff makes the weights (2 d m) match SwiGLU."""

    def __init__(self, d, d_ff, steps=4):
        super().__init__()
        m = int(1.5 * d_ff)
        self.steps = steps
        self.w = nn.Linear(d, m, bias=True)
        self.beta_logit = nn.Parameter(torch.full((m,), 1.4))        # beta ~ 0.8
        self.out = nn.Linear(m, d, bias=False)

    def forward(self, x):
        I = self.w(x).float()
        beta = torch.sigmoid(self.beta_logit)
        v = torch.zeros_like(I)
        rate = torch.zeros_like(I)
        for _ in range(self.steps):
            v = beta * v + I
            s = _Spike.apply(v - 1.0)
            v = v - s
            rate = rate + s
        return self.out((rate / self.steps).to(x.dtype))


class CrossbarLinear(nn.Module):
    """A weight stored as two non-negative conductances, W = s (G+ - G-), G = softplus(p),
    each read at 16 levels (straight-through) and, while training, with 2 % read noise per
    device and per pass, as in an analog in-memory crossbar."""

    def __init__(self, i, o, levels=16, noise=0.02):
        super().__init__()
        w0 = torch.empty(o, i)
        nn.init.kaiming_uniform_(w0, a=math.sqrt(5))
        inv = lambda g: torch.log(torch.expm1(g))  # noqa: E731
        self.p = nn.Parameter(inv(F.relu(w0) + 0.01))
        self.n = nn.Parameter(inv(F.relu(-w0) + 0.01))
        self.levels, self.noise = levels, noise

    def conductance(self, raw):
        g = F.softplus(raw)
        gmax = g.detach().max().clamp(min=1e-8)
        gq = torch.round(g / gmax * (self.levels - 1)) / (self.levels - 1) * gmax
        g = g + (gq - g).detach()                                  # straight-through
        if self.training and self.noise > 0:
            g = g * (1 + self.noise * torch.randn_like(g))
        return g

    def forward(self, x):
        return F.linear(x, self.conductance(self.p) - self.conductance(self.n))


class CrossbarFFN(nn.Module):
    """Idea 134, from the memo of 2026-12-12 (in-memory computing). SwiGLU whose three
    matrices are CrossbarLinear. Two devices per weight, so the hidden size is d_ff / 2 to
    keep the number of stored numbers equal to SwiGLU's."""

    def __init__(self, d, d_ff):
        super().__init__()
        hdim = max(1, d_ff // 2)
        self.w1, self.w3, self.w2 = CrossbarLinear(d, hdim), CrossbarLinear(d, hdim), CrossbarLinear(hdim, d)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def _hom_feats(ua, ub):
    """Two photons in modes ua, ub (unit vectors after the interferometer). Bosonic
    amplitudes: both in mode a -> sqrt(2) ua_a ub_a; one in a, one in a+1 ->
    ua_a ub_{a+1} + ua_{a+1} ub_a. Returns the probabilities (bunched m, neighbours m-1)."""
    bunch = 2 * (ua * ub).pow(2)
    pair = (ua[..., :-1] * ub[..., 1:] + ua[..., 1:] * ub[..., :-1]).pow(2)
    return torch.cat([bunch, pair], -1)


class HOMFFN(nn.Module):
    """Idea 135 (no prior work known as an FFN). Two photons, made from the input as unit
    vectors alpha = W1 x / |W1 x| and beta = W2 x / |W2 x| over m modes, go through a learned
    real interferometer U = exp(A - A^T). The output reads two-photon detection probabilities:
    both photons in the same mode (bunching) and in neighbouring modes. Identical photons
    interfere as bosons (Hong-Ou-Mandel: on a 50/50 splitter they never leave by different
    ports), so the features say how alike the two input-made photons are after mixing.
    m solves 4 d m + m^2 = 3 d d_ff."""

    def __init__(self, d, d_ff):
        super().__init__()
        m = max(2, int(-2 * d + math.sqrt(4 * d * d + 3 * d * d_ff)))
        self.m = m
        self.w1 = nn.Linear(d, m, bias=False)
        self.w2 = nn.Linear(d, m, bias=False)
        self.A = nn.Parameter(torch.randn(m, m) * (0.5 / math.sqrt(m)))
        self.out = nn.Linear(2 * m - 1, d, bias=False)

    def forward(self, x):
        U = torch.linalg.matrix_exp(self.A - self.A.T)
        a = F.normalize(self.w1(x).float(), dim=-1) @ U.T
        b = F.normalize(self.w2(x).float(), dim=-1) @ U.T
        return self.out(_hom_feats(a, b).to(x.dtype))


# =========================================================================== ideas 136-137 (user's idea)
def _sphere_points(m):
    """m nearly even points on the unit sphere (Fibonacci lattice)."""
    i = torch.arange(m).float() + 0.5
    z = 1 - 2 * i / m
    r = torch.sqrt(1 - z * z)
    ph = math.pi * (3 - math.sqrt(5)) * i
    return torch.stack([r * torch.cos(ph), r * torch.sin(ph), z], -1)


def _real_sh(p, L):
    """Real spherical harmonics up to degree L (L <= 3) at unit vectors p: (m, (L+1)^2),
    each column scaled to unit mean square on the sphere."""
    x, y, z = p.unbind(-1)
    cols = [torch.ones_like(x)]
    if L >= 1:
        cols += [x, y, z]
    if L >= 2:
        cols += [x * y, y * z, z * x, x * x - y * y, 3 * z * z - 1]
    if L >= 3:
        cols += [x * (x * x - 3 * y * y), y * (3 * x * x - y * y), z * (x * x - y * y), x * y * z,
                 x * (5 * z * z - 1), y * (5 * z * z - 1), z * (5 * z * z - 3)]
    Y = torch.stack(cols, -1)
    return Y / Y.pow(2).mean(0, keepdim=True).sqrt()


class EnclosedFFN(nn.Module):
    """Ideas 136 (ring) and 137 (sphere), the user's idea of 2026-12-29: "the observation
    point now sits under the stacked information; compute with elements that surround the
    observation point on a circle or a sphere".
    m compute elements (each with c channels) sit on a circle / a sphere around an observer at
    the centre. (1) Each element computes from the input, u0 = W_in x. (2) Neighbours on the
    circle / sphere exchange once: u = silu(u0 + K silu(u0)), K a heat kernel of the angle
    between elements (rows sum to 1, width learned). (3) The observer, equally far from
    every element, sees the surrounding activity as its multipole moments: the ring's Fourier
    modes up to k = 7 (15 functions) or the sphere's harmonics up to l = 3 (16 functions),
    as the potential, field and field gradient at the centre of a charged shell carry the
    l = 0, 1, 2 moments. Output = W_out (moments x c). c = 24 and m from the SwiGLU budget."""

    def __init__(self, d, d_ff, geom="sphere", c=24):
        super().__init__()
        nb = 16 if geom == "sphere" else 15
        m = max(4, int((3 * d_ff - nb * c) / c))
        self.m, self.c, self.geom = m, c, geom
        if geom == "sphere":
            pts = _sphere_points(m)
            B = _real_sh(pts, 3)
        else:
            th = 2 * math.pi * torch.arange(m).float() / m
            pts = torch.stack([torch.cos(th), torch.sin(th), torch.zeros(m)], -1)
            cols = [torch.ones(m)] + [f(k * th) for k in range(1, 8) for f in (torch.cos, torch.sin)]
            B = torch.stack(cols, -1)
            B = B / B.pow(2).mean(0, keepdim=True).sqrt()
        self.register_buffer("cosang", pts @ pts.T)                 # cos of the angle between elements
        self.register_buffer("basis", B / m)                         # (m, nb): averages over the shell
        self.kappa_log = nn.Parameter(torch.tensor(math.log(m / 4.0)))
        self.win = nn.Linear(d, m * c, bias=True)
        self.out = nn.Linear(B.shape[1] * c, d, bias=False)

    def forward(self, x):
        sh = x.shape[:-1]
        u0 = self.win(x).float().view(*sh, self.m, self.c)
        K = torch.softmax(torch.exp(self.kappa_log) * (self.cosang - 1)
                          - 1e4 * torch.eye(self.m, device=x.device), -1)   # neighbours, not self
        u = F.silu(u0 + K @ F.silu(u0))
        mom = torch.einsum("mb,...mc->...bc", self.basis, u)            # what the centre sees
        return self.out(mom.flatten(-2).to(x.dtype))


def _mobius_geometry(m, rings=1, tilt_deg=None):
    """Elements of `rings` Mobius rings around the centre. Ring r lies in the plane whose axis
    is the z axis turned by r * tilt about the x axis (tilt = 180 / rings degrees: a fan of
    shifted axes). Elements sit at the midpoints theta = 2 pi (i + 1/2) / m_r, so the seam
    (theta = 0) falls between two elements. Each element's face normal lives in 4D:
    n = cos(theta / 2) * inward (3D) + sin(theta / 2) * w (the fourth axis): half a turn over
    the ring, so the front at theta -> 0 meets the back at theta -> 2 pi with no border.
    Returns positions (m, 3), normals (m, 4), theta (m,), ring index (m,)."""
    tilt = math.radians(180.0 / rings if tilt_deg is None else tilt_deg)
    mr = max(2, m // rings)
    pos, nor, ths, rid = [], [], [], []
    for r in range(rings):
        a = r * tilt
        e1 = torch.tensor([1.0, 0.0, 0.0])
        e2 = torch.tensor([0.0, math.cos(a), math.sin(a)])
        th = 2 * math.pi * (torch.arange(mr).float() + 0.5) / mr
        p_ = torch.cos(th)[:, None] * e1 + torch.sin(th)[:, None] * e2
        n3 = -p_ * torch.cos(th / 2)[:, None]
        pos.append(p_)
        nor.append(torch.cat([n3, torch.sin(th / 2)[:, None]], -1))
        ths.append(th)
        rid.append(torch.full((mr,), r))
    return torch.cat(pos), torch.cat(nor), torch.cat(ths), torch.cat(rid)


def _mobius_coupling(pos, nor, kappa):
    """Heat kernel of the 3D distance between elements (rows sum to 1, without self), times
    the overlap of their 4D face normals n_i . n_j: neighbours on a ring face the same way
    (about +1), but across a ring's seam the front meets the back (about -1), and where two
    rings cross, the sign follows how their faces meet."""
    d2 = (pos[:, None] - pos[None]).pow(2).sum(-1)
    w = torch.softmax(-kappa * d2 / 2 - 1e4 * torch.eye(pos.shape[0], device=pos.device), -1)
    return w * (nor @ nor.T)


class MobiusFFN(nn.Module):
    """Idea 138, the user's idea of 2026-12-29: "with the observer at the centre, make the
    surrounding operators give a positive result on the inward face and a negative one on
    the back; twist them four-dimensionally like a Mobius band so front and back have no
    border; then take the centre point once around". Idea 139, the user's follow-up the same
    night: "shift the number of operator rings and the axes they enclose" -> `rings` Mobius
    rings whose axes are fanned out by 180 / rings degrees.
    m elements in all (c channels each). (1) u0 = W_in x. (2) One exchange with the Mobius
    coupling: u = silu(u0 + K silu(u0)). (3) The observer goes once around a circle of
    radius rho = 0.5 in the plane of ring 0, stopping at J = 8 points. At each stop it weighs
    the elements by 1 / distance^2 (normalised) and reads the face value n_i(3D) . (direction
    to the observer) u_i (positive from an inner face, negative from a back face) and the
    fourth-axis part sin(theta_i / 2) u_i. Output = W_out (J x 2 x c)."""

    def __init__(self, d, d_ff, c=24, stops=8, rho=0.5, rings=1, tilt_deg=None):
        super().__init__()
        nf = 2 * stops
        m = max(4, int((3 * d_ff - nf * c) / c))
        pos, nor, th, rid = _mobius_geometry(m, rings, tilt_deg)
        self.m, self.c, self.rings = pos.shape[0], c, rings
        ph = 2 * math.pi * torch.arange(stops).float() / stops
        po = rho * torch.stack([ph.cos(), ph.sin(), torch.zeros(stops)], -1)   # plane of ring 0
        diff = po[:, None] - pos[None]                                         # element -> observer
        dist2 = diff.pow(2).sum(-1)
        g = (1 / dist2) / (1 / dist2).sum(-1, keepdim=True)                    # (J, m)
        face = (nor[None, :, :3] * diff / dist2.sqrt()[..., None]).sum(-1)     # +inner / -back
        self.register_buffer("read", torch.stack([g * face, g * nor[None, :, 3]], 1))  # (J, 2, m)
        self.register_buffer("pos", pos)
        self.register_buffer("nor", nor)
        self.kappa_log = nn.Parameter(torch.tensor(math.log(float(self.m) / rings)))
        self.win = nn.Linear(d, self.m * c, bias=True)
        self.out = nn.Linear(nf * c, d, bias=False)

    def forward(self, x):
        sh = x.shape[:-1]
        u0 = self.win(x).float().view(*sh, self.m, self.c)
        K = _mobius_coupling(self.pos, self.nor, torch.exp(self.kappa_log))
        u = F.silu(u0 + K @ F.silu(u0))
        seen = torch.einsum("jfm,...mc->...jfc", self.read, u)                 # the observer's loop
        return self.out(seen.flatten(-3).to(x.dtype))


# =========================================================================== ideas 140-141 (user's idea)
def _gravity_weights(xq, xs, ms, eps2=0.01):
    """Newtonian limit of graviton exchange: the pull of source s on body q is
    G m_s / (|x_q - x_s|^2 + eps^2) (Plummer-softened), never negative (gravity only
    attracts, and couples to every body's mass alike). xq: (..., Q, k), xs: (..., S, k),
    ms: (..., S) -> (..., Q, S)."""
    d2 = (xq[..., :, None, :] - xs[..., None, :, :]).pow(2).sum(-1)      # exact (the |a|^2 + |b|^2
    return ms[..., None, :] / (d2 + eps2)                               # - 2ab form lost digits)


class GravDarkFFN(nn.Module):
    """Idea 140, the user's idea of 2026-12-29: "build gravitons and dark matter in as the
    main compute elements".
    Visible bodies: m_v per position, each with a place in a latent 3D space (a learned base
    place + W_p x), a mass softplus(W_m x + b) and a state of c channels (W_u x).
    Dark matter: m_d = 32 bodies with learned places, masses and states (a halo, the same
    for every input). It interacts ONLY through gravity: it is never read.
    Graviton exchange, 2 rounds: every visible body (a) falls one step towards the masses
    around it, dx = eta * sum_j G m_j (x_j - x) / (r^2 + eps^2)^(3/2) (step length capped),
    and (b) has its state pulled towards theirs, u <- u + sum_j w_j (u_j - u) / (1 + sum_j w_j),
    w from _gravity_weights; visible and dark bodies both pull; the halo stays put.
    The observer sees light only: the visible states and how far each visible body was
    moved (the lensing signal, the only trace the dark matter leaves).
    m_v = 3 d_ff / (2 c + 7) so the weights match SwiGLU."""

    def __init__(self, d, d_ff, c=16, m_dark=32, rounds=2):
        super().__init__()
        mv = max(2, int(3 * d_ff / (2 * c + 7)))
        self.mv, self.c, self.rounds = mv, c, rounds
        self.wu = nn.Linear(d, mv * c, bias=False)
        self.wp = nn.Linear(d, mv * 3, bias=False)
        nn.init.normal_(self.wp.weight, std=0.02)
        self.wm = nn.Linear(d, mv, bias=True)
        self.base = nn.Parameter(_sphere_points(mv))                       # visible bodies' places
        self.dpos = nn.Parameter(torch.randn(m_dark, 3) * 0.8)             # the halo
        self.dlogm = nn.Parameter(torch.zeros(m_dark))
        self.dstate = nn.Parameter(torch.randn(m_dark, c) * 0.5)
        self.G_log = nn.Parameter(torch.tensor(math.log(0.05)))
        self.eta_log = nn.Parameter(torch.tensor(math.log(0.05)))
        self.out = nn.Linear(mv * c + mv * 3, d, bias=False)

    def _rounds(self, u, pos, mass, dpos, dm, ds, G, eta):
        mv = self.mv
        eye = torch.eye(mv, device=u.device, dtype=torch.bool)
        for _ in range(self.rounds):
            allpos = torch.cat([pos, dpos], -2)
            allm = torch.cat([mass, dm], -1)
            # distances, sum_j w_j (x_j - x) / r and sum_j w_j (u_j - u) as matmuls: the
            # (..., mv, n, k) differences took 2.4 GB per round at batch 16 x 512 (review of
            # 2026-12-29). Per position, no decode state, so the |a|^2+|b|^2-2ab form is safe here.
            r2 = (pos.pow(2).sum(-1)[..., :, None] + allpos.pow(2).sum(-1)[..., None, :]
                  - 2 * pos @ allpos.transpose(-1, -2)).clamp(min=0) + 0.01
            w = G * allm[..., None, :] / r2                                    # (..., mv, mv + md)
            w = torch.cat([w[..., :mv].masked_fill(eye, 0.0), w[..., mv:]], -1)
            wr = w / r2.sqrt()
            acc = wr @ allpos - wr.sum(-1, keepdim=True) * pos                 # G m (x_j - x) / r^3
            step = eta * acc
            step = step / (1 + step.norm(dim=-1, keepdim=True))                # at most one unit
            allu = torch.cat([u, ds], -2)
            pull = w @ allu - w.sum(-1, keepdim=True) * u
            u = u + pull / (1 + w.sum(-1, keepdim=True))
            pos = pos + step
        return u, pos

    def forward(self, x):
        sh = x.shape[:-1]
        mv, c = self.mv, self.c
        u = self.wu(x).float().view(*sh, mv, c)
        pos0 = self.base + self.wp(x).float().view(*sh, mv, 3)
        mass = F.softplus(self.wm(x).float())                                  # (..., mv)
        dpos = self.dpos.expand(*sh, -1, -1)
        dm = torch.exp(self.dlogm).expand(*sh, -1)
        ds = self.dstate.expand(*sh, -1, -1)
        G, eta = torch.exp(self.G_log), torch.exp(self.eta_log)
        u, pos = _ckpt(self, self._rounds, u, pos0, mass, dpos, dm, ds, G, eta)   # 10.8 GB kept otherwise
        seen = torch.cat([u.flatten(-2), (pos - pos0).flatten(-2)], -1)        # light only
        return self.out(seen.to(x.dtype))


class GravDarkMixer(nn.Module):
    """Idea 141, the same idea as a token mixer. Every pixel is a body in a latent spacetime:
    a 3D place W_x x per head plus a time coordinate lambda * t (lambda learned per head), and
    a mass softplus(W_m x). A pixel gathers the values of the bodies before it, weighted by
    their pull m_s / (|x_t - x_s|^2 + eps^2) (graviton exchange, attractive only), normalised.
    Every head also has a dark-matter halo: 16 bodies with learned places (time coordinate 0
    relative to the reader, so they are always near), masses and values, which any pixel can
    feel; they are not pixels and never output on their own. Causal; decode keeps the past
    bodies like a KV cache."""

    def __init__(self, d, h, n_dark=16):
        super().__init__()
        self.h, self.hd = h, d // h
        self.wx = nn.Linear(d, h * 3, bias=False)
        self.wm = nn.Linear(d, h, bias=True)
        self.v = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.lam_log = nn.Parameter(torch.full((h,), math.log(0.1)))
        self.dpos = nn.Parameter(torch.randn(h, n_dark, 3))
        self.dlogm = nn.Parameter(torch.zeros(h, n_dark))
        self.dval = nn.Parameter(torch.randn(h, n_dark, self.hd) * 0.5)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, hd = self.h, self.hd
        p0 = 0 if cache is None else cache.get("gd_t", 0)
        t = torch.arange(p0, p0 + T, device=x.device).float()
        lam = torch.exp(self.lam_log)[None, :, None, None]
        xs = self.wx(x).float().view(B, T, H, 3).transpose(1, 2)              # (B, H, T, 3)
        xs = torch.cat([xs, lam * t[None, None, :, None].expand(B, H, T, 1)], -1)
        ms = F.softplus(self.wm(x).float()).transpose(1, 2)                   # (B, H, T)
        v = self.v(x).float().view(B, T, H, hd).transpose(1, 2)
        st = None if cache is None else cache.get("gd")
        if st is not None:
            xk, mk, vk = torch.cat([st[0], xs], 2), torch.cat([st[1], ms], 2), torch.cat([st[2], v], 2)
        else:
            xk, mk, vk = xs, ms, v
        if cache is not None:
            cache["gd"], cache["gd_t"] = (xk.detach(), mk.detach(), vk.detach()), p0 + T
        S = xk.shape[2]
        w = _gravity_weights(xs, xk, mk)                                        # (B, H, T, S)
        w = w * (torch.arange(S, device=x.device)[None] <= (S - T + torch.arange(T, device=x.device))[:, None])
        d2 = (xs[..., None, :3] - self.dpos[None, :, None]).pow(2).sum(-1)     # (B, H, T, n), same time
        wd = torch.exp(self.dlogm)[None, :, None] / (d2 + 0.01)
        num = w @ vk + wd @ self.dval[None]
        den = w.sum(-1, keepdim=True) + wd.sum(-1, keepdim=True)
        o = num / (den + 1e-6)
        o = _rmsn(o).transpose(1, 2).reshape(B, T, C)
        return self.o((o * F.silu(self.g(x).float())).to(x.dtype))


# =========================================================================== ideas 142-147
class FockFFN(nn.Module):
    """Idea 142. Each unit is a light mode put in a coherent state |alpha> by the input,
    alpha = w x. Its photon-number distribution is Poisson, P(n) = e^{-|alpha|^2}
    |alpha|^{2n} / n!, and the output reads P(0..N-1) (N = 8) for every unit: smooth bumps
    over the intensity, a learned basis like radial functions that peaks at n ~ |alpha|^2.
    L = 3 d_ff / (N + 1) units keep the SwiGLU weight budget."""

    def __init__(self, d, d_ff, N=8):
        super().__init__()
        L = max(1, int(3 * d_ff / (N + 1)))
        self.N = N
        self.w = nn.Linear(d, L, bias=True)
        self.register_buffer("n", torch.arange(N).float())
        self.register_buffer("lgam", torch.lgamma(torch.arange(N).float() + 1))
        self.out = nn.Linear(L * N, d, bias=False)

    def forward(self, x):
        r = self.w(x).float().pow(2)[..., None] + 1e-6                     # |alpha|^2
        logp = -r + self.n * torch.log(r) - self.lgam
        return self.out(torch.exp(logp).flatten(-2).to(x.dtype))


def _berry_feats(psi):
    """psi: (..., K, 2) complex states around a closed loop. Returns (..., 3):
    |prod| cos gamma, |prod| sin gamma (gamma = -arg prod <psi_k|psi_k+1>, the
    Pancharatnam-Berry phase) and |prod|. Not divided by |prod|: where the loop's overlaps
    vanish the phase is undefined and dividing blew fp32 rounding up (decode diff 1e-3)."""
    psi = psi / (psi.abs().pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)
    prod = (psi.conj() * psi.roll(-1, dims=-2)).sum(-1).prod(-1)
    return torch.stack([prod.real, -prod.imag, prod.abs()], -1)


class BerryFFN(nn.Module):
    """Idea 143, continuing the user's idea 71 (Berry phase). Each unit takes a closed loop of
    K = 4 qubit states made from the input, psi_k = normalise(W_k x) in C^2, and reads its
    geometric phase, the Pancharatnam-Berry phase gamma = -arg prod_k <psi_k | psi_{k+1}>
    (psi_{K+1} = psi_1), as |prod| cos gamma and |prod| sin gamma, plus |prod|.
    gamma is half the solid angle the loop encloses on the Bloch sphere and does not change
    when any psi_k is multiplied by a phase (gauge invariant): a feature of the shape of the
    path, not of the states. L = 3 d_ff / 19 units keep the SwiGLU budget."""

    def __init__(self, d, d_ff, K=4):
        super().__init__()
        L = max(1, int(3 * d_ff / (4 * K + 3)))
        self.L, self.K = L, K
        self.w = nn.Linear(d, L * K * 4, bias=True)
        self.out = nn.Linear(3 * L, d, bias=False)

    def forward(self, x):
        z = self.w(x).float().view(*x.shape[:-1], self.L, self.K, 2, 2)
        psi = torch.complex(z[..., 0], z[..., 1])
        return self.out(_berry_feats(psi).flatten(-2).to(x.dtype))


def _fermi_feats(ua, ub):
    """Two fermions in modes ua, ub: the amplitude for one in a and one in b is the
    determinant ua_a ub_b - ua_b ub_a, zero for a = b (Pauli) and for ua = ub. Reads
    neighbours (a, a+1) and next neighbours (a, a+2)."""
    p1 = (ua[..., :-1] * ub[..., 1:] - ua[..., 1:] * ub[..., :-1]).pow(2)
    p2 = (ua[..., :-2] * ub[..., 2:] - ua[..., 2:] * ub[..., :-2]).pow(2)
    return torch.cat([p1, p2], -1)


class FermiFFN(HOMFFN):
    """Idea 144, the fermion twin of idea 135. The same two input-made particles and learned
    interferometer, but they are fermions: their joint amplitude is antisymmetric, so they
    never share a mode (Pauli exclusion) and two identical ones give nothing at all; the
    output reads the probabilities of finding them in neighbouring and next-neighbouring
    modes. Bosons (135) say how alike the two are, fermions how different."""

    def __init__(self, d, d_ff):
        super().__init__(d, d_ff)
        self.out = nn.Linear(2 * self.m - 3, d, bias=False)

    def forward(self, x):
        U = torch.linalg.matrix_exp(self.A - self.A.T)
        a = F.normalize(self.w1(x).float(), dim=-1) @ U.T
        b = F.normalize(self.w2(x).float(), dim=-1) @ U.T
        return self.out(_fermi_feats(a, b).to(x.dtype))


def _tunnel_T(E, V, a):
    """Exact transmission through a rectangular barrier (height V, width a, hbar = m = 1):
    T = 1 / (1 + V^2 s^2 / (2 E)), s = sin(q a) / q with q^2 = 2 (E - V): sinh for E < V
    (tunnelling), sin for E > V (resonances, T = 1 at q a = n pi), a at E = V."""
    q2 = 2 * (E - V)
    small = q2.abs() < 1e-4
    qp = torch.sqrt(q2.clamp(min=1e-8))
    qm = torch.sqrt((-q2).clamp(min=1e-8))
    s_pos = torch.sin(qp * a) / qp
    s_neg = torch.sinh((qm * a).clamp(max=30.0)) / qm
    s0 = a * (1 - q2 * a * a / 6)
    s = torch.where(small, s0, torch.where(q2 > 0, s_pos, s_neg))
    return 1 / (1 + V * V * s * s / (2 * E))


class TunnelFFN(nn.Module):
    """Idea 147, continuing the user's idea 74 (tunnelling). Each unit is a particle of energy
    E = softplus(w_E x) + 0.05 meeting a rectangular barrier of height V = softplus(w_V x + b)
    and learned width a; the output reads the exact quantum transmission T(E, V, a): below
    the barrier it still gets through, falling off as exp(-2 sqrt(2 (V - E)) a); above it,
    it rings with resonances. A gate with quantum, not logistic, shape. L = d_ff units keep
    the SwiGLU budget (2 inputs, 1 output each)."""

    def __init__(self, d, d_ff):
        super().__init__()
        L = d_ff
        self.wE = nn.Linear(d, L, bias=True)
        self.wV = nn.Linear(d, L, bias=True)
        self.a_log = nn.Parameter(torch.zeros(L))
        self.out = nn.Linear(L, d, bias=False)

    def forward(self, x):
        E = F.softplus(self.wE(x).float()) + 0.05
        V = F.softplus(self.wV(x).float())
        T = _tunnel_T(E, V, torch.exp(self.a_log))
        return self.out(T.to(x.dtype))


def _orth(n, g, seed):
    gen = torch.Generator().manual_seed(seed)
    qm, r = torch.linalg.qr(torch.randn(g, n, n, generator=gen))
    return qm * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]


class HawkingMemory(nn.Module):
    """Idea 145 (no prior work known as a mixer). Groups of n = 32 channels are small black
    holes. Every pixel throws its content in (b = W x), the hole scrambles everything with a
    fixed random orthogonal map Q each step (a fast scrambler) and slowly shrinks (gamma):
    h_t = gamma Q h_{t-1} + b_t. The outside only ever sees the radiation, r = n / 4 channels
    of each hole; whatever fell in comes out there only after it has been scrambled into
    them (Hayden-Preskill: an old black hole returns what falls in after the scrambling
    time). Exact chunked scan with the powers (gamma Q)^k."""

    def __init__(self, d, n=32, seed=145):
        super().__init__()
        n = min(n, d)
        self.g, self.n, self.r = d // n, n, max(1, n // 4)
        self.b = nn.Linear(d, self.g * n, bias=False)
        gam = torch.linspace(0.9, 0.995, self.g)
        self.register_buffer("A", gam[:, None, None] * _orth(n, self.g, seed))   # (g, n, n)
        self.register_buffer("bnorm", torch.sqrt(1 - gam ** 2))              # as the other recurrences
        self.out = nn.Linear(self.g * self.r, d, bias=False)
        self.gt = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        g, n, L = self.g, self.n, 32
        b = self.b(x).float().view(B, T, g, n) * self.bnorm[:, None]
        P = [torch.eye(n, device=x.device).expand(g, n, n)]
        for _ in range(L):
            P.append(self.A @ P[-1])
        P = torch.stack(P)                                                      # (L+1, g, n, n)
        h = None if cache is None else cache.get("hk_h")
        h = torch.zeros(B, g, n, device=x.device) if h is None else h
        hs = []
        for c0 in range(0, T, L):
            bc = b[:, c0:c0 + L]
            m = bc.shape[1]
            r = torch.arange(m, device=x.device)
            dt = r[:, None] - r[None, :]
            K = P[dt.clamp(min=0)] * (dt >= 0)[..., None, None, None].float()   # (t, s, g, n, n)
            hc = torch.einsum("tsgij,bsgj->btgi", K, bc) + torch.einsum("tgij,bgj->btgi", P[1:m + 1], h)
            hs.append(hc)
            h = hc[:, -1]
        hs = torch.cat(hs, 1)
        if cache is not None:
            cache["hk_h"] = h.detach()
        rad = hs[..., :self.r].reshape(B, T, -1)                                # the radiation only
        return (self.out(rad) * F.silu(self.gt(x).float())).to(x.dtype)


class ShorMixer(nn.Module):
    """Idea 146 (Shor's period finding as a mixer). r channels (W_p x) are watched through a
    causal window of the last W = 32 pixels; for the frequencies w_k = 2 pi k / W (k = 1..16)
    the window's Fourier sum F_t(w) = sum_{s=t-W+1}^{t} e^{-i w (t - s)} p_s is kept exactly
    with running sums (e^{i w W} = 1, so acc_t - acc_{t-W} is the window). The output reads
    |F| / W: how strongly each channel repeats with period W / k, wherever the pattern
    started (the magnitude does not care about the phase, as in the quantum Fourier
    transform's sampling)."""

    def __init__(self, d, W=32, r=None):
        super().__init__()
        r = r or max(2, d // 16)
        self.W, self.r, self.K = W, r, W // 2
        self.p = nn.Linear(d, r, bias=False)
        self.register_buffer("w", 2 * math.pi * torch.arange(1, W // 2 + 1).float() / W)
        self.out = nn.Linear(r * self.K, d, bias=False)
        self.gt = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        W, r, K = self.W, self.r, self.K
        p0 = 0 if cache is None else cache.get("sh_t", 0)
        hist = None if cache is None else cache.get("sh_acc")
        hist = torch.zeros(B, W, r, K, dtype=torch.complex64, device=x.device) if hist is None else hist
        t = torch.arange(p0, p0 + T, device=x.device).float()
        ph = torch.polar(torch.ones(T, K, device=x.device), t[:, None] * self.w)          # e^{i w s}
        p = self.p(x).float()
        acc = hist[:, -1][:, None] + torch.cumsum(p[..., None] * ph[None, :, None], 1)    # (B, T, r, K)
        full = torch.cat([hist, acc], 1)
        win = acc - full[:, :T]                                                          # acc_t - acc_{t-W}
        Fm = win.abs() / W                                                               # |e^{-iwt}| = 1
        if cache is not None:
            cache["sh_acc"], cache["sh_t"] = full[:, -W:].detach(), p0 + T
        y = self.out(Fm.flatten(-2))
        return (y * F.silu(self.gt(x).float())).to(x.dtype)


# =========================================================================== ideas 148-149 (user's idea)
def _pmns(t12, t13, t23, delta):
    """The standard 3-flavour mixing matrix U (flavour <- mass), from three angles and the CP
    phase (PDG parametrisation). Rows e, mu, tau; columns mass states 1, 2, 3."""
    c12, s12, c13, s13, c23, s23 = t12.cos(), t12.sin(), t13.cos(), t13.sin(), t23.cos(), t23.sin()
    e = torch.polar(torch.ones_like(delta), delta)                                   # e^{i delta}
    z, one = torch.zeros_like(c12), torch.ones_like(c12)
    R23 = torch.stack([torch.stack([one, z, z]), torch.stack([z, c23, s23]), torch.stack([z, -s23, c23])]).to(torch.complex64)
    R13 = torch.stack([torch.stack([c13 + 0j, z + 0j, s13 / e]), torch.stack([z + 0j, one + 0j, z + 0j]),
                       torch.stack([-s13 * e, z + 0j, c13 + 0j])])
    R12 = torch.stack([torch.stack([c12, s12, z]), torch.stack([-s12, c12, z]), torch.stack([z, z, one])]).to(torch.complex64)
    return R23 @ R13 @ R12


class NeutrinoMixer(nn.Module):
    """Idea 148, the user's idea of 2026-12-29: "build neutralinos and neutrinos in as compute
    elements" (the neutrino half). Every pixel emits neutrinos: a flavour mix a = softmax(W_f x)
    over (e, mu, tau) for each of c channel groups and an intensity n = softplus(W_n x) in each
    of K = 8 energy bins (E from 0.5 to 8). Neutrinos hardly interact, so they cross the whole
    sequence almost unattenuated (gamma = 0.995 per pixel), and on the way their flavour
    oscillates: in the mass basis the density matrix entry rho_ij turns by
    e^{-i (m_i^2 - m_j^2) / (2 E)} per pixel. Neutrinos from different pixels do not interfere,
    so their density matrices add: rho_t = Lambda (.) rho_{t-1} + (1 - gamma) n_t U^dag diag(a_t) U,
    a linear recurrence per entry (exact scan, _lti_scan). A later pixel detects them weakly:
    P_beta = <beta| U rho U^dag |beta>, the flavour probabilities, for every group and energy.
    The mixing angles, the CP phase and the mass splittings are learned, starting near the
    measured ones (theta12 33.4, theta13 8.6, theta23 49 degrees, delta -90 degrees,
    dm21^2 / dm31^2 = 0.03), with dm31^2 = 0.5 so oscillations span tens of pixels."""

    def __init__(self, d, K=8):
        super().__init__()
        c = max(1, d // 32)
        self.c, self.K = c, K
        self.wf = nn.Linear(d, c * 3, bias=True)
        self.wn = nn.Linear(d, c * K, bias=True)
        deg = math.pi / 180
        self.angles = nn.Parameter(torch.tensor([33.4 * deg, 8.6 * deg, 49.0 * deg, -90.0 * deg]))
        self.m2_log = nn.Parameter(torch.log(torch.tensor([0.015, 0.5])))
        self.register_buffer("E", torch.exp(torch.linspace(math.log(0.5), math.log(8.0), K)))
        self.gamma = 0.995
        self.out = nn.Linear(c * K * 3, d, bias=False)
        self.gt = nn.Linear(d, d, bias=False)

    def U(self):
        return _pmns(*self.angles)

    def loglam(self):
        m2 = torch.cat([torch.zeros(1, device=self.m2_log.device), torch.exp(self.m2_log)])
        dm = m2[:, None] - m2[None, :]                                                 # (3, 3)
        ph = dm[None] / (2 * self.E[:, None, None])                                    # (K, 3, 3)
        return torch.complex(torch.full_like(ph, math.log(self.gamma)), -ph)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        c, K = self.c, self.K
        U = self.U()
        a = torch.softmax(self.wf(x).float().view(B, T, c, 3), -1).to(torch.complex64)
        n = F.softplus(self.wn(x).float()).view(B, T, c, K)
        Sm = torch.einsum("fi,btcf,fj->btcij", U.conj(), a, U)                         # U^dag diag(a) U
        S = (1 - self.gamma) * n[..., None, None] * Sm[:, :, :, None]                  # (B, T, c, K, 3, 3)
        ll = self.loglam()[None].expand(c, K, 3, 3).reshape(-1)
        h0 = None if cache is None else cache.get("nu_rho")
        h0 = torch.zeros(B, c * K * 9, dtype=torch.complex64, device=x.device) if h0 is None else h0
        rho, h = _lti_scan(ll, S.reshape(B, T, -1), h0)
        if cache is not None:
            cache["nu_rho"] = h.detach()
        rho = rho.view(B, T, c, K, 3, 3)
        P = torch.einsum("fi,btckij,fj->btckf", U, rho, U.conj()).real                 # flavour probabilities
        y = self.out(P.reshape(B, T, -1))
        return (y * F.silu(self.gt(x).float())).to(x.dtype)


def _neutralino_mass(M1, M2, mu, g):
    """The MSSM neutralino mass matrix in the (bino, wino, higgsino_d, higgsino_u) basis:
    [[M1, 0, -g0, g1], [0, M2, g2, -g3], [-g0, g2, 0, -mu], [g1, -g3, -mu, 0]], g the four
    electroweak mixing entries (m_Z cos/sin beta sin/cos theta_W, learned here)."""
    z = torch.zeros_like(M1)
    g0, g1, g2, g3 = [gi.expand_as(M1) for gi in g.unbind(-1)]
    rows = [torch.stack([M1, z, -g0, g1], -1), torch.stack([z, M2, g2, -g3], -1),
            torch.stack([-g0, g2, z, -mu], -1), torch.stack([g1, -g3, -mu, z], -1)]
    return torch.stack(rows, -2)


def _lightest(M, iters=8):
    """The lightest mass state of a real symmetric M (smallest |eigenvalue|), softly: power
    iteration on s I - M^2 (s = trace of M^2 bounds its largest eigenvalue) from the uniform
    state. Returns the state v (sign-free use only: a Majorana particle is its own antiparticle)
    and its mass sqrt(v^T M^2 v)."""
    M2 = M @ M
    s = torch.diagonal(M2, dim1=-2, dim2=-1).sum(-1, keepdim=True)[..., None] + 1e-6
    A = s * torch.eye(4, device=M.device) - M2
    v = torch.full(M.shape[:-1], 0.5, device=M.device)
    for _ in range(iters):
        v = (A @ v[..., None])[..., 0]
        v = v / (v.norm(dim=-1, keepdim=True) + 1e-9)
    mass = torch.sqrt(((M2 @ v[..., None])[..., 0] * v).sum(-1).clamp(min=0) + 1e-9)
    return v, mass


class NeutralinoFFN(nn.Module):
    """Idea 149, the neutralino half of the same idea. The neutralino is the lightest
    supersymmetric particle: stable, neutral, a dark-matter candidate, and a Majorana
    fermion (its own antiparticle), made of four states (bino, wino, two higgsinos) mixed by
    a 4 x 4 mass matrix. Each of L units builds that matrix from the input (M1, M2, mu = W x)
    with learned electroweak mixings, finds its lightest state softly (_lightest, 8 steps) and
    reads its mass and its composition v^2 (bino, wino, higgsino fractions; sign-free, as fits
    a Majorana state). L = 3 d_ff / 8 units keep the SwiGLU budget."""

    def __init__(self, d, d_ff, iters=8):
        super().__init__()
        L = max(1, int(3 * d_ff / 8))
        self.L, self.iters = L, iters
        self.w = nn.Linear(d, 3 * L, bias=True)
        self.g = nn.Parameter(torch.full((L, 4), 0.3) * torch.tensor([0.5, 1.0, 1.0, 0.5]))
        self.out = nn.Linear(5 * L, d, bias=False)

    def forward(self, x):
        M1, M2, mu = self.w(x).float().view(*x.shape[:-1], self.L, 3).unbind(-1)
        M = _neutralino_mass(M1, M2, mu, self.g)
        v, mass = _ckpt(self, _lightest, M, self.iters)                 # 8 steps: 6.2 GB kept otherwise
        return self.out(torch.cat([v.pow(2), mass[..., None]], -1).flatten(-2).to(x.dtype))


# =========================================================================== idea 150 (user's idea)
def _solid_angle(n1, n2, n3):
    """Signed solid angle of the spherical triangle (n1, n2, n3) (unit vectors), by
    tan(Omega / 2) = n1 . (n2 x n3) / (1 + n1.n2 + n2.n3 + n3.n1) (Van Oosterom-Strackee)."""
    num = (n1 * torch.cross(n2, n3, dim=-1)).sum(-1)
    den = 1 + (n1 * n2).sum(-1) + (n2 * n3).sum(-1) + (n3 * n1).sum(-1)
    return 2 * torch.atan2(num, den + 1e-7)


def _skyrmion_density(n):
    """n: (..., g, g, 3) unit spins on a g x g torus. Topological charge density per plaquette
    (Berg-Luscher: each plaquette split into two triangles, solid angles / 4 pi); the total
    over the torus is an integer, the number of times the spins wrap the sphere."""
    a = n
    b = n.roll(-1, dims=-2)                                    # right neighbour
    c = n.roll((-1, -1), dims=(-3, -2))                        # diagonal
    e = n.roll(-1, dims=-3)                                    # upper neighbour
    return (_solid_angle(a, b, c) + _solid_angle(a, c, e)) / (4 * math.pi)


class SkyrmionFFN(nn.Module):
    """Idea 150, the user's idea of 2026-12-29: "make skyrmions a part".
    A skyrmion is a whirl of spins whose winding number (topological charge Q) cannot change
    under smooth deformation: a feature that small noise does not move. Each of L units
    makes a g x g = 4 x 4 torus of unit spins from the input (n = normalise(W x)) and reads
    (1) the charge density of each of its 16 plaquettes (continuous, they sum to Q), (2) Q
    itself (an integer on a torus; constant almost everywhere, so it carries no gradient, the
    densities do) and (3) the exchange energy, the mean alignment of neighbouring spins
    (the term that makes a skyrmion cost energy to create). L = 3 d_ff / 66 units keep the
    SwiGLU budget (48 numbers in, 18 out per unit)."""

    def __init__(self, d, d_ff, g=4):
        super().__init__()
        nf = g * g + 2
        L = max(1, int(3 * d_ff / (3 * g * g + nf)))
        self.L, self.g = L, g
        self.w = nn.Linear(d, L * g * g * 3, bias=True)
        self.out = nn.Linear(L * nf, d, bias=False)

    def forward(self, x):
        g = self.g
        n = F.normalize(self.w(x).float().view(*x.shape[:-1], self.L, g, g, 3), dim=-1)
        q = _skyrmion_density(n).flatten(-2)                             # (..., L, g*g)
        Q = q.sum(-1, keepdim=True)
        ex = ((n * n.roll(-1, dims=-2)).sum(-1) + (n * n.roll(-1, dims=-3)).sum(-1)).mean((-1, -2))[..., None] / 2
        return self.out(torch.cat([q, Q, ex], -1).flatten(-2).to(x.dtype))


# =========================================================================== ideas 151-155
class DickeMixer(nn.Module):
    """Idea 151 (Dicke superradiance as a mixer). Every pixel's emitters give a complex
    amplitude z = a e^{i phi} per channel (a, phi from the input). The field keeps the
    coherent sum S_t = lambda S_{t-1} + z_t (lambda = gamma e^{i omega}, omega fixed per channel)
    and the incoherent sum N_t = gamma^2 N_{t-1} + |z_t|^2. Emitters in phase radiate
    together, |S|^2 ~ N^2, out of phase they do not, |S|^2 ~ N: the output reads the
    superradiant excess |S|^2 - N (pure interference between different pixels) and S itself,
    normalised. Both sums are linear recurrences (exact scans)."""

    def __init__(self, d):
        super().__init__()
        r = max(2, d // 4)
        self.r = r
        self.wa = nn.Linear(d, r, bias=False)
        self.wp = nn.Linear(d, r, bias=False)
        self.register_buffer("omega", torch.linspace(0, math.pi / 4, r))
        self.register_buffer("gamma", torch.linspace(0.9, 0.995, r))
        self.out = nn.Linear(3 * r, d, bias=False)
        self.gt = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        a, ph = self.wa(x).float(), self.wp(x).float()
        z = torch.polar(a.abs() + 1e-9, ph + math.pi * (a < 0))                     # signed a as a phase
        st = None if cache is None else cache.get("dk")
        S0, N0 = (torch.zeros(B, self.r, dtype=torch.complex64, device=x.device),) * 2 if st is None else st
        lamS = torch.complex(torch.log(self.gamma), self.omega)
        lamN = torch.complex(2 * torch.log(self.gamma), torch.zeros_like(self.omega))
        S, S1 = _lti_scan(lamS, z, S0)
        N, N1 = _lti_scan(lamN, (z.abs() ** 2).to(torch.complex64), N0)
        if cache is not None:
            cache["dk"] = (S1.detach(), N1.detach())
        excess = S.abs() ** 2 - N.real
        f = torch.cat([excess, S.real, S.imag], -1)
        return (self.out(_rmsn(f)) * F.silu(self.gt(x).float())).to(x.dtype)


def _bcs_gap(xi, g, T, iters=12, d0=1.0, damp=0.5):
    """Solve the BCS gap equation Delta = (g / K) sum_k Delta tanh(E_k / 2T) / (2 E_k),
    E_k = sqrt(xi_k^2 + Delta^2), by damped fixed-point iteration from Delta = d0
    (Delta <- (1 - damp) Delta + damp * rhs; damp = 1 is the plain iteration). Damping keeps
    the map gentle near the phase transition, where the plain one amplified fp32 rounding
    1000-fold (decode diff 6e-3). xi: (..., K), g, T: (...). Returns Delta (...)."""
    D = torch.full_like(g, d0)
    for _ in range(iters):
        E = torch.sqrt(xi * xi + D[..., None] ** 2 + 1e-9)
        D = (1 - damp) * D + damp * D * g * (torch.tanh(E / (2 * T[..., None])) / (2 * E)).mean(-1)
    return D


class BCSFFN(nn.Module):
    """Idea 152 (superconductivity as an FFN). Each unit is a little superconductor: K = 8
    electron levels xi_k = grid - mu (mu from the input), a pairing coupling g and a
    temperature T from the input. It solves the BCS gap equation for itself (12 fixed-point
    steps) and reads the gap Delta and the pair occupations v_k^2 = (1 - xi_k / E_k) / 2.
    Below a critical coupling (or above a critical temperature) Delta collapses to 0 (a phase
    transition), above it opens: a nonlinearity with a physical threshold.
    L = 3 d_ff / 12 units keep the SwiGLU budget."""

    def __init__(self, d, d_ff, K=8, iters=12):
        super().__init__()
        L = max(1, int(3 * d_ff / (3 + K + 1)))
        self.L, self.iters = L, iters
        self.w = nn.Linear(d, 3 * L, bias=True)
        self.register_buffer("grid", torch.linspace(-1, 1, K))
        self.out = nn.Linear((K + 1) * L, d, bias=False)

    def forward(self, x):
        mu, gr, tr = self.w(x).float().view(*x.shape[:-1], self.L, 3).unbind(-1)
        g = 0.1 + 2.9 * torch.sigmoid(gr)                       # coupling in (0.1, 3)
        T = F.softplus(tr) + 0.05                               # not below 0.05: tanh steps stay soft
        xi = self.grid - torch.tanh(mu)[..., None]
        D = _ckpt(self, _bcs_gap, xi, g, T, self.iters)                 # 12 steps: 11.8 GB kept otherwise
        E = torch.sqrt(xi * xi + D[..., None] ** 2 + 1e-9)
        v2 = (1 - xi / E) / 2
        return self.out(torch.cat([v2, D[..., None]], -1).flatten(-2).to(x.dtype))


def _qaoa_probs(w, gam, beta):
    """One QAOA layer on 4 qubits, all 6 edges weighted by w (..., 6): from |+>^4 apply
    exp(-i gam C), C = sum_e w_e Z_i Z_j, then exp(-i beta X) on every qubit; returns the 16
    measurement probabilities (..., 16)."""
    bits = torch.tensor([[(b >> (3 - q)) & 1 for q in range(4)] for b in range(16)], device=w.device).float()
    zz = 1 - 2 * bits                                                                   # (16, 4) +-1
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    Cz = torch.stack([zz[:, i] * zz[:, j] for i, j in pairs], -1)                       # (16, 6)
    C = w @ Cz.T                                                                         # (..., 16)
    psi = torch.polar(torch.full_like(C, 0.25), -gam[..., None] * C)
    c, s = torch.cos(beta), torch.sin(beta)
    RX = torch.stack([torch.stack([c + 0j, -1j * s], -1), torch.stack([-1j * s, c + 0j], -1)], -2)   # (..., 2, 2)
    psi = psi.view(*psi.shape[:-1], 2, 2, 2, 2)
    psi = torch.einsum("...ab,...bcde->...acde", RX, psi)
    psi = torch.einsum("...ab,...cbde->...cade", RX, psi)
    psi = torch.einsum("...ab,...cdbe->...cdae", RX, psi)
    psi = torch.einsum("...ab,...cdeb->...cdea", RX, psi)
    return psi.reshape(*psi.shape[:-4], 16).abs() ** 2


class QAOAFFN(nn.Module):
    """Idea 153. Each unit runs one exact layer of the quantum approximate optimisation
    algorithm on 4 qubits: the input sets the 6 edge weights of a small Ising (MaxCut-like)
    problem and the two angles gamma, beta; the output reads the 16 measurement
    probabilities (which cuts the circuit favours). L = 3 d_ff / 24 units keep the budget."""

    def __init__(self, d, d_ff):
        super().__init__()
        L = max(1, int(3 * d_ff / 24))
        self.L = L
        self.w = nn.Linear(d, 8 * L, bias=True)
        self.out = nn.Linear(16 * L, d, bias=False)

    def forward(self, x):
        p = self.w(x).float().view(*x.shape[:-1], self.L, 8)
        P = _qaoa_probs(p[..., :6], p[..., 6], p[..., 7])
        return self.out(P.flatten(-2).to(x.dtype))


_PHI = (1 + math.sqrt(5)) / 2


def _fib_braid(w):
    """Fibonacci anyons: three tau anyons, a 2-dim fusion space. R = diag(e^{-4 pi i/5},
    e^{3 pi i/5}), F = [[1/phi, 1/sqrt(phi)], [1/sqrt(phi), -1/phi]], sigma1 = R, sigma2 = F R F.
    w: (..., K) real exponents of the braid word sigma1^w1 sigma2^w2 sigma1^w3 ... (a soft
    braid: sigma^w = diag phases ^ w). Applied to |0>, returns the state (..., 2) complex."""
    Fm = torch.tensor([[1 / _PHI, _PHI ** -0.5], [_PHI ** -0.5, -1 / _PHI]], device=w.device).to(torch.complex64)
    ang = torch.tensor([-4 * math.pi / 5, 3 * math.pi / 5], device=w.device)
    psi = torch.zeros(*w.shape[:-1], 2, dtype=torch.complex64, device=w.device)
    psi[..., 0] = 1
    for k in range(w.shape[-1]):
        Rw = torch.polar(torch.ones_like(w[..., k:k + 1].expand(*w.shape[:-1], 2)), w[..., k:k + 1] * ang)
        if k % 2 == 0:
            psi = Rw * psi
        else:
            psi = (Fm @ (Rw * (Fm @ psi[..., None])[..., 0])[..., None])[..., 0]
    return psi


class AnyonFFN(nn.Module):
    """Idea 154, continuing the user's idea 71 (braiding of anyons). Each unit braids three
    Fibonacci anyons: the input chooses the soft exponents of a braid word of K = 6
    alternating generators, and the output reads the resulting state of the 2-dim fusion
    space: both probabilities and the interference Re, Im of psi_0 psi_1^*. Braiding is the
    computation of a topological quantum computer (Fibonacci anyons are universal), and the
    result depends only on the braid, not on how the anyons are moved.
    L = 3 d_ff / 10 units keep the budget."""

    def __init__(self, d, d_ff, K=6):
        super().__init__()
        L = max(1, int(3 * d_ff / (K + 4)))
        self.L, self.K = L, K
        self.w = nn.Linear(d, K * L, bias=True)
        self.out = nn.Linear(4 * L, d, bias=False)

    def forward(self, x):
        psi = _fib_braid(self.w(x).float().view(*x.shape[:-1], self.L, self.K))
        p = psi.abs() ** 2
        c = psi[..., 0] * psi[..., 1].conj()
        return self.out(torch.cat([p, c.real[..., None], c.imag[..., None]], -1).flatten(-2).to(x.dtype))


def _grover(o, iters=2):
    """Amplitude amplification over N items: the oracle turns item i by e^{i pi o_i}
    (o in [0, 1]: a soft mark, o = 1 is Grover's sign flip), the diffusion reflects about the
    uniform state, `iters` times, from the uniform state. o: (..., N) -> probabilities."""
    N = o.shape[-1]
    psi = torch.full(o.shape, N ** -0.5, dtype=torch.complex64, device=o.device)
    ph = torch.polar(torch.ones_like(o), math.pi * o)
    for _ in range(iters):
        psi = psi * ph
        psi = 2 * psi.mean(-1, keepdim=True) - psi
    return psi.abs() ** 2


class GroverFFN(nn.Module):
    """Idea 155 (the user's idea 14 exit, qgrover, moved into the FFN). Each unit holds N = 16
    items; the input marks them softly (o = sigmoid(W x)); two rounds of amplitude
    amplification concentrate the probability on the marked items, and the output reads the
    16 probabilities: a quantum alternative to softmax over the unit's items.
    L = 3 d_ff / 32 units keep the budget."""

    def __init__(self, d, d_ff, N=16, iters=2):
        super().__init__()
        L = max(1, int(3 * d_ff / (2 * N)))
        self.L, self.N, self.iters = L, N, iters
        self.w = nn.Linear(d, N * L, bias=True)
        self.out = nn.Linear(N * L, d, bias=False)

    def forward(self, x):
        o = torch.sigmoid(self.w(x).float().view(*x.shape[:-1], self.L, self.N))
        return self.out(_grover(o, self.iters).flatten(-2).to(x.dtype))


# =========================================================================== ideas 156-157 (user's idea)
def _gell_mann():
    """The 8 Gell-Mann matrices lambda^a (3 x 3, Tr lambda^a lambda^b = 2 delta^ab) and the
    SU(3) structure constants f^abc (antisymmetric) and d^abc (symmetric)."""
    L = torch.zeros(8, 3, 3, dtype=torch.complex64)
    L[0, 0, 1] = L[0, 1, 0] = 1
    L[1, 0, 1], L[1, 1, 0] = -1j, 1j
    L[2, 0, 0], L[2, 1, 1] = 1, -1
    L[3, 0, 2] = L[3, 2, 0] = 1
    L[4, 0, 2], L[4, 2, 0] = -1j, 1j
    L[5, 1, 2] = L[5, 2, 1] = 1
    L[6, 1, 2], L[6, 2, 1] = -1j, 1j
    L[7, 0, 0] = L[7, 1, 1] = 1 / math.sqrt(3)
    L[7, 2, 2] = -2 / math.sqrt(3)
    comm = torch.einsum("bij,cjk->bcik", L, L) - torch.einsum("cij,bjk->bcik", L, L)
    anti = torch.einsum("bij,cjk->bcik", L, L) + torch.einsum("cij,bjk->bcik", L, L)
    f = (-0.25j * torch.einsum("aij,bcji->abc", L, comm)).real
    dd = (0.25 * torch.einsum("aij,bcji->abc", L, anti)).real
    return L, f, dd


def _hadron_feats(q, qb, g, lam, f, dd):
    """Colour-singlet (observable) amplitudes of quark colour states. q: (..., 4, 3) complex
    quarks, qb: (..., 2, 3) complex antiquarks (anti-triplet), g: (..., 3, 8) real gluons
    (adjoint). Returns (..., 8) probabilities |amplitude|^2 of
    meson q1 qb1, baryon q1 q2 q3, tetraquark (q1 q2)(qb1 qb2), pentaquark q1 q2 q3 q4 qb1,
    hybrid meson q1 qb1 g1, glueballs g1 g2, f g1 g2 g3 and d g1 g2 g3.
    Every one is unchanged when all colours turn together (q -> U q, qb -> U* qb,
    g -> R(U) g): only colour-neutral combinations are seen (confinement)."""
    q1, q2, q3, q4 = q.unbind(-2)
    b1, b2 = qb.unbind(-2)
    g1, g2, g3 = g.unbind(-2)
    det = lambda a, b, c: (a * torch.linalg.cross(b, c)).sum(-1)  # noqa: E731
    meson = (q1 * b1).sum(-1)
    baryon = det(q1, q2, q3)
    tetra = (torch.linalg.cross(q1, q2) * torch.linalg.cross(b1, b2)).sum(-1)
    penta = det(q1, q2, q3) * (q4 * b1).sum(-1) - det(q1, q2, q4) * (q3 * b1).sum(-1)
    hybrid = torch.einsum("...i,aij,...j,...a->...", b1, lam, q1, g1.to(lam.dtype))
    gg = (g1 * g2).sum(-1)
    fggg = torch.einsum("abc,...a,...b,...c->...", f, g1, g2, g3)
    dggg = torch.einsum("abc,...a,...b,...c->...", dd, g1, g2, g3)
    amps = [meson, baryon, tetra, penta, hybrid]
    return torch.stack([a.abs() ** 2 for a in amps] + [gg ** 2, fggg ** 2, dggg ** 2], -1)


class HadronFFN(nn.Module):
    """Idea 156, the user's idea of 2026-12-29: "build in special things such as exotic mesons
    and exotic baryons as compute elements". Each unit makes, from the input, the colour
    states (qutrits) of 4 quarks and 2 antiquarks (unit complex 3-vectors) and of 3 gluons
    (real 8-vectors, unit), and reads how strongly they bind into colour-neutral hadrons, the
    only things an observer can see: ordinary meson and baryon, and the exotic tetraquark,
    pentaquark, hybrid meson and two- and three-gluon glueballs (_hadron_feats).
    L = 3 d_ff / 68 units keep the SwiGLU budget (60 numbers in, 8 out per unit)."""

    def __init__(self, d, d_ff):
        super().__init__()
        L = max(1, int(3 * d_ff / 68))
        self.L = L
        self.w = nn.Linear(d, L * 60, bias=True)
        lam, f, dd = _gell_mann()
        self.register_buffer("lam", lam)
        self.register_buffer("f", f)
        self.register_buffer("dd", dd)
        self.out = nn.Linear(L * 8, d, bias=False)

    def forward(self, x):
        z = self.w(x).float().view(*x.shape[:-1], self.L, 60)
        cq = torch.complex(z[..., :18], z[..., 18:36]).view(*z.shape[:-1], 6, 3)
        cq = cq / (cq.abs().pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)
        g = F.normalize(z[..., 36:].view(*z.shape[:-1], 3, 8), dim=-1)
        feats = _hadron_feats(cq[..., :4, :], cq[..., 4:, :], g, self.lam, self.f, self.dd)
        return self.out(feats.flatten(-2).to(x.dtype))


def _decay_scan(gamma_log, b, h0):
    """Real h_t = gamma h_{t-1} + b_t per channel (exact, via _lti_scan). gamma_log: (n,),
    b: (B, T, n), h0: (B, n). Returns all h and the last."""
    hs, h = _lti_scan(torch.complex(gamma_log, torch.zeros_like(gamma_log)), b.to(torch.complex64),
                      h0.to(torch.complex64))
    return hs.real, h.real


class BaryonMixer(nn.Module):
    """Idea 157, the same idea as a token mixer. Each pixel is a quark with a colour
    q_t (unit real 3-vector per head) and an antiquark colour qb_t, and carries a value v_t.
    Baryon channel: the pixel binds with every earlier pair (s < u < t) into a colour
    singlet with amplitude det(q_s, q_u, q_t) and gathers (v_s + v_u) / 2 with that signed
    amplitude, decayed by gamma^(t - s):
        y_b = sum_{s<u<t} gamma^(t-s) det(q_s, q_u, q_t) (v_s + v_u) / 2,
    computed exactly with linear recurrences (Q = sum q, D = sum of pair cross products
    q_s x q_u, and their value-carrying twins). Meson channel: the Born-like weight
    (q_t . qb_s)^2 over s <= t, normalised. Colour rotations (SO(3)) change nothing."""

    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.wq = nn.Linear(d, h * 3, bias=False)
        self.wb = nn.Linear(d, h * 3, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        gam = 1 - torch.exp(torch.linspace(math.log(1 / 16), math.log(1 / 256), h))
        self.register_buffer("glog", torch.log(gam))

    def forward(self, x, cos, sin, cache=None):
        if cache is None and self.training and torch.is_grad_enabled():   # recompute in backward:
            return torch.utils.checkpoint.checkpoint(self._fwd, x, cos, sin, None, use_reentrant=False)
        return self._fwd(x, cos, sin, cache)                              # over the 0.4 GPU cap otherwise

    def _fwd(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, hd = self.h, self.hd
        q = F.normalize(self.wq(x).float().view(B, T, H, 3), dim=-1)
        qb = F.normalize(self.wb(x).float().view(B, T, H, 3), dim=-1)
        v = self.v(x).float().view(B, T, H, hd)
        gam = torch.exp(self.glog)[None, None, :, None]
        st = {} if cache is None else cache.get("by", {})
        z = lambda *s: torch.zeros(B, *s, device=x.device)  # noqa: E731
        # Q, QV: decayed inclusive sums of q and q (x) v
        rep = lambda _unused, k: self.glog.repeat_interleave(k)  # noqa: E731   per-head gamma, k channels each
        Qi, Q1 = _decay_scan(rep(None, 3), q.reshape(B, T, -1), st.get("Q", z(H * 3)))
        QVi, QV1 = _decay_scan(rep(None, 3 * hd), (q[..., :, None] * v[..., None, :]).reshape(B, T, -1),
                               st.get("QV", z(H * 3 * hd)))
        Qi, QVi = Qi.view(B, T, H, 3), QVi.view(B, T, H, 3, hd)
        Qprev = torch.cat([st.get("Q", z(H * 3)).view(B, 1, H, 3), Qi[:, :-1]], 1) * gam      # sum_{s<t}
        QVprev = torch.cat([st.get("QV", z(H * 3 * hd)).view(B, 1, H, 3, hd), QVi[:, :-1]], 1) * gam[..., None]
        pair = torch.linalg.cross(Qprev, q)                                                    # sum_{s<t} q_s x q_t
        pairv = (torch.linalg.cross(QVprev.transpose(-1, -2), q[..., None, :].expand(B, T, H, hd, 3)).transpose(-1, -2)
                 + pair[..., None] * v[..., None, :]) / 2                                       # (B, T, H, 3, hd)
        Di, D1 = _decay_scan(rep(None, 3 * hd), pairv.reshape(B, T, -1), st.get("DV", z(H * 3 * hd)))
        Di = Di.view(B, T, H, 3, hd)
        Dprev = torch.cat([st.get("DV", z(H * 3 * hd)).view(B, 1, H, 3, hd), Di[:, :-1]], 1) * gam[..., None]
        yb = torch.einsum("bthc,bthcd->bthd", q, Dprev)                                         # sum_{s<u<t}
        if getattr(self, "keep_yb", False):                       # for the brute-force test
            self.last_yb = yb.detach()
        # meson channel: (q_t . qb_s)^2 as a linear attention with feature (x) itself
        fb = (qb[..., :, None] * qb[..., None, :]).reshape(B, T, H, 9)
        Si, S1 = _decay_scan(rep(None, 9 * hd), (fb[..., :, None] * v[..., None, :]).reshape(B, T, -1),
                             st.get("S", z(H * 9 * hd)))
        Zi, Z1 = _decay_scan(rep(None, 9), fb.reshape(B, T, -1), st.get("Z", z(H * 9)))
        fq = (q[..., :, None] * q[..., None, :]).reshape(B, T, H, 9)
        ym = torch.einsum("bthk,bthkd->bthd", fq, Si.view(B, T, H, 9, hd)) / (
            torch.einsum("bthk,bthk->bth", fq, Zi.view(B, T, H, 9))[..., None] + 1e-6)
        if cache is not None:
            cache["by"] = {"Q": Q1.detach(), "QV": QV1.detach(), "DV": D1.detach(), "S": S1.detach(), "Z": Z1.detach()}
        # yb is tiny at the first pixels (few pairs, determinants cancel): a hard RMS norm blew
        # its rounding up (decode diff 2.5e-4 with 4 threads), so its floor is 1e-2
        o = (yb * torch.rsqrt(yb.pow(2).mean(-1, keepdim=True) + 1e-2) + _rmsn(ym)).reshape(B, T, C)
        return self.o((o * F.silu(self.g(x).float())).to(x.dtype))


# =========================================================================== ideas 158-160 (user's idea)
def _polariton(Ec, Ex, g):
    """Exciton-polaritons: a photon (energy Ec) and an exciton (Ex) coupled with strength g.
    E_{+-} = (Ec + Ex) / 2 +- sqrt(((Ec - Ex) / 2)^2 + g^2); the lower polariton's exciton
    fraction (Hopfield coefficient) |X|^2 = (1 + (Ec - Ex) / (2 W)) / 2, W the square root.
    The branches never cross (anticrossing, gap 2 g at resonance)."""
    half = (Ec - Ex) / 2
    W = torch.sqrt(half * half + g * g + 1e-9)
    mid = (Ec + Ex) / 2
    X2 = (1 + half / W) / 2
    return mid - W, mid + W, X2


class PolaritonFFN(nn.Module):
    """Idea 158, the user's idea of 2026-12-29: "build quasiparticles in as operators" (the
    polariton). Each of L units is a light mode strongly coupled to an exciton: the input
    sets the photon energy, the exciton energy and the coupling g = softplus(.); the output
    reads the lower and upper polariton energies and how much exciton (matter) the lower one
    is. L = 3 d_ff / 6 units keep the SwiGLU budget (3 in, 3 out)."""

    def __init__(self, d, d_ff):
        super().__init__()
        L = max(1, int(3 * d_ff / 6))
        self.L = L
        self.w = nn.Linear(d, 3 * L, bias=True)
        self.out = nn.Linear(3 * L, d, bias=False)

    def forward(self, x):
        Ec, Ex, gr = self.w(x).float().view(*x.shape[:-1], self.L, 3).unbind(-1)
        lo, hi, X2 = _polariton(Ec, Ex, F.softplus(gr))
        return self.out(torch.stack([lo, hi, X2], -1).flatten(-2).to(x.dtype))


class MagnonMixer(nn.Module):
    """Idea 159, the magnon. Information from a past pixel reaches the present as a spin-wave
    (magnon) wave packet running along a chain: the amplitude to have moved Delta sites in
    time tau is the continuous-time quantum walk amplitude on the chain,
    K(Delta) = [exp(i tau J A)]_{0, Delta} (A the chain's hopping matrix, W = 32 sites),
    which spreads ballistically with a light-cone front at Delta ~ 2 J tau. Each of c channel
    groups has its own exchange J tau (learned); a pixel gathers its past through that
    kernel, y_t = sum_{Delta < W} K(Delta) b_{t - Delta}, and reads Re, Im. Causal, finite
    window; decoding keeps the last W - 1 inputs."""

    def __init__(self, d, W=32):
        super().__init__()
        c = max(2, d // 8)
        self.c, self.W = c, W
        self.b = nn.Linear(d, c, bias=False)
        self.jt_log = nn.Parameter(torch.log(torch.linspace(1.0, 10.0, c)))
        A = torch.diag(torch.ones(W - 1), 1) + torch.diag(torch.ones(W - 1), -1)
        self.register_buffer("A", A)
        self.out = nn.Linear(2 * c, d, bias=False)
        self.gt = nn.Linear(d, d, bias=False)

    def kernel(self):
        jt = torch.exp(self.jt_log)
        U = torch.linalg.matrix_exp(1j * jt[:, None, None] * self.A.to(torch.complex64))   # (c, W, W)
        return U[:, 0, :]                                                                  # (c, W): K(Delta)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        W = self.W
        b = self.b(x).float()                                                              # (B, T, c)
        prev = None if cache is None else cache.get("mg_prev")
        prev = torch.zeros(B, W - 1, self.c, device=x.device) if prev is None else prev
        full = torch.cat([prev, b], 1)                                                     # (B, W-1+T, c)
        if cache is not None:
            cache["mg_prev"] = full[:, -(W - 1):].detach()
        win = full.unfold(1, W, 1)                                                         # (B, T, c, W): oldest..newest
        K = self.kernel().flip(-1)                                                         # match oldest..newest
        y = torch.einsum("btcw,cw->btc", win.to(torch.complex64), K)
        f = torch.cat([y.real, y.imag], -1)
        return (self.out(f) * F.silu(self.gt(x).float())).to(x.dtype)


def _exciton(te, th, V, Ef, N=8, steps=8, tau=0.15):
    """An electron and a hole on N sites (open chain), hopping te, th, attracted by
    -V / (|i - j| + 1), in a field Ef (linear potential, opposite for the two). The two-body
    ground state is approached by imaginary-time steps psi <- normalise(psi - tau H psi) from
    the uniform state. Returns P(|i - j| = r) for r = 0..N-1 and the energy <H>."""
    sh = te.shape
    i = torch.arange(N, device=te.device).float()
    dist = (i[:, None] - i[None, :]).abs()
    Uc = -V[..., None, None] / (dist + 1)                                                  # (..., N, N)
    pot = Ef[..., None, None] * (i[:, None] - i[None, :])
    diag = Uc + pot

    def H(p):
        he = torch.zeros_like(p)
        he[..., 1:, :] += p[..., :-1, :]
        he[..., :-1, :] += p[..., 1:, :]
        hh = torch.zeros_like(p)
        hh[..., :, 1:] += p[..., :, :-1]
        hh[..., :, :-1] += p[..., :, 1:]
        return -te[..., None, None] * he - th[..., None, None] * hh + diag * p

    def one(p):
        p = p - tau * H(p)
        return p / (p.pow(2).sum((-1, -2), keepdim=True).sqrt() + 1e-9)

    psi = torch.full((*sh, N, N), 1.0 / N, device=te.device)
    for _ in range(steps):
        # while the outer checkpoint recomputes in backward, keep only one step at a time
        # (all 8 steps of (..., 8, 8) states went over the 0.4 GPU cap, 2026-12-29)
        psi = torch.utils.checkpoint.checkpoint(one, psi, use_reentrant=False) if torch.is_grad_enabled() else one(psi)
    prob = psi.pow(2)
    Pr = torch.stack([(prob * (dist == r)).sum((-1, -2)) for r in range(N)], -1)
    E = (psi * H(psi)).sum((-1, -2))
    return Pr, E


class ExcitonFFN(nn.Module):
    """Idea 160, the exciton: an electron and a hole bound by their Coulomb attraction. Each
    unit makes, from the input, the two hoppings, the attraction V and a field, cools the
    two-body state for 8 steps and reads how far apart the pair is (P(r), r = 0..7) and its
    energy: tightly bound (P peaked at 0) for strong V, spread out for weak V or a strong
    field (field ionisation). L = 3 d_ff / 13 units keep the SwiGLU budget (4 in, 9 out)."""

    def __init__(self, d, d_ff, N=8):
        super().__init__()
        L = max(1, int(3 * d_ff / (4 + N + 1)))
        self.L, self.N = L, N
        self.w = nn.Linear(d, 4 * L, bias=True)
        self.out = nn.Linear((N + 1) * L, d, bias=False)

    def forward(self, x):
        a, b, c, e = self.w(x).float().view(*x.shape[:-1], self.L, 4).unbind(-1)
        te, th = 0.2 + torch.sigmoid(a), 0.2 + torch.sigmoid(b)
        V = 3 * torch.sigmoid(c)
        Ef = 0.3 * torch.tanh(e)
        # 32 units at a time, each recomputed in backward: all 162 units' (..., 8, 8) states at
        # once went over the 0.4 GPU cap even with the steps checkpointed (2026-12-29 07:28)
        outs = [_ckpt(self, _exciton, te[..., j:j + 32], th[..., j:j + 32], V[..., j:j + 32],
                      Ef[..., j:j + 32], self.N) for j in range(0, self.L, 32)]
        Pr = torch.cat([o[0] for o in outs], -2)
        E = torch.cat([o[1] for o in outs], -1)
        return self.out(torch.cat([Pr, E[..., None]], -1).flatten(-2).to(x.dtype))


FFNS2 = ("ffn_mzi", "ffn_tritter", "ffn_ising", "ffn_ptrace", "ffn_unitary", "ffn_imagtime",
         "ffn_spike", "ffn_crossbar", "ffn_hom", "ffn_ring", "ffn_sphere", "ffn_mobius",
         "ffn_mobius2", "ffn_mobius3", "ffn_gravdark", "ffn_fock", "ffn_berry", "ffn_fermi",
         "ffn_tunnel", "ffn_neutralino", "ffn_skyrmion", "ffn_bcs", "ffn_qaoa", "ffn_anyon",
         "ffn_grover", "ffn_hadron", "ffn_polariton", "ffn_exciton", "ffn_mbl", "ffn_darwin",
         "ffn_superpose")


# =========================================================================== ideas 163-175 (2026-12-29 04:41-)
class MIPTMixer(nn.Module):
    """Idea 163 (measurement-induced transitions, AVERAGED). g groups of a 2-qubit density
    matrix rho (4 x 4). Each step a fixed random unitary U scrambles it and each basis state
    is measured with probability p (learned per layer); on average this is the dephasing
    channel rho -> (1 - p) U rho U^dag + p diag(U rho U^dag). The input feeds a pure state:
    rho_t = gamma Phi(rho_{t-1}) + (1 - gamma) |in_t><in_t|. p -> 0 keeps coherences (quantum
    memory spreads), p -> 1 makes rho diagonal at once (classical). Only the averaged dynamics:
    the entanglement transition of single measurement trajectories is not modelled (it needs a
    stochastic, nonlinear scan). The 16 x 16 superoperator is LTI: exact chunked powers."""

    def __init__(self, d, seed=163):
        super().__init__()
        self.g, self.m = max(1, d // 16), 4
        g, m = self.g, self.m
        self.inr = nn.Linear(d, g * m, bias=False)
        self.ini = nn.Linear(d, g * m, bias=False)
        self.register_buffer("U", _haar(m, g, seed))
        self.p_logit = nn.Parameter(torch.zeros(1))
        self.register_buffer("gamma", torch.linspace(0.85, 0.99, g))
        self.out = nn.Linear(g * m * m, d, bias=False)
        self.gt = nn.Linear(d, d, bias=False)

    def superop(self):
        m = self.m
        UU = torch.einsum("gij,gkl->gikjl", self.U, self.U.conj()).reshape(self.g, m * m, m * m)  # rho -> U rho U^dag
        dg = torch.zeros(m * m, device=UU.device)
        dg[torch.arange(m) * (m + 1)] = 1                                                    # keep only diagonal
        p = torch.sigmoid(self.p_logit)
        return self.gamma[:, None, None] * ((1 - p) * UU + p * dg[None, :, None] * UU)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        g, m = self.g, self.m
        z = torch.complex(self.inr(x).float(), self.ini(x).float()).view(B, T, g, m)
        z = z / (z.abs().pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)
        src = (z[..., :, None] * z[..., None, :].conj()).reshape(B, T, g, m * m)
        b = (1 - self.gamma)[:, None] * src
        Phi = self.superop()
        h = None if cache is None else cache.get("mi_h")
        h = torch.zeros(B, g, m * m, dtype=torch.complex64, device=x.device) if h is None else h
        L = 32
        P = [torch.eye(m * m, dtype=torch.complex64, device=x.device).expand(g, m * m, m * m)]
        for _ in range(L):
            P.append(Phi @ P[-1])
        P = torch.stack(P)
        hs = []
        for c0 in range(0, T, L):
            bc = b[:, c0:c0 + L]
            n = bc.shape[1]
            r = torch.arange(n, device=x.device)
            dt = r[:, None] - r[None, :]
            K = P[dt.clamp(min=0)] * (dt >= 0)[..., None, None, None]
            hc = torch.einsum("tsgij,bsgj->btgi", K, bc) + torch.einsum("tgij,bgj->btgi", P[1:n + 1], h)
            hs.append(hc)
            h = hc[:, -1]
        hs = torch.cat(hs, 1)
        if cache is not None:
            cache["mi_h"] = h.detach()
        f = torch.cat([hs.real, hs.imag], -1).view(B, T, g, 2, m * m)
        iu = torch.triu_indices(m, m, device=x.device)
        idx = iu[0] * m + iu[1]
        feat = torch.cat([f[..., 0, :][..., idx], f[..., 1, :][..., idx[iu[0] != iu[1]]]], -1)  # 10 + 6 = 16
        y = self.out(feat.reshape(B, T, -1))
        return (y * F.silu(self.gt(x).float())).to(x.dtype)


class MBLFFN(nn.Module):
    """Idea 164 (localization; single-particle Anderson form, no interactions). Each unit is
    a chain of N = 8 sites with fixed random site energies (seeded) scaled by a learned
    disorder W, hopping 1. The input sets the initial excitation psi_0 (unit vector); after
    a fixed time tau = 4 the output reads |psi(tau)|^2 and the inverse participation ratio.
    Strong W: the excitation stays where it was put (memory); weak W: it spreads (mixing).
    U = exp(-i H tau) depends only on W, so it is computed once per forward.
    L = 3 d_ff / (2 N + 1) units keep the SwiGLU budget."""

    def __init__(self, d, d_ff, N=8, tau=4.0, seed=164):
        super().__init__()
        L = max(1, int(3 * d_ff / (2 * N + 1)))
        self.L, self.N, self.tau = L, N, tau
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer("eps", torch.rand(L, N, generator=gen) * 2 - 1)
        hop = torch.diag(torch.ones(N - 1), 1) + torch.diag(torch.ones(N - 1), -1)
        self.register_buffer("hop", hop)
        self.W_log = nn.Parameter(torch.log(torch.linspace(0.3, 6.0, L)))
        self.w = nn.Linear(d, L * N, bias=True)
        self.out = nn.Linear(L * (N + 1), d, bias=False)

    def unitary(self):
        H = -self.hop + torch.exp(self.W_log)[:, None, None] * torch.diag_embed(self.eps)
        return torch.linalg.matrix_exp(-1j * self.tau * H.to(torch.complex64))          # (L, N, N)

    def forward(self, x):
        psi0 = F.normalize(self.w(x).float().view(*x.shape[:-1], self.L, self.N), dim=-1)
        psi = torch.einsum("lij,...lj->...li", self.unitary(), psi0.to(torch.complex64))
        p = psi.abs() ** 2
        ipr = p.pow(2).sum(-1, keepdim=True)
        return self.out(torch.cat([p, ipr], -1).flatten(-2).to(x.dtype))


class DarwinFFN(nn.Module):
    """Idea 165 (quantum Darwinism). The input's features are copied into F = 8 environment
    fragments, each through its own map (z_f = tanh(A_f x)); the next layer reads only what
    the fragments agree on: the consensus mean_f z_f times the agreement 1 - var_f z_f (1 when
    all fragments carry the same value). While training, each fragment is lost with
    probability 1/4 (part of the environment is not observed), so only redundantly copied
    features survive reliably. m = 3 d_ff / (F + 1) features keep the SwiGLU budget."""

    def __init__(self, d, d_ff, Fr=8, drop=0.25):
        super().__init__()
        m = max(1, int(3 * d_ff / (Fr + 1)))
        self.m, self.Fr, self.drop = m, Fr, drop
        self.A = nn.Linear(d, Fr * m, bias=True)
        self.out = nn.Linear(m, d, bias=False)

    def forward(self, x):
        z = torch.tanh(self.A(x).float()).view(*x.shape[:-1], self.Fr, self.m)
        keep = torch.ones_like(z[..., :1])
        if self.training and self.drop > 0:
            keep = (torch.rand_like(z[..., :1]) > self.drop).float()
            keep = torch.where(keep.sum(-2, keepdim=True) > 0, keep, torch.ones_like(keep))
        n = keep.sum(-2)
        mean = (z * keep).sum(-2) / n
        var = ((z - mean[..., None, :]) ** 2 * keep).sum(-2) / n
        return self.out((mean * (1 - var)).to(x.dtype))


class TimeCrystalMixer(nn.Module):
    """Idea 166 (inspired by discrete time crystals; the interaction-induced rigidity is NOT
    modelled). Channel groups respond at subharmonics of the pixel clock: their phase turns by
    pi (period 2), 2 pi / 3 (period 3) or pi / 2 (period 4) per pixel, plus a learned detuning
    epsilon (0 at start), with slow decay: a fixed set of beats along the sequence, e.g. for a
    UTF-8 character's byte position. h_t = gamma e^{i(theta + eps)} h_{t-1} + (1 - gamma) b_t."""

    def __init__(self, d):
        super().__init__()
        r = max(3, d // 4)
        self.r = r
        self.b = nn.Linear(d, r, bias=False)
        base = torch.tensor([math.pi, 2 * math.pi / 3, math.pi / 2]).repeat((r + 2) // 3)[:r]
        self.register_buffer("theta", base)
        self.eps = nn.Parameter(torch.zeros(r))
        self.register_buffer("gamma", torch.full((r,), 0.97))
        self.out = nn.Linear(2 * r, d, bias=False)
        self.gt = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        b = (1 - self.gamma) * self.b(x).float()
        ll = torch.complex(torch.log(self.gamma), self.theta + self.eps)
        h0 = None if cache is None else cache.get("tc_h")
        h0 = torch.zeros(x.shape[0], self.r, dtype=torch.complex64, device=x.device) if h0 is None else h0
        hs, h = _lti_scan(ll, b.to(torch.complex64), h0)
        if cache is not None:
            cache["tc_h"] = h.detach()
        y = self.out(torch.cat([hs.real, hs.imag], -1))
        return (y * F.silu(self.gt(x).float())).to(x.dtype)


class ComplexTimeAttention(nn.Module):
    """Idea 169 (attention between imaginary and real time). Weights w = e^{(eps + i) s} with
    s = q . k / sqrt(hd) (RoPE on q, k): eps -> large is ordinary attention (imaginary time),
    eps -> 0 is a Feynman-like oscillating weight (real time) whose terms can cancel. The
    output divides by sum |w| (not |sum w|, which can vanish when the phases cancel), so
    |y| <= max |v|: y = sum w v / sum |w|, read as [Re y, Im y]. eps = softplus(.) per head,
    starting at 1. Quadratic like attention; decoding keeps keys and values."""

    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.eps_raw = nn.Parameter(torch.full((h,), math.log(math.e - 1)))
        self.o = nn.Linear(2 * d, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).float().view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin).float(), apply_rope(k, cos, sin).float()
        st = None if cache is None else cache.get("ct")
        if st is not None:
            k, v = torch.cat([st[0], k], 2), torch.cat([st[1], v], 2)
        if cache is not None:
            cache["ct"] = (k.detach(), v.detach())
        S = k.shape[2]
        s = q @ k.transpose(-1, -2) / math.sqrt(self.hd)
        mask = torch.arange(S, device=x.device)[None] <= (S - T + torch.arange(T, device=x.device))[:, None]
        eps = F.softplus(self.eps_raw)[None, :, None, None]
        re = (eps * s).masked_fill(~mask, float("-inf"))
        mag = torch.exp(re - re.amax(-1, keepdim=True))
        w = torch.polar(mag, s.masked_fill(~mask, 0.0))
        y = (w @ v.to(torch.complex64)) / (mag.sum(-1, keepdim=True) + 1e-9)
        y = torch.cat([y.real, y.imag], -1).transpose(1, 2).reshape(B, T, 2 * C)
        return self.o(y.to(x.dtype))


class SuperposeFFN(nn.Module):
    """Idea 172 (superposed weights). K = 4 SwiGLU branches of hidden size d_ff / K (the same
    weights in all as one SwiGLU), mixed by input-made amplitudes a_k = r_k cos(phi_k) with
    sum r_k^2 = 1 (Born-normalised moduli, phases from the input): unlike a mixture of
    experts the branches can cancel (a_k < 0). The which-branch entropy of r^2 says how
    'collapsed' the choice is; it is not read, only the mixed output."""

    def __init__(self, d, d_ff, K=4):
        super().__init__()
        hh = max(1, d_ff // K)
        self.K = K
        self.w1 = nn.Linear(d, K * hh, bias=False)
        self.w3 = nn.Linear(d, K * hh, bias=False)
        self.w2 = nn.Parameter(torch.randn(K, hh, d) / math.sqrt(hh))
        self.amp = nn.Linear(d, 2 * K, bias=True)

    def forward(self, x):
        sh = x.shape[:-1]
        hcat = (F.silu(self.w1(x).float()) * self.w3(x).float()).view(*sh, self.K, -1)
        fk = torch.einsum("...kh,khd->...kd", hcat, self.w2)
        ra, ph = self.amp(x).float().chunk(2, -1)
        r = torch.softmax(ra, -1).sqrt()
        a = r * torch.cos(ph)
        return (a[..., None] * fk).sum(-2).to(x.dtype)


def _affine_mat_scan(A, b, h0, L=32):
    """H_t = A_t H_{t-1} + b_t with A: (B, T, H, S, S), b: (B, T, H, S, D), h0: (B, H, S, D);
    doubling inside chunks of L (Hillis-Steele), chunks chained in order."""
    hs = []
    h = h0
    for c0 in range(0, b.shape[1], L):
        Ac, bc = A[:, c0:c0 + L], b[:, c0:c0 + L]
        n = bc.shape[1]
        k = 1
        while k < n:
            bc = torch.cat([bc[:, :k], Ac[:, k:] @ bc[:, :-k] + bc[:, k:]], 1)
            Ac = torch.cat([Ac[:, :k], Ac[:, k:] @ Ac[:, :-k]], 1)
            k *= 2
        hc = Ac @ h[:, None] + bc
        hs.append(hc)
        h = hc[:, -1]
    return torch.cat(hs, 1), h


class PathIntegralMixer(nn.Module):
    """Idea 175 (a path sum instead of a pair comparison). Every pixel s launches a walker that
    carries its value v_s and starts in a distribution pi_s over S = 8 states; at every later
    pixel u the walker moves with the transition matrix A_u = gamma softmax_rows(W_A x_u)
    (a Euclidean path weight e^{-S} along the pixels in between); at t the query q_t picks
    the states it listens to. y_t = sum_s q_t^T (prod_u A_u^T) pi_s v_s / (same with v = 1):
    the weight of s is the sum over all paths through every pixel between s and t (an HMM
    forward pass). Exact affine scan of the (S x D) states."""

    def __init__(self, d, h, S=8):
        super().__init__()
        self.h, self.hd, self.S = h, d // h, S
        self.wa = nn.Linear(d, h * S * S, bias=True)
        nn.init.normal_(self.wa.weight, std=0.02)
        with torch.no_grad():
            self.wa.bias.copy_((torch.eye(S) * 3.0).repeat(h, 1, 1).flatten())        # start: stay put
        self.wp = nn.Linear(d, h * S, bias=False)
        self.wq = nn.Linear(d, h * S, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gamma = 0.98

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        H, S, hd = self.h, self.S, self.hd
        A = self.gamma * torch.softmax(self.wa(x).float().view(B, T, H, S, S), -1)       # rows: from-state
        At = A.transpose(-1, -2)                                                          # acts on columns
        pi = torch.softmax(self.wp(x).float().view(B, T, H, S), -1)
        q = torch.softmax(self.wq(x).float().view(B, T, H, S), -1)
        v = self.v(x).float().view(B, T, H, hd)
        bvec = torch.cat([pi[..., None] * v[..., None, :], pi[..., None]], -1)           # (B, T, H, S, hd + 1)
        h0 = None if cache is None else cache.get("pi_h")
        h0 = torch.zeros(B, H, S, hd + 1, device=x.device) if h0 is None else h0
        # M_t = A_t^T M_{t-1} + pi_t (v_t, 1): the walker launched at t has not moved yet
        Ms, h = _affine_mat_scan(At, bvec, h0)
        if cache is not None:
            cache["pi_h"] = h.detach()
        num = torch.einsum("bths,bthsd->bthd", q, Ms[..., :hd])
        den = torch.einsum("bths,bths->bth", q, Ms[..., hd])[..., None]
        o = _rmsn(num / (den + 1e-6)).reshape(B, T, C)
        return self.o((o * F.silu(self.g(x).float())).to(x.dtype))


# =========================================================================== fp32 inside the parts
def _fp32_forward(cls):
    """Run cls.forward with autocast off and fp32 inputs, then cast back (review of
    2026-12-29): under the training's bf16 autocast, matmul / einsum turn even .float()
    inputs back into bf16, which rounded slow decays (0.999 -> 1.0), the powers (gamma Q)^k
    and the lightest-state iteration; decoding runs without autocast, so the two differed.
    The circuits in arch_mixers.py do the same."""
    f = cls.forward
    if getattr(f, "_fp32", False):
        return cls

    def fwd(self, x, *a, **k):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return f(self, x.float(), *a, **k).to(x.dtype)
    fwd._fp32 = True
    fwd.__doc__ = f.__doc__
    cls.forward = fwd
    return cls


for _cls in (BornMemory, PhaseMemory, BlochLRU, SelectiveBloch, SwapGate, Decohere, SpinEcho, RabiDrive,
             Collapse, InterferenceFFN, IsingFFN, PartialTraceFFN, HierMemory, QReservoir, UnitaryFFN,
             ImagTimeFFN, ABPhaseMemory, SpikeFFN, CrossbarFFN, HOMFFN, EnclosedFFN, MobiusFFN,
             GravDarkFFN, GravDarkMixer, FockFFN, BerryFFN, FermiFFN, TunnelFFN, HawkingMemory,
             ShorMixer, NeutrinoMixer, NeutralinoFFN, SkyrmionFFN, DickeMixer, BCSFFN, QAOAFFN,
             AnyonFFN, GroverFFN, HadronFFN, BaryonMixer, PolaritonFFN, MagnonMixer, ExcitonFFN,
             MIPTMixer, MBLFFN, DarwinFFN, TimeCrystalMixer, ComplexTimeAttention, SuperposeFFN,
             PathIntegralMixer):
    _fp32_forward(_cls)


def apply_arch2(model, o):
    """Replace every block's attention with one of ARCHS2 (keep 1 in 4 with 'hyb'),
    then wrap whatever attention there is with SwapGate when 'swapgate' is in o."""
    kinds = [a for a in ARCHS2 if a in o]
    if len(kinds) > 1:
        raise ValueError(f"pick one architecture: {kinds}")
    d, h = model.cfg.d_model, model.cfg.n_head
    if kinds:
        a = kinds[0]
        make = {"arch_bornmem": lambda: BornMemory(d, h),
                "arch_bornmem2": lambda: BornMemory(d, h, dk=8, p=2),
                "arch_phasemem": lambda: PhaseMemory(d, h),
                "arch_bloch": lambda: BlochLRU(d),
                "arch_bloch_sel": lambda: SelectiveBloch(d),
                "arch_decohere": lambda: Decohere(d, h),
                "arch_echo": lambda: SpinEcho(d),
                "arch_rabi": lambda: RabiDrive(d),
                "arch_collapse": lambda: Collapse(d, h),
                "arch_photon": lambda: HierMemory(d, h),
                "arch_qres": lambda: QReservoir(d),
                "arch_abphase": lambda: ABPhaseMemory(d, h),
                "arch_gravdark": lambda: GravDarkMixer(d, h),
                "arch_hawking": lambda: HawkingMemory(d),
                "arch_shor": lambda: ShorMixer(d),
                "arch_neutrino": lambda: NeutrinoMixer(d),
                "arch_dicke": lambda: DickeMixer(d),
                "arch_baryon": lambda: BaryonMixer(d, h),
                "arch_magnon": lambda: MagnonMixer(d),
                "arch_mipt": lambda: MIPTMixer(d),
                "arch_tcrystal": lambda: TimeCrystalMixer(d),
                "arch_ctime": lambda: ComplexTimeAttention(d, h),
                "arch_pathint": lambda: PathIntegralMixer(d, h)}[a]
        for i, blk in enumerate(model.blocks):
            if "hyb" in o and (i + 1) % 4 == 0:
                continue
            blk.attn = make()
    ffns = [f for f in FFNS2 if f in o]
    if len(ffns) > 1:
        raise ValueError(f"pick one FFN part: {ffns}")
    if ffns:
        dff = model.cfg.d_ff
        make_f = {"ffn_mzi": lambda: InterferenceFFN(d, dff, 2),
                  "ffn_tritter": lambda: InterferenceFFN(d, dff, 3),
                  "ffn_ising": lambda: IsingFFN(d, dff),
                  "ffn_ptrace": lambda: PartialTraceFFN(d, dff),
                  "ffn_unitary": lambda: UnitaryFFN(d, dff),
                  "ffn_imagtime": lambda: ImagTimeFFN(d, dff),
                  "ffn_spike": lambda: SpikeFFN(d, dff),
                  "ffn_crossbar": lambda: CrossbarFFN(d, dff),
                  "ffn_hom": lambda: HOMFFN(d, dff),
                  "ffn_ring": lambda: EnclosedFFN(d, dff, "ring"),
                  "ffn_sphere": lambda: EnclosedFFN(d, dff, "sphere"),
                  "ffn_mobius": lambda: MobiusFFN(d, dff),
                  "ffn_mobius2": lambda: MobiusFFN(d, dff, rings=2),
                  "ffn_mobius3": lambda: MobiusFFN(d, dff, rings=3),
                  "ffn_gravdark": lambda: GravDarkFFN(d, dff),
                  "ffn_fock": lambda: FockFFN(d, dff),
                  "ffn_berry": lambda: BerryFFN(d, dff),
                  "ffn_fermi": lambda: FermiFFN(d, dff),
                  "ffn_tunnel": lambda: TunnelFFN(d, dff),
                  "ffn_neutralino": lambda: NeutralinoFFN(d, dff),
                  "ffn_skyrmion": lambda: SkyrmionFFN(d, dff),
                  "ffn_bcs": lambda: BCSFFN(d, dff),
                  "ffn_qaoa": lambda: QAOAFFN(d, dff),
                  "ffn_anyon": lambda: AnyonFFN(d, dff),
                  "ffn_grover": lambda: GroverFFN(d, dff),
                  "ffn_hadron": lambda: HadronFFN(d, dff),
                  "ffn_polariton": lambda: PolaritonFFN(d, dff),
                  "ffn_exciton": lambda: ExcitonFFN(d, dff),
                  "ffn_mbl": lambda: MBLFFN(d, dff),
                  "ffn_darwin": lambda: DarwinFFN(d, dff),
                  "ffn_superpose": lambda: SuperposeFFN(d, dff)}[ffns[0]]
        for blk in model.blocks:
            blk.mlp = make_f()
    if "swapgate" in o:
        for blk in model.blocks:
            blk.attn = SwapGate(blk.attn, d, h)
    return model
