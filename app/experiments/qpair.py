"""Idea 100 (2026-12-23 night): a quantum head that predicts the NEXT TWO pixels together.

PixelLM's pixels are a 1-D stream (UTF-8 bytes packed as RGB), so "left and right" are the
two neighbours t+1 and t+2 in the stream. From the frozen model's hidden state at t (it has
seen pixels <= t only), one circuit of 2b qubits (b top bits of one channel for each pixel)
gives p(x_{t+1}, x_{t+2}) at once. Both pixels are still in the future, so nothing leaks.

  modes  indep     two separate registers, no edge between them: p = p(x1) p(x2)
                   (the baseline: what predicting one pixel at a time can express here)
         pair      + bit k of pixel 1 to bit k of pixel 2 (the pixels entangled)
         pair_sym  pair with the two pixels tied (one encoder, one phase per edge class) and
                   only small learned per-position offsets: swapping the offsets swaps the
                   distribution (equivariant under the left-right reflection, idea 97)
         pair_lc   pair_sym + layers on the smooth sector only and on the edge sector only
                   (the reflection's sectors, idea 97; --lc n_smooth,n_edge)

The state is held for a batch of pixels at once (2^(2b) amplitudes each; b = 8 -> 16 qubits,
65,536 amplitudes) and differentiated by ordinary autograd. GPU only 07-09 / 17-22.
  python experiments/qpair.py --check
  python experiments/qpair.py --ckpt ../models/_exp/swiglu_qbyte_qlink.pt --mode pair_lc"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.qsym import project, shift_perm  # noqa: E402


class BatchGates:
    """gates on a batch of states (N, 2^nq); qubit 0 = top bit of pixel 1."""

    def __init__(self, nq, device):
        self.nq = nq
        idx = torch.arange(2 ** nq, device=device)
        self.bits = ((idx[:, None] >> (nq - 1 - torch.arange(nq, device=device))) & 1).float()   # (2^nq, nq)

    def rot(self, psi, a):
        """RY(a[:, q, 0]) then RZ(a[:, q, 1]) on every qubit q; a (N, nq, 2). RZ folded into
        one diagonal at the end (gates on different qubits commute)."""
        N = psi.shape[0]
        c, s = torch.cos(a[..., 0] / 2), torch.sin(a[..., 0] / 2)
        v = torch.view_as_real(psi)
        for q in range(self.nq):
            v = v.reshape(N, 2 ** q, 2, 2 ** (self.nq - 1 - q), 2)
            v0, v1 = v[:, :, 0], v[:, :, 1]
            cq, sq = c[:, q, None, None, None], s[:, q, None, None, None]
            v = torch.stack([cq * v0 - sq * v1, sq * v0 + cq * v1], 2)
        psi = torch.view_as_complex(v.reshape(N, -1, 2).contiguous())
        ph = a[..., 1] @ (self.bits - 0.5).T                                    # (N, 2^nq)
        return psi * torch.polar(torch.ones_like(ph), ph)

    def two(self, psi, a, c, U):
        """a 4x4 gate U (N, 4, 4) on qubits a < c (basis |q_a q_c>)."""
        N = psi.shape[0]
        v = psi.reshape(N, 2 ** a, 2, 2 ** (c - a - 1), 2, 2 ** (self.nq - c - 1))
        U = U.view(N, 2, 2, 2, 2)
        v = torch.einsum("nijkl,nakxlb->naixjb", U, v)        # out bits (i, j) from in bits (k, l)
        return v.reshape(N, -1)

    def phases(self, psi, edges, ph):
        """controlled phases ph (E,) on the edges."""
        tot = sum(self.bits[:, a_] * self.bits[:, c_] * p for (a_, c_), p in zip(edges, ph))
        return psi * torch.polar(torch.ones_like(tot), tot)


def edges_for(mode, b):
    """(edges, classes): rings inside each pixel (class k), and for the paired modes bit k of
    pixel 1 to bit k of pixel 2 (class b + k)."""
    edges = [(r * b + k, r * b + (k + 1) % b) for r in range(2) for k in range(b)]
    cls = [k for r in range(2) for k in range(b)]
    if mode != "indep":
        edges += [(k, b + k) for k in range(b)]
        cls += [b + k for k in range(b)]
    return edges, cls


class PairHead(nn.Module):
    def __init__(self, d, b=8, mode="pair", layers=3, lc=(1, 1), readout=""):
        super().__init__()
        self.readout = readout          # idea 103: "", "local", "cry", "sym"
        if readout:
            self.enc_r = nn.Linear(d, b * 2)
            nn.init.zeros_(self.enc_r.weight)               # all angles 0: starts as exactly the identity
            nn.init.zeros_(self.enc_r.bias)                 # (the gradient is not 0, so it learns)
            # local: a learned per-position offset (pixel 1 and 2 may turn differently; with equal
            # offsets the step is swap-symmetric)
            self.r_off = nn.Parameter(torch.zeros(2, b))
        self.b, self.nq, self.L, self.mode = b, 2 * b, layers, mode
        self.edges, cls = edges_for(mode, b)
        self.tied = mode in ("pair_sym", "pair_lc")
        if self.tied:
            self.enc = nn.Linear(d, layers * b * 2)
            self.pos_off = nn.Parameter(torch.zeros(2, layers, b, 2))
            self.ph = nn.Parameter(torch.full((layers, max(cls) + 1), math.pi / 2))
            self.register_buffer("cls", torch.tensor(cls), persistent=False)
        else:
            self.enc = nn.Linear(d, layers * self.nq * 2)
            self.ph = nn.Parameter(torch.full((layers, len(self.edges)), math.pi / 2))
        nn.init.normal_(self.enc.weight, std=0.02)
        nn.init.uniform_(self.enc.bias, -math.pi, math.pi)
        self.plan = [[0]] * lc[0] + [[1]] * lc[1] if mode == "pair_lc" else []
        if self.plan:
            self.enc_x = nn.Linear(d, len(self.plan) * b * 2)
            nn.init.normal_(self.enc_x.weight, std=0.02)
            nn.init.uniform_(self.enc_x.bias, -math.pi, math.pi)
            self.phx = nn.Parameter(torch.full((len(self.plan), max(cls) + 1), math.pi / 2))
        self.register_buffer("perm", shift_perm(2, b), persistent=False)   # swap the two pixels
        self.g = None

    def edge_ph(self, ph):
        return ph[..., self.cls] if self.tied else ph

    def angles(self, z):
        N = z.shape[0]
        if not self.tied:
            return self.enc(z).view(N, self.L, self.nq, 2)
        a = self.enc(z).view(N, self.L, 1, self.b, 2) + self.pos_off.transpose(0, 1)[None]
        return a.reshape(N, self.L, self.nq, 2)

    def probs(self, z):
        """(N, 2^b, 2^b): p(x1, x2) for every pixel pair."""
        N = z.shape[0]
        if self.g is None or self.g.bits.device != z.device:
            self.g = BatchGates(self.nq, z.device)
        g = self.g
        psi = torch.zeros(N, 2 ** self.nq, dtype=torch.complex64, device=z.device)
        psi[:, 0] = 1
        ang = self.angles(z.float())
        ph = self.edge_ph(self.ph)
        for l in range(self.L):
            psi = g.phases(g.rot(psi, ang[:, l]), self.edges, ph[l])
        if self.plan:
            ax = self.enc_x(z.float()).view(N, len(self.plan), 1, self.b, 2).expand(-1, -1, 2, -1, -1)
            ax = ax.reshape(N, len(self.plan), self.nq, 2)
            phx = self.edge_ph(self.phx)
            for i, ks in enumerate(self.plan):
                # the swap is its own inverse, so G psi = psi[:, perm]; Pi_0 = (1 + G)/2, Pi_1 = (1 - G)/2
                sgn = 1.0 if ks == [0] else -1.0
                inside = (psi + sgn * psi[:, self.perm]) / 2
                psi = g.phases(g.rot(inside, ax[:, i]), self.edges, phx[i]) + (psi - inside)
        psi = apply_readout(self, psi, z)                       # idea 103 (nothing when off)
        self.last_psi = psi.detach()
        p = psi.real ** 2 + psi.imag ** 2
        return p.view(N, 2 ** self.b, 2 ** self.b)

    def nll(self, z, x1, x2):
        """mean -log p(x1, x2); x1, x2 = byte values (N,) of the two next pixels."""
        p = self.probs(z)
        t1, t2 = (x1.long() >> (8 - self.b)), (x2.long() >> (8 - self.b))
        return -torch.log(p[torch.arange(len(z)), t1, t2].clamp(min=1e-30)).mean()


# ----------------------------------------------------------------------------- check
def check():
    ok = True
    torch.manual_seed(0)
    d, b, N = 7, 3, 5
    z = torch.randn(N, d)
    res = {}
    for mode in ("indep", "pair", "pair_sym", "pair_lc"):
        h = PairHead(d, b, mode, 2)
        with torch.no_grad():
            h.enc.weight.normal_(std=0.7)
            h.ph.normal_()
            if h.tied:
                h.pos_off.normal_(std=0.7)
            if h.plan:
                h.enc_x.weight.normal_(std=0.7)
                h.phx.normal_()
        p = h.probs(z)
        tot = (p.sum((1, 2)) - 1).abs().max().item()
        p1, p2 = p.sum(2), p.sum(1)
        dep = (p - p1[:, :, None] * p2[:, None, :]).abs().max().item()
        res[mode] = (h, p)
        good = tot < 1e-5 and (dep < 1e-6 if mode == "indep" else dep > 1e-4)
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {mode:8s} {2 * b} qubits: sum p - 1 = {tot:.1e}, "
              f"dependence of the two pixels max |p(x1,x2) - p(x1)p(x2)| = {dep:.1e}")
    # equivariance: with the position offsets swapped, the distribution is the transpose
    for mode in ("pair_sym", "pair_lc"):
        h, p = res[mode]
        with torch.no_grad():
            h.pos_off.copy_(h.pos_off.flip(0))
            q = h.probs(z)
            h.pos_off.copy_(h.pos_off.flip(0))
        eq = (q - p.transpose(1, 2)).abs().max().item()
        good = eq < 1e-6
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {mode:8s} offsets of pixel 1 and 2 swapped -> p(x1,x2) becomes p(x2,x1): {eq:.1e}")
    # the sector layers act only on their sector (smooth-only leaves the edge part, and the other way)
    h, _ = res["pair_lc"]
    perm = h.perm
    g = BatchGates(2 * b, "cpu")
    torch.manual_seed(1)
    v = torch.randn(1, 2 ** (2 * b), dtype=torch.complex64)
    ax = torch.randn(1, b, 2).repeat(1, 2, 1)
    phx = torch.randn(int(h.cls.max()) + 1)[h.cls]
    for ks, other, name in (([0], [1], "smooth-only"), ([1], [0], "edge-only")):
        inside = project(v[0], perm, 2, ks)[None]
        out = g.phases(g.rot(inside, ax), h.edges, phx) + (v - inside)
        keep = (project(out[0], perm, 2, other) - project(v[0], perm, 2, other)).abs().max().item()
        norm = abs(out.abs().pow(2).sum().item() / v.abs().pow(2).sum().item() - 1)
        good = keep < 1e-5 and norm < 1e-5
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {name:11s} layer: the other sector unchanged {keep:.1e}, norm kept {norm:.1e}")
    # gradient: autograd vs finite difference on a few parameters of pair_lc
    h, _ = res["pair_lc"]
    x1, x2 = torch.randint(0, 256, (N,)), torch.randint(0, 256, (N,))
    h.zero_grad()
    h.nll(z, x1, x2).backward()
    worst = 0.0
    for name in ("enc.bias", "pos_off", "ph", "enc_x.bias", "phx"):
        prm = dict(h.named_parameters())[name]
        flat, gf = prm.data.view(-1), prm.grad.view(-1)
        for i in (0, flat.numel() // 2):
            with torch.no_grad():
                flat[i] += 1e-3
                up = h.nll(z, x1, x2).item()
                flat[i] -= 2e-3
                dn = h.nll(z, x1, x2).item()
                flat[i] += 1e-3
            worst = max(worst, abs((up - dn) / 2e-3 - gf[i].item()))
    good = worst < 2e-3
    ok &= good
    print(f"{'OK ' if good else 'BAD'} pair_lc gradient vs finite differences: worst {worst:.1e}")
    for mode in ("indep", "pair", "pair_sym", "pair_lc"):
        n = sum(p_.numel() for p_ in PairHead(256, 8, mode, 3).parameters())
        print(f"    parameters (d = 256, 16 qubits, 3 layers): {mode:8s} {n}")
    # the batched projector used in probs() equals the generic one of qsym.py
    vb = torch.randn(3, 2 ** (2 * b), dtype=torch.complex64)
    e = max((((vb + sg * vb[:, perm]) / 2)[i] - project(vb[i], perm, 2, ks)).abs().max().item()
            for i in range(3) for sg, ks in ((1.0, [0]), (-1.0, [1])))
    good = e < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} batched projector (psi +- psi[:, perm]) / 2 = qsym.project: {e:.1e}")
    ok &= check_entanglement()
    ok &= check_readout()
    print("ALL OK" if ok else "FAILED")
    return ok


# ----------------------------------------------------------------------------- idea 103
# Basis rotation before the measurement (2026-12-23). Every layer ends with diagonal phases,
# and the bytes are read in the computational basis, so the LAST layer's phases (and its RZ)
# never change the probabilities: the entanglement they make stays hidden in phases. A
# readout step after the last layer turns it into measurable correlation:
#   local  one more RY on every qubit (angles from z)
#   cry    controlled-RY from bit k of pixel 1 to bit k of pixel 2 (breaks the left-right symmetry)
#   sym    exp(-i t (XX+YY)/2) then exp(-i u YY) on bit k of both pixels: both commute with
#          swapping the two qubits, so pair_sym / pair_lc stay equivariant
def readout_gate(kind, t, u):
    """(N, 4, 4) on |q_a q_c>; t, u (N,)."""
    N = t.shape[0]
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    one, zero = torch.ones_like(t), torch.zeros_like(t)
    if kind == "cry":
        U = torch.stack([torch.stack([one, zero, zero, zero], -1), torch.stack([zero, one, zero, zero], -1),
                         torch.stack([zero, zero, c, -s], -1), torch.stack([zero, zero, s, c], -1)], -2)
        return U.to(torch.complex64)
    ct, st = torch.cos(t), torch.sin(t)                    # XY(t) = exp(-i t (XX+YY)/2)
    XY = torch.zeros(N, 4, 4, dtype=torch.complex64)
    XY[:, 0, 0] = XY[:, 3, 3] = 1
    XY[:, 1, 1] = XY[:, 2, 2] = ct
    XY[:, 1, 2] = XY[:, 2, 1] = -1j * st
    cu, su = torch.cos(u), torch.sin(u)                    # exp(-i u YY): YY|00> = -|11>, YY|01> = |10>
    YY = torch.zeros(N, 4, 4, dtype=torch.complex64)
    for i in range(4):
        YY[:, i, i] = cu
    YY[:, 0, 3] = YY[:, 3, 0] = 1j * su
    YY[:, 1, 2] = YY[:, 2, 1] = -1j * su
    return YY @ XY


def apply_readout(head, psi, z):
    kind = head.readout
    if not kind:
        return psi
    g, N, b = head.g, z.shape[0], head.b
    r = head.enc_r(z.float()).view(N, b, 2)
    if kind == "local":
        a = torch.zeros(N, head.nq, 2, device=z.device)
        a[:, :, 0] = r[:, :, 0].repeat(1, 2) + head.r_off.view(1, -1)          # RY only (RZ is invisible)
        return g.rot(psi, a)
    for k in range(b):
        U = readout_gate(kind, r[:, k, 0], r[:, k, 1]).to(psi.device)
        psi = g.two(psi, k, b + k, U)
    return psi


# ----------------------------------------------------------------------------- idea 102
# Entanglement between the two pixels (2026-12-23). For the pure state psi of the two pixel
# registers, write psi as a 2^b x 2^b matrix M (rows: pixel 1, columns: pixel 2). Its
# singular values s_i are the Schmidt coefficients; S = -sum s_i^2 log2 s_i^2 is the
# entanglement entropy (= the von Neumann entropy of either pixel's reduced state).
# Holevo bound: measuring pixel 1 leaves pixel 2 in pure states, so the mutual information of
# the two measured bytes is at most S:  I(X1; X2) <= S(rho_1).  S is therefore the most
# correlation (in bits) the circuit can put between the two predicted pixels, at one context.
# After training, what the head actually took from the data is (bits of indep) - (bits of
# pair) on the same pixels: the conditional mutual information it captured.

def entanglement_bits(psi, b):
    """S (bits) for each state; psi (N, 2^(2b))."""
    M = psi.reshape(-1, 2 ** b, 2 ** b)
    sv = torch.linalg.svdvals(M.to(torch.complex128))
    lam = (sv ** 2).clamp(min=1e-300)
    lam = lam / lam.sum(-1, keepdim=True)
    return -(lam * torch.log2(lam)).sum(-1)


def mutual_info_bits(p):
    """I(X1; X2) in bits for each joint distribution p (N, D, D)."""
    p = p.double().clamp(min=0)
    p = p / p.sum((1, 2), keepdim=True)
    p1, p2 = p.sum(2, keepdim=True), p.sum(1, keepdim=True)
    r = torch.where(p > 0, p / (p1 * p2).clamp(min=1e-300), torch.ones_like(p))
    return (p * torch.log2(r)).sum((1, 2))


def entanglement_report(head, z):
    """mean entanglement S and mean mutual information of the predicted pair (bits)."""
    with torch.no_grad():
        p = head.probs(z)
        S = entanglement_bits(head.last_psi, head.b)
        I = mutual_info_bits(p)
    return {"entanglement_bits": round(S.mean().item(), 4), "mutual_info_bits": round(I.mean().item(), 4),
            "max_possible_bits": head.b, "holevo_ok_share": round((I <= S + 1e-6).float().mean().item(), 4)}


def check_entanglement():
    ok = True
    torch.manual_seed(3)
    d, b, N = 7, 3, 64
    z = torch.randn(N, d)
    for mode in ("indep", "pair", "pair_sym", "pair_lc"):
        h = PairHead(d, b, mode, 2)
        with torch.no_grad():
            h.enc.weight.normal_(std=0.9)
            h.ph.normal_(std=1.5)
            if h.plan:
                h.enc_x.weight.normal_(std=0.9)
                h.phx.normal_(std=1.5)
        p = h.probs(z)
        S = entanglement_bits(h.last_psi, b)
        I = mutual_info_bits(p)
        # S from the reduced state of pixel 1 equals S from pixel 2
        M = h.last_psi.reshape(N, 2 ** b, 2 ** b).to(torch.complex128)
        r1, r2 = M @ M.conj().transpose(1, 2), M.transpose(1, 2) @ M.conj()
        ent = lambda r: -(torch.linalg.eigvalsh(r).clamp(min=1e-300) * torch.log2(torch.linalg.eigvalsh(r).clamp(min=1e-300))).sum(-1)
        sym = (ent(r1) - ent(r2)).abs().max().item()
        viol = (I - S).max().item()
        good = sym < 1e-6 and viol <= 1e-6 and (S.max().item() < 1e-6 if mode == "indep" else S.mean().item() > 1e-2)
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {mode:8s} entanglement S mean {S.mean().item():.3f} max {S.max().item():.3f} bits "
              f"(at most {b}); S(pixel 1) = S(pixel 2) ({sym:.1e}); mutual information I mean {I.mean().item():.3f}, "
              f"max I - S = {viol:+.1e} (Holevo: <= 0)")
    # a maximally entangled pair (|x,x> summed): S = b and I = b, the bound is reached
    D = 2 ** b
    bell = torch.zeros(1, D * D, dtype=torch.complex64)
    for x in range(D):
        bell[0, x * D + x] = 1 / math.sqrt(D)
    S = entanglement_bits(bell, b).item()
    I = mutual_info_bits((bell.abs() ** 2).view(1, D, D)).item()
    good = abs(S - b) < 1e-6 and abs(I - b) < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} sum_x |x,x> / sqrt(2^b): S = {S:.4f}, I = {I:.4f} bits (both = b = {b}: the bound is reached)")
    return ok


def check_readout():
    ok = True
    torch.manual_seed(4)
    d, b, N = 7, 3, 64
    z = torch.randn(N, d)
    # 1. the last layer's phases do not change the probabilities (without a readout)
    h = PairHead(d, b, "pair", 2)
    with torch.no_grad():
        h.enc.weight.normal_(std=0.9)
    p0 = h.probs(z)
    with torch.no_grad():
        h.ph[-1].add_(1.3)
    p1 = h.probs(z)
    with torch.no_grad():
        h.ph[-1].sub_(1.3)
    inv = (p0 - p1).abs().max().item()
    good = inv < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} without a readout, changing the LAST layer's phases changes nothing: {inv:.1e}")
    # 2. the readout kinds: probabilities sum to 1, the readout starts as the identity, and the
    #    last phases matter once there is one
    for kind in ("local", "cry", "sym"):
        for mode in ("pair", "pair_sym"):
            h = PairHead(d, b, mode, 2, readout=kind)
            with torch.no_grad():
                h.enc.weight.normal_(std=0.9)
            plain = PairHead(d, b, mode, 2)
            plain.load_state_dict({k: v for k, v in h.state_dict().items() if not k.startswith(("enc_r", "r_off"))})
            ident = (h.probs(z) - plain.probs(z)).abs().max().item()
            with torch.no_grad():
                h.enc_r.weight.normal_(std=0.9)
                p0 = h.probs(z)
                h.ph[-1].add_(1.3)
                p1 = h.probs(z)
                h.ph[-1].sub_(1.3)
            tot = (p0.sum((1, 2)) - 1).abs().max().item()
            eff = (p0 - p1).abs().max().item()
            good = tot < 1e-5 and ident < 1e-6 and eff > 1e-3
            line = (f"{'OK ' if good else 'BAD'} readout {kind:5s} on {mode:8s}: sum p - 1 {tot:.1e}, starts as the identity "
                    f"{ident:.1e}, the last phases now matter {eff:.1e}")
            if mode == "pair_sym":
                with torch.no_grad():
                    h.pos_off.normal_(std=0.7)
                    p = h.probs(z)
                    h.pos_off.copy_(h.pos_off.flip(0))
                    q = h.probs(z)
                eq = (q - p.transpose(1, 2)).abs().max().item()
                want = kind != "cry"
                good2 = (eq < 1e-6) == want
                good &= good2
                line += f"; swap-equivariant {eq:.1e} ({'kept' if want else 'broken, as expected for cry'})"
            ok &= good
            print(line)
    # 3. hidden entanglement made visible: CZ |+>|+> has S = 1 bit but I = 0 in the byte basis;
    #    an RY(-pi/2) on the second qubit (the local readout) turns it into I = 1 bit
    g = BatchGates(2, "cpu")
    plus = torch.full((1, 4), 0.5, dtype=torch.complex64)
    cz = plus * torch.tensor([1, 1, 1, -1], dtype=torch.complex64)
    pr = lambda v: (v.abs() ** 2).view(1, 2, 2)
    S = entanglement_bits(cz, 1).item()
    I0 = mutual_info_bits(pr(cz)).item()
    a = torch.zeros(1, 2, 2)
    a[0, 1, 0] = -math.pi / 2
    I1 = mutual_info_bits(pr(g.rot(cz, a))).item()
    good = abs(S - 1) < 1e-6 and I0 < 1e-6 and abs(I1 - 1) < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} CZ|+>|+>: S = {S:.3f} bit, I = {I0:.1e} (hidden in phases); after RY(-pi/2) on one qubit I = {I1:.3f}")
    # 4. on random weights: how much of S is measurable, with and without a readout
    for kind in ("", "local", "sym"):
        h = PairHead(d, b, "pair", 2, readout=kind)
        with torch.no_grad():
            h.enc.weight.normal_(std=0.9)
            h.ph.normal_(std=1.5)
            if kind:
                h.enc_r.weight.normal_(std=0.9)
        rep = entanglement_report(h, z)
        print(f"    random weights, readout {kind or 'none':5s}: S {rep['entanglement_bits']:.3f}, I {rep['mutual_info_bits']:.3f} bits, "
              f"Holevo holds for {rep['holevo_ok_share']:.0%}")
    return ok


# ----------------------------------------------------------------------------- run
def gpu_window_ok(now=None):
    h = (now or dt.datetime.now()).hour
    return 7 <= h < 9 or 17 <= h < 22


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--mode", default="pair", choices=("indep", "pair", "pair_sym", "pair_lc"))
    ap.add_argument("--bits", type=int, default=8, help="top bits of the channel per pixel (8 -> 16 qubits)")
    ap.add_argument("--channel", type=int, default=0, help="0 R, 1 G, 2 B")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lc", default="1,1", help="pair_lc: smooth-only and edge-only layers")
    ap.add_argument("--readout", default="", choices=("", "local", "cry", "sym"),
                    help="idea 103: basis rotation before the measurement")
    ap.add_argument("--train-pixels", type=int, default=4096)
    ap.add_argument("--eval-pixels", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "qpair.json"))
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    if a.device == "cuda" and not gpu_window_ok():
        print("GPU work is allowed only 07-09 and 17-22 (the night is for the queue). Not started.")
        sys.exit(2)
    from experiments.blend_ffn import swap_ffn
    from pixellm.model import PRESETS, PixelLM, PixelLMConfig
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = swap_ffn(PixelLM(PixelLMConfig(**PRESETS[ck["preset"]])), ck["kind"])
    model.load_state_dict(ck["state_dict"])
    model.to(a.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    px = np.fromfile(Path(__file__).resolve().parents[2] / "datasets" / "main" / "pretrain.bin", dtype=np.uint8).reshape(-1, 3)
    n_train, T = int(len(px) * 0.99), 512
    rng = np.random.default_rng(100)

    def sample(n, lo, hi):
        zs, y1, y2 = [], [], []
        for s0 in rng.integers(lo, hi - T - 2, (n + 31) // 32):
            w = torch.from_numpy(px[s0:s0 + T + 1].astype(np.int64))[None].to(a.device)
            with torch.no_grad():
                h = model.hidden(w[:, :-1])[0]                  # h[t] has seen pixels <= t
            pos = torch.from_numpy(rng.choice(T - 1, 32, replace=False)).to(a.device)
            zs.append(h[pos].float())
            y1.append(w[0, pos + 1, a.channel])
            y2.append(w[0, pos + 2, a.channel])
        return torch.cat(zs)[:n], torch.cat(y1)[:n], torch.cat(y2)[:n]

    ztr, atr, btr = sample(a.train_pixels, 0, n_train)
    zev, aev, bev = sample(a.eval_pixels, n_train, len(px))
    head = PairHead(ztr.shape[-1], a.bits, a.mode, a.layers, lc=tuple(int(x) for x in a.lc.split(",")),
                    readout=a.readout).to(a.device)
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    log, t0 = [], time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(len(ztr))
        for i in range(0, len(ztr), a.batch):
            j = perm[i:i + a.batch]
            loss = head.nll(ztr[j], atr[j], btr[j])
            opt.zero_grad(); loss.backward(); opt.step()
            if (i // a.batch) % 20 == 0:
                print(f"  epoch {ep} pair {i:5d}  train {loss.item() / math.log(2) / 2:.4f} bits/byte  {time.time() - t0:.0f}s", flush=True)
        with torch.no_grad():
            ev = sum(head.nll(zev[i:i + a.batch], aev[i:i + a.batch], bev[i:i + a.batch]).item() * len(zev[i:i + a.batch])
                     for i in range(0, len(zev), a.batch)) / len(zev)
        log.append({"epoch": ep, "eval_bits_per_byte": round(ev / math.log(2) / 2, 4), "seconds": round(time.time() - t0),
                    **entanglement_report(head, zev[:256])})             # idea 102
        print(log[-1], flush=True)
    res = {"ckpt": a.ckpt, "mode": a.mode, "readout": a.readout, "bits": a.bits, "channel": a.channel, "qubits": 2 * a.bits,
           "layers": a.layers, "lc": a.lc, "params": sum(p.numel() for p in head.parameters()), "log": log,
           "note": "bits per byte of the two next pixels of one channel, from the frozen model's state at t; "
                   "entanglement / mutual information per context in bits (idea 102). The data correlation the "
                   "head captured = (indep bits - this mode's bits) x 2 bytes, on the same seed and pixels"}
    out = Path(a.out)
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    out.write_text(json.dumps(old + [res], ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
