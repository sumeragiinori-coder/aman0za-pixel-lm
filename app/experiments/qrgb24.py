"""案80 (idea by 皇杞 禱璃): R, G and B as ONE circuit of 24 qubits (prepared 2026-12-23, not run).

A trained model is kept frozen; only a quantum output head is trained, on a few thousand
pixels, from the model's hidden state h:
  qubits     colour c, bit k -> qubit c*b + k (b = 8 bits per colour -> 24 qubits)
  layer x L  RY(a) then RZ(b) on every qubit (angles = Linear(h)), then controlled phases
             on the edges of the chosen graph (learned)
  read       p(r, g, b) = |psi|^2 for the whole colour at once
  modes      joint     one ring through all 24 qubits (the colours are entangled)
             separate  three rings, one per colour (no entanglement between colours)
             thin      separate + one edge R->G and one edge G->B (like qlink)
             tri       separate + one edge R-G, G-B and B-R: the colours as a triangle (a
                       cycle of 3 vertices). Only possible because R, G, B are measured
                       TOGETHER here; in the R -> G -> B decoder a B -> R edge would let R
                       see the answer.
             tri_bits  separate + the triangle on every bit (R_k-G_k, G_k-B_k, B_k-R_k)
             tri_sym   tri_bits with the colour register seen as a QUTRIT |c> (c = R, G, B):
                       one encoder and one phase per edge class for all colours, the colour
                       enters only as learned per-colour angle offsets. With equal offsets the
                       circuit commutes with the colour cycle X3 (R -> G -> B -> R); in general
                       turning the offsets turns the distribution (equivariance).
The three modes have (almost) the same number of parameters.

A 24-qubit state is 2^24 complex numbers (134 MB). Ordinary backpropagation would keep a
copy after every gate (~150 copies, ~20 GB per pixel), so the gradient is computed by the
ADJOINT method (Jones & Gacon, arXiv:2009.02823): after the forward run, the state and an
adjoint vector are walked back through the gates, undoing each one; only a few states are
ever held. The test (--check) compares it with plain autograd on a small register.

GPU use follows the project rule: only 07-09 and 17-22 (the night belongs to the queue).
  python experiments/qrgb24.py --check
  python experiments/qrgb24.py --ckpt ../models/_exp/swiglu_qbyte_qlink.pt --mode joint
"""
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


def edges_for(mode, b):
    nq = 3 * b
    if mode == "joint":
        return [(q, (q + 1) % nq) for q in range(nq)]
    rings = [(c * b + k, c * b + (k + 1) % b) for c in range(3) for k in range(b)]
    if mode == "separate":
        return rings
    if mode == "thin":
        return rings + [(b - 1, b), (2 * b - 1, 2 * b)]
    if mode == "tri":            # 2026-12-23 (皇杞 禱璃案): R, G, B as the 3 vertices of a triangle
        return rings + [(b - 1, b), (2 * b - 1, 2 * b), (3 * b - 1, 0)]          # R-G, G-B, B-R
    if mode in ("tri_bits", "tri_sym", "tri_lc"):   # the triangle on every bit: R_k-G_k, G_k-B_k, B_k-R_k
        return rings + [(c * b + k, ((c + 1) % 3) * b + k) for c in range(3) for k in range(b)]
    raise ValueError(mode)


def edge_classes(mode, b):
    """tri_sym / tri_lc: one phase per edge class shared by the three colours (ring edge k of every
    colour = class k; triangle edge of bit k between colour c and c+1 = class b + k), so
    turning the colours R -> G -> B -> R maps every edge onto an edge of the same class."""
    if mode not in ("tri_sym", "tri_lc"):
        return None
    return [k for c in range(3) for k in range(b)] + [b + k for c in range(3) for k in range(b)]


def colour_cycle(b):
    """the colour register as a qutrit: X3 |c> = |c+1 mod 3>, i.e. the qubit block of colour c
    moves to colour c+1. Returns the permutation of the 2^(3b) basis states."""
    D = 2 ** b
    idx = torch.arange(D ** 3)
    x0, x1, x2 = idx // (D * D), (idx // D) % D, idx % D
    return x2 * D * D + x0 * D + x1          # new basis index of each old basis state


class Register:
    """gates on one state vector of nq qubits (qubit 0 = top bit of R)."""

    def __init__(self, nq, edges, device):
        self.nq, self.edges = nq, edges
        idx = torch.arange(2 ** nq, device=device, dtype=torch.int64)
        self.masks = [(((idx >> (nq - 1 - a)) & 1) & ((idx >> (nq - 1 - c)) & 1)).bool() for a, c in edges]
        self.zmask = lambda q: ((idx >> (nq - 1 - q)) & 1).bool()
        self._idx = idx

    def u(self, psi, q, U):
        v = psi.view(2 ** q, 2, 2 ** (self.nq - 1 - q))
        return torch.einsum("ij,ajb->aib", U, v).reshape(-1)

    @staticmethod
    def ry(a):
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        return torch.stack([torch.stack([c, -s]), torch.stack([s, c])]).to(torch.complex64)

    @staticmethod
    def rz(b):
        e = torch.polar(torch.ones_like(b), b / 2)
        z = torch.zeros_like(e)
        return torch.stack([torch.stack([e.conj(), z]), torch.stack([z, e])])

    def phase(self, ph):
        tot = torch.zeros(2 ** self.nq, device=ph.device)
        for e, m in enumerate(self.masks):
            tot = tot + m * ph[e]
        return torch.polar(torch.ones_like(tot), tot)

    def run(self, ang, ph):
        """ang (L, nq, 2), ph (L, E) -> final state."""
        psi = torch.zeros(2 ** self.nq, dtype=torch.complex64, device=ang.device)
        psi[0] = 1
        for l in range(ang.shape[0]):
            for q in range(self.nq):
                psi = self.u(psi, q, self.ry(ang[l, q, 0]))
                psi = self.u(psi, q, self.rz(ang[l, q, 1]))
            psi = psi * self.phase(ph[l])
        return psi


class AdjointLogP(torch.autograd.Function):
    """-log p(target) of one pixel, gradient by the adjoint method (few states in memory)."""

    @staticmethod
    def forward(ctx, ang, ph, reg, target):
        with torch.no_grad():
            psi = reg.run(ang, ph)
        p = (psi[target].abs() ** 2).clamp(min=1e-30)
        ctx.reg, ctx.target = reg, target
        ctx.save_for_backward(ang, ph)
        ctx.psi = psi
        return -torch.log(p)

    @staticmethod
    def backward(ctx, g):
        ang, ph = ctx.saved_tensors
        reg, T, psi = ctx.reg, ctx.target, ctx.psi
        with torch.no_grad():
            lam = torch.zeros_like(psi)
            lam[T] = -psi[T] / (psi[T].abs() ** 2).clamp(min=1e-30)          # dL / d conj(psi)
            gang, gph = torch.zeros_like(ang), torch.zeros_like(ph)
            for l in range(ang.shape[0] - 1, -1, -1):
                v = lam.conj() * psi                                        # psi after the phases
                for e, m in enumerate(reg.masks):
                    gph[l, e] = -2 * v[m].sum().imag
                D = reg.phase(ph[l])
                psi, lam = psi * D.conj(), lam * D.conj()
                for q in range(reg.nq - 1, -1, -1):
                    zq = reg.zmask(q)
                    zpsi = torch.where(zq, -psi, psi)                       # Z_q psi (after RZ)
                    gang[l, q, 1] = (lam.conj() * zpsi).sum().imag
                    Rz = reg.rz(ang[l, q, 1])
                    psi, lam = reg.u(psi, q, Rz.conj().T), reg.u(lam, q, Rz.conj().T)
                    Ry = reg.ry(ang[l, q, 0])
                    prev = reg.u(psi, q, Ry.conj().T)
                    gang[l, q, 0] = (lam.conj() * reg.u(prev, q, reg.ry(ang[l, q, 0] + math.pi))).sum().real
                    psi, lam = prev, reg.u(lam, q, Ry.conj().T)
        ctx.psi = None
        return g * gang, g * gph, None, None


class Head24(nn.Module):
    def __init__(self, d, b=8, mode="joint", layers=3, lc=(1, 2)):
        super().__init__()
        self.b, self.nq, self.L = b, 3 * b, layers
        self.edges = edges_for(mode, b)
        self.enc = nn.Linear(d, layers * self.nq * 2)
        nn.init.normal_(self.enc.weight, std=0.02)
        nn.init.uniform_(self.enc.bias, -math.pi, math.pi)
        cls = edge_classes(mode, b)
        self.sym = cls is not None
        if self.sym:      # 2026-12-23 (idea 94): qutrit colour register, symmetric under X3
            self.enc = nn.Linear(d, layers * b * 2)
            nn.init.normal_(self.enc.weight, std=0.02)
            nn.init.uniform_(self.enc.bias, -math.pi, math.pi)
            self.col_off = nn.Parameter(torch.zeros(3, layers, b, 2))
            self.ph_cls = nn.Parameter(torch.full((layers, max(cls) + 1), math.pi / 2))
            self.register_buffer("cls", torch.tensor(cls), persistent=False)
        else:
            self.ph = nn.Parameter(torch.full((layers, len(self.edges)), math.pi / 2))
        # idea 95: after the base layers, colour-symmetric layers on brightness / hue only
        self.plan = [[0]] * lc[0] + [[1, 2]] * lc[1] if mode == "tri_lc" else []
        self.skip_eps = 0.0                                    # idea 96 (off): skip a hue layer
        if self.plan:
            self.enc_x = nn.Linear(d, len(self.plan) * b * 2)
            nn.init.normal_(self.enc_x.weight, std=0.02)
            nn.init.uniform_(self.enc_x.bias, -math.pi, math.pi)
            self.phx_cls = nn.Parameter(torch.full((len(self.plan), max(cls) + 1), math.pi / 2))
        self.perm = colour_cycle(b) if self.plan else None
        self.reg = None

    def sector_angles(self, z):
        """(N, n_sector_layers, nq, 2): the same angles on bit k of every colour."""
        a = self.enc_x(z).view(-1, len(self.plan), 1, self.b, 2).expand(-1, -1, 3, -1, -1)
        return a.reshape(-1, len(self.plan), self.nq, 2)

    def edge_ph(self):
        return self.ph_cls[:, self.cls] if self.sym else self.ph

    def angles(self, z):
        if not self.sym:
            return self.enc(z).view(-1, self.L, self.nq, 2)
        a = self.enc(z).view(-1, self.L, 1, self.b, 2) + self.col_off.transpose(0, 1)[None]
        return a.reshape(-1, self.L, self.nq, 2)                              # colour blocks R, G, B

    def target_index(self, rgb):
        top = (rgb.long() >> (8 - self.b))                                  # top b bits of each byte
        return int((top[0] << (2 * self.b)) | (top[1] << self.b) | top[2])

    def nll(self, z, rgb):
        """mean -log p over the pixels (one state vector at a time)."""
        if self.reg is None:
            self.reg = Register(self.nq, self.edges, z.device)
        ang = self.angles(z)
        ph = self.edge_ph()
        if self.plan:
            if self.perm.device != z.device:
                self.perm = self.perm.to(z.device)
            ax, phx = self.sector_angles(z), self.phx_cls[:, self.cls]
            out = [AdjointLogPLC.apply(ang[i], ph, ax[i], phx, self.reg, self.perm, self.plan,
                                       self.target_index(rgb[i]), self.skip_eps) for i in range(z.shape[0])]
            return torch.stack(out).mean()
        out = [AdjointLogP.apply(ang[i], ph, self.reg, self.target_index(rgb[i])) for i in range(z.shape[0])]
        return torch.stack(out).mean()


# ----------------------------------------------------------------------------- check
def check():
    torch.manual_seed(0)
    ok = True
    for mode in ("joint", "separate", "thin", "tri", "tri_bits", "tri_sym"):
        b, L = 2, 2
        nq = 3 * b
        reg = Register(nq, edges_for(mode, b), "cpu")
        ang = torch.randn(L, nq, 2, requires_grad=True)
        ph = torch.randn(L, len(reg.edges), requires_grad=True)
        T = 37
        lo = AdjointLogP.apply(ang, ph, reg, T)
        ga, gp = torch.autograd.grad(lo, (ang, ph))
        a2, p2 = ang.detach().clone().requires_grad_(), ph.detach().clone().requires_grad_()
        ref = -torch.log(reg.run(a2, p2)[T].abs() ** 2)                     # plain autograd
        ra, rp = torch.autograd.grad(ref, (a2, p2))
        err = max((ga - ra).abs().max().item(), (gp - rp).abs().max().item(), abs(lo.item() - ref.item()))
        tot = (reg.run(ang.detach(), ph.detach()).abs() ** 2).sum().item()
        good = err < 1e-4 and abs(tot - 1) < 1e-5
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {mode:9s} {nq} qubits, {len(reg.edges)} edges: adjoint vs autograd {err:.1e}, sum p {tot:.6f}")
    # colours must be independent in 'separate' and can be correlated in 'joint'
    for mode in ("separate", "joint"):
        b = 2
        reg = Register(3 * b, edges_for(mode, b), "cpu")
        torch.manual_seed(3)
        p = (reg.run(torch.randn(2, 3 * b, 2), torch.randn(2, len(reg.edges))).abs() ** 2).view(4, 4, 4)
        pr, pg = p.sum((1, 2)), p.sum((0, 2))
        dep = (p.sum(2) - pr[:, None] * pg[None, :]).abs().max().item()
        good = dep < 1e-6 if mode == "separate" else dep > 1e-4
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {mode:9s} R-G dependence max |p(r,g) - p(r)p(g)| = {dep:.1e}")
    # the triangle: every pair of colours depends on each other, and the edge set is the same
    # after turning the colours R -> G -> B -> R (the order of the colours does not matter)
    for mode in ("thin", "tri", "tri_bits"):
        b = 2
        e = edges_for(mode, b)
        turned = {tuple(sorted(((x + b) % (3 * b), (y + b) % (3 * b)))) for x, y in e}
        sym = turned == {tuple(sorted(t)) for t in e}
        reg = Register(3 * b, e, "cpu")
        torch.manual_seed(3)
        p = (reg.run(torch.randn(2, 3 * b, 2), torch.randn(2, len(e))).abs() ** 2).view(4, 4, 4)
        dep = []
        for i, j in ((0, 1), (1, 2), (0, 2)):
            k = 3 - i - j
            pij = p.sum(k)
            pi, pj = p.sum((j, k) if j < k else (k, j)), p.sum((i, k) if i < k else (k, i))
            dep.append((pij - pi[:, None] * pj[None, :]).abs().max().item())
        # thin (a chain R-G-B): R and B stay independent at this depth (only noise, ~1e-7);
        # the triangle's B-R edge makes them depend on each other directly
        good = (sym == (mode != "thin")) and (dep[2] < 1e-6 if mode == "thin" else min(dep) > 1e-6)
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {mode:9s} {len(e)} edges, same after turning the colours: {sym}, "
              f"dependence R-G {dep[0]:.1e} G-B {dep[1]:.1e} R-B {dep[2]:.1e}")
    # idea 94: the qutrit colour register. X3 = the colour cycle on the basis states.
    b, L, d = 2, 2, 5
    perm = colour_cycle(b)
    D3 = 2 ** (3 * b)
    X3 = torch.zeros(D3, D3, dtype=torch.complex64)
    X3[perm, torch.arange(D3)] = 1
    good = torch.equal(torch.linalg.matrix_power(X3, 3), torch.eye(D3, dtype=torch.complex64))
    ok &= good
    print(f"{'OK ' if good else 'BAD'} colour cycle X3 on {3 * b} qubits: X3^3 = I")
    for mode in ("tri_sym", "tri_bits"):
        torch.manual_seed(5)
        h = Head24(d, b, mode, L)
        reg = Register(3 * b, h.edges, "cpu")
        with torch.no_grad():
            h.enc.weight.normal_(std=0.7)
            if not h.sym:
                h.ph.normal_()
        z = torch.randn(1, d)
        with torch.no_grad():     # tri_sym: colour offsets 0, so the colours are equal
            ang = h.angles(z)[0]
            U = torch.stack([_run_from(reg, ang, h.edge_ph(), j) for j in range(D3)], 1)
        comm = (X3 @ U - U @ X3).abs().max().item()
        good = comm < 1e-5 if mode == "tri_sym" else comm > 1e-3
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {mode:9s} |X3 U - U X3| = {comm:.1e} "
              f"({'commutes: the circuit treats R, G, B alike' if mode == 'tri_sym' else 'colours untied: no symmetry'})")
    # equivariance: turning the colour offsets turns the distribution, p'(x0,x1,x2) = p(x1,x2,x0)
    torch.manual_seed(6)
    h = Head24(d, b, "tri_sym", L)
    reg = Register(3 * b, h.edges, "cpu")
    with torch.no_grad():
        h.enc.weight.normal_(std=0.7)
        h.col_off.normal_(std=0.7)
        h.ph_cls.normal_()
        z = torch.randn(1, d)
        p = (reg.run(h.angles(z)[0], h.edge_ph()).abs() ** 2).view(2 ** b, 2 ** b, 2 ** b)
        h.col_off.copy_(h.col_off.roll(1, 0))                                 # colour c's offsets -> c+1
        p2 = (reg.run(h.angles(z)[0], h.edge_ph()).abs() ** 2).view(2 ** b, 2 ** b, 2 ** b)
    eq = (p2 - p.permute(2, 0, 1)).abs().max().item()
    good = eq < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} tri_sym equivariance: offsets turned R->G->B->R, distribution turned too: {eq:.1e}")
    n_sym = sum(p_.numel() for p_ in Head24(256, 8, "tri_sym", 3).parameters())
    n_tri = sum(p_.numel() for p_ in Head24(256, 8, "tri_bits", 3).parameters())
    print(f"    parameters (d = 256, 24 qubits, 3 layers): tri_sym {n_sym} vs tri_bits {n_tri}")
    ok &= check_sectors()
    ok &= check_lc()
    print("ALL OK" if ok else "FAILED")
    return ok



# ----------------------------------------------------------------------------- idea 95
# Brightness and hue as the sectors of the colour cycle X3 (2026-12-23). X3 has eigenvalues
# 1, w, w^2 (w = e^{2 pi i/3}); Pi_k = (1/3) sum_j w^{-jk} X3^j projects a state onto sector k.
# Sector 0 (unchanged when the colours are turned; every grey pixel |x,x,x> lies there) is
# taken as BRIGHTNESS, sectors 1 and 2 as HUE. Classical counterpart: the 3-point Fourier
# transform of (R, G, B): k = 0 gives R + G + B, the angle of the k = 1 component is the
# circular hue atan2(sqrt(3)(G - B), 2R - G - B).
# A sector layer applies a colour-symmetric layer V (commutes with X3, so it keeps every
# sector) only on some sectors: psi -> Pi_S V psi + (1 - Pi_S) psi. It is unitary (identity on
# the other sectors) and still commutes with X3, so brightness and hue can get circuits of
# different depth.

def cycle_apply(psi, perm, times=1):
    """X3^times psi (the colour blocks moved R -> G -> B -> R)."""
    for _ in range(times % 3):
        out = torch.empty_like(psi)
        out[perm] = psi
        psi = out
    return psi


def sector_project(psi, perm, ks):
    """sum over k in ks of Pi_k psi."""
    w = torch.exp(torch.tensor(2j * math.pi / 3)).to(psi.dtype)
    shifted = [psi, cycle_apply(psi, perm, 1), cycle_apply(psi, perm, 2)]
    out = torch.zeros_like(psi)
    for k in ks:
        for j in range(3):
            out = out + (w ** (-j * k)) * shifted[j] / 3
    return out


def sym_layer(reg, a, ph, psi):
    """one colour-symmetric layer: the same RY / RZ on bit k of every colour (a: (b, 2)) and
    one phase per edge class (ph already expanded to the edges)."""
    b = a.shape[0]
    for q in range(reg.nq):
        psi = reg.u(psi, q, reg.ry(a[q % b, 0]))
        psi = reg.u(psi, q, reg.rz(a[q % b, 1]))
    return psi * reg.phase(ph)


def sector_layer(reg, perm, a, ph, psi, ks):
    """V on the sectors ks only: Pi_S V psi + (1 - Pi_S) psi."""
    inside = sector_project(psi, perm, ks)
    return sym_layer(reg, a, ph, inside) + (psi - inside)


def check_sectors():
    """idea 95 on 6 qubits (2 bits per colour)."""
    ok = True
    b = 2
    nq, D3 = 3 * b, 2 ** (3 * b)
    perm = colour_cycle(b)
    reg = Register(nq, edges_for("tri_sym", b), "cpu")
    cls = torch.tensor(edge_classes("tri_sym", b))
    torch.manual_seed(7)
    v = torch.randn(D3, dtype=torch.complex64) + 1j * torch.randn(D3, dtype=torch.complex64)
    parts = [sector_project(v, perm, [k]) for k in range(3)]
    e1 = (sum(parts) - v).abs().max().item()
    e2 = max((sector_project(p_, perm, [k]) - p_).abs().max().item() for k, p_ in enumerate(parts))
    e3 = max((sector_project(parts[k], perm, [j])).abs().max().item() for k in range(3) for j in range(3) if j != k)
    good = e1 < 1e-5 and e2 < 1e-5 and e3 < 1e-5
    ok &= good
    print(f"{'OK ' if good else 'BAD'} sectors: Pi_0 + Pi_1 + Pi_2 = I ({e1:.1e}), Pi_k^2 = Pi_k ({e2:.1e}), Pi_j Pi_k = 0 ({e3:.1e})")
    D = 2 ** b
    grey = torch.zeros(D3, dtype=torch.complex64)
    for x in range(D):
        grey[x * D * D + x * D + x] = 1
    g0 = (sector_project(grey, perm, [0]) - grey).abs().max().item()
    good = g0 < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} every grey pixel |x,x,x> lies in sector 0 (brightness): {g0:.1e}")
    a = torch.randn(b, 2)
    ph = torch.randn(int(cls.max()) + 1)[cls]
    for name, ks, other in (("brightness-only", [0], [1, 2]), ("hue-only", [1, 2], [0])):
        out = sector_layer(reg, perm, a, ph, v, ks)
        keep = (sector_project(out, perm, other) - sector_project(v, perm, other)).abs().max().item()
        norm = abs(out.abs().pow(2).sum().item() - v.abs().pow(2).sum().item()) / v.abs().pow(2).sum().item()
        moved = (sector_project(out, perm, ks) - sector_project(v, perm, ks)).abs().max().item()
        good = keep < 1e-5 and norm < 1e-5 and moved > 1e-2
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {name:15s} layer: other sectors unchanged {keep:.1e}, norm kept {norm:.1e}, own sectors changed {moved:.1e}")
    # a whole circuit: 2 symmetric layers, then 1 brightness-only and 2 hue-only layers
    layers = [(torch.randn(b, 2), torch.randn(int(cls.max()) + 1)[cls], ks) for ks in (None, None, [0], [1, 2], [1, 2])]

    def run(psi):
        for a_, ph_, ks in layers:
            psi = sym_layer(reg, a_, ph_, psi) if ks is None else sector_layer(reg, perm, a_, ph_, psi, ks)
        return psi
    cols = []
    for j in range(D3):
        e = torch.zeros(D3, dtype=torch.complex64)
        e[j] = 1
        cols.append(run(e))
    U = torch.stack(cols, 1)
    X3 = torch.zeros(D3, D3, dtype=torch.complex64)
    X3[perm, torch.arange(D3)] = 1
    uni = (U.conj().T @ U - torch.eye(D3)).abs().max().item()
    comm = (X3 @ U - U @ X3).abs().max().item()
    good = uni < 1e-5 and comm < 1e-5
    ok &= good
    print(f"{'OK ' if good else 'BAD'} circuit with 1 brightness-only and 2 hue-only layers: unitary {uni:.1e}, commutes with X3 {comm:.1e}")
    # the classical counterpart: angle of the k = 1 Fourier component = circular hue
    rgb = torch.rand(1000, 3, dtype=torch.float64)
    w = complex(math.cos(2 * math.pi / 3), math.sin(2 * math.pi / 3))
    c1 = rgb[:, 0] + w * rgb[:, 1] + w * w * rgb[:, 2]
    hue = torch.atan2(math.sqrt(3) * (rgb[:, 1] - rgb[:, 2]), 2 * rgb[:, 0] - rgb[:, 1] - rgb[:, 2])
    dh = (torch.angle(c1) - hue).abs().max().item()
    good = dh < 1e-12
    ok &= good
    print(f"{'OK ' if good else 'BAD'} classical: angle of R + wG + w^2B = atan2(sqrt3 (G-B), 2R-G-B), {dh:.1e}")
    return ok


# ----------------------------------------------------------------------------- idea 95 (training)
def _back_layer(reg, psi, lam, ang_l, ph_l):
    """undo one layer (RY, RZ on every qubit, then the phases) on psi and the adjoint lam;
    returns psi, lam before the layer and the gradients of its angles (nq, 2) and phases (E).
    For a sector layer only the sums over the tied copies (3 colours, an edge class) are
    gradients: the layer is walked back on the sector part alone."""
    ga = torch.zeros_like(ang_l)
    gp = torch.zeros_like(ph_l)
    v = lam.conj() * psi
    for e, m in enumerate(reg.masks):
        gp[e] = -2 * v[m].sum().imag
    D = reg.phase(ph_l)
    psi, lam = psi * D.conj(), lam * D.conj()
    for q in range(reg.nq - 1, -1, -1):
        zpsi = torch.where(reg.zmask(q), -psi, psi)
        ga[q, 1] = (lam.conj() * zpsi).sum().imag
        Rz = reg.rz(ang_l[q, 1])
        psi, lam = reg.u(psi, q, Rz.conj().T), reg.u(lam, q, Rz.conj().T)
        Ry = reg.ry(ang_l[q, 0])
        prev = reg.u(psi, q, Ry.conj().T)
        ga[q, 0] = (lam.conj() * reg.u(prev, q, reg.ry(ang_l[q, 0] + math.pi))).sum().real
        psi, lam = prev, reg.u(lam, q, Ry.conj().T)
    return psi, lam, ga, gp


def _layer_fwd(reg, psi, ang_l, ph_l):
    for q in range(reg.nq):
        psi = reg.u(psi, q, reg.ry(ang_l[q, 0]))
        psi = reg.u(psi, q, reg.rz(ang_l[q, 1]))
    return psi * reg.phase(ph_l)


class AdjointLogPLC(torch.autograd.Function):
    """-log p(target) for tri_lc: the base layers, then sector layers (idea 95): a
    colour-symmetric layer applied only to the sectors ks (brightness [0] or hue [1, 2]).
    Backward by the adjoint method: for a sector layer, psi and the adjoint are split into the
    part inside the sectors (walked back through the layer) and the rest (left as it is).
    skip_eps (idea 96): a hue layer is skipped for this pixel when the hue weight
    s = |(1 - Pi_0) psi|^2 is below skip_eps; the state then moves by at most 2 sqrt(s)."""

    @staticmethod
    def forward(ctx, ang, ph, axf, phx, reg, perm, plan, target, skip_eps):
        with torch.no_grad():
            psi = reg.run(ang, ph)
            done = []
            for i, ks in enumerate(plan):
                if skip_eps > 0 and ks != [0]:
                    s = sector_project(psi, perm, [1, 2]).abs().pow(2).sum().item()
                    if s < skip_eps:
                        done.append(False)
                        continue
                inside = sector_project(psi, perm, ks)
                psi = _layer_fwd(reg, inside, axf[i], phx[i]) + (psi - inside)
                done.append(True)
        p = (psi[target].abs() ** 2).clamp(min=1e-30)
        ctx.reg, ctx.perm, ctx.plan, ctx.target, ctx.done = reg, perm, plan, target, done
        ctx.save_for_backward(ang, ph, axf, phx)
        ctx.psi = psi
        return -torch.log(p)

    @staticmethod
    def backward(ctx, g):
        ang, ph, axf, phx = ctx.saved_tensors
        reg, perm, plan, T, psi = ctx.reg, ctx.perm, ctx.plan, ctx.target, ctx.psi
        with torch.no_grad():
            lam = torch.zeros_like(psi)
            lam[T] = -psi[T] / (psi[T].abs() ** 2).clamp(min=1e-30)
            gax, gphx = torch.zeros_like(axf), torch.zeros_like(phx)
            for i in range(len(plan) - 1, -1, -1):
                if not ctx.done[i]:
                    continue
                ps, ls = sector_project(psi, perm, plan[i]), sector_project(lam, perm, plan[i])
                ps_in, ls_in, gax[i], gphx[i] = _back_layer(reg, ps, ls, axf[i], phx[i])
                psi, lam = ps_in + (psi - ps), ls_in + (lam - ls)
            gang, gph = torch.zeros_like(ang), torch.zeros_like(ph)
            for l in range(ang.shape[0] - 1, -1, -1):
                psi, lam, gang[l], gph[l] = _back_layer(reg, psi, lam, ang[l], ph[l])
        ctx.psi = None
        return g * gang, g * gph, g * gax, g * gphx, None, None, None, None, None


def check_lc():
    """tri_lc (idea 95) and the hue-layer skip (idea 96) on 6 qubits: adjoint vs autograd."""
    ok = True
    b, L = 2, 2
    perm = colour_cycle(b)
    reg = Register(3 * b, edges_for("tri_lc", b), "cpu")
    plan = [[0], [1, 2], [1, 2]]

    def forward_ref(ang, ph, axf, phx, skip):
        psi = reg.run(ang, ph)
        for i, ks in enumerate(plan):
            if skip[i]:
                continue
            inside = sector_project(psi, perm, ks)
            psi = _layer_fwd(reg, inside, axf[i], phx[i]) + (psi - inside)
        return psi

    torch.manual_seed(8)
    cls = torch.tensor(edge_classes("tri_lc", b))
    for eps, name in ((0.0, "tri_lc"), (0.05, "tri_lc, skip")):
        ang = torch.randn(L, 3 * b, 2)
        if eps:      # a nearly grey pixel: equal angles on every colour, so the hue weight is small
            ang = ang[:, :b].repeat(1, 3, 1) + 0.02 * torch.randn(L, 3 * b, 2)
        ang.requires_grad_(True)
        # the phases are tied by edge class, as in Head24: the sector layers must commute with X3
        # (an untied V would not keep the sectors, and the layer would not even be unitary)
        ph = torch.randn(L, int(cls.max()) + 1)[:, cls].requires_grad_(True)
        axf = torch.randn(len(plan), b, 2).repeat(1, 3, 1).requires_grad_(True)
        phx = torch.randn(len(plan), int(cls.max()) + 1)[:, cls].requires_grad_(True)
        T = 21
        lo = AdjointLogPLC.apply(ang, ph, axf, phx, reg, perm, plan, T, eps)
        g = torch.autograd.grad(lo, (ang, ph, axf, phx))
        with torch.no_grad():                      # which layers the forward skipped
            psi = reg.run(ang, ph)
            skip = []
            for i, ks in enumerate(plan):
                s_ = sector_project(psi, perm, [1, 2]).abs().pow(2).sum().item()
                sk = eps > 0 and ks != [0] and s_ < eps
                skip.append(sk)
                if not sk:
                    inside = sector_project(psi, perm, ks)
                    psi = _layer_fwd(reg, inside, axf[i], phx[i]) + (psi - inside)
        ref = -torch.log(forward_ref(ang, ph, axf, phx, skip)[T].abs() ** 2)
        r = torch.autograd.grad(ref, (ang, ph, axf, phx))
        # the sector layers' parameters are tied (one angle per bit for all colours, one phase
        # per edge class), as in Head24; only these tied sums are gradients of the model. (One
        # qubit alone does not commute with X3, so its own derivative leaves the sector.)
        tie = lambda x: x.view(len(plan), 3, b, 2).sum(1)
        tiep = lambda x: torch.zeros(len(plan), int(cls.max()) + 1).index_add_(1, cls, x)
        pairs = [(g[0], r[0]), (g[1], r[1]), (tie(g[2]), tie(r[2])), (tiep(g[3]), tiep(r[3]))]
        err = max(max((a_ - b_).abs().max().item() for a_, b_ in pairs), abs(lo.item() - ref.item()))
        good = err < 1e-4
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {name:13s} adjoint vs autograd {err:.1e}  (hue layers skipped: {sum(skip)} of 2)")
        if eps:
            with torch.no_grad():
                full = forward_ref(ang, ph, axf, phx, [False] * len(plan))
                cut = forward_ref(ang, ph, axf, phx, skip)
                s0 = sector_project(reg.run(ang, ph), perm, [1, 2]).abs().pow(2).sum().item()
                moved = (full - cut).abs().pow(2).sum().sqrt().item()
            good = sum(skip) > 0 and moved <= 2 * len(plan) * math.sqrt(s0) + 1e-6
            ok &= good
            print(f"{'OK ' if good else 'BAD'} skip (idea 96): hue weight {s0:.1e}, state moved {moved:.1e} "
                  f"<= bound {2 * len(plan) * math.sqrt(s0):.1e}")
    h = Head24(16, 8, "tri_lc", 3)
    n_lc = sum(p_.numel() for p_ in Head24(256, 8, "tri_lc", 3).parameters())
    print(f"    parameters (d = 256, 24 qubits, 3 base + 1 brightness + 2 hue layers): tri_lc {n_lc}; plan {h.plan}")
    return ok

def _run_from(reg, ang, ph, j):
    """the circuit applied to basis state j (a column of the whole unitary)."""
    psi = torch.zeros(2 ** reg.nq, dtype=torch.complex64)
    psi[j] = 1
    for l in range(ang.shape[0]):
        for q in range(reg.nq):
            psi = reg.u(psi, q, reg.ry(ang[l, q, 0]))
            psi = reg.u(psi, q, reg.rz(ang[l, q, 1]))
        psi = psi * reg.phase(ph[l])
    return psi


# ----------------------------------------------------------------------------- run
def gpu_window_ok(now=None):
    h = (now or dt.datetime.now()).hour
    return 7 <= h < 9 or 17 <= h < 22


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ckpt", help="a model saved by blend_compare --save-models (kind, preset, state_dict)")
    ap.add_argument("--mode", default="joint", choices=("joint", "separate", "thin", "tri", "tri_bits", "tri_sym", "tri_lc"))
    ap.add_argument("--bits", type=int, default=8, help="bits per colour (8 -> 24 qubits)")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lc", default="1,2", help="tri_lc: brightness-only and hue-only layers (idea 95)")
    ap.add_argument("--skip-eps", type=float, default=0.0,
                    help="tri_lc: skip a hue layer when the hue weight is below this (idea 96; 0 = never)")
    ap.add_argument("--train-pixels", type=int, default=2048)
    ap.add_argument("--eval-pixels", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "qrgb24.json"))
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
    rng = np.random.default_rng(80)

    def sample(n, lo, hi):
        zs, ys = [], []
        for s0 in rng.integers(lo, hi - T - 1, (n + 31) // 32):
            w = torch.from_numpy(px[s0:s0 + T + 1].astype(np.int64))[None].to(a.device)
            with torch.no_grad():
                h = model.hidden(w[:, :-1])[0]
            pos = torch.from_numpy(rng.choice(T, 32, replace=False)).to(a.device)
            zs.append(h[pos].float()); ys.append(w[0, pos + 1])
        return torch.cat(zs)[:n], torch.cat(ys)[:n]

    ztr, ytr = sample(a.train_pixels, 0, n_train)
    zev, yev = sample(a.eval_pixels, n_train, len(px))
    head = Head24(ztr.shape[-1], a.bits, a.mode, a.layers,
                  lc=tuple(int(x) for x in a.lc.split(","))).to(a.device)
    head.skip_eps = a.skip_eps
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    log = []
    t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(len(ztr))
        for i in range(0, len(ztr), a.batch):
            j = perm[i:i + a.batch]
            loss = head.nll(ztr[j], ytr[j])
            opt.zero_grad(); loss.backward(); opt.step()
            if (i // a.batch) % 20 == 0:
                print(f"  epoch {ep} pixel {i:5d}  train {loss.item() / math.log(2) / 3:.4f} bits/byte  {time.time() - t0:.0f}s", flush=True)
        with torch.no_grad():
            ev = sum(head.nll(zev[i:i + a.batch], yev[i:i + a.batch]).item() * len(zev[i:i + a.batch])
                     for i in range(0, len(zev), a.batch)) / len(zev)
        log.append({"epoch": ep, "eval_bits_per_byte": round(ev / math.log(2) / 3, 4), "seconds": round(time.time() - t0)})
        print(log[-1], flush=True)
    res = {"ckpt": a.ckpt, "mode": a.mode, "bits": a.bits, "qubits": 3 * a.bits, "layers": a.layers,
           "params": sum(p.numel() for p in head.parameters()), "log": log,
           "note": "the frozen model's own classical head is not used; bits/byte of the quantum head alone"}
    out = Path(a.out)
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    out.write_text(json.dumps(old + [res], ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
