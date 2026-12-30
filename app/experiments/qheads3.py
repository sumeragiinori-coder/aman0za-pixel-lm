"""Idea 91 (2026-12-23): the R, G, B qubit heads as ONE circuit with a colour register.

Block encoding view: a 2-qubit colour register |c> (c = 0, 1, 2) controls the colour's own
circuit, U = sum_c |c><c| (x) U_c (block diagonal). Started in |c>|0...0>, the data register
ends in U_c|0...0>, and measuring the colour first gives each colour's byte distribution
unchanged: the blocks never mix. So the three heads can run as one batch of 3N rows, each
row carrying its colour's angles (its own encoder) and its colour's controlled phases.

This file is not used by the night queue. It
  --check : (CPU) 1. the block-diagonal circuit on a small register equals the three
            circuits one by one (dense matrices); 2. the batched heads (plain qbyte on the
            fast "kron4" path) equal the three QubitByteHead.circuit() calls, probabilities
            and gradients.
  --bench : (GPU, only 07-09 / 17-22) three heads one by one vs one batch, forward+backward.
Only plain heads (no branch modes, no link) are batched here; qlink cannot be, since G
starts from R's measured state."""
from __future__ import annotations

import argparse
import datetime
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.blend_ffn import QubitByteHead  # noqa: E402


def block_check(n=3, seed=0):
    """dense: sum_c |c><c| (x) U_c on |c>|0> vs U_c|0> for each c."""
    g = torch.Generator().manual_seed(seed)
    D = 2 ** n
    Us = []
    for _ in range(3):
        A = torch.randn(D, D, generator=g, dtype=torch.float64) + 1j * torch.randn(D, D, generator=g, dtype=torch.float64)
        Q, _ = torch.linalg.qr(A)
        Us.append(Q)
    U = torch.zeros(4 * D, 4 * D, dtype=torch.complex128)
    for c in range(3):
        U[c * D:(c + 1) * D, c * D:(c + 1) * D] = Us[c]
    U[3 * D:, 3 * D:] = torch.eye(D, dtype=torch.complex128)                # unused colour 3
    worst = 0.0
    for c in range(3):
        psi = torch.zeros(4 * D, dtype=torch.complex128)
        psi[c * D] = 1                                                       # |c>|0...0>
        out = U @ psi
        p_joint = out.abs() ** 2
        p_colour = p_joint.view(4, D).sum(1)
        p_data = p_joint.view(4, D)[c] / p_colour[c]                         # measure colour, then data
        ref = (Us[c][:, 0]).abs() ** 2
        worst = max(worst, (p_data - ref).abs().max().item(), abs(p_colour[c].item() - 1))
    # a colour register in superposition: after measuring the colour, still the same blocks
    psi = torch.zeros(4 * D, dtype=torch.complex128)
    for c in range(3):
        psi[c * D] = 1 / math.sqrt(3)
    p = ((U @ psi).abs() ** 2).view(4, D)
    for c in range(3):
        worst = max(worst, (p[c] * 3 - (Us[c][:, 0]).abs() ** 2).abs().max().item())
    return worst


def batched_probs(heads, zs, first_prod=False):
    """byte distributions of the three plain heads as one batch of 3N rows (fast kron4 path).
    heads: 3 QubitByteHead (modes empty, nq = 8); zs: 3 tensors (N, d). Returns (3, N, 256)."""
    h0 = heads[0]
    N = zs[0].shape[0]
    L, nq = h0.LAYERS, h0.nq
    ang = torch.cat([h.enc(z.float()).view(N, L, nq, 2) for h, z in zip(heads, zs)], 0)   # (3N, L, nq, 2)
    cph = torch.cat([h.cphase[None].expand(N, -1, -1) for h in heads], 0)                # (3N, L, nq)
    return rows_probs(ang, cph, h0.bits, h0.pairs, first_prod).view(3, N, 256)


def rows_probs(ang, cph, bits, pairs, first_prod=False):
    """the plain 8-qubit circuit on M rows, each with its own angles (M, L, nq, 2) and
    controlled phases (M, L, nq). Returns (M, 256)."""
    M, L, nq = ang.shape[0], ang.shape[1], ang.shape[2]
    rzs = bits - 0.5                                                                       # (256, nq)
    psi = torch.zeros(M, 2 ** nq, dtype=torch.complex64, device=ang.device)
    psi[:, 0] = 1
    for l in range(L):
        a, b = ang[:, l, :, 0], ang[:, l, :, 1]
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        if l == 0 and first_prod:
            v = torch.stack([c, s], -1)
            out = v[:, 0]
            for q in range(1, nq):
                out = (out[:, :, None] * v[:, q, None, :]).flatten(1)
            psi = out.to(torch.complex64)
        else:
            ry = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)       # (M, nq, 2, 2)
            G = []
            for g0 in (0, 4):
                k = ry[:, g0]
                for q in range(g0 + 1, g0 + 4):
                    k = torch.einsum("nij,nkl->nikjl", k, ry[:, q]).reshape(M, k.shape[1] * 2, -1)
                G.append(k)
            v = torch.view_as_real(psi).view(M, 16, 16, 2)
            v = torch.einsum("nij,njkc->nikc", G[0], v)
            v = torch.einsum("nij,nkjc->nkic", G[1], v)
            psi = torch.view_as_complex(v.reshape(M, -1, 2).contiguous())
        phase = b @ rzs.T + cph[:, l] @ pairs.T                                         # (M, 256)
        psi = psi * torch.polar(torch.ones_like(phase), phase)
    return psi.real ** 2 + psi.imag ** 2


class SharedColourHeads(torch.nn.Module):
    """Idea 92 (2026-12-23): the colour register controls only a SMALL part of the circuit.
    The encoder (z -> angles) and the controlled phases are one set for all three colours;
    the colour register |c> adds its own angle offsets (controlled single-qubit rotations,
    3 x L x nq x 2) and phase offsets (controlled phases, 3 x L x nq). Each colour still reads
    only its own input z_c (R's head never sees G or B). With the offsets at 0 the three
    colours run the same circuit; the offsets start at 0 and are learned."""

    def __init__(self, d, nq=8, layers=3):
        super().__init__()
        self.nq, self.L = nq, layers
        self.enc = torch.nn.Linear(d, layers * nq * 2)
        torch.nn.init.normal_(self.enc.weight, std=0.02)
        torch.nn.init.uniform_(self.enc.bias, -math.pi, math.pi)
        self.cphase = torch.nn.Parameter(torch.full((layers, nq), math.pi / 2))
        self.ang_off = torch.nn.Parameter(torch.zeros(3, layers, nq, 2))
        self.ph_off = torch.nn.Parameter(torch.zeros(3, layers, nq))
        idx = torch.arange(2 ** nq)
        bits = ((idx[:, None] >> (nq - 1 - torch.arange(nq))) & 1).float()
        self.register_buffer("bits", bits, persistent=False)
        self.register_buffer("pairs", bits * bits.roll(-1, dims=1), persistent=False)

    def probs(self, zs, first_prod=False):
        """zs: 3 tensors (N, d) -> (3, N, 256), one batch of 3N rows."""
        N = zs[0].shape[0]
        ang = torch.cat([self.enc(z.float()).view(N, self.L, self.nq, 2) + self.ang_off[c]
                         for c, z in enumerate(zs)], 0)
        cph = torch.cat([(self.cphase + self.ph_off[c])[None].expand(N, -1, -1) for c in range(3)], 0)
        return rows_probs(ang, cph, self.bits, self.pairs, first_prod).view(3, N, 256)


def make_heads(d, device="cpu", seed=0):
    torch.manual_seed(seed)
    heads = [QubitByteHead(torch.nn.Linear(d, 256, bias=False), d, modes=()).to(device) for _ in range(3)]
    with torch.no_grad():
        for h in heads:
            h.enc.weight.normal_(std=0.5)
            h.cphase.add_(torch.randn_like(h.cphase))
            h.fast_gates = "kron4"
            h.first_prod = False
    return heads


def check():
    ok = True
    w = block_check()
    good = w < 1e-12
    ok &= good
    print(f"{'OK ' if good else 'BAD'} block-diagonal circuit with a colour register = 3 circuits (dense, 3 data qubits): {w:.1e}")
    d, N = 16, 7
    for fp in (False, True):
        heads = make_heads(d)
        zs = [torch.randn(N, d) for _ in range(3)]
        sep = torch.stack([h.byte_probs(*h.circuit(z)) for h, z in zip(heads, zs)])
        (sep * torch.arange(256.)).sum().backward()
        g_sep = torch.cat([p.grad.flatten() for h in heads for p in h.parameters() if p.grad is not None])
        for h in heads:
            h.zero_grad(set_to_none=True)
        bat = batched_probs(heads, zs, first_prod=fp)
        (bat * torch.arange(256.)).sum().backward()
        g_bat = torch.cat([p.grad.flatten() for h in heads for p in h.parameters() if p.grad is not None])
        dp = (sep - bat).abs().max().item()
        dg = ((g_sep - g_bat).abs().max() / g_sep.abs().max()).item()
        good = dp < 1e-6 and dg < 1e-5
        ok &= good
        print(f"{'OK ' if good else 'BAD'} 3 heads as one batch (first layer {'product' if fp else 'gates'}): probs {dp:.1e}  grad(rel) {dg:.1e}")
    # idea 92: shared encoder + colour-controlled offsets = three heads whose encoder bias is
    # (shared bias + offset of the colour) and whose phases are (shared + offset): the same circuit
    torch.manual_seed(1)
    S = SharedColourHeads(d)
    with torch.no_grad():
        S.enc.weight.normal_(std=0.5)
        S.ang_off.normal_(std=0.7)
        S.ph_off.normal_(std=0.7)
    zs = [torch.randn(N, d) for _ in range(3)]
    heads = make_heads(d)
    with torch.no_grad():
        for c, h in enumerate(heads):
            h.enc.weight.copy_(S.enc.weight)
            h.enc.bias.copy_(S.enc.bias + S.ang_off[c].flatten())
            h.cphase.copy_(S.cphase + S.ph_off[c])
    ref = torch.stack([h.byte_probs(*h.circuit(z)) for h, z in zip(heads, zs)])
    dp = (S.probs(zs) - ref).abs().max().item()
    n_sh = sum(p.numel() for p in S.parameters())
    n_3 = sum(p.numel() for h in heads for n_, p in h.named_parameters() if n_.startswith(("enc", "cphase")))
    good = dp < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} shared colour register (idea 92) = 3 heads with tied weights: probs {dp:.1e}; "
          f"circuit parameters {n_sh} vs {n_3} for three separate heads (d = {d})")
    # each colour reads only its own input: changing z_G leaves R's distribution unchanged
    zs2 = [zs[0], zs[1] + 1.0, zs[2]]
    leak = (S.probs(zs2)[0] - S.probs(zs)[0]).abs().max().item()
    good = leak == 0
    ok &= good
    print(f"{'OK ' if good else 'BAD'} R does not see G's input: change {leak:.1e}")
    print("ALL OK" if ok else "BAD")


def bench(N=16 * 512, d=256, reps=5):
    h = datetime.datetime.now().hour
    if not (7 <= h < 9 or 17 <= h < 22) and not __import__("os").environ.get("N0A_GPU_NOW"):  # N0A_GPU_NOW=1: the user asked for a run now
        sys.exit("GPU tests only 07-09 or 17-22")
    heads = make_heads(d, "cuda")
    zs = [torch.randn(N, d, device="cuda") for _ in range(3)]
    ts = {"one by one": [], "one batch": []}
    for rep in range(reps + 1):
        for k in ts:
            for hd in heads:
                hd.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t = time.time()
            if k == "one by one":
                p = torch.stack([hd.byte_probs(*hd.circuit(z)) for hd, z in zip(heads, zs)])
            else:
                p = batched_probs(heads, zs)
            p.sum().backward()
            torch.cuda.synchronize()
            if rep:
                ts[k].append(time.time() - t)
    a, b = sorted(ts["one by one"])[reps // 2], sorted(ts["one batch"])[reps // 2]
    print(f"3 heads, {N} pixels, forward+backward: one by one {a * 1000:.0f} ms, one batch {b * 1000:.0f} ms (x{a / b:.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    if a.bench:
        bench()
