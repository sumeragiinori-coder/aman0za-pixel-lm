"""Checks for the 8-qubit head (案61) and its quantum modes (qhalf, qzeno, qwrap,
qdefine, qpeel, qlink): every probability is compared with an independent
density-matrix simulation built from Kronecker products and Kraus operators.
Run: python experiments/test_qbyte.py"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.blend_ffn import QubitByteHead, swap_ffn  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402

C = torch.complex128
I2 = torch.eye(2, dtype=C)
Z2 = torch.tensor([[1, 0], [0, -1]], dtype=C)
X2 = torch.tensor([[0, 1], [1, 0]], dtype=C)


def on(q, U, nq):
    M = torch.ones(1, 1, dtype=C)
    for k in range(nq):
        M = torch.kron(M, U if k == q else I2)
    return M


def ref_probs(H, z, link_rho=None):
    """density-matrix reference for one pixel. returns full diag (2**nq,)."""
    nq = H.nq
    if H.q4:
        gen = H.enc(z[None]).view(H.LAYERS, 4, 4, 4).double()
    else:
        ang = H.enc(z[None]).view(H.LAYERS, nq, 2).double()
    rho = torch.zeros(2 ** nq, 2 ** nq, dtype=C)
    if link_rho is not None:
        rho[:2, :2] = link_rho
    else:
        rho[0, 0] = 1
    sig = lambda t: torch.sigmoid(t).double()

    def deph(rho, q, g):
        Zq = on(q, Z2, nq)
        return (1 - g / 2) * rho + (g / 2) * Zq @ rho @ Zq

    def flip(rho, q, p):
        Xq = on(q, X2, nq)
        return (1 - p) * rho + p * Xq @ rho @ Xq

    for l in range(H.LAYERS):
        if H.q4:
            for k in range(4):
                M = gen[l, k]
                Hm = torch.complex((M + M.T) / 2, (M - M.T) / 2)
                U4 = torch.linalg.matrix_exp(1j * Hm)
                full = torch.ones(1, 1, dtype=C)
                for kk in range(4):
                    full = torch.kron(full, U4 if kk == k else torch.eye(4, dtype=C))
                rho = full @ rho @ full.conj().T
            ph = torch.exp(1j * (H.qpairs.double() @ H.q4phase[l].detach().double()))
        else:
            nrot = H.NQ if H.observer else nq
            for q in range(nrot):
                U = H._rzry(ang[l, q, 0], ang[l, q, 1]).to(C)
                Uq = on(q, U, nq)
                rho = Uq @ rho @ Uq.conj().T
            if H.observer:
                b8 = H.bits[:, :H.NQ].double()
                ph = torch.exp(1j * ((b8 * b8.roll(-1, dims=1)) @ H.cphase[l, :H.NQ].detach().double()))
            else:
                ph = torch.exp(1j * (H.pairs.double() @ H.cphase[l].detach().double()))
        D = torch.diag(ph.to(C))
        rho = D @ rho @ D.conj().T
        if "qab" in H.modes:
            for q in range(H.NQ):
                th, A = float(H.ab_theta[l, q]), float(H.ab_A[q])
                M = torch.eye(2 ** nq, dtype=C)
                i10, i01 = H.ab_i10[q], H.ab_i01[q]
                M[i10, i10] = math.cos(th); M[i01, i01] = math.cos(th)
                M[i10, i01] = -1j * math.sin(th) * complex(math.cos(-A), math.sin(-A))
                M[i01, i10] = -1j * math.sin(th) * complex(math.cos(A), math.sin(A))
                rho = M @ rho @ M.conj().T
        m = H.modes
        if "qzeno" in m and l in (0, 1):
            rho = deph(rho, 0, sig(H.zeno_logit[l]))
        z0 = torch.zeros((), dtype=torch.float64)
        RY = lambda t: H._rzry(t.detach().double(), z0).to(C)
        P0, P1 = torch.diag(torch.tensor([1, 0], dtype=C)), torch.diag(torch.tensor([0, 1], dtype=C))
        if "qslow" in m:                         # controlled-RY: qubit 0 -> observer, every layer
            M = on(0, P0, nq) + on(0, P1, nq) @ on(nq - 1, RY(H.slow_theta[l]), nq)
            rho = M @ rho @ M.conj().T
        def pswap(a, b, th):
            S = torch.zeros(2 ** nq, 2 ** nq, dtype=C)
            for x in range(2 ** nq):
                ba, bb = (x >> (nq - 1 - a)) & 1, (x >> (nq - 1 - b)) & 1
                y = x ^ (((1 << (nq - 1 - a)) | (1 << (nq - 1 - b))) if ba != bb else 0)
                S[y, x] = 1
            th = float(th)
            return math.cos(th) * torch.eye(2 ** nq, dtype=C) - 1j * math.sin(th) * S

        def scramble(rho, qs, sv):
            for r in range(2):
                for j, q in enumerate(qs):
                    Uq = on(q, RY(torch.tensor(sv * float(H.scr_ang[r, j]))), nq)
                    rho = Uq @ rho @ Uq.conj().T
                ph = torch.zeros(2 ** nq, dtype=torch.float64)
                for j, q in enumerate(qs):
                    ph += (H.bits[:, q] * H.bits[:, qs[(j + 1) % len(qs)]]).double()
                D = torch.diag(torch.exp(1j * sv * math.pi * ph).to(C))
                rho = D @ rho @ D.conj().T
            return rho
        if l == 1:
            if "qgrav" in m:
                for dist in range(H.NQ - 1, 0, -1):
                    om = H.grav_omega.detach().double() * dist
                    Rz = on(dist, H._rzry(torch.zeros((), dtype=torch.float64), om).to(C), nq)
                    rho = Rz @ rho @ Rz.conj().T
                    U = pswap(dist, dist - 1, H.grav_theta * (1 + dist) ** (-H.grav_G))
                    rho = U @ rho @ U.conj().T
            if "qrepel" in m:
                for q in range(H.NQ - 1):
                    U = pswap(q, q + 1, H.rep_theta)
                    rho = U @ rho @ U.conj().T
                gm = float(torch.sigmoid(H.rep_logit))
                K0 = on(H.NQ - 1, torch.tensor([[1, 0], [0, math.sqrt(1 - gm)]], dtype=C), nq)
                K1 = on(H.NQ - 1, torch.tensor([[0, math.sqrt(gm)], [0, 0]], dtype=C), nq)
                rho = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
            if "qworm" in m:
                U = pswap(0, H.NQ - 1, H.worm_theta)
                rho = U @ rho @ U.conj().T
            if "qhorizon" in m:
                rho = scramble(rho, (0, 1, 2, 3), float(H.hor_s))
            if "qburst" in m:
                qs = (0, 1, 2, 3) + ((nq - 1,) if H.n_link and not H.observer else ())
                rho = scramble(rho, qs, float(torch.sigmoid(H.burst(z[None]))[0, 0]))
            if "qmeta" in m:
                P = torch.zeros(2 ** nq, 2 ** nq, dtype=C)              # CNOT q0 -> observer (last qubit)
                for x in range(2 ** nq):
                    y = x ^ 1 if (x >> (nq - 1)) & 1 else x
                    P[y, x] = 1
                rho = P @ rho @ P.conj().T
                V = on(nq - 1, H._rzry(H.meta_phi.detach().double(), torch.zeros((), dtype=torch.float64)).to(C), nq)
                rho = V.conj().T @ rho @ V
                rho = deph(rho, nq - 1, sig(H.meta_logit))
                chi = float(H.meta_chi)
                ff = torch.tensor([((x & 1) * chi * (((x >> (nq - 1)) & 1) - 0.5)) for x in range(2 ** nq)], dtype=torch.float64)
                Dff = torch.diag(torch.exp(1j * ff).to(C))
                rho = Dff @ rho @ Dff.conj().T
                rho = V @ rho @ V.conj().T
            if "qfault" in m:
                P = torch.zeros(2 ** nq, 2 ** nq, dtype=C)
                for x in range(2 ** nq):
                    P[(x ^ 1) if (x >> (nq - 1)) & 1 else x, x] = 1
                rho = P @ rho @ P.conj().T
                rho = deph(rho, nq - 1, 1.0)
                rho = flip(rho, nq - 1, 0.5 * sig(H.fault_logit))
                S = torch.zeros(2 ** nq, 2 ** nq, dtype=C)                  # SWAP(q0, observer)
                for x in range(2 ** nq):
                    b0, ba = (x >> (nq - 1)) & 1, x & 1
                    y = (x & ~((1 << (nq - 1)) | 1)) | (ba << (nq - 1)) | b0
                    S[y, x] = 1
                th = float(H.fault_theta)
                Uf = math.cos(th) * torch.eye(2 ** nq, dtype=C) - 1j * math.sin(th) * S
                rho = Uf @ rho @ Uf.conj().T
            if "qblur" in m:
                P = torch.zeros(2 ** nq, 2 ** nq, dtype=C)
                for x in range(2 ** nq):
                    P[(x ^ 1) if (x >> (nq - 1)) & 1 else x, x] = 1
                rho = P @ rho @ P.conj().T
                R = on(nq - 1, H._rzry(H.blur_delta.detach().double(), torch.zeros((), dtype=torch.float64)).to(C), nq)
                rho = R @ rho @ R.conj().T
                S = torch.zeros(2 ** nq, 2 ** nq, dtype=C)
                for x in range(2 ** nq):
                    b0, ba = (x >> (nq - 1)) & 1, x & 1
                    S[(x & ~((1 << (nq - 1)) | 1)) | (ba << (nq - 1)) | b0, x] = 1
                th = float(H.blur_theta)
                Ub = math.cos(th) * torch.eye(2 ** nq, dtype=C) - 1j * math.sin(th) * S
                rho = Ub @ rho @ Ub.conj().T
            if "qshave" in m:
                for q in range(4):
                    V = on(q, H._euler(H.shave_euler[q].detach().double()).to(C), nq)
                    rho = V.conj().T @ rho @ V
                    rho = deph(rho, q, sig(H.shave_logit[q]))
                    rho = V @ rho @ V.conj().T
            if "qworlds" in m:
                Hd = on(nq - 1, torch.tensor([[1, 1], [1, -1]], dtype=C) / math.sqrt(2), nq)
                M = (on(nq - 1, P0, nq) @ on(0, RY(H.worlds_ab[0]), nq)
                     + on(nq - 1, P1, nq) @ on(0, RY(H.worlds_ab[1]), nq))
                U = Hd @ M @ Hd
                rho = U @ rho @ U.conj().T
            if "qwall" in m:
                R = on(nq - 1, RY(H.wall_phi), nq)
                CX = on(0, P0, nq) + on(0, P1, nq) @ on(nq - 1, X2, nq)
                rho = (CX @ R) @ rho @ (CX @ R).conj().T
                rho = deph(rho, nq - 1, sig(H.wall_logit))
                U = R.conj().T @ CX
                rho = U @ rho @ U.conj().T
            if "qhalf" in m:
                for k, q in enumerate((0, 1)):
                    rho = deph(rho, q, sig(H.half_logit[k]))
            if "qwrap" in m:
                for k, q in enumerate((0, 1)):
                    rho = deph(rho, q, 1.0)
                    rho = flip(rho, q, 0.5 * sig(H.wrap_logit[k]))
            if "qdefine" in m:
                for j in range(3):
                    V = on(0, H._euler(H.def_euler[j].detach().double()).to(C), nq)
                    rho = V.conj().T @ rho @ V
                    rho = deph(rho, 0, sig(H.def_logit[j]))
                    rho = V @ rho @ V.conj().T
            if "qpeel" in m:
                for k, q in enumerate((6, 7)):
                    rho = deph(rho, q, sig(H.peel_logit[k]))
    if "qgrover" in H.modes:
        ph = math.pi * torch.sigmoid(H.oracle(z[None])[0].double())
        O = torch.diag(torch.exp(1j * ph).to(C))
        u = torch.full((256, 1), 1 / 16, dtype=C)
        D = 2 * u @ u.conj().T - torch.eye(256, dtype=C)
        U = D @ O
        rho = U @ rho @ U.conj().T
    if "qqft" in H.modes:
        k = torch.arange(256, dtype=torch.float64)
        F = torch.exp(-2j * math.pi * torch.outer(k, k) / 256).to(C) / 16
        rho = F @ rho @ F.conj().T
    return rho


def check_modes():
    torch.manual_seed(0)
    d = 32
    ok = True
    for modes in [(), ("qhalf",), ("qzeno",), ("qwrap",), ("qdefine",), ("qpeel",), ("q4",), ("q4", "qhalf"), ("qgrover",), ("qqft",), ("qhalf", "qgrover", "qqft"), ("qmeta",), ("qab",), ("qmeta", "qab", "qhalf"), ("qfault",), ("qfault", "qab"), ("qblur",), ("qblur", "qhalf"),
                  ("qshave",), ("qslow",), ("qworlds",), ("qwall",), ("qshave", "qslow", "qhalf"), ("qwall", "qab", "qdefine"),
                  ("qgrav",), ("qrepel",), ("qworm",), ("qhorizon",), ("qburst",),
                  ("qgrav", "qrepel", "qworm", "qhorizon"), ("qburst", "qslow", "qhalf"),
                  ("qhalf", "qzeno", "qwrap", "qdefine", "qpeel")]:
        H = QubitByteHead(torch.nn.Linear(d, 256, bias=False), d, modes=modes)
        with torch.no_grad():
            H.enc.weight.normal_(std=0.5)
            for name, p in H.named_parameters():      # move strengths off their start
                if "logit" in name:
                    p.add_(torch.randn_like(p) * 0.7)
        z = torch.randn(3, d)
        psi, w = H.circuit(z)
        p = H.byte_probs(psi, w).double()
        refp = lambda zz: ref_probs(H, zz).diagonal().real.reshape(256, -1).sum(-1)   # marginal over extra qubits
        diff = max((p[i] - refp(z[i])).abs().max().item() for i in range(3))
        tot = (p.sum(-1) - 1).abs().max().item()
        good = diff < 1e-5 and tot < 1e-5
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {'+'.join(modes) or 'plain':40s} branches {psi.shape[1]:3d}  "
              f"sum-1 {tot:.1e}  vs density matrix {diff:.1e}")
        H._snap = (psi.detach(), w.detach())
        if modes and len(modes) == 1:
            print("    report:", {k: v for k, v in H.qubit_report().items() if k != "gate"})
    return ok


def check_link():
    """R -> G with a shared link qubit, against the density-matrix reference:
    measure R's byte = r on the 9-qubit state, keep the link qubit's 2x2 state,
    start G from it, read G's byte marginal."""
    torch.manual_seed(1)
    d = 32
    cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": d, "n_head": 4, "d_ff": 64})
    ok = True
    for spec in ("swiglu+qbyte+qlink", "swiglu+qbyte+qhalf+qlink", "swiglu+qbyte+qburst+qlink"):
        m = swap_ffn(PixelLM(cfg), spec)
        dec = m.decoder
        with torch.no_grad():
            for hd in dec.heads:
                hd.enc.weight.normal_(std=0.5)
                hd.gate.fill_(1.0)
                if hasattr(hd, "burst"):
                    hd.burst.weight.normal_(std=0.3); hd.burst.bias.fill_(0.0)
        h = torch.randn(4, d)
        prev = torch.randint(0, 256, (4, 2))
        logits = dec.channel_logits(h, 1, prev).double()
        HR, HG = dec.heads[0], dec.heads[1]

        def zc(j):
            z = h
            for i in range(j):
                z = z + dec.cond(prev[..., i].long() + 256 * i)
            z = z + dec.mlps[j](dec.norms[j](z))
            return dec.outn[j](z)

        zR, zG = zc(0), zc(1)
        worst = 0.0
        for i in range(4):
            rhoR = ref_probs(HR, zR[i])
            r = prev[i, 0].item()
            blk = rhoR[2 * r:2 * r + 2, 2 * r:2 * r + 2]
            link = blk / blk.trace()
            pG = ref_probs(HG, zG[i], link).diagonal().real.view(256, 2).sum(-1)
            want = HG.lin(zG[i]).double() + HG.gate.double() * torch.log(pG + 1e-6)
            worst = max(worst, (logits[i] - want).abs().max().item())
        good = worst < 1e-3
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {spec:40s} G logits vs density-matrix collapse {worst:.1e}")
        loss = m(torch.randint(0, 256, (2, 12, 3)))
        loss.backward()
        g = dec.heads[0].enc.weight.grad
        print(f"    loss {loss.item():.3f}, gradient reaches R's circuit through the link: "
              f"{g is not None and g.abs().sum().item() > 0}")
    return ok


def check_eraser():
    """案72: qubit 0 in |+>, recorded by the observer (CNOT): its coherence is gone.
    Observing the observer in the same basis (phi = 0) keeps it gone; in the X basis
    with the feed-forward phase pi (phi = 90 deg, chi = 180 deg) it comes back."""
    H = QubitByteHead(torch.nn.Linear(8, 256, bias=False), 8, modes=("qmeta",))
    a = H.nq - 1
    psi = torch.zeros(1, 1, 2 ** H.nq, dtype=torch.complex64)
    psi[..., 0] = 2 ** -0.5
    psi[..., 1 << (H.nq - 1)] = 2 ** -0.5                               # q0 = |+>, observer |0>
    w = torch.ones(1, 1)
    out = {}
    for name, ph, chi in (("same basis", 0.0, 0.0), ("X basis, no correction", math.pi / 2, 0.0),
                          ("X basis + correction pi", math.pi / 2, math.pi)):
        with torch.no_grad():
            H.meta_phi.fill_(ph); H.meta_chi.fill_(chi); H.meta_logit.fill_(20.0)
            p, ww = H._channels(1, psi.clone(), w.clone())
        t = p.reshape(1, p.shape[1], 2, -1)
        r01 = ((t[:, :, 0] * t[:, :, 1].conj()).sum(-1) * ww).sum().abs().item()
        out[name] = r01
    print("案72 coherence of qubit 0 after observing the observer:", {k: round(v, 4) for k, v in out.items()},
          "(before the record: 0.5)")
    return out["same basis"] < 1e-6 and out["X basis, no correction"] < 1e-6 and abs(out["X basis + correction pi"] - 0.5) < 1e-5


def check_fault():
    """案75: qubit 0 is certainly 1; a damaged observer misreads with probability eps and
    the system is decided by the misreading: P(qubit 0 = 0) afterwards = eps (full override)."""
    H = QubitByteHead(torch.nn.Linear(8, 256, bias=False), 8, modes=("qfault",))
    psi = torch.zeros(1, 1, 2 ** H.nq, dtype=torch.complex64)
    psi[..., 1 << (H.nq - 1)] = 1                                       # q0 = |1>, observer |0>
    res = {}
    for eps in (0.0, 0.1, 0.3):
        with torch.no_grad():
            H.fault_logit.fill_(math.log(2 * eps / (1 - 2 * eps)) if eps > 0 else -30.0)
            H.fault_theta.fill_(math.pi / 2)
            p, w = H._channels(1, psi.clone(), torch.ones(1, 1))
        pr = ((p.abs() ** 2) * w[:, :, None]).sum(1).reshape(2, -1).sum(-1)
        res[eps] = round(float(pr[0]), 4)
    print("案75 damaged observer: P(qubit 0 decided as 0 although it was 1) for eps 0 / 0.1 / 0.3:", list(res.values()))
    return all(abs(v - e) < 1e-5 for e, v in res.items())


def check_blur():
    """案76: qubit 0 is certainly 1; the damaged observer turns its record by delta and the
    system is decided by it: qubit 0 becomes a superposition (undecided), P(1) = cos^2(delta/2)."""
    H = QubitByteHead(torch.nn.Linear(8, 256, bias=False), 8, modes=("qblur",))
    psi = torch.zeros(1, 1, 2 ** H.nq, dtype=torch.complex64)
    psi[..., 1 << (H.nq - 1)] = 1
    ok, rows = True, []
    for dl in (0.0, math.pi / 3, math.pi / 2):
        with torch.no_grad():
            H.blur_delta.fill_(dl); H.blur_theta.fill_(math.pi / 2)
            p, w = H._channels(1, psi.clone(), torch.ones(1, 1))
        pr = (p.abs() ** 2).sum(1).reshape(2, -1).sum(-1)
        und = float(4 * pr[0] * pr[1])
        rows.append((round(math.degrees(dl)), round(float(pr[1]), 4), round(und, 4)))
        ok &= abs(float(pr[1]) - math.cos(dl / 2) ** 2) < 1e-5
    print("案76 damaged observer of a decided value: (damage deg, P(qubit 0 = 1), undecidedness 4p(1-p)):", rows)
    return ok


def check_ab():
    """案73: a single excitation hopping around the ring picks up only the TOTAL flux:
    spreading the same flux differently over the links gives the same occupation
    probabilities, and the probabilities change with the flux (period 2 pi)."""
    H = QubitByteHead(torch.nn.Linear(8, 256, bias=False), 8, modes=("qab",))
    psi = torch.zeros(1, 1, 256, dtype=torch.complex64)
    psi[..., 1 << 7] = 1                                               # one excitation on qubit 0
    def run(A):
        with torch.no_grad():
            H.ab_A.copy_(torch.tensor(A))
            H.ab_theta.fill_(0.6)
            v = psi
            for l in range(6):
                v = H.ab_hop(v, l % H.LAYERS)
        return (v.abs() ** 2)[0, 0]
    Phi = 1.3
    p1 = run([Phi, 0, 0, 0, 0, 0, 0, 0])
    p2 = run([Phi / 8] * 8)
    p3 = run([0.5, -0.2, 0.7, 0.0, 0.1, 0.1, 0.05, Phi - 1.25])
    p0 = run([0.0] * 8)
    p2pi = run([Phi + 2 * math.pi, 0, 0, 0, 0, 0, 0, 0])
    same = max((p1 - p2).abs().max().item(), (p1 - p3).abs().max().item())
    print(f"案73 Aharonov-Bohm: same total flux, different gauges: max diff {same:.1e}; "
          f"flux 0 vs 1.3: {(p1 - p0).abs().max().item():.3f}; flux +2pi: {(p1 - p2pi).abs().max().item():.1e}")
    return same < 1e-5 and (p1 - p0).abs().max().item() > 1e-3 and (p1 - p2pi).abs().max().item() < 1e-5


def check_candidates():
    """2026-12-23 candidates: qwall with no leak goes exactly back (identity); qworlds with
    the same observation in both worlds gives P(world 0) = 1; qslow with no coupling is the
    plain circuit."""
    torch.manual_seed(1)
    d, z = 16, torch.randn(2, 16)
    ok = True
    for mode, setp in (("qwall", lambda H: H.wall_logit.fill_(-60.0)),
                       ("qslow", lambda H: H.slow_theta.zero_())):
        H = QubitByteHead(torch.nn.Linear(d, 256, bias=False), d, modes=(mode,))
        # the same size with nothing done to the extra qubit: qworlds with alpha = beta = 0 (H H = I)
        P = QubitByteHead(torch.nn.Linear(d, 256, bias=False), d, modes=("qworlds",))
        with torch.no_grad():
            H.enc.weight.normal_(std=0.5); setp(H)
            P.enc.load_state_dict(H.enc.state_dict()); P.cphase.copy_(H.cphase)
            P.worlds_ab.zero_()
        a = H.byte_probs(*H.circuit(z)); b = P.byte_probs(*P.circuit(z))
        diff = (a - b).abs().max().item()
        ok &= diff < 1e-5
        print(f"{'OK ' if diff < 1e-5 else 'BAD'} {mode} switched off = the plain circuit: max diff {diff:.1e}")
    H = QubitByteHead(torch.nn.Linear(d, 256, bias=False), d, modes=("qworlds",))
    for ab, want in (((0.4, 0.4), 1.0), ((0.4, -0.4), None)):
        with torch.no_grad():
            H.enc.weight.normal_(std=0.5); H.worlds_ab.copy_(torch.tensor(ab))
        H.circuit(z)
        pw = H.qubit_report()["P_world0_after_interference"] if H._snap else None
        H._snap = H._snapW
        pw = H.qubit_report()["P_world0_after_interference"]
        good = abs(pw - 1.0) < 1e-4 if want else pw < 1.0 - 1e-3
        ok &= good
        print(f"{'OK ' if good else 'BAD'} qworlds alpha, beta = {ab}: P(world 0) = {pw}")
    # 案21: scrambling inside the horizon makes qubit 0 alone look random, while qubits 0-3
    # together keep exactly what they had (a unitary inside them cannot change their entropy)
    H = QubitByteHead(torch.nn.Linear(d, 256, bias=False), d, modes=("qhorizon",))
    with torch.no_grad():
        H.enc.weight.normal_(std=0.5); H.hor_s.fill_(1.0)
    H._snap = H.circuit(z)
    r = H.qubit_report()
    a1, a4 = r["horizon_q0_alone_before_after"], r["horizon_q0to3_together_before_after"]
    good = a1[1] > a1[0] and abs(a4[1] - a4[0]) < 1e-3
    ok &= good
    print(f"{'OK ' if good else 'BAD'} qhorizon: qubit 0 alone {a1}, qubits 0-3 together {a4}")
    return ok


if __name__ == "__main__":
    a = check_modes()
    b = check_link()
    c = check_ab()
    e = check_eraser()
    f = check_fault()
    g = check_blur()
    h = check_candidates()
    print("ALL OK" if a and b and c and e and f and g and h else "FAILED")
