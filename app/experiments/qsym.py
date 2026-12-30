"""Symmetry sectors of a cyclic symmetry, for any symmetry that only re-orders the basis states
(prepared 2026-12-23 night; not used by the night queue).

A symmetry G with G^m = I that maps basis state i to basis state perm[i] has eigenvalues
w^k (w = e^{2 pi i/m}, k = 0..m-1); Pi_k = (1/m) sum_j w^{-jk} G^j projects onto sector k.
A layer V that commutes with G keeps every sector, so it can be applied to some sectors only:
psi -> Pi_S V psi + (1 - Pi_S) psi (unitary, still commutes with G). Different sectors can
then get circuits of different depth. Cases prepared here:

  idea 97  left-right reflection of two neighbouring pixels (Z2: swap the two pixel
           registers). Sector 0 (symmetric, every pair of equal pixels |x,x>) ~ smoothness,
           sector 1 (antisymmetric, needs two different pixels) ~ edges. Classical
           counterpart: the Haar wavelet a + b (low pass) and a - b (high pass).
  idea 98  shift along a row of m pixels (Z_m: the registers turned by one). The sectors are
           the m spatial frequencies (the quantum Fourier picture of a row).
  idea 99  photographic negative (Z2: every qubit flipped, x -> 255 - x). A layer that
           commutes with it uses only RX rotations and ZZ phases (RY / RZ / CZ do not).
  (idea 94/95, the colour cycle Z3, is the register shift with m = 3.)
  idea 101 a 2x2 block of pixels under D4 (rotations and reflections of the square; not
           commutative: sectors by characters, one of them 2-dimensional), check_d4().

Symmetric layers for register permutations tie the parameters over the registers (one RY/RZ
pair per bit position, one phase per edge class), as in qrgb24.py tri_sym.
  python experiments/qsym.py --check"""
from __future__ import annotations

import argparse
import math

import torch


# ----------------------------------------------------------------------------- generic
def shift_perm(n_reg, b):
    """register shift: the content of register r moves to register r+1 (mod n_reg)."""
    D = 2 ** b
    idx = torch.arange(D ** n_reg)
    digits = [(idx // D ** (n_reg - 1 - r)) % D for r in range(n_reg)]       # register r value
    new = torch.zeros_like(idx)
    for r in range(n_reg):
        new = new + digits[r] * D ** (n_reg - 1 - (r + 1) % n_reg)
    return new


def flip_perm(nq):
    """every qubit flipped: i -> 2^nq - 1 - i."""
    return (2 ** nq - 1) - torch.arange(2 ** nq)


def apply_perm(psi, perm, times=1):
    for _ in range(times):
        out = torch.empty_like(psi)
        out[perm] = psi
        psi = out
    return psi


def project(psi, perm, m, ks):
    """sum over k in ks of Pi_k psi, Pi_k = (1/m) sum_j w^{-jk} G^j."""
    w = complex(math.cos(2 * math.pi / m), math.sin(2 * math.pi / m))
    shifted = [psi]
    for _ in range(m - 1):
        shifted.append(apply_perm(shifted[-1], perm))
    out = torch.zeros_like(psi)
    for k in ks:
        for j in range(m):
            out = out + (w ** (-j * k)) * shifted[j] / m
    return out


def sector_layer(layer, psi, perm, m, ks):
    """layer (commuting with G) on the sectors ks only."""
    inside = project(psi, perm, m, ks)
    return layer(inside) + (psi - inside)


# ----------------------------------------------------------------------------- gates
class Gates:
    def __init__(self, nq):
        self.nq = nq
        idx = torch.arange(2 ** nq)
        self.bit = lambda q: ((idx >> (nq - 1 - q)) & 1)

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

    @staticmethod
    def rx(a):
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        return torch.stack([torch.stack([c + 0j, -1j * s]), torch.stack([-1j * s, c + 0j])]).to(torch.complex64)

    def cphase(self, edges, ph):
        tot = torch.zeros(2 ** self.nq)
        for (a, c), p in zip(edges, ph):
            tot = tot + (self.bit(a) & self.bit(c)) * p
        return torch.polar(torch.ones_like(tot), tot)

    def zz(self, edges, ph):
        """exp(i ph Z_a Z_c): commutes with flipping every qubit."""
        tot = torch.zeros(2 ** self.nq)
        for (a, c), p in zip(edges, ph):
            tot = tot + (1 - 2 * self.bit(a)) * (1 - 2 * self.bit(c)) * p
        return torch.polar(torch.ones_like(tot), tot)


def register_edges(n_reg, b):
    """ring inside every register (class k) and bit k of register r to bit k of r+1 (class b+k)."""
    edges, cls = [], []
    for r in range(n_reg):
        for k in range(b):
            if b > 1:
                edges.append((r * b + k, r * b + (k + 1) % b))
                cls.append(k)
    if n_reg > 1:
        for r in range(n_reg if n_reg > 2 else 1):       # 2 registers: one edge per bit, not two
            for k in range(b):
                edges.append((r * b + k, ((r + 1) % n_reg) * b + k))
                cls.append(b + k)
    return edges, cls


def register_layer(g, n_reg, b, a, ph_cls, edges, cls):
    """symmetric under the register shift: a (b, 2) tied over registers, one phase per class."""
    def f(psi):
        for q in range(n_reg * b):
            psi = g.u(psi, q, g.ry(a[q % b, 0]))
            psi = g.u(psi, q, g.rz(a[q % b, 1]))
        return psi * g.cphase(edges, ph_cls[torch.tensor(cls)])
    return f


def flip_layer(g, ax, ph_ring):
    """symmetric under flipping every qubit: RX on every qubit, ZZ phases on the ring."""
    nq = g.nq
    edges = [(q, (q + 1) % nq) for q in range(nq)]

    def f(psi):
        for q in range(nq):
            psi = g.u(psi, q, g.rx(ax[q]))
        return psi * g.zz(edges, ph_ring)
    return f


def dense(f, D):
    cols = []
    for j in range(D):
        e = torch.zeros(D, dtype=torch.complex64)
        e[j] = 1
        cols.append(f(e))
    return torch.stack(cols, 1)


def perm_matrix(perm):
    D = perm.numel()
    P = torch.zeros(D, D, dtype=torch.complex64)
    P[perm, torch.arange(D)] = 1
    return P


# ----------------------------------------------------------------------------- checks
def check_case(name, nq, perm, m, layers, invariant_states, sectors):
    """projectors, invariant states in sector 0, sector-only layers, the whole circuit."""
    ok = True
    D = 2 ** nq
    torch.manual_seed(11)
    v = torch.randn(D, dtype=torch.complex64)
    parts = [project(v, perm, m, [k]) for k in range(m)]
    e1 = (sum(parts) - v).abs().max().item()
    e2 = max((project(p_, perm, m, [k]) - p_).abs().max().item() for k, p_ in enumerate(parts))
    Gm = apply_perm(v, perm, m)
    good = e1 < 1e-5 and e2 < 1e-5 and (Gm - v).abs().max().item() < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} {name}: G^{m} = I, sum of the {m} projectors = I ({e1:.1e}), Pi_k^2 = Pi_k ({e2:.1e})")
    inv = max((project(s_, perm, m, [0]) - s_).abs().max().item() for s_ in invariant_states)
    good = inv < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} {name}: the invariant states lie in sector 0 ({inv:.1e})")
    for ks in sectors:
        out = sector_layer(layers[0], v, perm, m, ks)
        rest = [k for k in range(m) if k not in ks]
        keep = (project(out, perm, m, rest) - project(v, perm, m, rest)).abs().max().item()
        moved = (project(out, perm, m, ks) - project(v, perm, m, ks)).abs().max().item()
        norm = abs(out.abs().pow(2).sum().item() / v.abs().pow(2).sum().item() - 1)
        good = keep < 1e-5 and norm < 1e-5 and moved > 1e-3
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {name}: layer on sectors {ks} only: the others unchanged ({keep:.1e}), "
              f"norm kept ({norm:.1e}), its own sectors changed ({moved:.1e})")

    def run(psi):
        psi = layers[0](psi)
        for ks, lay in zip(sectors, layers[1:]):
            psi = sector_layer(lay, psi, perm, m, ks)
        return psi
    U = dense(run, D)
    P = perm_matrix(perm)
    uni = (U.conj().T @ U - torch.eye(D)).abs().max().item()
    comm = (P @ U - U @ P).abs().max().item()
    good = uni < 1e-5 and comm < 1e-5
    ok &= good
    print(f"{'OK ' if good else 'BAD'} {name}: whole circuit unitary ({uni:.1e}), commutes with G ({comm:.1e})")
    return ok


def check():
    ok = True
    # idea 97: two neighbouring pixels, 3 bits each, swapped by the reflection
    b, n_reg = 3, 2
    nq, D = n_reg * b, 2 ** b
    g = Gates(nq)
    perm = shift_perm(n_reg, b)
    edges, cls = register_edges(n_reg, b)
    mk = lambda: register_layer(g, n_reg, b, torch.randn(b, 2), torch.randn(max(cls) + 1), edges, cls)
    equal = []
    for x in range(D):
        s_ = torch.zeros(2 ** nq, dtype=torch.complex64)
        s_[x * D + x] = 1
        equal.append(s_)
    ok &= check_case("reflection Z2 (2 pixels)", nq, perm, 2, [mk(), mk(), mk()], equal, [[0], [1]])
    # the antisymmetric sector needs two different pixels; its weight is the quantum "edge"
    ab = torch.zeros(2 ** nq, dtype=torch.complex64)
    ab[1 * D + 6] = 1                                       # |a, b> with a != b
    w_edge = project(ab, perm, 2, [1]).abs().pow(2).sum().item()
    good = abs(w_edge - 0.5) < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} reflection: |a,b> with a != b is half smooth, half edge (edge weight {w_edge:.3f})")
    a_, b_ = torch.rand(1000, dtype=torch.float64), torch.rand(1000, dtype=torch.float64)
    lo, hi = (a_ + b_) / math.sqrt(2), (a_ - b_) / math.sqrt(2)
    good = (lo * math.sqrt(2) - (a_ + b_)).abs().max() < 1e-12 and (lo ** 2 + hi ** 2 - a_ ** 2 - b_ ** 2).abs().max() < 1e-12
    ok &= good
    print(f"{'OK ' if good else 'BAD'} classical counterpart: the Haar pair (a+b)/sqrt2, (a-b)/sqrt2 keeps a^2 + b^2; "
          f"the swap leaves a+b and flips the sign of a-b")
    # idea 98: a row of 4 pixels, 2 bits each, shifted by one
    b, n_reg = 2, 4
    nq, D = n_reg * b, 2 ** b
    g = Gates(nq)
    perm = shift_perm(n_reg, b)
    edges, cls = register_edges(n_reg, b)
    mk = lambda: register_layer(g, n_reg, b, torch.randn(b, 2), torch.randn(max(cls) + 1), edges, cls)
    flat = []
    for x in range(D):
        s_ = torch.zeros(2 ** nq, dtype=torch.complex64)
        s_[sum(x * D ** r for r in range(n_reg))] = 1
        flat.append(s_)
    ok &= check_case("shift Z4 (row of 4 pixels)", nq, perm, 4, [mk(), mk(), mk(), mk()], flat, [[0], [1, 3], [2]])
    # idea 99: the photographic negative on 6 qubits
    nq = 6
    g = Gates(nq)
    perm = flip_perm(nq)
    mk = lambda: flip_layer(g, torch.randn(nq), torch.randn(nq))
    pairs = []
    for x in (0, 5, 22):
        s_ = torch.zeros(2 ** nq, dtype=torch.complex64)
        s_[x] = s_[2 ** nq - 1 - x] = 1 / math.sqrt(2)
        pairs.append(s_)
    ok &= check_case("negative Z2 (6 qubits)", nq, perm, 2, [mk(), mk(), mk()], pairs, [[0], [1]])
    # RY does not commute with the negative (why the negative layer uses RX and ZZ only)
    ryl = lambda psi: g.u(psi, 0, g.ry(torch.tensor(0.7)))
    P = perm_matrix(perm)
    U = dense(ryl, 2 ** nq)
    c_ry = (P @ U - U @ P).abs().max().item()
    good = c_ry > 1e-2
    ok &= good
    print(f"{'OK ' if good else 'BAD'} negative: an RY does not commute with it ({c_ry:.1e}), so the symmetric layer uses RX and ZZ")
    # the colour cycle of qrgb24 is the register shift with 3 registers
    from experiments.qrgb24 import colour_cycle
    same = torch.equal(colour_cycle(2), shift_perm(3, 2))
    ok &= same
    print(f"{'OK ' if same else 'BAD'} the colour cycle of qrgb24 (idea 94) = the register shift with 3 registers")
    ok &= check_d4()
    print("ALL OK" if ok else "FAILED")
    return ok


# ----------------------------------------------------------------------------- idea 101: 2x2 block, D4
# Four pixel registers on a 2x2 block (positions 0 TL, 1 TR, 2 BL, 3 BR). D4 = the 8 rotations
# and reflections of the square; it is NOT commutative, so the sectors come from characters:
# P_chi = (dim chi / 8) sum_g chi(g) G_g. D4 has four 1-dimensional irreps (A1, A2, B1, B2)
# and one 2-dimensional irrep E (a pair of directions, e.g. horizontal and vertical).
# Classical counterpart: the 2x2 Haar transform (LL in A1, the horizontal and vertical
# details together in E, the diagonal detail in a B).
R90 = {0: 1, 1: 3, 3: 2, 2: 0}             # clockwise: what was at TL is now at TR, ...
FLIP_LR = {0: 1, 1: 0, 2: 3, 3: 2}


def _compose(f, g):
    """first g, then f."""
    return {k: f[g[k]] for k in g}


def d4_elements():
    rots = [{0: 0, 1: 1, 2: 2, 3: 3}]
    for _ in range(3):
        rots.append(_compose(R90, rots[-1]))
    return rots + [_compose(r, FLIP_LR) for r in rots]


def d4_class(m):
    """conjugacy class of a position map: e, r2, r (90/270), axis (left-right / up-down
    reflections), diag (reflections in a diagonal)."""
    fixed = [k for k in m if m[k] == k]
    if len(fixed) == 4:
        return "e"
    if len(fixed) == 2:
        return "diag"
    order2 = all(m[m[k]] == k for k in m)
    if not order2:
        return "r"
    return "r2" if m[0] == 3 else "axis"


CHARS = {   # character table of D4 on the classes
    "A1": {"e": 1, "r2": 1, "r": 1, "axis": 1, "diag": 1},
    "A2": {"e": 1, "r2": 1, "r": 1, "axis": -1, "diag": -1},
    "B1": {"e": 1, "r2": 1, "r": -1, "axis": 1, "diag": -1},
    "B2": {"e": 1, "r2": 1, "r": -1, "axis": -1, "diag": 1},
    "E": {"e": 2, "r2": -2, "r": 0, "axis": 0, "diag": 0},
}


def reg_perm(posmap, n_reg, b):
    """basis permutation: the content of register r moves to register posmap[r]."""
    D = 2 ** b
    idx = torch.arange(D ** n_reg)
    new = torch.zeros_like(idx)
    for r in range(n_reg):
        val = (idx // D ** (n_reg - 1 - r)) % D
        new = new + val * D ** (n_reg - 1 - posmap[r])
    return new


def d4_project(psi, perms, classes, irreps):
    """sum over the irreps of P_chi psi."""
    out = torch.zeros_like(psi)
    for chi in irreps:
        dim = CHARS[chi]["e"]
        for perm, c in zip(perms, classes):
            x = CHARS[chi][c]
            if x:
                moved = torch.empty_like(psi)
                moved[perm] = psi
                out = out + (dim * x / 8) * moved
    return out


def square_edges(b):
    """ring inside every register (class k), and bit k across the 4 sides of the square
    (TL-TR, TR-BR, BR-BL, BL-TL; class b+k): the set is the same under every element of D4."""
    edges, cls = [], []
    for r in range(4):
        for k in range(b):
            edges.append((r * b + k, r * b + (k + 1) % b))
            cls.append(k)
    for x, y in ((0, 1), (1, 3), (3, 2), (2, 0)):
        for k in range(b):
            edges.append((x * b + k, y * b + k))
            cls.append(b + k)
    return edges, cls


def check_d4():
    ok = True
    b = 2
    nq, D = 4 * b, 2 ** (4 * b)
    els = d4_elements()
    perms = [reg_perm(m, 4, b) for m in els]
    classes = [d4_class(m) for m in els]
    cnt = {c: classes.count(c) for c in ("e", "r2", "r", "axis", "diag")}
    good = len({tuple(m.items()) for m in els}) == 8 and cnt == {"e": 1, "r2": 1, "r": 2, "axis": 2, "diag": 2}
    ok &= good
    print(f"{'OK ' if good else 'BAD'} D4: 8 distinct elements, classes {cnt}; not commutative: "
          f"r then flip != flip then r: {_compose(R90, FLIP_LR) != _compose(FLIP_LR, R90)}")
    # projectors
    torch.manual_seed(12)
    v = torch.randn(D, dtype=torch.complex64)
    parts = {chi: d4_project(v, perms, classes, [chi]) for chi in CHARS}
    e1 = (sum(parts.values()) - v).abs().max().item()
    e2 = max((d4_project(p_, perms, classes, [chi]) - p_).abs().max().item() for chi, p_ in parts.items())
    e3 = max(d4_project(parts[a_], perms, classes, [c_]).abs().max().item() for a_ in CHARS for c_ in CHARS if a_ != c_)
    good = e1 < 1e-5 and e2 < 1e-5 and e3 < 1e-5
    ok &= good
    print(f"{'OK ' if good else 'BAD'} D4 sectors: sum = I ({e1:.1e}), P^2 = P ({e2:.1e}), P_a P_b = 0 ({e3:.1e})")
    dims = {}
    for chi in CHARS:
        tr = 0.0
        for j in range(D):
            e = torch.zeros(D, dtype=torch.complex64)
            e[j] = 1
            tr += d4_project(e, perms, classes, [chi])[j].real.item()
        dims[chi] = round(tr)
    print(f"    sector sizes on {nq} qubits (sum {sum(dims.values())} = {D}): {dims}")
    flat = torch.zeros(D, dtype=torch.complex64)
    flat[sum(3 * 2 ** (b * r) for r in range(4))] = 1                        # |x,x,x,x>
    good = (d4_project(flat, perms, classes, ["A1"]) - flat).abs().max().item() < 1e-6
    ok &= good
    print(f"{'OK ' if good else 'BAD'} a flat block |x,x,x,x> lies in A1")
    # a D4-symmetric layer, and layers on some sectors only
    g = Gates(nq)
    edges, cls = square_edges(b)
    mk = lambda: register_layer(g, 4, b, torch.randn(b, 2), torch.randn(max(cls) + 1), edges, cls)
    lay = [mk() for _ in range(4)]
    plan = [["A1"], ["E"], ["B1", "B2", "A2"]]
    for ks, f in zip(plan, lay[1:]):
        inside = d4_project(v, perms, classes, ks)
        out = f(inside) + (v - inside)
        rest = [c for c in CHARS if c not in ks]
        keep = (d4_project(out, perms, classes, rest) - d4_project(v, perms, classes, rest)).abs().max().item()
        norm = abs(out.abs().pow(2).sum().item() / v.abs().pow(2).sum().item() - 1)
        good = keep < 1e-5 and norm < 1e-5
        ok &= good
        print(f"{'OK ' if good else 'BAD'} layer on {'+'.join(ks):8s} only: other sectors unchanged {keep:.1e}, norm kept {norm:.1e}")

    def run(psi):
        psi = lay[0](psi)
        for ks, f in zip(plan, lay[1:]):
            inside = d4_project(psi, perms, classes, ks)
            psi = f(inside) + (psi - inside)
        return psi
    U = dense(run, D)
    uni = (U.conj().T @ U - torch.eye(D)).abs().max().item()
    comm = max((perm_matrix(p_) @ U - U @ perm_matrix(p_)).abs().max().item() for p_ in perms)
    good = uni < 1e-5 and comm < 1e-5
    ok &= good
    print(f"{'OK ' if good else 'BAD'} whole circuit: unitary {uni:.1e}, commutes with all 8 elements {comm:.1e}")
    # classical counterpart: D4 acting on the 4 numbers of a 2x2 block
    P4 = [torch.zeros(4, 4) for _ in els]
    for P_, m in zip(P4, els):
        for r in range(4):
            P_[m[r], r] = 1
    proj = lambda chi: sum((CHARS[chi]["e"] * CHARS[chi][c] / 8) * P_ for P_, c in zip(P4, classes))
    haar = {"LL": torch.tensor([1., 1, 1, 1]) / 2, "horizontal": torch.tensor([1., -1, 1, -1]) / 2,
            "vertical": torch.tensor([1., 1, -1, -1]) / 2, "diagonal": torch.tensor([1., -1, -1, 1]) / 2}
    where = {}
    for name, vec in haar.items():
        where[name] = [chi for chi in CHARS if (proj(chi) @ vec - vec).abs().max() < 1e-6]
    good = where["LL"] == ["A1"] and where["horizontal"] == ["E"] and where["vertical"] == ["E"] and len(where["diagonal"]) == 1
    ok &= good
    print(f"{'OK ' if good else 'BAD'} classical 2x2 Haar: {where}")
    return ok


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
