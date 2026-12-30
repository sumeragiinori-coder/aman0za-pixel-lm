"""Multi-precision simulation of the qbyte circuit: FP16 / BF16 / FP32 / FP64 / FP128 / FP256.

GPUs (and CPUs) have no FP128 or FP256 hardware. Here they are built from several float64
numbers whose sum is the value ("multi-double" expansions, Dekker / Shewchuk / Rump):

  format   made of                     significand        exponent range
  fp16     IEEE half (torch.float16)   11 bits            1e-5 .. 6.5e4
  bf16     bfloat16                    8 bits             like fp32
  fp32     IEEE single                 24 bits
  fp64     IEEE double                 53 bits
  fp128    3 float64 (multi-double)    >= 159 bits (IEEE binary128 has 113)    like fp64
  fp256    5 float64 (multi-double)    >= 265 bits (IEEE binary256 has 237)    like fp64

Every operation of fp128 / fp256 is made of error-free transformations (TwoSum, TwoProd
with Dekker splitting), so they run on any torch device (CPU, or a GPU in float64) and are
vectorised over the whole state vector. They are slow (hundreds of float64 operations per
multiplication) and meant for checking, not for training: how far does the low-precision
circuit drift from the exact one, for a given depth?

The circuit is the one of QubitByteHead (blend_ffn.py): 8 qubits, per layer an Rz(b)Ry(a)
rotation on every qubit (angles per pixel) and a ring of ZZ-type phases (cphase).
Gate entries (cos / sin) are computed with Python's decimal module at 100 digits and then
rounded to each format, so every format gets its best possible gates.

  python experiments/hiprec.py                     # table: error of each format vs fp256
  python experiments/hiprec.py --layers 3,30,300 --pixels 32
  python experiments/hiprec.py --device cuda        # everything on the GPU (float64 there)

Future hardware: native_dtype() picks up a hardware FP128 / FP256 torch dtype by itself when
one exists (FUTURE_DTYPES); until then fp128 / fp256 are emulated. See docs/precision.md.
"""
from __future__ import annotations

import argparse
import math
import time
from decimal import Decimal, getcontext

import torch

getcontext().prec = 100
F64 = torch.float64
NCOMP = {"fp128": 3, "fp256": 5}
NATIVE = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}
FORMATS = ["fp16", "bf16", "fp32", "fp64", "fp128", "fp256"]
# Hardware FP128 / FP256: no GPU (and no torch dtype) has them yet (2026-12). This file is
# written so that when a torch build adds such a dtype (any of the names below) and the
# device can compute with it, that dtype is used directly by run_native() and the
# multi-double emulation is only the fallback. Tuning for that hardware is left for then.
FUTURE_DTYPES = {"fp128": ("float128", "quad", "binary128"), "fp256": ("float256", "octuple", "binary256")}


def native_dtype(fmt, device="cpu"):
    """torch dtype that computes `fmt` in hardware on `device`, or None (-> multi-double)."""
    if fmt in NATIVE:
        return NATIVE[fmt]
    for name in FUTURE_DTYPES.get(fmt, ()):
        dt = getattr(torch, name, None)
        if isinstance(dt, torch.dtype):
            try:
                x = torch.full((4,), 3, dtype=dt, device=device)
                (x * x + x - x / 3).sum().item()
                return dt
            except Exception:
                pass
    return None
_SPLIT = 134217729.0            # 2**27 + 1 (Dekker)


# --------------------------------------------------------------------------------------
# error-free transformations (exact: a + b == s + e, a * b == p + e)
def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _split(a):
    t = _SPLIT * a
    hi = t - (t - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


class MD:
    """multi-double number: value = sum of comps (n, ...) float64, largest first."""

    def __init__(self, comps):
        self.c = comps

    n = property(lambda self: self.c.shape[0])
    shape = property(lambda self: self.c.shape[1:])

    @staticmethod
    def from_float(x, n):
        x = torch.as_tensor(x, dtype=F64)
        return MD(torch.cat([x[None], torch.zeros((n - 1, *x.shape), dtype=F64, device=x.device)]))

    @staticmethod
    def from_decimal(values, n, device="cpu"):
        """values: nested list of Decimal (any shape) -> MD, each component the float64
        rounding of what is left (exact remainders: Decimal(float) is exact)."""
        flat, shape = [], []

        def walk(v, depth):
            if isinstance(v, (list, tuple)):
                if len(shape) <= depth:
                    shape.append(len(v))
                for u in v:
                    walk(u, depth + 1)
            else:
                flat.append(v)
        walk(values, 0)
        out = []
        for v in flat:
            r, cs = Decimal(v), []
            for _ in range(n):
                f = float(r)
                cs.append(f)
                r -= Decimal(f)
            out.append(cs)
        t = torch.tensor(out, dtype=F64, device=device).T.reshape(n, *shape)
        return MD(t)

    def to_decimal(self, idx):
        return sum((Decimal(float(self.c[(k, *idx)])) for k in range(self.n)), Decimal(0))

    def to_float(self):
        return self.c.sum(0)            # rounding of the exact sum to float64 (close enough)

    @staticmethod
    def _renorm(terms, n, passes=None):
        """terms: (m, ...) float64 with an exact sum -> MD of n components.
        Repeated VecSum (error-free) pushes the sum into the last entry; it is taken as the
        next component and the rest is summed again (Rump-Ogita-Oishi accurate summation)."""
        passes = passes or n + 2
        t = terms
        comps = []
        for _ in range(n):
            if t.shape[0] == 1:
                comps.append(t[0])
                t = torch.zeros_like(t)
                continue
            for _ in range(passes):
                rows = list(t.unbind(0))
                for i in range(1, len(rows)):
                    rows[i], rows[i - 1] = two_sum(rows[i], rows[i - 1])
                t = torch.stack(rows)
            comps.append(t[-1])
            t = t[:-1]
        return MD(torch.stack(comps))

    def __add__(self, o):
        return MD._renorm(torch.cat([self.c, o.c]), self.n)

    def __neg__(self):
        return MD(-self.c)

    def __sub__(self, o):
        return self + (-o)

    def __mul__(self, o):
        n = self.n
        terms = []
        for i in range(n):
            for j in range(n - i):          # products below 2^-53n of the result are dropped
                p, e = two_prod(self.c[i], o.c[j])
                terms += [p, e]
        return MD._renorm(torch.stack(terms), n)

    def reshape(self, *s):
        return MD(self.c.reshape(self.n, *s))

    def __getitem__(self, idx):
        idx = idx if isinstance(idx, tuple) else (idx,)
        return MD(self.c[(slice(None), *idx)])

    @staticmethod
    def stack(xs, dim):
        return MD(torch.stack([x.c for x in xs], dim + 1 if dim >= 0 else dim))


# --------------------------------------------------------------------------------------
# high-precision cos / sin (decimal, 100 digits)
def dcos(x: Decimal) -> Decimal:
    getcontext().prec += 4
    i, lasts, s, fact, num, sign = 0, 0, Decimal(1), 1, Decimal(1), 1
    while s != lasts:
        lasts = s
        i += 2
        fact *= i * (i - 1)
        num *= x * x
        sign *= -1
        s += num / fact * sign
    getcontext().prec -= 4
    return +s


def dsin(x: Decimal) -> Decimal:
    getcontext().prec += 4
    i, lasts, s, fact, num, sign = 1, 0, x, 1, x, 1
    while s != lasts:
        lasts = s
        i += 2
        fact *= i * (i - 1)
        num *= x * x
        sign *= -1
        s += num / fact * sign
    getcontext().prec -= 4
    return +s


# --------------------------------------------------------------------------------------
# the circuit
def gates(ang, cph, nq):
    """ang: (N, L, nq, 2) float64 angles (a, b); cph: (L, nq) ring phases.
    returns exact (decimal) gate entries: rot[(N, L, nq)] = 2x2 complex as (re, im) pairs,
    and diag[(L, 2**nq)] = (cos, sin) of the ring phase of every basis state."""
    N, L = ang.shape[:2]
    rot = []
    for p in range(N):
        rl = []
        for l in range(L):
            rq = []
            for q in range(nq):
                a, b = Decimal(float(ang[p, l, q, 0])) / 2, Decimal(float(ang[p, l, q, 1])) / 2
                c, s, cb, sb = dcos(a), dsin(a), dcos(b), dsin(b)
                # Rz(b) Ry(a) = [[c e^{-ib/2}, -s e^{-ib/2}], [s e^{ib/2}, c e^{ib/2}]]
                rq.append([[(c * cb, -c * sb), (-s * cb, s * sb)],
                           [(s * cb, s * sb), (c * cb, c * sb)]])
            rl.append(rq)
        rot.append(rl)
    diag = []
    for l in range(L):
        row = []
        for x in range(2 ** nq):
            bits = [(x >> (nq - 1 - k)) & 1 for k in range(nq)]
            ph = sum((Decimal(float(cph[l, k])) for k in range(nq) if bits[k] and bits[(k + 1) % nq]), Decimal(0))
            row.append((dcos(ph), dsin(ph)))
        diag.append(row)
    return rot, diag


def run_native(rot, diag, nq, dt, device="cpu"):
    """state vector in a native dtype (real and imaginary parts kept apart, so fp16 / bf16
    really compute in that precision). Gates come from the 5-double values, summed in `dt`
    (largest last), so a future FP128 / FP256 dtype also gets gates at its full precision."""
    N, L = len(rot), len(rot[0])

    def todt(m):
        x = torch.zeros(m.shape, dtype=dt, device=device)
        for k in reversed(range(m.n)):
            x = x + m.c[k].to(device).to(dt)
        return x
    g = todt(MD.from_decimal(rot, NCOMP["fp256"]))                         # (N, L, nq, 2, 2, 2)
    dg = todt(MD.from_decimal(diag, NCOMP["fp256"]))                       # (L, 2**nq, 2)
    re = torch.zeros(N, 2 ** nq, dtype=dt, device=device)
    im = torch.zeros(N, 2 ** nq, dtype=dt, device=device)
    re[:, 0] = 1
    for l in range(L):
        for q in range(nq):
            sr = re.view(N, 2 ** q, 2, -1)
            si = im.view(N, 2 ** q, 2, -1)
            G = g[:, l, q]
            nr, ni = [], []
            for i in range(2):
                ar = br = None
                for j in range(2):
                    gr, gi = G[:, i, j, 0][:, None, None], G[:, i, j, 1][:, None, None]
                    tr = gr * sr[:, :, j] - gi * si[:, :, j]
                    ti = gr * si[:, :, j] + gi * sr[:, :, j]
                    ar = tr if ar is None else ar + tr
                    br = ti if br is None else br + ti
                nr.append(ar)
                ni.append(br)
            re = torch.stack(nr, 2).reshape(N, -1)
            im = torch.stack(ni, 2).reshape(N, -1)
        c, s = dg[l, :, 0], dg[l, :, 1]
        re, im = re * c - im * s, re * s + im * c
    wide = dt if torch.finfo(dt).bits > 64 else F64     # read out in float64, or wider
    return re.to(wide) ** 2 + im.to(wide) ** 2


def run_md(rot, diag, nq, n, device="cpu"):
    N, L = len(rot), len(rot[0])
    G = MD.from_decimal(rot, n, device)                    # (N, L, nq, 2, 2, 2)
    D = MD.from_decimal(diag, n, device)                   # (L, 2**nq, 2)
    re = MD(torch.zeros(n, N, 2 ** nq, dtype=F64, device=device))
    im = MD(torch.zeros(n, N, 2 ** nq, dtype=F64, device=device))
    re.c[0, :, 0] = 1
    for l in range(L):
        for q in range(nq):
            sr = re.reshape(N, 2 ** q, 2, -1)
            si = im.reshape(N, 2 ** q, 2, -1)
            nr, ni = [], []
            for i in range(2):
                ar = br = None
                for j in range(2):
                    gr = MD(G.c[:, :, l, q, i, j, 0][..., None, None])
                    gi = MD(G.c[:, :, l, q, i, j, 1][..., None, None])
                    xr, xi = sr[:, :, j], si[:, :, j]
                    tr = gr * xr - gi * xi
                    ti = gr * xi + gi * xr
                    ar = tr if ar is None else ar + tr
                    br = ti if br is None else br + ti
                nr.append(ar)
                ni.append(br)
            re = MD.stack(nr, 2).reshape(N, -1)
            im = MD.stack(ni, 2).reshape(N, -1)
        c, s = MD(D.c[:, l, :, 0]), MD(D.c[:, l, :, 1])
        re, im = re * c - im * s, re * s + im * c
    return re * re + im * im                               # probabilities as MD


def compare(N=16, L=3, nq=8, seed=0, formats=FORMATS, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    ang = (torch.rand(N, L, nq, 2, generator=g, dtype=F64) * 2 - 1) * math.pi
    cph = torch.full((L, nq), math.pi / 2, dtype=F64) + 0.1 * torch.randn(L, nq, generator=g, dtype=F64)
    rot, diag = gates(ang, cph, nq)
    t0 = time.time()
    ref = run_md(rot, diag, nq, NCOMP["fp256"], device)
    t_ref = time.time() - t0
    rows = []
    for f in formats:
        t = time.time()
        dt = native_dtype(f, device)
        if dt is not None:                                  # hardware format (fp128/fp256 some day)
            p = run_native(rot, diag, nq, dt, device)
            r = torch.zeros(ref.shape, dtype=p.dtype, device=p.device)
            for k in reversed(range(ref.n)):
                r = r + ref.c[k].to(p.device).to(p.dtype)
            err = float((p - r).abs().max().item())
            norm = float((p.sum(-1) - 1).abs().max().item())
        else:
            pm = ref if f == "fp256" else run_md(rot, diag, nq, NCOMP[f], device)
            d = pm - ref
            err = d.to_float().abs().max().item()
            terms = pm.c.permute(0, 2, 1).reshape(-1, N)    # every component of every state
            tot = MD._renorm(torch.cat([terms, -torch.ones(1, N, dtype=F64, device=terms.device)]), pm.n, passes=3)
            norm = tot.to_float().abs().max().item()        # exact sum of p, minus 1
        rows.append((f, err, norm, time.time() - t + (t_ref if f == "fp256" else 0)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pixels", type=int, default=16)
    ap.add_argument("--layers", default="3,30")
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="cpu or cuda (all formats run on it)")
    a = ap.parse_args()
    for f in ("fp128", "fp256"):
        dt = native_dtype(f, a.device)
        print(f"{f}: " + (f"hardware dtype {dt}" if dt else f"multi-double emulation ({NCOMP[f]} x float64)"))
    for L in [int(x) for x in a.layers.split(",")]:
        print(f"\n{a.qubits} qubits, {L} layers, {a.pixels} pixels  (error of the byte probabilities vs fp256)")
        print(f"  {'format':7s} {'max |p - p_fp256|':>18s} {'|sum p - 1|':>12s} {'time':>8s}")
        for f, err, norm, dt in compare(a.pixels, L, a.qubits, device=a.device):
            print(f"  {f:7s} {err:18.2e} {norm:12.2e} {dt:7.1f}s" + ("   (reference)" if f == "fp256" else ""))


if __name__ == "__main__":
    main()
