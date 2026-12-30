"""Checks of hiprec.py against exact rational arithmetic (fractions.Fraction)."""
import random
import sys
from fractions import Fraction
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hiprec import MD, NCOMP, compare  # noqa: E402


def frac(m, i):
    return sum((Fraction(float(m.c[k, i])) for k in range(m.n)), Fraction(0))


def rand_md(n, size, rng):
    c = torch.zeros(n, size, dtype=torch.float64)
    for i in range(size):
        x = rng.uniform(-1, 1) * 2.0 ** rng.randint(-30, 30)
        for k in range(n):
            c[k, i] = x
            x *= 2.0 ** -53 * rng.uniform(-1, 1)
    return MD._renorm(c, n)


def test_arith():
    rng = random.Random(1)
    for name, n in NCOMP.items():
        bits = 53 * n - 2 * n - 4                         # promised relative accuracy (with margin)
        a, b = rand_md(n, 200, rng), rand_md(n, 200, rng)
        worst = {"add": 0.0, "mul": 0.0}
        for op, r in (("add", a + b), ("mul", a * b)):
            for i in range(200):
                x, y = frac(a, i), frac(b, i)
                exact = x + y if op == "add" else x * y
                got = frac(r, i)
                scale = abs(x) + abs(y) if op == "add" else abs(exact)
                if scale:
                    worst[op] = max(worst[op], float(abs(got - exact) / scale))
        for op, w in worst.items():
            assert w < 2.0 ** -bits, (name, op, w)
            print(f"{name} {op}: worst relative error 2^{(w and __import__('math').log2(w)) or -9999:.0f} (needs < 2^-{bits})")


def test_circuit():
    rows = {f: (e, nrm) for f, e, nrm, _ in compare(N=4, L=2)}
    assert rows["fp128"][0] < 1e-40 and rows["fp64"][0] < 1e-13 and rows["fp32"][0] < 1e-5, rows
    assert rows["fp16"][0] > rows["fp32"][0] > rows["fp64"][0] > rows["fp128"][0], rows
    print("circuit:", {k: f"{v[0]:.1e}" for k, v in rows.items()})


if __name__ == "__main__":
    test_arith()
    test_circuit()
    print("ok")
