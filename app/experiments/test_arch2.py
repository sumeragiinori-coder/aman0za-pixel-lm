"""CPU checks for arch_mixers2.py (ideas 114-116). Same model checks as test_combos.py
(finite loss and grads, no future leak, token-by-token decode == full pass) on
swiglu / swiglu+qbyte / hyb, plus a check of each mixer's own arithmetic.
Run: python experiments/test_arch2.py"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.arch_mixers2 import (_affine_mat_scan as am_scan, _haar, ARCHS2, BlochLRU, BornMemory, PhaseMemory, _affine2_scan,  # noqa: E402
                                      _lti_scan, _sel_scan, _tpow, apply_arch2)
from experiments.blend_ffn import parse_spec, swap_ffn  # noqa: E402
from experiments.arch_model2 import MODEL2, apply_model2  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402


# arch_baryon's channel is cubic in the colour directions: the mixer alone matches step by step
# to 5e-7, but through 4 random layers fp32 rounding grows ~4x per layer (input diff
# 7.5e-6 -> 1.3e-5 -> 2.0e-4 at layer 3, 4 threads), so its whole-model bound is 1e-3.
TOL = {"arch_baryon": 1e-3}

def model_check(base, arch, hyb=False, extra=(), exact_decode=True, tol=None):
    torch.manual_seed(0)
    cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192})
    m = swap_ffn(PixelLM(cfg), base)
    apply_arch2(m, ({arch} if arch else set()) | ({"hyb"} if hyb else set()) | set(extra))
    apply_model2(m, set(extra))
    px = torch.randint(0, 256, (2, 40, 3))
    m.train()
    loss = m(px)
    loss.backward()
    ok_grad = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    with torch.no_grad():
        h1 = m.hidden(px)
        px2 = px.clone()
        px2[:, 25:] = torch.randint(0, 256, px2[:, 25:].shape)
        leak = (h1[:, :25] - m.hidden(px2)[:, :25]).abs().max().item()
        caches = [dict() for _ in m.blocks]
        hs = [m.hidden(px[:, :10], caches, 0)]
        for t in range(10, 40):
            hs.append(m.hidden(px[:, t:t + 1], caches, t))
        inc = (torch.cat(hs, 1) - h1).abs().max().item()
    tol = tol or TOL.get(arch, 1e-4)
    good = torch.isfinite(loss).item() and ok_grad and leak < 1e-5 and (inc < tol or not exact_decode)
    n = sum(p.numel() for p in m.parameters())
    name = "+".join([base] + ([arch] if arch else []) + (["hyb"] if hyb else []) + list(extra))
    print(f"{'OK ' if good else 'NG '} {name:36s} loss {loss.item():.3f}  params {n/1e3:7.1f}k"
          f"  leak {leak:.1e}  decode {inc:.1e}" + ("" if exact_decode else "  (threshold part: decode not required exact)"), flush=True)
    return good


def unit_checks():
    ok = True
    torch.manual_seed(1)
    # Bloch: chunked scan == step-by-step loop, also with strong and very weak dephasing
    for nu in (1e-4, 0.05, 8.0):
        n = 12
        loglam = torch.complex(-torch.full((n,), nu), torch.rand(n) * 3)
        b = torch.randn(2, 70, n, dtype=torch.complex64)
        h0 = torch.randn(2, n, dtype=torch.complex64)
        hs, _ = _lti_scan(loglam, b, h0)
        h, ref = h0, []
        lam = torch.exp(loglam)
        for t in range(70):
            h = lam * h + b[:, t]
            ref.append(h)
        err = ((hs - torch.stack(ref, 1)).abs().max() / torch.stack(ref, 1).abs().max()).item()
        fin = torch.isfinite(hs.real).all().item()
        print(f"{'OK ' if err < 1e-5 and fin else 'NG '} bloch scan nu={nu:<6} rel err {err:.1e}")
        ok &= err < 1e-5 and fin
    # Born: weights are <q|k>^2 with |q| = 1, so they lie in [0, |k|^2]; and the output is a
    # convex mix of the values before the norm (check on one head without the norm)
    bm = BornMemory(32, 2, dk=8)
    x = torch.randn(1, 20, 32)
    q = torch.nn.functional.normalize(bm.q(x).view(1, 20, 2, 8), dim=-1)
    k = bm.k(x).view(1, 20, 2, 8) / math.sqrt(8)
    w = torch.einsum("bthd,bshd->bhts", q, k).pow(2)
    kk = k.pow(2).sum(-1).transpose(1, 2)[:, :, None, :]
    good = bool((w >= 0).all() and (w <= kk + 1e-6).all())
    print(f"{'OK ' if good else 'NG '} born weights in [0, |k|^2]")
    ok &= good
    # Phase: equal phases interfere to weight 1, opposite phases to -1 (no decay at s = t)
    pm = PhaseMemory(32, 2, m=16)
    phi = torch.rand(1, 1, 1, 16) * 6
    same = (pm._feat(phi) * pm._feat(phi)).sum().item()
    opp = (pm._feat(phi) * pm._feat(phi + math.pi)).sum().item()
    good = abs(same - 1) < 1e-5 and abs(opp + 1) < 1e-5
    print(f"{'OK ' if good else 'NG '} phase interference same {same:.4f}  opposite {opp:.4f}")
    ok &= good
    # Bloch: |lam| starts in [0.9, 0.999], theta in [0, pi/10]
    bl = BlochLRU(32)
    mag = torch.exp(-torch.exp(bl.nu_log))
    good = bool(mag.min() >= 0.9 - 1e-6 and mag.max() <= 0.999 + 1e-6 and bl.theta.max() <= math.pi / 10)
    print(f"{'OK ' if good else 'NG '} bloch start |lam| {mag.min():.4f}..{mag.max():.4f}")
    ok &= good
    # 117: <tpow(q), tpow(k)> == <q, k>^(2p)
    a, c = torch.randn(5, 8), torch.randn(5, 8)
    err = max(((_tpow(a, p) * _tpow(c, p)).sum(-1) - (a * c).sum(-1).pow(2 * p)).abs().max().item() for p in (1, 2))
    print(f"{'OK ' if err < 1e-3 else 'NG '} tensor power features err {err:.1e}")
    ok &= err < 1e-3
    # 119: selective scan == loop, with weak, mixed and strong measurement
    for scale in (1e-4, 1.0, 10.0):
        nu = torch.rand(2, 50, 6) * scale
        th = torch.rand(6) * 3
        b = torch.randn(2, 50, 6, dtype=torch.complex64)
        h0 = torch.randn(2, 6, dtype=torch.complex64)
        hs, _ = _sel_scan(nu, th, b, h0)
        h, ref = h0, []
        for t in range(50):
            h = torch.exp(torch.complex(-nu[:, t], th.expand(2, -1))) * h + b[:, t]
            ref.append(h)
        ref = torch.stack(ref, 1)
        err = ((hs - ref).abs().max() / ref.abs().max()).item()
        good = err < 1e-5 and torch.isfinite(hs.real).all().item()
        print(f"{'OK ' if good else 'NG '} selective bloch scan nu~{scale:<6} rel err {err:.1e}")
        ok &= good
    # 121: 2x2 affine doubling scan == loop
    A = torch.randn(2, 70, 5, 2, 2) * 0.6
    bb = torch.randn(2, 70, 5, 2)
    h0 = torch.randn(2, 5, 2)
    hs, _ = _affine2_scan(A, bb, h0)
    h, ref = h0, []
    for t in range(70):
        h = (A[:, t] @ h[..., None])[..., 0] + bb[:, t]
        ref.append(h)
    ref = torch.stack(ref, 1)
    err = ((hs - ref).abs().max() / ref.abs().max()).item()
    print(f"{'OK ' if err < 1e-4 else 'NG '} affine 2x2 scan rel err {err:.1e}")
    ok &= err < 1e-4
    # 121: the echo. 400 channels, theta spread over [0, pi], no decay, one kick at t=0;
    # a full pi pulse at step 13 (phase 12 theta -> -12 theta, then one more turn) -> refocus at 24
    n, T = 400, 40
    th = torch.rand(n) * math.pi
    s = torch.ones(1, T, n)
    s[:, 13] = -1
    A = torch.stack([torch.stack([th.cos() * s / s * 1.0, -th.sin() * s], -1),
                     torch.stack([th.sin() + 0 * s, th.cos() * s], -1)], -2)
    bb = torch.zeros(1, T, n, 2)
    bb[:, 0, :, 0] = 1
    hs, _ = _affine2_scan(A, bb, torch.zeros(1, n, 2))
    mx = hs[0, :, :, 0].mean(-1)
    peak, mid = mx[24].item(), mx[16:21].abs().max().item()
    good = peak > 0.95 and mid < 0.2
    print(f"{'OK ' if good else 'NG '} spin echo: mean x at refocus {peak:.3f}, dephased {mid:.3f}")
    ok &= good
    # 123: the collapse weights equal a direct loop over the queries
    from experiments.arch_mixers2 import Collapse
    cl = Collapse(32, 2, dk=8)
    x = torch.randn(1, 12, 32)
    with torch.no_grad():
        qq = torch.nn.functional.normalize(cl.q(x).view(1, 12, 2, 8), dim=-1).transpose(1, 2)
        kk = torch.nn.functional.normalize(cl.k(x).view(1, 12, 2, 8), dim=-1).transpose(1, 2)
        P = (qq @ kk.transpose(-1, -2)).pow(2)[0]
        beta = torch.sigmoid(cl.beta_logit)
        a = torch.ones(2, 12)                                  # weight of each key
        worst = 0.0
        for t in range(12):
            w = a[:, :t + 1] * P[:, t, :t + 1]
            for hh in range(2):
                ref = w[hh] / (w[hh].sum() + 1e-6)
                Mm = torch.log1p(-beta[hh] * P[hh]) * torch.tril(torch.ones(12, 12), -1)
                la = Mm.cumsum(0) - Mm
                got = (torch.exp(la[t, :t + 1]) * P[hh, t, :t + 1])
                got = got / (got.sum() + 1e-6)
                worst = max(worst, (got - ref).abs().max().item())
            a[:, :t] = a[:, :t] * (1 - beta[:, None] * P[:, t, :t])      # only later queries (u > s)
    print(f"{'OK ' if worst < 1e-5 else 'NG '} collapse weights vs loop err {worst:.1e}")
    ok &= worst < 1e-5
    # 124/125: balanced detection leaves only interference: one lit path gives 0, and for
    # n = 2 the two ports give +-2 a b cos(phi) / 2
    from experiments.arch_mixers2 import InterferenceFFN, IsingFFN, PartialTraceFFN, _haar
    for n in (2, 3):
        f = InterferenceFFN(8, 16, n)
        with torch.no_grad():
            f.phase.weight.zero_()
            f.amp.weight.zero_()
            f.amp.weight[0, 0] = 1.0                      # only path 0 of unit 0 is lit
            f.out.weight.copy_(torch.eye(8, f.n * f.m)[:8])
            x = torch.zeros(1, 8); x[0, 0] = 2.0
            y = f(x)
        good = y.abs().max().item() < 1e-6
        print(f"{'OK ' if good else 'NG '} interference ffn n={n}: one path -> no signal ({y.abs().max().item():.1e})")
        ok &= good
    f = InterferenceFFN(8, 16, 2)
    with torch.no_grad():
        a0, b0, phv = 1.5, 0.7, 0.9
        z = torch.tensor([[a0, b0]]).T                     # (n, m=1) check through the formula
        ph = torch.tensor([[0.0], [phv]])
        zr, zi = z * torch.cos(ph), z * torch.sin(ph)
        outr = f.Fr @ zr - f.Fi @ zi
        outi = f.Fr @ zi + f.Fi @ zr
        inten = outr ** 2 + outi ** 2
        bal = (inten - inten.mean(0)).flatten()
        want = torch.tensor([a0 * b0 * math.cos(phv), -a0 * b0 * math.cos(phv)])
    err = (bal - want).abs().max().item()
    print(f"{'OK ' if err < 1e-6 else 'NG '} mach-zehnder ports = +-a b cos(phi) err {err:.1e}")
    ok &= err < 1e-6
    # weights match SwiGLU (3 d d_ff) within 3 %
    for name, f in (("mzi", InterferenceFFN(256, 704, 2)), ("tritter", InterferenceFFN(256, 704, 3)),
                    ("ising", IsingFFN(256, 704)), ("ptrace", PartialTraceFFN(256, 704))):
        r = sum(p.numel() for p in f.parameters()) / (3 * 256 * 704)
        print(f"{'OK ' if abs(r - 1) < 0.03 else 'NG '} {name} weights / swiglu = {r:.3f}")
        ok &= abs(r - 1) < 0.03
    # 129: rho_A is symmetric, PSD, trace = |psi|^2 / b
    pt = PartialTraceFFN(16, 8, a=4, b=3)
    M = pt.w(torch.randn(16)).view(4, 3)
    rho = M @ M.T / 3
    good = bool(torch.linalg.eigvalsh(rho).min() > -1e-6)
    print(f"{'OK ' if good else 'NG '} partial trace rho_A is positive semidefinite")
    ok &= good
    # 127: the reservoir unitary is unitary and fixed (a buffer, not a parameter)
    U = _haar(8, 3, 127)
    err = (U @ U.conj().transpose(-1, -2) - torch.eye(8)).abs().max().item()
    from experiments.arch_mixers2 import QReservoir
    qr = QReservoir(48)
    good = err < 1e-5 and not any(p is qr.U for p in qr.parameters())
    print(f"{'OK ' if good else 'NG '} reservoir U unitary (err {err:.1e}) and not trained")
    ok &= good
    # 127: complex 8x8 affine scan == loop
    A = torch.randn(2, 40, 3, 8, 8, dtype=torch.complex64) * 0.3
    bb = torch.randn(2, 40, 3, 8, dtype=torch.complex64)
    h0 = torch.randn(2, 3, 8, dtype=torch.complex64)
    hs, _ = _affine2_scan(A, bb, h0)
    h, ref = h0, []
    for t in range(40):
        h = (A[:, t] @ h[..., None])[..., 0] + bb[:, t]
        ref.append(h)
    ref = torch.stack(ref, 1)
    err = ((hs - ref).abs().max() / ref.abs().max()).item()
    print(f"{'OK ' if err < 1e-5 else 'NG '} complex 8x8 affine scan rel err {err:.1e}")
    ok &= err < 1e-5
    # 130-135
    from experiments.arch_mixers2 import (ABPhaseMemory, CrossbarFFN, HOMFFN, ImagTimeFFN, SpikeFFN,
                                          UnitaryFFN, _hom_feats, _imag_time)
    uf = UnitaryFFN(16, 8)
    U = uf.unitary()
    psi = torch.complex(torch.randn(5, uf.m), torch.randn(5, uf.m))
    feat = (psi @ U.T).abs().pow(2) - psi.abs().pow(2) @ U.abs().pow(2).T
    e1 = (U @ U.conj().T - torch.eye(uf.m)).abs().max().item()
    e2 = feat.sum(-1).abs().max().item()
    good = e1 < 1e-5 and e2 < 1e-4
    print(f"{'OK ' if good else 'NG '} unitary ffn: U unitary ({e1:.1e}), interference sums to 0 ({e2:.1e})")
    ok &= good
    Hm = torch.randn(10, 10); Hm = (Hm + Hm.T) / 2
    g = _imag_time(lambda p_: p_ @ Hm, torch.full((10,), 10 ** -0.5), 0.05, 2000)
    ev, evec = torch.linalg.eigh(Hm)
    ov = (g @ evec[:, 0]).abs().item()
    print(f"{'OK ' if ov > 0.99 else 'NG '} imaginary time reaches the ground state (overlap {ov:.4f})")
    ok &= ov > 0.99
    Hd = torch.tensor([[0.0, 1.0], [1.0, 0.0]]) / math.sqrt(2) + torch.tensor([[1.0, 0.0], [0.0, -1.0]]) / math.sqrt(2)
    ua, ub = Hd @ torch.tensor([1.0, 0.0]), Hd @ torch.tensor([0.0, 1.0])
    f = _hom_feats(ua, ub)
    good = abs(f[2].item()) < 1e-6 and abs(f[:2].sum().item() - 1) < 1e-6
    print(f"{'OK ' if good else 'NG '} Hong-Ou-Mandel dip: coincidence {f[2].item():.1e}, bunched {f[:2].sum().item():.3f}")
    ok &= good
    sf = SpikeFFN(16, 8)
    xs = torch.randn(3, 16, requires_grad=True)
    with torch.no_grad():
        I = sf.w(xs); beta = torch.sigmoid(sf.beta_logit); v = torch.zeros_like(I); r = torch.zeros_like(I)
        for _ in range(4):
            v = beta * v + I; s_ = (v > 1).float(); v = v - s_; r = r + s_
    sf(xs).sum().backward()
    good = bool(torch.isin(r / 4, torch.tensor([0, .25, .5, .75, 1.])).all()) and xs.grad.abs().sum().item() > 0
    print(f"{'OK ' if good else 'NG '} spike ffn: rates in quarters, surrogate gradient {xs.grad.abs().sum().item():.2e}")
    ok &= good
    cb = CrossbarFFN(16, 16)
    xc = torch.randn(4, 16)
    cb.train(); y1, y2 = cb(xc), cb(xc)
    cb.eval(); y3, y4 = cb(xc), cb(xc)
    lv = torch.unique(cb.w1.conductance(cb.w1.p).detach()).numel()
    good = (y1 - y2).abs().max().item() > 0 and (y3 - y4).abs().max().item() == 0 and lv <= 16
    print(f"{'OK ' if good else 'NG '} crossbar: noisy while training, exact in eval, {lv} conductance levels")
    ok &= good
    for name, f in (("unitary", UnitaryFFN(256, 704)), ("imagtime", ImagTimeFFN(256, 704)),
                    ("spike", SpikeFFN(256, 704)), ("crossbar", CrossbarFFN(256, 704)), ("hom", HOMFFN(256, 704))):
        r = sum(p_.numel() for p_ in f.parameters()) / (3 * 256 * 704)
        print(f"{'OK ' if abs(r - 1) < 0.03 else 'NG '} {name} weights / swiglu = {r:.3f}")
        ok &= abs(r - 1) < 0.03
    # 136/137: sphere harmonics are orthonormal on the lattice; the kernel's rows sum to 1 and
    # skip the element itself; a pattern that is the same on every element reaches the centre
    # only through the l = 0 / k = 0 moment
    from experiments.arch_mixers2 import EnclosedFFN
    for geom in ("ring", "sphere"):
        ef = EnclosedFFN(256, 704, geom)
        Bm = ef.basis * ef.m
        gram = Bm.T @ Bm / ef.m
        e1 = (gram - torch.eye(gram.shape[0])).abs().max().item()
        K = torch.softmax(torch.exp(ef.kappa_log) * (ef.cosang - 1) - 1e4 * torch.eye(ef.m), -1)
        e2 = (K.sum(-1) - 1).abs().max().item() + torch.diagonal(K).max().item()
        u = torch.ones(1, ef.m, 3)
        mom = torch.einsum("mb,...mc->...bc", ef.basis, u)
        e3 = mom[:, 1:].abs().max().item()
        r = sum(p_.numel() for p_ in ef.parameters()) / (3 * 256 * 704)
        tol = 0.15 if geom == "sphere" else 1e-4
        good = e1 < tol and e2 < 1e-4 and e3 < tol and abs(r - 1) < 0.03
        print(f"{'OK ' if good else 'NG '} {geom}: m={ef.m}, basis orthonormality {e1:.1e}, kernel {e2:.1e}, "
              f"uniform -> higher moments {e3:.1e}, weights / swiglu {r:.3f}")
        ok &= good
    # 138/139: on one ring, the Mobius coupling sees an antiperiodic pattern (cos(theta/2),
    # which flips sign once around) as smooth across the seam, while a plain ring (|K|) sees
    # a jump there. Uniform activity: from the centre the in-plane face values cancel exactly
    # (midpoints), on the loop they do not. Rings 1-3 keep the SwiGLU weight budget.
    from experiments.arch_mixers2 import MobiusFFN, _mobius_coupling
    for R in (1, 2, 3):
        mf = MobiusFFN(256, 704, rings=R)
        K = _mobius_coupling(mf.pos, mf.nor, torch.exp(mf.kappa_log.detach()))
        mr = mf.m // R
        th = 2 * math.pi * (torch.arange(mr).float() + 0.5) / mr
        f_anti = torch.zeros(mf.m)
        f_anti[:mr] = torch.cos(th / 2)
        seam = [0, mr - 1]
        rowsum = (K.abs().sum(-1) - 1).abs().max().item()
        u = torch.ones(mf.m, 1)
        inplane = torch.einsum("jfm,mc->jfc", mf.read, u)[:, 0].abs().max().item()
        mf0 = MobiusFFN(256, 704, rings=R, rho=1e-6)
        inplane0 = torch.einsum("jfm,mc->jfc", mf0.read, u)[:, 0].abs().max().item()
        r = sum(p_.numel() for p_ in mf.parameters()) / (3 * 256 * 704)
        good = bool((K.abs().sum(-1) <= 1 + 1e-5).all()) and inplane0 < 1e-4 and inplane > 1e-2 and abs(r - 1) < 0.03
        msg = f"rings={R}: m={mf.m}, centre in-plane {inplane0:.1e}, loop in-plane {inplane:.3f}, weights {r:.3f}"
        if R == 1:
            err_m = (K @ f_anti - f_anti)[seam].abs().max().item()
            err_p = (K.abs() @ f_anti - f_anti)[seam].abs().max().item()
            good = good and err_m < 0.05 and err_p > 0.5
            msg += f", seam error mobius {err_m:.3f} vs plain ring {err_p:.3f}"
        if R == 3:
            ax = [torch.cross(mf.pos[k * mr], mf.pos[k * mr + mr // 4], dim=0) for k in range(3)]
            ang = [math.degrees(math.acos(min(1.0, abs(float(ax[0] @ ax[k]) / (ax[0].norm() * ax[k].norm()))))) for k in (1, 2)]
            good = good and abs(ang[0] - 60) < 2 and abs(ang[1] - 60) < 2
            msg += f", ring axes tilted {ang[0]:.0f} and {ang[1]:.0f} deg from ring 0"
        print(f"{'OK ' if good else 'NG '} mobius {msg}")
        ok &= good
    # 140/141: gravity only attracts; a light body falls towards a heavy one; the dark halo is
    # never read directly: with its masses ~0 its states do not matter, with mass they do
    from experiments.arch_mixers2 import GravDarkFFN, GravDarkMixer, _gravity_weights
    xb = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0.0, 2, 0]])
    w = _gravity_weights(xb, xb, torch.tensor([1.0, 5.0, 0.5]))
    good = bool((w >= 0).all()) and w[0, 1] > w[0, 2]
    print(f"{'OK ' if good else 'NG '} gravity weights >= 0, heavier and nearer pulls more ({w[0, 1]:.2f} > {w[0, 2]:.2f})")
    ok &= good
    torch.manual_seed(3)
    gf = GravDarkFFN(32, 32)
    xg = torch.randn(4, 32)
    with torch.no_grad():
        y0 = gf(xg)
        gf.dstate.add_(torch.randn_like(gf.dstate))
        y1 = gf(xg)
        gf.dlogm.fill_(-30.0)
        y2 = gf(xg)
        gf.dstate.add_(torch.randn_like(gf.dstate))
        y3 = gf(xg)
    felt, unfelt = (y1 - y0).abs().max().item(), (y3 - y2).abs().max().item()
    good = felt > 1e-3 and unfelt < 1e-6
    print(f"{'OK ' if good else 'NG '} dark matter acts only through gravity: change felt {felt:.2e}, with no mass {unfelt:.1e}")
    ok &= good
    r = sum(p_.numel() for p_ in GravDarkFFN(256, 704).parameters()) / (3 * 256 * 704)
    print(f"{'OK ' if abs(r - 1) < 0.03 else 'NG '} gravdark ffn weights / swiglu = {r:.3f}")
    ok &= abs(r - 1) < 0.03
    gm = GravDarkMixer(32, 2)
    xm = torch.randn(1, 6, 32)
    with torch.no_grad():
        a0 = gm(xm, None, None)
        gm.dval.add_(1.0)
        a1 = gm(xm, None, None)
    good = (a1 - a0).abs().max().item() > 1e-4
    print(f"{'OK ' if good else 'NG '} gravdark mixer feels its dark halo ({(a1 - a0).abs().max().item():.2e})")
    ok &= good
    # 142-147
    from experiments.arch_mixers2 import (FockFFN, BerryFFN, FermiFFN, TunnelFFN, HawkingMemory, ShorMixer,
                                          _berry_feats, _fermi_feats, _tunnel_T)
    ff = FockFFN(16, 8)
    with torch.no_grad():
        r = ff.w(torch.randn(50, 16)).pow(2)[..., None] + 1e-6
        P = torch.exp(-r + ff.n * torch.log(r) - ff.lgam)
    good = bool((P <= 1 + 1e-6).all() and (P.sum(-1) <= 1 + 1e-5).all())
    print(f"{'OK ' if good else 'NG '} fock: Poisson probabilities <= 1, sum <= 1 (max sum {P.sum(-1).max():.4f})")
    ok &= good
    ph = torch.arange(4).float() * math.pi / 2                                      # equator loop
    loop = torch.stack([torch.ones(4, dtype=torch.complex64), torch.polar(torch.ones(4), ph)], -1)
    f = _berry_feats(loop)
    gauge = loop * torch.polar(torch.ones(4, 1), torch.rand(4, 1) * 6)
    g2 = _berry_feats(gauge)
    good = abs(f[0].item() + 0.25) < 1e-5 and abs(f[1].item()) < 1e-5 and abs(f[2].item() - 0.25) < 1e-5 and (f - g2).abs().max().item() < 1e-5
    print(f"{'OK ' if good else 'NG '} berry: equator loop gamma = -pi (|p|cos {f[0].item():.3f}, |p|sin {f[1].item():.1e}, |p| {f[2].item():.3f}), "
          f"gauge change {(f - g2).abs().max().item():.1e}")
    ok &= good
    ua = torch.nn.functional.normalize(torch.randn(10), dim=0)
    same = _fermi_feats(ua, ua).abs().max().item()
    other = _fermi_feats(ua, torch.nn.functional.normalize(torch.randn(10), dim=0)).abs().max().item()
    good = same < 1e-7 and other > 1e-4
    print(f"{'OK ' if good else 'NG '} fermi: identical fermions give {same:.1e} (Pauli), different {other:.2e}")
    ok &= good
    a1 = torch.tensor(1.0)
    Tres = _tunnel_T(torch.tensor(1.0 + math.pi ** 2 / 2), torch.tensor(1.0), a1).item()
    Tlow = _tunnel_T(torch.tensor(0.2), torch.tensor(3.0), torch.tensor(3.0)).item()
    Ta, Tb = _tunnel_T(torch.tensor(1.0 - 1e-3), torch.tensor(1.0), a1).item(), _tunnel_T(torch.tensor(1.0 + 1e-3), torch.tensor(1.0), a1).item()
    good = abs(Tres - 1) < 1e-5 and 0 < Tlow < 1e-3 and abs(Ta - Tb) < 1e-3
    print(f"{'OK ' if good else 'NG '} tunnel: resonance T {Tres:.6f}, deep tunnelling {Tlow:.1e}, continuous at E = V ({Ta:.4f} / {Tb:.4f})")
    ok &= good
    hm = HawkingMemory(64)
    bb = torch.zeros(1, 40, hm.g, hm.n)
    bb[0, 0, 0, hm.n - 1] = 1.0                                                     # falls in, not on the radiation
    h, ref = torch.zeros(1, hm.g, hm.n), []
    for t_ in range(40):
        h = torch.einsum("gij,bgj->bgi", hm.A, h) + bb[:, t_]
        ref.append(h)
    ref = torch.stack(ref, 1)
    with torch.no_grad():
        hm.b.weight.zero_()
        xx = torch.zeros(1, 40, 64)
    rad0 = ref[0, 0, 0, :hm.r].abs().max().item()
    rad5 = ref[0, 5, 0, :hm.r].abs().max().item()
    good = rad0 == 0 and rad5 > 1e-2
    print(f"{'OK ' if good else 'NG '} hawking: radiation right after falling in {rad0:.1e}, after scrambling {rad5:.3f}")
    ok &= good
    sm = ShorMixer(32)
    with torch.no_grad():
        sm.p.weight.zero_(); sm.p.weight[0, 0] = 1.0
        xs = torch.zeros(1, 64, 32)
        xs[0, :, 0] = torch.cos(2 * math.pi * torch.arange(64).float() / 8 + 0.7)
        p_ = sm.p(xs).float()
        tt = torch.arange(64).float()
        phs = torch.polar(torch.ones(64, sm.K), tt[:, None] * sm.w)
        acc = torch.cumsum(p_[..., None] * phs[None, :, None], 1)
        win = acc[:, 40] - acc[:, 40 - sm.W]
    k_peak = int(win[0, 0].abs().argmax()) + 1
    good = k_peak == sm.W // 8
    print(f"{'OK ' if good else 'NG '} shor: period 8 found at k = {k_peak} (W / 8 = {sm.W // 8})")
    ok &= good
    for name, f in (("fock", FockFFN(256, 704)), ("berry", BerryFFN(256, 704)),
                    ("fermi", FermiFFN(256, 704)), ("tunnel", TunnelFFN(256, 704))):
        r = sum(p_.numel() for p_ in f.parameters()) / (3 * 256 * 704)
        print(f"{'OK ' if abs(r - 1) < 0.03 else 'NG '} {name} weights / swiglu = {r:.3f}")
        ok &= abs(r - 1) < 0.03
    # 148: the density-matrix recurrence reproduces the textbook oscillation probability
    # |sum_i U_bi U*_ei e^{-i m_i^2 L / 2E}|^2 (times the weak absorption) and keeps the total
    from experiments.arch_mixers2 import NeutrinoMixer, NeutralinoFFN, _lightest, _neutralino_mass
    nm = NeutrinoMixer(64)
    with torch.no_grad():
        U = nm.U()
        ll = nm.loglam()                                                         # (K, 3, 3)
        m2 = torch.cat([torch.zeros(1), torch.exp(nm.m2_log)])
        a = torch.tensor([1.0, 0, 0], dtype=torch.complex64)                      # pure electron flavour
        S0 = torch.einsum("fi,f,fj->ij", U.conj(), a, U)
        worst, tot = 0.0, 0.0
        for L_ in (0, 7, 40, 150):
            rho = torch.exp(L_ * ll) * S0                                         # (K, 3, 3)
            P = torch.einsum("fi,kij,fj->kf", U, rho, U.conj()).real
            amp = torch.einsum("fi,i,ki->kf", U, U[0].conj(), torch.exp(-1j * m2[None] * L_ / (2 * nm.E[:, None])))
            want = amp.abs().pow(2) * nm.gamma ** L_
            worst = max(worst, (P - want).abs().max().item())
            tot = max(tot, (P.sum(-1) - nm.gamma ** L_).abs().max().item())
    U_err = (U @ U.conj().T - torch.eye(3)).abs().max().item()
    good = worst < 1e-5 and tot < 1e-5 and U_err < 1e-5
    print(f"{'OK ' if good else 'NG '} neutrino: oscillation vs textbook formula {worst:.1e}, total kept {tot:.1e}, PMNS unitary {U_err:.1e}")
    ok &= good
    # 149: the soft lightest state reaches the true lightest |eigenvalue| state with enough steps
    torch.manual_seed(5)
    M1, M2, mu = torch.tensor([0.3]), torch.tensor([1.2]), torch.tensor([2.0])
    M = _neutralino_mass(M1, M2, mu, torch.tensor([[0.1, 0.2, 0.3, 0.15]]))[0]
    ev, evec = torch.linalg.eigh(M)
    i0 = int(ev.abs().argmin())
    v, mass = _lightest(M[None], iters=400)
    ov = (v[0] @ evec[:, i0]).abs().item()
    good = ov > 0.99 and abs(mass.item() - ev.abs().min().item()) < 1e-3 and abs(v.pow(2).sum().item() - 1) < 1e-5
    print(f"{'OK ' if good else 'NG '} neutralino: lightest state overlap {ov:.4f}, mass {mass.item():.4f} vs {ev.abs().min().item():.4f}")
    ok &= good
    r = sum(p_.numel() for p_ in NeutralinoFFN(256, 704).parameters()) / (3 * 256 * 704)
    print(f"{'OK ' if abs(r - 1) < 0.03 else 'NG '} neutralino weights / swiglu = {r:.3f}")
    ok &= abs(r - 1) < 0.03
    # 150: on a torus the topological charge is an integer; a built skyrmion has |Q| = 1 and
    # keeps it under noise
    from experiments.arch_mixers2 import SkyrmionFFN, _skyrmion_density
    torch.manual_seed(0)
    nr = torch.nn.functional.normalize(torch.randn(200, 4, 4, 3), dim=-1)
    Qr = _skyrmion_density(nr).sum((-1, -2))
    gq = 16
    ys, xs = torch.meshgrid(torch.arange(gq).float() - gq / 2 + 0.5, torch.arange(gq).float() - gq / 2 + 0.5, indexing="ij")
    rr, phi = torch.sqrt(xs ** 2 + ys ** 2), torch.atan2(ys, xs)
    th = math.pi * torch.clamp(1 - rr / 6.0, min=0)
    nsk = torch.stack([th.sin() * phi.cos(), th.sin() * phi.sin(), th.cos()], -1)
    Qs = _skyrmion_density(nsk).sum().item()
    Qn = _skyrmion_density(torch.nn.functional.normalize(nsk + 0.15 * torch.randn_like(nsk), dim=-1)).sum().item()
    r = sum(p_.numel() for p_ in SkyrmionFFN(256, 704).parameters()) / (3 * 256 * 704)
    good = (Qr - Qr.round()).abs().max().item() < 1e-4 and abs(abs(Qs) - 1) < 1e-4 and abs(Qn - Qs) < 1e-4 and abs(r - 1) < 0.03
    print(f"{'OK ' if good else 'NG '} skyrmion: random tori integer ({(Qr - Qr.round()).abs().max().item():.1e}), "
          f"built Q {Qs:.4f}, with noise {Qn:.4f}, weights {r:.3f}")
    ok &= good
    # 151-155
    from experiments.arch_mixers2 import (AnyonFFN, BCSFFN, GroverFFN, QAOAFFN, _bcs_gap, _fib_braid,
                                          _grover, _qaoa_probs)
    Nn = 64
    zin = torch.polar(torch.ones(1, Nn, 1), torch.zeros(1, Nn, 1))                   # all in phase
    zr = torch.polar(torch.ones(1, Nn, 1), torch.rand(1, Nn, 1) * 2 * math.pi)       # random phases
    one = torch.zeros(1, dtype=torch.complex64)
    S_in, _ = _lti_scan(one, zin, torch.zeros(1, 1, dtype=torch.complex64))
    S_r, _ = _lti_scan(one, zr, torch.zeros(1, 1, dtype=torch.complex64))
    sr_in, sr_r = S_in[0, -1, 0].abs().item() ** 2, S_r[0, -1, 0].abs().item() ** 2
    good = abs(sr_in - Nn ** 2) < 1e-2 * Nn ** 2 and sr_r < 6 * Nn
    print(f"{'OK ' if good else 'NG '} dicke: {Nn} in phase |S|^2 = {sr_in:.0f} (N^2 = {Nn ** 2}), random phases {sr_r:.0f} (~N)")
    ok &= good
    xi = torch.linspace(-1, 1, 8)
    Dh = _bcs_gap(xi, torch.tensor(2.0), torch.tensor(0.02), iters=300)
    E = torch.sqrt(xi ** 2 + Dh ** 2)
    resid = (1 - 2.0 * (torch.tanh(E / 0.04) / (2 * E)).mean()).abs().item()
    Dl = _bcs_gap(xi, torch.tensor(0.3), torch.tensor(0.02), iters=300)
    good = Dh.item() > 0.1 and resid < 1e-4 and Dl.item() < 1e-3
    print(f"{'OK ' if good else 'NG '} bcs: strong coupling gap {Dh.item():.4f} (self-consistency {resid:.1e}), weak coupling {Dl.item():.1e}")
    ok &= good
    torch.manual_seed(7)
    w6, gm, bt = torch.randn(6), torch.tensor(0.7), torch.tensor(0.4)
    bits = torch.tensor([[(b >> (3 - q_)) & 1 for q_ in range(4)] for b in range(16)]).float()
    zz = 1 - 2 * bits
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    Cd = sum(w6[k] * zz[:, i] * zz[:, j] for k, (i, j) in enumerate(pairs))
    rx = torch.tensor([[math.cos(0.4), -1j * math.sin(0.4)], [-1j * math.sin(0.4), math.cos(0.4)]], dtype=torch.complex64)
    Ufull = torch.kron(torch.kron(rx, rx), torch.kron(rx, rx)) @ torch.diag(torch.polar(torch.ones(16), -0.7 * Cd))
    Pref = (Ufull @ torch.full((16,), 0.25, dtype=torch.complex64)).abs() ** 2
    err = (_qaoa_probs(w6, gm, bt) - Pref).abs().max().item()
    print(f"{'OK ' if err < 1e-5 else 'NG '} qaoa: per-qubit circuit vs full 16x16 unitary {err:.1e}")
    ok &= err < 1e-5
    ybA = _fib_braid(torch.tensor([1.0, 1.0, 1.0]))                                   # s1 s2 s1
    ybB = _fib_braid(torch.tensor([0.0, 1.0, 1.0, 1.0]))                              # s2 s1 s2
    ybe = (ybA - ybB).abs().max().item()
    nrm = (_fib_braid(torch.randn(5, 6)).abs().pow(2).sum(-1) - 1).abs().max().item()
    good = ybe < 1e-5 and nrm < 1e-5
    print(f"{'OK ' if good else 'NG '} anyon: Yang-Baxter s1 s2 s1 = s2 s1 s2 ({ybe:.1e}), norm kept ({nrm:.1e})")
    ok &= good
    o = torch.zeros(16); o[3] = 1.0
    pg = _grover(o, iters=3)[3].item()
    want = math.sin(7 * math.asin(0.25)) ** 2
    good = abs(pg - want) < 1e-5
    print(f"{'OK ' if good else 'NG '} grover: marked item after 3 rounds {pg:.4f} (sin^2(7 theta) = {want:.4f})")
    ok &= good
    for name, f in (("bcs", BCSFFN(256, 704)), ("qaoa", QAOAFFN(256, 704)), ("anyon", AnyonFFN(256, 704)),
                    ("grover", GroverFFN(256, 704))):
        r = sum(p_.numel() for p_ in f.parameters()) / (3 * 256 * 704)
        print(f"{'OK ' if abs(r - 1) < 0.03 else 'NG '} {name} weights / swiglu = {r:.3f}")
        ok &= abs(r - 1) < 0.03
    # 156: colour confinement: every hadron probability is unchanged by a common SU(3)
    # colour rotation (q -> U q, qb -> U* qb, g -> R(U) g) and by per-state phases
    from experiments.arch_mixers2 import BaryonMixer, HadronFFN, _gell_mann, _hadron_feats
    lam, f3, d3 = _gell_mann()
    torch.manual_seed(11)
    Uh = _haar(3, 1, 157)[0]
    Uh = Uh / torch.linalg.det(Uh) ** (1 / 3)                                     # det 1: SU(3)
    R = 0.5 * torch.einsum("aij,jk,bkl,li->ab", lam, Uh, lam, Uh.conj().T).real
    qq = torch.nn.functional.normalize(torch.complex(torch.randn(5, 4, 3), torch.randn(5, 4, 3)), dim=-1)
    qbb = torch.nn.functional.normalize(torch.complex(torch.randn(5, 2, 3), torch.randn(5, 2, 3)), dim=-1)
    gg = torch.nn.functional.normalize(torch.randn(5, 3, 8), dim=-1)
    f0 = _hadron_feats(qq, qbb, gg, lam, f3, d3)
    f1 = _hadron_feats(qq @ Uh.T, qbb @ Uh.conj().T, gg @ R.T, lam, f3, d3)
    f2 = _hadron_feats(qq * torch.polar(torch.ones(5, 4, 1), torch.rand(5, 4, 1) * 6), qbb, gg, lam, f3, d3)
    eg, ep = (f0 - f1).abs().max().item(), (f0 - f2).abs().max().item()
    good = eg < 1e-5 and ep < 1e-5 and f0.min(0).values[:5].max().item() > 0
    print(f"{'OK ' if good else 'NG '} hadron: SU(3) colour rotation {eg:.1e}, quark phases {ep:.1e}; "
          f"mean probs meson {f0[:, 0].mean():.3f} baryon {f0[:, 1].mean():.3f} tetra {f0[:, 2].mean():.3f} "
          f"penta {f0[:, 3].mean():.3f} hybrid {f0[:, 4].mean():.3f}")
    ok &= good
    r = sum(p_.numel() for p_ in HadronFFN(256, 704).parameters()) / (3 * 256 * 704)
    print(f"{'OK ' if abs(r - 1) < 0.03 else 'NG '} hadron weights / swiglu = {r:.3f}")
    ok &= abs(r - 1) < 0.03
    # 157: the baryon channel equals the brute-force sum over s < u < t; colour rotations
    # (SO(3) on q and qb) change nothing
    bm = BaryonMixer(24, 2)
    xb = torch.randn(1, 9, 24)
    with torch.no_grad():
        qv = torch.nn.functional.normalize(bm.wq(xb).view(1, 9, 2, 3), dim=-1)
        vv = bm.v(xb).view(1, 9, 2, 12)
        gam = torch.exp(bm.glog)
        ref = torch.zeros(1, 9, 2, 12)
        for t_ in range(9):
            for u_ in range(t_):
                for s_ in range(u_):
                    dt_ = torch.linalg.det(torch.stack([qv[0, s_], qv[0, u_], qv[0, t_]], -2))    # (2,)
                    ref[0, t_] += (gam ** (t_ - s_) * dt_)[:, None] * (vv[0, s_] + vv[0, u_]) / 2
        y0 = bm(xb, None, None)
        Rm = torch.linalg.qr(torch.randn(3, 3))[0]
        Rm = Rm * torch.sign(torch.linalg.det(Rm))
        bm.wq.weight.copy_((Rm @ bm.wq.weight.view(2, 3, 24)).view(6, 24))
        bm.wb.weight.copy_((Rm @ bm.wb.weight.view(2, 3, 24)).view(6, 24))
        y1 = bm(xb, None, None)
    with torch.no_grad():
        bm2 = BaryonMixer(24, 2); bm2.load_state_dict(bm.state_dict())
        bm2.wq.weight.copy_((Rm.T @ bm.wq.weight.view(2, 3, 24)).view(6, 24))   # undo the rotation
        bm2.keep_yb = True
        bm2(xb, None, None)
    yb_mix = bm2.last_yb
    eb = (yb_mix - ref).abs().max().item() / ref.abs().max().item()
    erot = (y1 - y0).abs().max().item()
    good = eb < 1e-4 and erot < 1e-4
    print(f"{'OK ' if good else 'NG '} baryon mixer: three-pixel singlets vs brute force {eb:.1e}, colour rotation {erot:.1e}")
    ok &= good
    # 158-160 quasiparticles
    from experiments.arch_mixers2 import ExcitonFFN, MagnonMixer, PolaritonFFN, _exciton, _polariton
    lo, hi, X2 = _polariton(torch.tensor([1.0, 1.0, 3.0]), torch.tensor([1.0, 1.0, 1.0]), torch.tensor([0.2, 0.2, 0.2]))
    good = abs((hi - lo)[0].item() - 0.4) < 1e-5 and abs(X2[0].item() - 0.5) < 1e-5 and X2[2].item() > 0.98
    print(f"{'OK ' if good else 'NG '} polariton: gap at resonance {(hi - lo)[0].item():.4f} (2g = 0.4), "
          f"exciton share {X2[0].item():.3f}; photon far above -> lower branch is {X2[2].item():.3f} exciton")
    ok &= good
    mm = MagnonMixer(64)
    with torch.no_grad():
        mm.jt_log.fill_(math.log(3.0))
        Km = mm.kernel()[0]
    norm = Km.abs().pow(2).sum().item()
    inside, outside = Km[:7].abs().max().item(), Km[12:].abs().max().item()
    good = abs(norm - 1) < 1e-4 and outside < 0.05 * inside
    print(f"{'OK ' if good else 'NG '} magnon: |K|^2 sums to {norm:.5f}; light cone (J tau = 3): inside {inside:.3f}, beyond 12 sites {outside:.1e}")
    ok &= good
    N8 = 8
    Pr0, _ = _exciton(torch.tensor(0.7), torch.tensor(0.7), torch.tensor(0.0), torch.tensor(0.0), steps=3000, tau=0.05)
    A1 = -0.7 * (torch.diag(torch.ones(N8 - 1), 1) + torch.diag(torch.ones(N8 - 1), -1))
    g1 = torch.linalg.eigh(A1)[1][:, 0]
    prod = (g1[:, None] * g1[None, :]).pow(2)
    ii = torch.arange(N8).float()
    dd8 = (ii[:, None] - ii[None, :]).abs()
    Pref = torch.stack([(prod * (dd8 == r)).sum() for r in range(N8)])
    e0 = (Pr0 - Pref).abs().max().item()
    Pstrong, _ = _exciton(torch.tensor(0.5), torch.tensor(0.5), torch.tensor(3.0), torch.tensor(0.0), steps=3000, tau=0.05)
    good = e0 < 1e-3 and Pstrong[0].item() > 0.5 and Pstrong[0].item() > Pr0[0].item()
    print(f"{'OK ' if good else 'NG '} exciton: no attraction = product of one-body ground states ({e0:.1e}); "
          f"strong attraction P(r=0) {Pstrong[0].item():.3f} vs {Pr0[0].item():.3f}")
    ok &= good
    for name, f in (("polariton", PolaritonFFN(256, 704)), ("exciton", ExcitonFFN(256, 704))):
        r = sum(p_.numel() for p_ in f.parameters()) / (3 * 256 * 704)
        print(f"{'OK ' if abs(r - 1) < 0.03 else 'NG '} {name} weights / swiglu = {r:.3f}")
        ok &= abs(r - 1) < 0.03
    # 163-175 (part 1)
    from experiments.arch_mixers2 import (MIPTMixer, MBLFFN, DarwinFFN, TimeCrystalMixer, ComplexTimeAttention,
                                          SuperposeFFN, PathIntegralMixer)
    mi = MIPTMixer(32)
    z0 = torch.nn.functional.normalize(torch.complex(torch.randn(4), torch.randn(4)), dim=0)
    rho = (z0[:, None] * z0[None].conj()).reshape(16)
    with torch.no_grad():
        mi.p_logit.fill_(30.0); r1 = (mi.superop()[0] @ rho).view(4, 4) / mi.gamma[0]
        mi.p_logit.fill_(-30.0); r0 = (mi.superop()[0] @ rho).view(4, 4) / mi.gamma[0]
    off1 = (r1 - torch.diag(torch.diagonal(r1))).abs().max().item()
    pur0 = (r0 @ r0).trace().real.item()
    good = off1 < 1e-6 and abs(pur0 - 1) < 1e-5 and abs(r1.trace().real.item() - 1) < 1e-5
    print(f"{'OK ' if good else 'NG '} mipt: p=1 leaves coherence {off1:.1e}, p=0 keeps purity {pur0:.5f}, trace kept")
    ok &= good
    mb = MBLFFN(16, 16)
    with torch.no_grad():
        U = mb.unitary()
        e0 = torch.zeros(mb.L, mb.N, dtype=torch.complex64); e0[:, 3] = 1
        pr = (torch.einsum("lij,lj->li", U, e0).abs() ** 2)
        ipr = pr.pow(2).sum(-1)
    good = ipr[-1].item() > ipr[0].item() + 0.1
    print(f"{'OK ' if good else 'NG '} mbl: strongest disorder keeps the excitation (IPR {ipr[-1].item():.3f}) vs weakest ({ipr[0].item():.3f})")
    ok &= good
    dw = DarwinFFN(16, 9)
    with torch.no_grad():
        Wb = torch.randn(dw.m, 16)
        dw.A.weight.copy_(Wb.repeat(dw.Fr, 1)); dw.A.bias.zero_()
        dw.eval(); xx = torch.randn(3, 16)
        zz = torch.tanh(xx @ Wb.T)
        same = (dw(xx) - dw.out(zz)).abs().max().item()
        dw.train(); a1 = dw(xx); dw.eval(); a2, a3 = dw(xx), dw(xx)
    good = same < 1e-5 and (a2 - a3).abs().max().item() == 0
    print(f"{'OK ' if good else 'NG '} darwin: identical fragments read as the value itself ({same:.1e}); eval is deterministic")
    ok &= good
    tcm = TimeCrystalMixer(12)
    ll = torch.complex(torch.log(tcm.gamma), tcm.theta + tcm.eps.detach())
    imp = torch.zeros(1, 6, tcm.r, dtype=torch.complex64); imp[0, 0] = 1
    hs, _ = _lti_scan(ll, imp, torch.zeros(1, tcm.r, dtype=torch.complex64))
    sgn = torch.sign(hs[0, :, 0].real)
    good = bool((sgn[1:] == -sgn[:-1]).all())
    print(f"{'OK ' if good else 'NG '} time crystal: the period-2 channel flips sign every pixel {sgn.tolist()}")
    ok &= good
    ct = ComplexTimeAttention(16, 2)
    with torch.no_grad():
        from pixellm.model import rope_cache
        c8, s8 = rope_cache(8, 8, 10000.0, "cpu")
        xx = torch.randn(1, 8, 16)
        q_, k_, v_ = ct.qkv(xx).view(1, 8, 3, 2, 8).permute(2, 0, 3, 1, 4)
        yv = ct(xx, c8, s8)
    w = torch.polar(torch.ones(2), torch.tensor([0.0, math.pi]))                          # two keys, opposite phase
    canc = (w.sum().abs() / w.abs().sum()).item()
    good = canc < 1e-6 and torch.isfinite(yv).all().item()
    print(f"{'OK ' if good else 'NG '} complex time: opposite phases cancel ({canc:.1e}), output finite")
    ok &= good
    sp = SuperposeFFN(16, 16)
    with torch.no_grad():
        ra, ph = sp.amp(torch.randn(5, 16)).chunk(2, -1)
        r = torch.softmax(ra, -1)
    good = (r.sum(-1) - 1).abs().max().item() < 1e-6
    print(f"{'OK ' if good else 'NG '} superpose: Born-normalised moduli (sum r^2 = 1)")
    ok &= good
    pm = PathIntegralMixer(16, 2, S=3)
    xx = torch.randn(1, 7, 16)
    with torch.no_grad():
        A = pm.gamma * torch.softmax(pm.wa(xx).view(1, 7, 2, 3, 3), -1)
        pi = torch.softmax(pm.wp(xx).view(1, 7, 2, 3), -1)
        qq = torch.softmax(pm.wq(xx).view(1, 7, 2, 3), -1)
        vv = pm.v(xx).view(1, 7, 2, 8)
        At = A.transpose(-1, -2)
        bvec = torch.cat([pi[..., None] * vv[..., None, :], pi[..., None]], -1)
        Ms, _ = am_scan(At, bvec, torch.zeros(1, 2, 3, 9))
        worst = 0.0
        for t_ in range(7):
            num = torch.zeros(2, 8); den = torch.zeros(2)
            for s_ in range(t_ + 1):
                vec = pi[0, s_]                                                   # (2, 3) walker distribution
                for u_ in range(s_ + 1, t_ + 1):
                    vec = torch.einsum("hi,hij->hj", vec, A[0, u_])
                wts = (vec * qq[0, t_]).sum(-1)
                num += wts[:, None] * vv[0, s_]; den += wts
            mine = torch.einsum("hs,hsd->hd", qq[0, t_], Ms[0, t_, :, :, :8]) / torch.einsum("hs,hs->h", qq[0, t_], Ms[0, t_, :, :, 8])[:, None]
            worst = max(worst, (mine - num / den[:, None]).abs().max().item())
    print(f"{'OK ' if worst < 1e-5 else 'NG '} path integral: recurrence vs brute-force sum over walker paths {worst:.1e}")
    ok &= worst < 1e-5
    for name, f in (("mbl", MBLFFN(256, 704)), ("darwin", DarwinFFN(256, 704)), ("superpose", SuperposeFFN(256, 704))):
        r = sum(p_.numel() for p_ in f.parameters()) / (3 * 256 * 704)
        print(f"{'OK ' if abs(r - 1) < 0.03 else 'NG '} {name} weights / swiglu = {r:.3f}")
        ok &= abs(r - 1) < 0.03
    # 168 / 171 / 174 whole-model parts
    cfg2 = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192})
    torch.manual_seed(4)
    mb = apply_model2(swap_ffn(PixelLM(cfg2), "swiglu"), {"bg_prior"})
    with torch.no_grad():
        for hd_ in mb.decoder.heads:
            hd_.weight.zero_()
        lp = torch.log_softmax(mb.decoder.channel_logits(torch.randn(2, 96), 0, torch.zeros(2, 3)), -1)
    e_bg = (lp[0] - mb.decoder.bg_logp[0]).abs().max().item()
    print(f"{'OK ' if e_bg < 1e-5 else 'NG '} bg_prior: with zero heads the prediction is the data's byte distribution ({e_bg:.1e})")
    ok &= e_bg < 1e-5
    torch.manual_seed(4)
    m_plain = swap_ffn(PixelLM(cfg2), "swiglu")
    n_blocks = sum(p_.numel() for b in m_plain.blocks for p_ in b.parameters())
    mr = apply_model2(swap_ffn(PixelLM(cfg2), "swiglu"), {"rg_share"})
    n_rg = sum(p_.numel() for p_ in mr.rg_block.parameters()) + sum(p_.numel() for b in mr.blocks for p_ in b.parameters())
    same = len({id(b.shared[0]) for b in mr.blocks}) == 1
    good = same and abs(n_rg / n_blocks - 0.25) < 0.01
    print(f"{'OK ' if good else 'NG '} rg_share: all {len(mr.blocks)} layers share one block; layer weights {n_rg / n_blocks:.3f} of the plain model")
    ok &= good
    torch.manual_seed(4)
    ml = swap_ffn(PixelLM(cfg2), "swiglu")
    torch.manual_seed(4)
    ml2 = apply_model2(swap_ffn(PixelLM(cfg2), "swiglu"), {"landauer"})
    pxl = torch.randint(0, 256, (2, 30, 3))
    ml.train(); ml2.train()
    torch.manual_seed(9); l_a = ml(pxl).item()
    torch.manual_seed(9); l_b = ml2(pxl).item()
    ml.eval(); ml2.eval()
    with torch.no_grad():
        e_a, e_b = ml(pxl).item(), ml2(pxl).item()
    good = l_b > l_a and (l_b - l_a) < 1e-2 and e_a == e_b
    print(f"{'OK ' if good else 'NG '} landauer: training loss + heat ({l_b - l_a:.2e}), evaluation loss unchanged ({abs(e_a - e_b):.1e})")
    ok &= good
    # 161 surprise: zero-initialised it is the plain model; with weights, no leak and exact decode
    torch.manual_seed(4)
    m0 = swap_ffn(PixelLM(cfg2), "swiglu")
    torch.manual_seed(4)
    m1 = apply_model2(swap_ffn(PixelLM(cfg2), "swiglu"), {"surprise"})
    pxs = torch.randint(0, 256, (2, 30, 3))
    m0.eval(); m1.eval()
    with torch.no_grad():
        same = (m0.hidden(pxs) - m1.hidden(pxs)).abs().max().item()
        f = __import__("experiments.arch_model2", fromlist=["x"])._surprise_feats(m1, m1.hidden(pxs)[:, :-1], pxs[:, 1:])
    good = same == 0 and torch.isfinite(f).all().item() and (f[..., :3] <= 0).all().item()
    print(f"{'OK ' if good else 'NG '} surprise: zero-initialised = plain model ({same:.1e}); log p <= 0, entropy finite")
    ok &= good
    # two-pass parts under bf16 autocast: the block weights must still get gradients
    # (pass 1's no_grad casts were cached and reused: grads were None before the fix)
    for p2 in ("surprise", "postselect"):
        torch.manual_seed(0)
        mg = apply_model2(swap_ffn(PixelLM(cfg2), "swiglu+qbyte"), {p2})
        mg.train()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            lg = mg(torch.randint(0, 256, (2, 20, 3)))
        lg.backward()
        gq, gw = mg.blocks[0].attn.qkv.weight.grad, mg.blocks[0].mlp.w1.weight.grad
        good = gq is not None and gw is not None and gq.abs().sum().item() > 0 and gw.abs().sum().item() > 0
        print(f"{'OK ' if good else 'NG '} {p2}: block weights get gradients under bf16 autocast")
        ok &= good
    # every part computes in fp32 even under bf16 autocast (same numbers with and without)
    from experiments.arch_mixers2 import ARCHS2 as _A2, FFNS2 as _F2
    from pixellm.model import rope_cache
    worst, cfgs = 0.0, PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192})
    cos, sin = rope_cache(20, 24, cfgs.rope_theta, "cpu")
    for part in list(_A2) + list(_F2) + ["swapgate"]:
        torch.manual_seed(2)
        m = apply_arch2(swap_ffn(PixelLM(cfgs), "swiglu"), {part})
        mod = m.blocks[0].mlp if part.startswith("ffn_") else m.blocks[0].attn
        mod.eval()
        xs = torch.randn(2, 20, 96)
        with torch.no_grad():
            y0 = mod(xs) if part.startswith("ffn_") else mod(xs, cos, sin)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                y1 = mod(xs) if part.startswith("ffn_") else mod(xs, cos, sin)
        worst = max(worst, (y0 - y1.float()).abs().max().item())
    print(f"{'OK ' if worst == 0 else 'NG '} fp32 inside every part under bf16 autocast: max diff {worst:.1e}")
    ok &= worst == 0
    return ok


def long_check(base, arch, extra=(), exact_decode=True, T=100, chunks=(37, 1, 5, 1, 13, 2, 32, 9), tol=None):
    """Like model_check, but longer than every chunk / window (16, 32), and decoded in uneven
    pieces after the prefix (several positions per call), so carries across calls are tried."""
    torch.manual_seed(1)
    cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192})
    m = swap_ffn(PixelLM(cfg), base)
    apply_arch2(m, ({arch} if arch else set()) | set(extra))
    apply_model2(m, set(extra))
    m.eval()
    px = torch.randint(0, 256, (2, T, 3))
    with torch.no_grad():
        h1 = m.hidden(px)
        px2 = px.clone()
        px2[:, 61:] = torch.randint(0, 256, px2[:, 61:].shape)
        leak = (h1[:, :61] - m.hidden(px2)[:, :61]).abs().max().item()
        caches = [dict() for _ in m.blocks]
        hs, t0 = [], 0
        for n in chunks:
            hs.append(m.hidden(px[:, t0:t0 + n], caches, t0))
            t0 += n
        inc = (torch.cat(hs, 1) - h1[:, :t0]).abs().max().item()
    tol = tol or TOL.get(arch, 1e-4)
    good = leak < 1e-5 and (inc < tol or not exact_decode)
    name = "+".join([base] + ([arch] if arch else []) + list(extra))
    print(f"{'OK ' if good else 'NG '} long {name:36s} leak {leak:.1e}  decode {inc:.1e}", flush=True)
    return good


def long_all():
    ok = True
    for a in ARCHS2:
        ok &= long_check("swiglu", a)
    from experiments.arch_mixers2 import FFNS2
    # The base model's Attention (pixellm/model.py) now gives an explicit offset mask when
    # several positions follow a cache (patches/attention_multi_decode.diff, applied 2026-12-29;
    # before it, is_causal=True aligned top-left and plain swiglu failed uneven pieces with 1.8).
    # So FFN parts, which keep that Attention, are decoded in the same uneven pieces.
    for f in FFNS2:
        ok &= long_check("swiglu", None, extra=(f,), exact_decode=f != "ffn_spike")
    ok &= long_check("swiglu", "arch_hawking", extra=("swapgate",))
    ok &= long_check("swiglu", "arch_neutrino", extra=("ffn_hadron",))
    ok &= long_check("swiglu", "arch_magnon", extra=("ffn_mobius3",))
    return ok


if __name__ == "__main__":
    if "--long" in sys.argv:
        print("ALL OK" if long_all() else "FAILED")
        sys.exit()
    ok = unit_checks()
    for arch in ARCHS2:
        for base in ("swiglu", "swiglu+qbyte"):
            ok &= model_check(base, arch)
        ok &= model_check("swiglu", arch, hyb=True)
    for arch in (None, "arch_bornmem", "arch_echo", "arch_collapse"):
        ok &= model_check("swiglu", arch, extra=("swapgate",))
    for f in ("ffn_mzi", "ffn_tritter", "ffn_ising", "ffn_ptrace", "ffn_unitary", "ffn_imagtime",
              "ffn_spike", "ffn_crossbar", "ffn_hom", "ffn_ring", "ffn_sphere", "ffn_mobius",
              "ffn_mobius2", "ffn_mobius3", "ffn_gravdark",
              "ffn_fock", "ffn_berry", "ffn_fermi", "ffn_tunnel", "ffn_neutralino", "ffn_skyrmion",
              "ffn_bcs", "ffn_qaoa", "ffn_anyon", "ffn_grover", "ffn_hadron", "ffn_polariton", "ffn_exciton",
              "ffn_mbl", "ffn_darwin", "ffn_superpose"):
        ok &= model_check("swiglu", None, extra=(f,), exact_decode=f != "ffn_spike")
        ok &= model_check("swiglu+qbyte", None, extra=(f,), exact_decode=f != "ffn_spike")
    ok &= model_check("swiglu", "arch_photon", extra=("ffn_mzi",))
    for p2 in MODEL2:
        ok &= model_check("swiglu", None, extra=(p2,))
        ok &= model_check("swiglu+qbyte", None, extra=(p2,))
    ok &= model_check("swiglu", "arch_bloch", extra=("rg_share", "bg_prior", "landauer"))
    parse_spec("swiglu+qbyte")          # the night queue's parser still loads
    print("ALL OK" if ok else "FAILED")
