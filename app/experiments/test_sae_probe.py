"""CPU checks for sae_probe.py (idea 180).

1. on synthetic sparse data with a known dictionary, the SAE finds the true features
   (decoder cosine >= 0.9 for most of them) and explains most of the variance
2. seed-vs-seed matching: two seeds on the same data mostly agree; an SAE against itself has
   0 unmatched; against a random dictionary almost all are unmatched
3. activation-correlation matching: an SAE against itself 0, against shuffled pixels ~ all
4. a site pair where half of the true features are swapped for new ones: born / vanished come
   out near the swapped share and well above the seed floor
5. on a random tiny swiglu+peel+qbyte model: the before / after peel sites and the residual
   sites are found and give (N, d) activations; the peel really changes the 'after' site
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.blend_ffn import swap_ffn  # noqa: E402
from experiments.sae_probe import (CFG, SAE, analyse, collect, peel_sites, resid_sites, sae_stats,  # noqa: E402
                                   train_sae, unmatched_corr, unmatched_cos)
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402

OK = True
TEST = {**CFG, "steps": 4000, "batch": 512, "l1": 1.0, "dict_mult": 4, "seeds": (0, 1)}


def report(good, msg):
    global OK
    OK &= bool(good)
    print(f"{'OK ' if good else 'NG '} {msg}", flush=True)


def synth(D, n, d=32, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(D.shape[0], generator=g)[:k] for _ in range(n)])
    mag = 1 + torch.rand(n, k, generator=g) * 2
    X = torch.zeros(n, d)
    for j in range(k):
        X += mag[:, j:j + 1] * D[idx[:, j]]
    return X


def scaled(X):
    return X / (X.pow(2).sum(-1).mean() / X.shape[1]).sqrt()


def recovered(sae, D, alive):
    return float(((F_norm(D) @ sae.dirs()[alive].t()).max(1).values >= 0.9).float().mean())


def F_norm(D):
    return torch.nn.functional.normalize(D, dim=-1)


if __name__ == "__main__":
    torch.manual_seed(0)
    d, m = 32, 48
    D = F_norm(torch.randn(m, d))
    Xtr, Xev = scaled(synth(D, 20000)), scaled(synth(D, 4000, seed=1))
    s0, _ = train_sae(Xtr, 0, TEST)
    st0, a0, f0 = sae_stats(s0, Xev)
    rec = recovered(s0, D, a0)
    report(rec >= 0.8 and st0["explained_variance"] >= 0.8,
           f"synthetic: {rec:.0%} of the {m} true features found (cos >= 0.9)  EV {st0['explained_variance']:.3f}"
           f"  L0 {st0['l0']:.1f}  dead {st0['dead_share']:.2f}")

    s1, _ = train_sae(Xtr, 1, TEST)
    st1, a1, f1 = sae_stats(s1, Xev)
    self_u = unmatched_cos(s0, s0, a0, a0, 0.7)
    seed_u = unmatched_cos(s0, s1, a0, a1, 0.7)
    rnd = SAE(d, TEST["dict_mult"] * d)
    rnd_u = unmatched_cos(s0, rnd, a0, torch.ones(TEST["dict_mult"] * d, dtype=torch.bool), 0.7)
    report(self_u == 0.0 and seed_u < 0.6 and rnd_u > 0.9,
           f"cosine matching: self {self_u:.2f}  seed 0 vs 1 {seed_u:.2f}  vs random dictionary {rnd_u:.2f}")

    cu_self = unmatched_corr(f0, f0, a0, a0, 0.6)
    perm = torch.randperm(len(f0))
    cu_shuf = unmatched_corr(f0, f0[perm], a0, a0, 0.6)
    report(cu_self == 0.0 and cu_shuf > 0.9, f"correlation matching: self {cu_self:.2f}  shuffled pixels {cu_shuf:.2f}")

    # site B: half of the true features replaced by new ones
    D2 = D.clone()
    D2[: m // 2] = F_norm(torch.randn(m // 2, d))
    acts_tr = {"A": synth(D, 20000, seed=2), "B": synth(D2, 20000, seed=3)}
    acts_ev = {"A": synth(D, 4000, seed=4), "B": synth(D2, 4000, seed=5)}
    res = analyse(acts_tr, acts_ev, [("A", "B")], cfg=TEST, log=lambda s: None)
    p = res["pairs"]["A -> B"]
    floor = max(res["sites"]["A"]["seed_unmatched_mean"], res["sites"]["B"]["seed_unmatched_mean"])
    report(p["born_mean"] > floor + 0.15 and p["vanished_mean"] > floor + 0.15,
           f"half the features swapped: born {p['born_mean']:.2f}  vanished {p['vanished_mean']:.2f}  seed floor {floor:.2f}")
    res0 = analyse({"A": acts_tr["A"], "A2": synth(D, 20000, seed=6)}, {"A": acts_ev["A"], "A2": acts_ev["A"]},
                   [("A", "A2")], cfg=TEST, log=lambda s: None)
    p0 = res0["pairs"]["A -> A2"]
    report(p0["born_mean"] < floor + 0.15, f"same features at both sites: born {p0['born_mean']:.2f} (near the floor {floor:.2f})")

    torch.manual_seed(0)
    cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 64, "n_head": 4, "d_ff": 128})
    model = swap_ffn(PixelLM(cfg), "swiglu+peel+qbyte").eval()
    with torch.no_grad():                       # trained models observe at full strength
        for b in model.blocks:
            b.obs_strength.fill_(3.0); b.in_strength.fill_(3.0)
    ps, rs = peel_sites(model), resid_sites(model)
    px = [torch.randint(0, 256, (2, 40, 3)) for _ in range(3)]
    acts = collect(model, {**ps, **rs}, px)
    shapes = {k: tuple(v.shape) for k, v in acts.items()}
    good = len(ps) == 8 and len(rs) == 4 and all(s == (240, 64) for s in shapes.values())
    report(good, f"peel model: {len(ps)} peel sites + {len(rs)} residual sites, each {shapes['L0.before']}")
    diff = (acts["L1.after"] - acts["L1.before"]).abs().mean().item()
    report(diff > 1e-3, f"the peel changes the residual: mean |after - before| at L1 = {diff:.3f}")
    try:
        peel_sites(swap_ffn(PixelLM(cfg), "swiglu+qbyte"))
        report(False, "a model without peel is refused")
    except ValueError:
        report(True, "a model without peel is refused")
    print("ALL OK" if OK else "FAILED")
