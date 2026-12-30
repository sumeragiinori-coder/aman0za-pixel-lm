"""Idea 180: sparse autoencoders (SAE) as a ruler for the observation series (CPU).

Take the residual stream of a saved model at named sites, fit SAEs (dictionary = 8 x width,
ReLU, L1 on f * |decoder column|, Bricken et al. 2023), and count which features appear or
vanish between two sites (e.g. before and after the peel observation of idea 57).

The rules are fixed in CFG before any result (idea 180):
  * main control: SAEs that differ only in the seed (same model, same site). The share of
    features without a partner between two seeds is the noise floor (Paulo & Belrose,
    arXiv:2501.16615, find only part of the features shared across seeds).
  * same model, two sites: partner = decoder cosine >= tau_cos
    two models: partner = activation correlation on the same held-out pixels >= tau_corr
  * only live features are counted (fire at least once on the held-out pixels); the share of
    dead features and the explained variance are recorded; an SAE with explained variance
    below ev_min is reported as unusable and not counted.

  python experiments/sae_probe.py --model ../models/_exp/swiglu_peel_qbyte.pt --sites peel
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CFG = {                      # fixed before results (idea 180, 2026-12-29)
    "dict_mult": 8,          # dictionary = 8 x width (256 -> 2048)
    "l1": None,              # on inputs scaled to mean |x|^2 = width; set by calibrate() on a
                             # model that is NOT studied (swiglu_qbyte@s1), then fixed here
    "lr": 1e-3, "steps": 4000, "batch": 1024,
    "l1_grid": (0.3, 1.0, 3.0),          # calibrate(): the largest l1 whose mean EV >= ev_calib
    "ev_calib": 0.85,
    "calib_model": "swiglu_qbyte@s1",    # a model that is not studied
    "seeds": (0, 1, 2),      # 3 SAEs per site -> 3 seed pairs for the noise floor
    "n_train_px": 200_000,   # activations from the first 99 % of the data
    "n_eval_px": 50_000,     # held-out: the last 1 %
    "tau_cos": 0.7, "tau_corr": 0.6,
    "ev_min": 0.80,
}


# ------------------------------------------------------------------------------------ SAE
class SAE(nn.Module):
    def __init__(self, d, m):
        super().__init__()
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.W_enc = nn.Parameter(torch.empty(m, d))
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.W_dec = nn.Parameter(torch.empty(d, m))
        nn.init.kaiming_uniform_(self.W_dec, a=5 ** 0.5)
        with torch.no_grad():
            self.W_dec /= self.W_dec.norm(dim=0, keepdim=True)
            self.W_enc.copy_(self.W_dec.t())

    def encode(self, x):
        return F.relu((x - self.b_dec) @ self.W_enc.t() + self.b_enc)

    def forward(self, x):
        f = self.encode(x)
        return f @ self.W_dec.t() + self.b_dec, f

    def dirs(self):
        """Unit decoder directions (m, d)."""
        return F.normalize(self.W_dec.t(), dim=-1)


def train_sae(X, seed, cfg=CFG):
    """X: (N, d) scaled activations. Returns the SAE and its training loss curve."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    d = X.shape[1]
    sae = SAE(d, cfg["dict_mult"] * d)
    with torch.no_grad():
        sae.b_dec.copy_(X.median(0).values)
    opt = torch.optim.Adam(sae.parameters(), lr=cfg["lr"])
    curve = []
    for step in range(cfg["steps"]):
        x = X[torch.randint(0, X.shape[0], (cfg["batch"],), generator=g)]
        xh, f = sae(x)
        mse = (xh - x).pow(2).sum(-1).mean()
        l1 = (f * sae.W_dec.norm(dim=0)).sum(-1).mean()
        loss = mse + cfg["l1"] * l1                             # mse summed over the d channels
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():                                  # keep decoder columns unit length
            sae.W_dec /= sae.W_dec.norm(dim=0, keepdim=True).clamp(min=1e-8)
        if step % 100 == 0 or step == cfg["steps"] - 1:
            curve.append(round(float(mse), 4))
    return sae.eval(), curve


@torch.no_grad()
def sae_stats(sae, X):
    xh, f = sae(X)
    ev = 1 - (xh - X).pow(2).sum() / (X - X.mean(0)).pow(2).sum()
    alive = (f > 0).any(0)
    return {"explained_variance": round(float(ev), 4), "l0": round(float((f > 0).float().sum(-1).mean()), 2),
            "dead_share": round(float(1 - alive.float().mean()), 4)}, alive, f


# ------------------------------------------------------------------------------- matching
@torch.no_grad()
def unmatched_cos(sa, sb, alive_a, alive_b, tau):
    """Share of live features of A with no live feature of B at decoder cosine >= tau."""
    da, db = sa.dirs()[alive_a], sb.dirs()[alive_b]
    if len(da) == 0 or len(db) == 0:
        return 1.0
    best = (da @ db.t()).max(1).values
    return float((best < tau).float().mean())


@torch.no_grad()
def unmatched_corr(fa, fb, alive_a, alive_b, tau):
    """Same with activation correlation on the same pixels (for two different models)."""
    a, b = fa[:, alive_a], fb[:, alive_b]
    if a.shape[1] == 0 or b.shape[1] == 0:
        return 1.0
    a = (a - a.mean(0)) / a.std(0).clamp(min=1e-8)
    b = (b - b.mean(0)) / b.std(0).clamp(min=1e-8)
    best = torch.cat([(a[:, i:i + 512].t() @ b / len(a)).max(1).values for i in range(0, a.shape[1], 512)])
    return float((best < tau).float().mean())


# ---------------------------------------------------------------------------- activations
def peel_sites(model):
    """For each PeelBlock i: 'L{i}.before' = its input, 'L{i}.after' = input of the inner block."""
    from experiments.blend_ffn import PeelBlock
    out = {}
    for i, b in enumerate(model.blocks):
        if isinstance(b, PeelBlock):
            out[f"L{i}.before"] = (b, "pre")
            out[f"L{i}.after"] = (b.blk, "pre")
    if not out:
        raise ValueError("no PeelBlock in this model")
    return out


def resid_sites(model):
    """Residual stream after every block: 'L{i}.post'."""
    return {f"L{i}.post": (b, "post") for i, b in enumerate(model.blocks)}


@torch.no_grad()
def collect(model, sites, windows):
    """Run the model on windows (iterable of (B, T, 3)); return site -> (N, d) float32."""
    bufs = {k: [] for k in sites}
    hooks = []
    for k, (mod, kind) in sites.items():
        if kind == "pre":
            hooks.append(mod.register_forward_pre_hook(lambda m, a, k=k: bufs[k].append(a[0].detach().float().reshape(-1, a[0].shape[-1]))))
        else:
            hooks.append(mod.register_forward_hook(lambda m, a, o, k=k: bufs[k].append(o.detach().float().reshape(-1, o.shape[-1]))))
    try:
        for px in windows:
            model.hidden(px)
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(v) for k, v in bufs.items()}


def data_windows(path, n_px, T, held_out, seed):
    px = np.memmap(path, dtype=np.uint8, mode="r")
    px = px[: len(px) // 3 * 3].reshape(-1, 3)
    cut = int(len(px) * 0.99)
    lo, hi = (cut, len(px) - T - 1) if held_out else (0, cut - T - 1)
    rng = np.random.default_rng(seed)
    B = 16
    for _ in range((n_px + B * T - 1) // (B * T)):
        idx = rng.integers(lo, hi, B)
        yield torch.as_tensor(np.stack([px[i:i + T] for i in idx]).astype(np.int64))


# ----------------------------------------------------------------------------------- run
def analyse(acts_train, acts_eval, pairs, cfg=CFG, log=print):
    """Fit cfg['seeds'] SAEs per site, then for each (a, b) site pair count unmatched features
    (born = in b without partner in a, vanished = in a without partner in b) next to the
    seed-vs-seed noise floor of each site."""
    res = {"cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}, "sites": {}, "pairs": {}}
    fitted = {}
    for site, X in acts_train.items():
        scale = (X.pow(2).sum(-1).mean() / X.shape[1]).sqrt()
        Xs, Es = X / scale, acts_eval[site] / scale
        runs = []
        for s in cfg["seeds"]:
            t0 = time.time()
            sae, curve = train_sae(Xs, s, cfg)
            st, alive, f = sae_stats(sae, Es)
            st.update(seed=s, seconds=round(time.time() - t0, 1), usable=st["explained_variance"] >= cfg["ev_min"])
            runs.append((sae, alive, st))
            log(f"  {site:10s} seed {s}: EV {st['explained_variance']:.3f}  L0 {st['l0']:.1f}  dead {st['dead_share']:.3f}  ({st['seconds']}s)")
        floor = [unmatched_cos(runs[i][0], runs[j][0], runs[i][1], runs[j][1], cfg["tau_cos"])
                 for i in range(len(runs)) for j in range(len(runs)) if i != j]
        res["sites"][site] = {"scale": float(scale), "runs": [r[2] for r in runs],
                              "seed_unmatched": [round(v, 4) for v in floor],
                              "seed_unmatched_mean": round(float(np.mean(floor)), 4),
                              "seed_unmatched_sd": round(float(np.std(floor, ddof=1)), 4) if len(floor) > 1 else 0.0}
        fitted[site] = runs
        log(f"  {site:10s} seed-vs-seed unmatched {np.mean(floor):.3f} +- {np.std(floor, ddof=1) if len(floor) > 1 else 0:.3f}")
    for a, b in pairs:
        born = [unmatched_cos(fitted[b][i][0], fitted[a][i][0], fitted[b][i][1], fitted[a][i][1], cfg["tau_cos"])
                for i in range(len(cfg["seeds"]))]
        gone = [unmatched_cos(fitted[a][i][0], fitted[b][i][0], fitted[a][i][1], fitted[b][i][1], cfg["tau_cos"])
                for i in range(len(cfg["seeds"]))]
        res["pairs"][f"{a} -> {b}"] = {"born": [round(v, 4) for v in born], "vanished": [round(v, 4) for v in gone],
                                       "born_mean": round(float(np.mean(born)), 4),
                                       "vanished_mean": round(float(np.mean(gone)), 4)}
        log(f"  {a} -> {b}: born {np.mean(born):.3f}  vanished {np.mean(gone):.3f}")
    return res


CALIB = Path(__file__).parent / "results" / "sae_calibration.json"


def calibrate(acts_train, acts_eval, cfg=CFG, log=print):
    """Pick l1 on a model that is not studied: the largest of l1_grid whose mean explained
    variance over the sites (seed 0) is >= ev_calib; then every later run uses it."""
    rows = []
    for l1 in cfg["l1_grid"]:
        evs, l0s = [], []
        for site, X in acts_train.items():
            scale = (X.pow(2).sum(-1).mean() / X.shape[1]).sqrt()
            sae, _ = train_sae(X / scale, 0, {**cfg, "l1": l1})
            st, _, _ = sae_stats(sae, acts_eval[site] / scale)
            evs.append(st["explained_variance"]); l0s.append(st["l0"])
            log(f"  l1 {l1}: {site:8s} EV {st['explained_variance']:.3f}  L0 {st['l0']:.1f}  dead {st['dead_share']:.3f}")
        rows.append({"l1": l1, "ev_mean": round(float(np.mean(evs)), 4), "l0_mean": round(float(np.mean(l0s)), 2)})
    ok = [r for r in rows if r["ev_mean"] >= cfg["ev_calib"]]
    pick = max(ok, key=lambda r: r["l1"])["l1"] if ok else min(cfg["l1_grid"])
    return {"l1": pick, "grid": rows, "rule": f"largest l1 with mean EV >= {cfg['ev_calib']}"}


def main():
    from experiments.recall_probe import load_model
    from paths import DATASETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sites", choices=("peel", "resid"), default="peel")
    ap.add_argument("--data", default=None)
    ap.add_argument("--len", type=int, default=256)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--calibrate", action="store_true",
                    help="pick l1 on --model (must be CFG['calib_model']) and write results/sae_calibration.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.calibrate and Path(a.model).stem != CFG["calib_model"]:
        sys.exit(f"calibrate on {CFG['calib_model']} only (a model that is not studied)")
    if not a.calibrate:
        if not CALIB.exists():
            sys.exit(f"no {CALIB.name}: run --calibrate on {CFG['calib_model']} first")
        CFG["l1"] = json.loads(CALIB.read_text(encoding="utf-8"))["l1"]
    model, st = load_model(a.model)
    sites = resid_sites(model) if (a.calibrate or a.sites == "resid") else peel_sites(model)
    data = Path(a.data) if a.data else DATASETS / "main" / "pretrain.bin"
    t0 = time.time()
    tr = collect(model, sites, data_windows(data, CFG["n_train_px"], a.len, False, 0))
    ev = collect(model, sites, data_windows(data, CFG["n_eval_px"], a.len, True, 1))
    print(f"activations: {len(next(iter(tr.values())))} train / {len(next(iter(ev.values())))} held-out pixels per site"
          f" ({time.time() - t0:.0f}s)", flush=True)
    if a.calibrate:
        cal = calibrate(tr, ev, log=lambda s: print(s, flush=True))
        cal.update(model=str(a.model), date=time.strftime("%Y-%m-%d %H:%M"))
        CALIB.write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"l1 = {cal['l1']} -> {CALIB}")
        return
    pairs = [(f"L{i}.before", f"L{i}.after") for i in range(len(model.blocks))] if a.sites == "peel" else \
            [(f"L{i}.post", f"L{i + 1}.post") for i in range(len(model.blocks) - 1)]
    res = analyse(tr, ev, pairs, log=lambda s: print(s, flush=True))
    res.update(model=str(a.model), kind=st["kind"], sites_kind=a.sites)
    out = Path(a.out) if a.out else Path(__file__).parent / "results" / f"sae_{Path(a.model).stem}_{a.sites}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
