"""Analysis tools from the ledger.

  interactions  (案42) read every results file and measure how two parts interact:
                I(A,B) = bpb(base+A+B) - bpb(base+A) - bpb(base+B) + bpb(base)
                (0 = the effects simply add; < 0 = they help each other;
                 > 0 = they get in each other's way). Like reading an interference
                fringe: the cross term is what the parts do TOGETHER.
  quantum       (案43, 63, 65) load the trained models saved by the night runs
                (models/_exp/*.pt, kinds with qbyte), feed held-out text and read the
                8-qubit states of every colour channel:
                  - tomography (案43): the average state rho = E|psi><psi| over many
                    pixels; its effective rank exp(S(rho)) = how many of the 256
                    dimensions the model really uses
                  - Bell / CHSH (案65): for every pair of qubits the largest CHSH
                    value of the two-qubit state (Horodecki criterion, maximised over
                    all measurement directions): > 2 = correlations no classical
                    local model can give (max 2*sqrt(2))
                  - no-signalling (案63): measuring one qubit (not reading the result)
                    must not change the state of any other qubit; the largest change
                    found is reported (should be ~1e-7)
Run:
  python experiments/analyze.py interactions
  python experiments/analyze.py quantum [--fake]     (--fake: untrained model, for testing)
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from experiments.blend_ffn import KINDS, QubitByteHead, parse_spec, swap_ffn  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
EXP = APP.parent / "models" / "_exp"


# ------------------------------------------------------------------ 案42
def load_all():
    """kind -> mean eval bpb over all seeds ("spec@s1" runs are averaged in)."""
    acc = {}
    for f in sorted(glob.glob(str(RESULTS / "blend_*.json"))):
        for r in json.loads(Path(f).read_text(encoding="utf-8")).get("results", []):
            if "error" in r or "final_eval_bpb" not in r or "~" in r["kind"]:   # "~muon": optimizer runs
                continue
            base, opts = parse_spec(r["kind"])
            acc.setdefault((base, frozenset(opts)), []).append(r["final_eval_bpb"])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def load_seeds():
    """(base, parts) -> {seed: eval bpb}"""
    acc = {}
    for f in sorted(glob.glob(str(RESULTS / "blend_*.json"))):
        for r in json.loads(Path(f).read_text(encoding="utf-8")).get("results", []):
            if "error" in r or "final_eval_bpb" not in r or "~" in r["kind"]:   # "~muon": optimizer runs
                continue
            base, opts = parse_spec(r["kind"])
            seed = int(r["kind"].rpartition("@s")[2]) if "@s" in r["kind"] else 0
            acc.setdefault((base, frozenset(opts)), {})[seed] = r["final_eval_bpb"]
    return acc


def interactions():
    """I(A, B), averaged over the seeds that all four kinds share. Mixing a one-seed kind
    with a three-seed mean would add the seed effect to I."""
    res = load_seeds()
    rows = []
    for (base, opts), v in res.items():
        if len(opts) < 2:
            continue
        for a, b in itertools.combinations(sorted(opts), 2):
            rest = opts - {a, b}
            k0, ka, kb = (base, frozenset(rest)), (base, frozenset(rest | {a})), (base, frozenset(rest | {b}))
            if all(k in res for k in (k0, ka, kb)):
                seeds = set(v) & set(res[ka]) & set(res[kb]) & set(res[k0])
                if not seeds:
                    continue
                m = lambda d: sum(d[s] for s in seeds) / len(seeds)
                I = m(v) - m(res[ka]) - m(res[kb]) + m(res[k0])
                rows.append({"kind": "+".join([base] + sorted(opts)), "A": a, "B": b,
                             "context": "+".join([base] + sorted(rest)), "interaction": round(I, 4),
                             "seeds": sorted(seeds),
                             "bpb": m(v), "bpb_A": m(res[ka]), "bpb_B": m(res[kb]), "bpb_context": m(res[k0])})
    rows.sort(key=lambda r: r["interaction"])
    out = RESULTS / "interactions.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rows)} pairs  (negative = the two parts help each other)")
    for r in rows:
        print(f"{r['interaction']:+.4f}  {r['A']:>12s} x {r['B']:<12s} in {r['context']}")
    print("saved ->", out)
    return rows


# ------------------------------------------------------------------ 案43 63 65
PAULI = [torch.tensor(m, dtype=torch.complex128) for m in
         ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]


def reduced(psi, w, keep, nq):
    """psi: (N, B, 2**nq), w: (N, B) -> density matrix of the qubits in `keep` averaged over N."""
    N, B = psi.shape[:2]
    t = psi.reshape(N, B, *([2] * nq)).to(torch.complex128)
    other = [q for q in range(nq) if q not in keep]
    perm = [0, 1] + [2 + q for q in keep] + [2 + q for q in other]
    t = t.permute(*perm).reshape(N, B, 2 ** len(keep), -1)
    rho = torch.einsum("nbik,nbjk->nbij", t, t.conj())
    return (rho * w[:, :, None, None].to(torch.complex128)).sum(1)          # (N, d, d)


def chsh_max(rho2):
    """largest CHSH value of a two-qubit state (Horodecki): 2*sqrt(m1 + m2)."""
    T = torch.zeros(3, 3, dtype=torch.float64)
    for i in range(3):
        for j in range(3):
            T[i, j] = torch.trace(rho2 @ torch.kron(PAULI[i], PAULI[j])).real
    ev = torch.linalg.eigvalsh(T.T @ T)
    return 2 * math.sqrt(max(0.0, float(ev[-1] + ev[-2])))


def entropy_bits(rho):
    ev = torch.linalg.eigvalsh(rho).real.clamp(min=1e-15)
    return float(-(ev * torch.log2(ev)).sum())


def head_states(head, z):
    with torch.no_grad():
        psi, w = head.circuit(z.float())
    return psi, w


def quantum(fake=False, n_windows=8, T=256, max_pixels=512):
    files = sorted(EXP.glob("*.pt")) if not fake else [None]
    if not files:
        print("no saved models in", EXP)
        return []
    data = np.fromfile(APP.parent / "datasets/main/pretrain.bin", dtype=np.uint8).reshape(-1, 3)
    n_train = int(len(data) * 0.99)
    starts = np.random.default_rng(7).integers(n_train, len(data) - T - 1, n_windows)
    px = torch.from_numpy(np.stack([data[s:s + T] for s in starts]).astype(np.int64))
    report = []
    for f in files:
        if fake:
            kind = "swiglu+qbyte"
            cfg = PixelLMConfig(**PRESETS["tiny"])
            m = swap_ffn(PixelLM(cfg), kind)
            with torch.no_grad():
                for hd in m.decoder.heads:
                    hd.enc.weight.normal_(std=0.3)
        else:
            ck = torch.load(f, map_location="cpu", weights_only=True)
            kind = ck["kind"]
            cfg = PixelLMConfig(**PRESETS[ck.get("preset", "tiny")])
            m = swap_ffn(PixelLM(cfg), kind)
            m.load_state_dict(ck["state_dict"])
            bad = [k for k, v in ck["state_dict"].items() if v.is_floating_point() and not torch.isfinite(v).all()]
            if bad:                     # diverged runs (2026-12-28: arch_mingru) have nan weights; eigh fails on them
                print(f"  skip {kind}: {len(bad)} tensors are not finite (the run diverged)", flush=True)
                report.append({"kind": kind, "skipped": "weights not finite (diverged)", "channels": []})
                continue
        m.eval()
        dec = m.decoder
        with torch.no_grad():
            h = m.hidden(px[:, :-1])
            target = px[:, 1:]
        rep = {"kind": kind, "channels": []}
        for c, name in enumerate("RGB"):
            head = dec.heads[c]
            if not isinstance(head, QubitByteHead):
                rep["channels"].append({"channel": name, "quantum": False})
                continue
            z = h
            for j in range(c):
                z = z + dec.cond(target[..., j] + 256 * j)
            z = dec.outn[c](z + dec.mlps[c](dec.norms[c](z)))
            z = z.reshape(-1, z.shape[-1])[:max_pixels]
            psi, w = head_states(head, z)
            nq = head.nq
            # 案43 tomography: average state over pixels
            rho_avg = reduced(psi, w, list(range(min(nq, 8))), nq).mean(0)
            S = entropy_bits(rho_avg)
            # 案65 CHSH for every pair of byte qubits (per pixel, then averaged / max)
            chsh = {}
            sub = slice(0, min(64, psi.shape[0]))
            for a, b in itertools.combinations(range(8), 2):
                r2 = reduced(psi[sub], w[sub], [a, b], nq)
                vals = [chsh_max(r2[i]) for i in range(r2.shape[0])]
                chsh[f"{a}-{b}"] = (float(np.mean(vals)), float(np.max(vals)))
            best = max(chsh.items(), key=lambda kv: kv[1][1])
            # 案63 no-signalling: dephase qubit a (not read) -> others' state unchanged?
            gap = 0.0
            for a in range(8):
                Za = head._z(psi[sub], a)
                psi2 = torch.cat([psi[sub], Za], 1)
                w2 = torch.cat([w[sub] / 2, w[sub] / 2], 1)
                for b in range(8):
                    if b == a:
                        continue
                    r_before = reduced(psi[sub], w[sub], [b], nq)
                    r_after = reduced(psi2, w2, [b], nq)
                    gap = max(gap, float((r_before - r_after).abs().max()))
            ch = {"channel": name, "quantum": True, "gate": round(float(head.gate), 4),
                  "tomography_entropy_bits": round(S, 3), "effective_rank_of_256": round(2 ** S, 1),
                  "chsh_best_pair": best[0], "chsh_best_mean_max": [round(v, 3) for v in best[1]],
                  "pairs_violating_bell_(max>2)": sum(1 for v in chsh.values() if v[1] > 2.0),
                  "no_signalling_largest_change": f"{gap:.1e}"}
            rep["channels"].append(ch)
        report.append(rep)
        print(json.dumps(rep, ensure_ascii=False))
    if not fake:
        (RESULTS / "quantum_analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


# ------------------------------------------------------------------ 案71 (idea by 皇杞 禱璃)
def pancharatnam(states):
    """discrete Berry (Pancharatnam) phase of a sequence of pure states, closed
    back to the first one: Phi = -arg prod <psi_k|psi_k+1>. Gauge invariant
    (does not depend on the global phase of any single state)."""
    s = states / states.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    nxt = torch.roll(s, -1, dims=0)
    ov = (s.conj() * nxt).sum(-1)                                  # (K,)
    return float(-torch.angle(torch.prod(ov))), float(ov.abs().min())


def geometry(fake=False, n_windows=6, T=200, K=12):
    """案71: traces of a Berry phase and of anyon-like braiding in the trained
    quantum parts.
      Berry: along the text, the 8-qubit output state of the R channel (qbyte) and
        the memory state of the quantum recurrent layer (arch_qrnn) are pure states;
        for windows of K consecutive pixels the Pancharatnam phase is computed.
        A geometric phase that is systematically non-zero (and different from the
        same windows with shuffled pixels) is a trace of a curved state space.
      Braiding: for two consecutive pixels a, b with step unitaries U_a, U_b of the
        recurrent memory, the exchange amplitude E = <psi| (U_a U_b)^dag U_b U_a |psi>
        tells what swapping the order does: |E| ~ 1 with a fixed phase = an
        abelian-anyon-like exchange phase; |E| < 1 = the order matters as a whole
        operator (non-abelian-like)."""
    files = sorted(EXP.glob("*.pt")) if not fake else [None, None]
    data = np.fromfile(APP.parent / "datasets/main/pretrain.bin", dtype=np.uint8).reshape(-1, 3)
    n_train = int(len(data) * 0.99)
    starts = np.random.default_rng(11).integers(n_train, len(data) - T - 1, n_windows)
    px = torch.from_numpy(np.stack([data[s:s + T] for s in starts]).astype(np.int64))
    out = []
    for fi, f in enumerate(files):
        if fake:
            kind = ["swiglu+qbyte", "swiglu+arch_qrnn+qbyte"][fi]
            m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), kind)
            with torch.no_grad():
                for p_ in m.parameters():
                    if p_.abs().max() == 0:
                        p_.normal_(0, 0.2)
                for hd in m.decoder.heads:
                    if hasattr(hd, "enc"):
                        hd.enc.weight.normal_(std=0.3)
        else:
            ck = torch.load(f, map_location="cpu", weights_only=True)
            kind = ck["kind"]
            m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS[ck.get("preset", "tiny")])), kind)
            m.load_state_dict(ck["state_dict"])
        m.eval()
        rep = {"kind": kind}
        with torch.no_grad():
            h = m.hidden(px)
            head = m.decoder.heads[0]
            if isinstance(head, QubitByteHead) and not head.modes and not head.n_link:
                z = m.decoder.outn[0](h + m.decoder.mlps[0](m.decoder.norms[0](h)))
                psi, w = head.circuit(z)
                psi = psi[:, 0].view(px.shape[0], T, -1)
                ph, sh = [], []
                g = torch.Generator().manual_seed(0)
                for b in range(px.shape[0]):
                    for s0 in range(0, T - K, K):
                        ph.append(pancharatnam(psi[b, s0:s0 + K])[0])
                        idx = torch.randperm(T, generator=g)[:K]
                        sh.append(pancharatnam(psi[b, idx])[0])
                ph, sh = np.abs(ph), np.abs(sh)
                rep["berry_qbyte_R"] = {"windows": len(ph), "mean_abs_phase": round(float(ph.mean()), 4),
                                        "share_abs_gt_0.1": round(float((ph > 0.1).mean()), 3),
                                        "shuffled_mean_abs_phase": round(float(sh.mean()), 4)}
            qr = [b.blk if hasattr(b, "blk") else b for b in m.blocks]
            mixers = []
            for b in m.blocks:
                x_ = b
                while hasattr(x_, "blk"):
                    x_ = x_.blk
                if type(x_.attn).__name__ == "QRNN":
                    mixers.append(x_.attn)
            if mixers:
                # inputs of the first quantum recurrent layer
                off = torch.arange(3) * 256
                x0 = m.embed(px + off).sum(2)
                blk0 = m.blocks[0]
                while hasattr(blk0, "blk"):
                    blk0 = blk0.blk
                qr0 = mixers[0]
                U = qr0.step_unitaries(blk0.n1(x0))                           # (B, T, H, D, D)
                Bn, Tn, H, D, _ = U.shape
                psi = torch.zeros(Bn, H, D, dtype=torch.complex64)
                psi[..., 0] = 1
                states = []
                for t in range(Tn):
                    states.append(psi)
                    psi = (U[:, t] @ psi[..., None]).squeeze(-1)
                st = torch.stack(states, 1)                                   # (B, T, H, D)
                ph, ex_abs, ex_ph = [], [], []
                for b in range(Bn):
                    for hh in range(H):
                        for s0 in range(0, Tn - K, K):
                            ph.append(abs(pancharatnam(st[b, s0:s0 + K, hh])[0]))
                        for t in range(1, Tn - 1, 7):
                            Ua, Ub, v = U[b, t, hh], U[b, t + 1, hh], st[b, t, hh]
                            ab, ba = Ub @ (Ua @ v), Ua @ (Ub @ v)                # a then b / b then a
                            E = (ab.conj() * ba).sum()
                            ex_abs.append(float(E.abs()))
                            ex_ph.append(float(torch.angle(E)))
                ph, ex_abs, ex_ph = np.array(ph), np.array(ex_abs), np.array(ex_ph)
                hist = np.histogram(ex_ph, bins=8, range=(-math.pi, math.pi))[0].tolist()
                rep["berry_qrnn_memory"] = {"windows": len(ph), "mean_abs_phase": round(float(ph.mean()), 4),
                                            "share_abs_gt_0.1": round(float((ph > 0.1).mean()), 3)}
                rep["braiding_qrnn_exchange"] = {"pairs": len(ex_abs), "mean_abs_E": round(float(ex_abs.mean()), 4),
                                                 "share_abs_E_gt_0.99": round(float((ex_abs > 0.99).mean()), 3),
                                                 "exchange_phase_histogram_8bins_-pi..pi": hist}
        out.append(rep)
        print(json.dumps(rep, ensure_ascii=False))
    if not fake:
        (RESULTS / "geometry_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["interactions", "quantum", "geometry"])
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    {"interactions": lambda: interactions(), "quantum": lambda: quantum(fake=a.fake),
     "geometry": lambda: geometry(fake=a.fake)}[a.what]()
