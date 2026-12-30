"""CPU checks for spec_decode.py (idea 176, speculative decoding).

1. the per-channel rule gives exactly p (closed form, random p and q)
2. temperature 0: spec_stream gives the same pixels as PixelLM.stream (plain Attention with
   k/v cutting; qbyte exit; a recurrent mixer and a two-pass part through the cache copy;
   crossing the context limit), with drafts rejected and with drafts partly kept
3. temperature 1, top-k 3: the distribution of the 2nd and 3rd pixel (both drafted) matches
   the exact one as closely as plain sampling does, with drafts both kept and rejected
4. when drafts are right part of the time, fewer forward passes than pixels
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.arch_mixers2 import apply_arch2  # noqa: E402
from experiments.arch_model2 import apply_model2  # noqa: E402
from experiments.blend_ffn import swap_ffn  # noqa: E402
from experiments.spec_decode import (DraftHeads, accept_channel, channel_probs, self_distill_pixels,  # noqa: E402
                                     spec_stream, train_draft_heads)
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402

OK = True


def report(good, msg):
    global OK
    OK &= bool(good)
    print(f"{'OK ' if good else 'NG '} {msg}", flush=True)


def make(base="swiglu", arch=None, extra=(), max_pixels=512, sharp=None, seed=0, weak=None):
    torch.manual_seed(seed)
    cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192,
                           "max_pixels": max_pixels, "dropout": 0.0})
    m = swap_ffn(PixelLM(cfg), base)
    apply_arch2(m, ({arch} if arch else set()) | set(extra))
    apply_model2(m, set(extra))
    if weak is not None:  # input matters only a little, so a draft is right part of the time
        with torch.no_grad():
            m.embed.weight.mul_(weak)
    if sharp:  # wide margins so float noise (1e-6) between one-pass and batched hidden never flips argmax
        orig = m.decoder.channel_logits
        m.decoder.channel_logits = lambda h, c, prev=None, _o=orig: sharp * _o(h, c, prev)
    return m.eval()


def check_rule():
    g = torch.Generator().manual_seed(3)
    worst = 0.0
    for _ in range(200):
        V = 7
        p = torch.rand(V, generator=g) ** 3
        q = torch.rand(V, generator=g) ** 3
        p[torch.rand(V, generator=g) < 0.3] = 0
        q[torch.rand(V, generator=g) < 0.2] = 0
        p, q = p / p.sum(), (q + 1e-12) / (q + 1e-12).sum()
        out = torch.zeros(V, dtype=torch.float64)
        for x in range(V):
            a = min(1.0, float(p[x] / q[x]))              # P(kept | x) for u ~ U[0, 1)
            _, res = accept_channel(p, q, x, 0.0)
            out[x] += q[x] * a
            out += q[x] * (1 - a) * res.double()
        worst = max(worst, (out - p.double()).abs().max().item())
    report(worst < 1e-6, f"rule: kept + residual == p over 200 random (p, q)   max|diff| {worst:.1e}")


def trained_heads(m, n=3, steps=150):
    torch.manual_seed(5)
    prompts = [torch.randint(0, 256, (12, 3)).tolist() for _ in range(24)]
    data = self_distill_pixels(m, prompts, n_new=48)
    heads = DraftHeads(m.cfg.d_model, n)
    batches = [data[i:i + 8] for i in range(0, len(data), 8)]
    losses = train_draft_heads(m, heads, batches, steps=steps)
    return heads, losses


def check_greedy(name, m, heads, n_new=80, prompt_len=20, mixed=False):
    torch.manual_seed(11)
    pr = torch.randint(0, 256, (prompt_len, 3)).tolist()
    ref = [tuple(int(v) for v in p) for p in m.stream(pr, max_new_pixels=n_new, temperature=0, stop=())]
    st = {}
    got = [tuple(int(v) for v in p) for p in spec_stream(m, heads, pr, max_new_pixels=n_new,
                                                          temperature=0, stop=(), stats=st)]
    same = got == ref
    first = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), None)
    report(same, f"greedy == stream  {name:38s} {len(got)} px  steps {st['steps']:3d}"
                 f"  kept {st['kept']}/{st['drafted']}" + ("" if same else f"  first diff at {first}"))
    if mixed:
        report(0 < st["kept"] < st["drafted"] and st["steps"] < n_new,
               f"  drafts both kept and rejected, {st['steps']} forward passes for {n_new} pixels")
    return st


def exact_marginals(m, pr, temperature, top_k, top_p):
    """Exact P(pixel 2) and P(pixel 3) by enumerating pixels 1 and 2 over the top-k support."""
    def dist(ctx):
        h = m.hidden(torch.as_tensor(ctx)[None])[0, -1:]
        out = {}

        def rec(prev, pr_):
            c = len(prev)
            if c == 3:
                out[tuple(prev)] = pr_
                return
            pv = torch.as_tensor([prev], dtype=torch.long).reshape(1, c)
            p = channel_probs(m, h, c, pv, temperature, top_k, top_p)[0]
            for v in torch.nonzero(p).flatten().tolist():
                rec(prev + [v], pr_ * float(p[v]))
        rec([], 1.0)
        return out
    with torch.no_grad():
        d1 = dist(pr)
        m2, m3 = {}, {}
        for a, pa in d1.items():
            d2 = dist(pr + [list(a)])
            for b, pb in d2.items():
                m2[b] = m2.get(b, 0.0) + pa * pb
                d3 = dist(pr + [list(a), list(b)])
                for c, pc in d3.items():
                    m3[c] = m3.get(c, 0.0) + pa * pb * pc
    return m2, m3


def tv(emp, exact, N):
    keys = set(emp) | set(exact)
    return 0.5 * sum(abs(emp.get(k, 0) / N - exact.get(k, 0.0)) for k in keys)


def check_distribution(m, heads, N=3000):
    temperature, top_k, top_p = 1.0, 3, 1.0
    torch.manual_seed(21)
    pr = torch.randint(0, 256, (10, 3)).tolist()
    m2, m3 = exact_marginals(m, pr, temperature, top_k, top_p)
    res = {}
    for name in ("stream", "spec"):
        st = {}
        torch.manual_seed(100)
        g = torch.Generator().manual_seed(100)
        c2, c3 = {}, {}
        for _ in range(N):
            if name == "stream":
                run = m.stream(pr, max_new_pixels=3, temperature=temperature, top_k=top_k, top_p=top_p, stop=())
            else:
                run = spec_stream(m, heads, pr, max_new_pixels=3, temperature=temperature, top_k=top_k,
                                  top_p=top_p, stop=(), generator=g, stats=st)
            px = [tuple(int(v) for v in p) for p in run]
            c2[px[1]] = c2.get(px[1], 0) + 1
            c3[px[2]] = c3.get(px[2], 0) + 1
        res[name] = (tv(c2, m2, N), tv(c3, m3, N), dict(st))
    (s2, s3, _), (p2, p3, st) = res["stream"], res["spec"]
    # sampling noise of a TV estimate is ~ sqrt(bins / N) / 2; allow spec 1.6x plain + 0.02
    good = p2 < 1.6 * s2 + 0.02 and p3 < 1.6 * s3 + 0.02
    report(good, f"T=1 top-k 3, N={N}: TV to exact  pixel2 stream {s2:.3f} spec {p2:.3f}"
                 f"  pixel3 stream {s3:.3f} spec {p3:.3f}  ({len(m2)} / {len(m3)} bins)")
    report(0 < st["kept"] < st["drafted"], f"  drafts were both kept and rejected: kept {st['kept']}/{st['drafted']}")


if __name__ == "__main__":
    check_rule()
    # random tiny models: their next pixel is hard to guess two ahead, so drafts are rejected;
    # this tries the rejection path and head training
    m = make(sharp=30.0)
    ht, losses = trained_heads(m)
    report(losses[-1] < losses[0], f"draft heads learn: loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    check_greedy("swiglu, untrained heads", m, DraftHeads(m.cfg.d_model, 3))
    check_greedy("swiglu, trained heads", m, ht)
    # weak-input models (embedding x 0.05): drafts are right part of the time -> both paths
    # (the recurrent arch_bloch still follows its last inputs closely even at x 0.002, so it is
    #  checked for equality only, plus x 0 where every draft is kept; the cache-copy path with
    #  mixed kept/rejected drafts is tried by surprise)
    for name, kw, n_new, weak, mixed in (
            ("swiglu, weak input", {}, 80, 0.05, True),
            ("swiglu, weak input, context limit 48", {"max_pixels": 48}, 120, 0.05, True),
            ("swiglu+qbyte, weak input", {"base": "swiglu+qbyte"}, 80, 0.05, True),
            ("arch_bloch (cache copy), weak", {"arch": "arch_bloch"}, 80, 0.05, False),
            ("arch_bloch (cache copy), no input", {"arch": "arch_bloch"}, 80, 0.0, False),
            ("surprise (two-pass, cache copy), weak", {"extra": ("surprise",)}, 80, 0.05, True)):
        mw = make(sharp=30.0, weak=weak, **kw)
        check_greedy(name, mw, DraftHeads(mw.cfg.d_model, 3), n_new=n_new, mixed=mixed)
    md = make(weak=0.1, seed=1)
    check_distribution(md, DraftHeads(md.cfg.d_model, 3))
    print("ALL OK" if OK else "FAILED")
