"""CPU checks for ideas_obs.py with every gate turned ON (random, non-zero): finite loss
and gradients, gradient reaches the gates, no future leak, token-by-token decode equals
the full pass, and the parts change the output once their gates are open.
Run: python experiments/test_obs.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.blend_ffn import swap_ffn  # noqa: E402
from experiments.ideas_obs import wall_probe  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402

KINDS = ["swiglu+shave", "swiglu+wall", "swiglu+afterimage", "swiglu+afterimage_fast",
         "swiglu+afterimage_shuf", "swiglu+entburst", "swiglu+entburst_keep", "swiglu+worlds",
         "swiglu+worlds_mean", "swiglu+unitop", "swiglu+unitop_fixed", "swiglu+unitop_mean",
         "swiglu+wall+unitop+qbyte", "swiglu+unitlib", "swiglu+entburst_noise", "swiglu+mps", "swiglu+mps_diag"]


def build(kind):
    torch.manual_seed(0)
    cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192})
    return swap_ffn(PixelLM(cfg), kind)


def check(kind):
    m = build(kind)
    px = torch.randint(0, 256, (2, 41, 3))
    m.eval()
    with torch.no_grad():
        h_closed = m.hidden(px)
        g = torch.Generator().manual_seed(1)
        for name, p in m.named_parameters():          # open every gate / weight a little
            p.add_(0.05 * torch.randn(p.shape, generator=g))
        h_open = m.hidden(px)
    moved = (h_open - h_closed).abs().max().item()
    m.train()
    loss = m(px)
    loss.backward()
    ok_grad = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    new = [n for n, p in m.named_parameters() if any(k in n for k in
           (".W.", ".Wm.", ".Ws.", ".W1.", ".a", ".s", "flow", "wall.W", "order", "eps_logit", "lam_logit", "sel1", "sel2", "box", ".A", "phi"))]
    # the controls leave some parts unused on purpose (kept so the parameter counts match)
    unused = {"afterimage_fast": ("eps_logit", "Ws."), "entburst_keep": (".W.",),
              "unitop_fixed": ("order",), "unitop_mean": ("order",)}.get(kind.split("+")[1], ())
    no_grad = [n for n, p in m.named_parameters() if n in new and not any(u in n for u in unused)
               and (p.grad is None or p.grad.abs().sum() == 0)]
    m.eval()
    with torch.no_grad():
        h1 = m.hidden(px)
        px2 = px.clone()
        px2[:, 25:] = torch.randint(0, 256, px2[:, 25:].shape)
        h2 = m.hidden(px2)
        leak = (h1[:, :25] - h2[:, :25]).abs().max().item()
        caches = [dict() for _ in m.blocks]
        hs = [m.hidden(px[:, :11], caches, 0)]
        for t in range(11, 41):
            hs.append(m.hidden(px[:, t:t + 1], caches, t))
        inc = (torch.cat(hs, 1) - h1).abs().max().item()
    good = torch.isfinite(loss).item() and ok_grad and leak < 1e-5 and inc < 1e-4 and moved > 1e-4 and not no_grad
    print(f"{'OK ' if good else 'NG '} {kind:30s} loss {loss.item():.3f} leak {leak:.1e} decode {inc:.1e}"
          f" moved {moved:.1e}" + (f" no-grad {no_grad}" if no_grad else ""), flush=True)
    return good


if __name__ == "__main__":
    bad = [k for k in KINDS if not check(k)]
    m = build("swiglu+wall")
    with torch.no_grad():
        m.wall.W.weight.normal_(0, 0.5)
        m.wall.lam_logit.fill_(3.0)
    r = wall_probe(m, torch.randint(0, 256, (2, 30, 3)), t0=10)
    ok = len(r["after_t0_seen"]) == 20 and r["after_t0_seen"][0] > 0 and r["after_t0_random"][0] > 0
    print(f"{'OK ' if ok else 'NG '} wall_probe  seen {r['after_t0_seen'][0]:.2e} -> {r['after_t0_seen'][-1]:.2e}"
          f"  random {r['after_t0_random'][0]:.2e} -> {r['after_t0_random'][-1]:.2e}")
    if not ok:
        bad.append("wall_probe")
    print("ALL OK" if not bad else f"FAILED: {bad}")
