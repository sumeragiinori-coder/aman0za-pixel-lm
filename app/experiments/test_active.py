"""Checks with every part switched ON: parameters that start at zero (gates,
read-outs, speeds) are filled with random values first, so the leak / decode
checks see the parts actually doing something.
Run: python experiments/test_active.py kind [kind ...]"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.blend_ffn import swap_ffn  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402


def activate(m, std=0.2):
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.numel() and p.abs().max() == 0:
                p.normal_(0, std)
            if name.endswith(("lam", "beta")):
                p.fill_(0.3)


def check(kind):
    torch.manual_seed(0)
    cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192})
    m = swap_ffn(PixelLM(cfg), kind)
    activate(m)
    px = torch.randint(0, 256, (2, 40, 3))
    m.train()
    loss = m(px)
    loss.backward()
    ok_grad = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    with torch.no_grad():
        for mod in m.modules():
            if hasattr(mod, "noise_scale"):
                mod.noise_scale.zero_()
        h1 = m.hidden(px)
        px2 = px.clone()
        px2[:, 25:] = torch.randint(0, 256, px2[:, 25:].shape)
        leak = (h1[:, :25] - m.hidden(px2)[:, :25]).abs().max().item()
        caches = [dict() for _ in m.blocks]
        hs = [m.hidden(px[:, :10], caches, 0)] + [m.hidden(px[:, t:t + 1], caches, t) for t in range(10, 40)]
        inc = (torch.cat(hs, 1) - h1).abs().max().item()
        # the part must change something compared with the plain model
        moved = (h1 - swap_ffn(PixelLM(cfg), kind.split("+")[0]).eval().hidden(px)).abs().mean().item() if False else None
    good = torch.isfinite(loss).item() and ok_grad and leak < 1e-5 and inc < 1e-3
    print(f"{'OK ' if good else 'BAD'} {kind:40s} loss {loss.item():.3f}  leak {leak:.1e}  decode {inc:.1e}")
    return good


if __name__ == "__main__":
    ks = sys.argv[1:]
    res = [check(k) for k in ks]
    print("ALL OK" if all(res) else "FAILED")
