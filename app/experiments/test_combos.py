"""CPU checks for every kind / combination: finite loss+grads, no future leak,
token-by-token decode == full pass. Run: python experiments/test_combos.py [kinds...]"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.blend_ffn import COMBOS, KINDS, swap_ffn  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402


def check(kind):
    torch.manual_seed(0)
    cfg = PixelLMConfig(**{**PRESETS["tiny"], "d_model": 96, "n_head": 4, "d_ff": 192})
    m = swap_ffn(PixelLM(cfg), kind)
    px = torch.randint(0, 256, (2, 40, 3))
    m.train()
    loss = m(px)
    loss.backward()
    ok_grad = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    noisy = "noise" in kind or "aux" in kind
    with torch.no_grad():
        if noisy:   # the noise port is random also at inference: silence it for the checks
            for mod in m.modules():
                if hasattr(mod, "noise_scale"):
                    mod.noise_scale.zero_()
        h1 = m.hidden(px)
        px2 = px.clone()
        px2[:, 25:] = torch.randint(0, 256, px2[:, 25:].shape)
        h2 = m.hidden(px2)
        leak = (h1[:, :25] - h2[:, :25]).abs().max().item()
        caches = [dict() for _ in m.blocks]
        hs = [m.hidden(px[:, :10], caches, 0)]
        for t in range(10, 40):
            hs.append(m.hidden(px[:, t:t + 1], caches, t))
        inc = (torch.cat(hs, 1) - h1).abs().max().item()
    good = torch.isfinite(loss).item() and ok_grad and leak < 1e-5 and inc < 1e-4
    n = sum(p.numel() for p in m.parameters())
    print(f"{'OK ' if good else 'NG '} {kind:45s} loss {loss.item():.3f}  params {n/1e3:7.1f}k"
          f"  leak {leak:.1e}  decode {inc:.1e}", flush=True)
    return good


if __name__ == "__main__":
    kinds = sys.argv[1:] or list(KINDS) + COMBOS
    bad = [k for k in kinds if not check(k)]
    print("ALL OK" if not bad else f"FAILED: {bad}")
