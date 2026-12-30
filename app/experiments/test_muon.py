"""CPU tests for idea 183 (experiments/muon.py and the --opt switch in blend_compare.py).

python experiments/test_muon.py   (from app/)
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.muon import MuonAdamW, make_muon, newton_schulz, split_params  # noqa: E402
from experiments.blend_compare import label, ckpt_path  # noqa: E402
from experiments.blend_ffn import swap_ffn  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402


def tiny(kind="swiglu+conv", seed=0):
    torch.manual_seed(seed)
    return swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), kind)


def test_newton_schulz():
    torch.manual_seed(0)
    for shape in ((64, 256), (256, 64), (128, 128)):
        G = torch.randn(*shape) * 3.0
        s = torch.linalg.svdvals(newton_schulz(G))
        # 5 quintic steps lift every singular value above ~1e-3 of the largest into about
        # (0.68, 1.2); a square Gaussian matrix has a few far smaller ones, so test the bulk
        s0 = torch.linalg.svdvals(G / G.norm())
        q = torch.quantile(s, 0.05)
        assert 0.5 < q and s.max() < 1.25, (shape, q.item(), s.max().item())
        assert (s >= s0 * 0.999).all(), shape                # never shrinks a direction
        # same singular vectors: X ~ U V^T, so X^T G is symmetric positive (semi)definite
        X = newton_schulz(G)
        M = X.T @ G if shape[0] >= shape[1] else G @ X.T
        assert torch.allclose(M, M.T, atol=1e-2 * M.abs().max()), shape
    print("  newton_schulz: singular values in (0.5, 1.25), vectors kept")


def test_split():
    m = tiny()
    muon, decay, no_decay = split_params(m)
    names = {id(p): n for n, p in m.named_parameters()}
    mn = sorted(names[id(p)] for p in muon)
    assert len(mn) == 4 * 7, mn                              # qkv, o, w1, w2, w3, P, W per block
    assert all(n.startswith("blocks.") for n in mn)
    assert not any("conv" in n for n in mn)                  # 3-D filters stay on AdamW
    dn = {names[id(p)] for p in decay}
    assert "embed.weight" in dn and "decoder.heads.0.weight" in dn and "decoder.mlps.0.w1.weight" in dn
    assert "blocks.0.conv.weight" in dn
    assert all(p.dim() < 2 for p in no_decay)
    assert len(muon) + len(decay) + len(no_decay) == len(list(m.parameters()))
    print(f"  split: {len(muon)} Muon / {len(decay)} AdamW decay / {len(no_decay)} AdamW no-decay")


def test_adamw_part_matches_torch():
    torch.manual_seed(1)
    ps = [torch.nn.Parameter(torch.randn(8, 5)), torch.nn.Parameter(torch.randn(5))]
    qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    a = MuonAdamW([{"params": [ps[0]], "use_muon": False, "weight_decay": 0.1},
                   {"params": [ps[1]], "use_muon": False, "weight_decay": 0.0}], lr=3e-3, betas=(0.9, 0.95))
    b = torch.optim.AdamW([{"params": [qs[0]], "weight_decay": 0.1},
                           {"params": [qs[1]], "weight_decay": 0.0}], lr=3e-3, betas=(0.9, 0.95))
    for _ in range(7):
        g = [torch.randn_like(p) for p in ps]
        for p, q, gg in zip(ps, qs, g):
            p.grad, q.grad = gg.clone(), gg.clone()
        a.step(); b.step()
    for p, q in zip(ps, qs):
        assert torch.allclose(p, q, atol=1e-6), (p - q).abs().max()
    print("  AdamW part: same as torch.optim.AdamW over 7 steps")


def test_muon_update_size():
    torch.manual_seed(2)
    p = torch.nn.Parameter(torch.zeros(256, 704))
    opt = MuonAdamW([{"params": [p], "use_muon": True, "weight_decay": 0.0}], lr=1e-3)
    p.grad = torch.randn_like(p)
    opt.step()
    rms = p.detach().pow(2).mean().sqrt().item() / 1e-3
    # 0.2 * sqrt(max dim) * RMS of an orthogonal (256 x 704) matrix = 0.2 * sqrt(704/256) ... ~0.2 * 0.88
    assert 0.12 < rms < 0.26, rms
    print(f"  Muon update RMS / lr = {rms:.3f} (AdamW-like ~0.2)")


def test_state_dict_resume():
    m1 = tiny(seed=3)
    o1 = make_muon(m1, lr=1e-3)
    x = torch.randint(0, 256, (2, 33, 3), dtype=torch.uint8)

    def step(m, o):
        o.zero_grad(set_to_none=True)
        m(x).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o.step()

    for _ in range(3):
        step(m1, o1)
    # the model is copied whole (deepcopy): this test is about the optimizer state only
    m2 = copy.deepcopy(m1)
    o2 = make_muon(m2, lr=1e-3)
    # through a byte copy, as blend_compare's torch.save / torch.load does (load_state_dict
    # alone would share the buffers of o1, and both optimizers would update them)
    import io
    buf = io.BytesIO()
    torch.save(o1.state_dict(), buf)
    buf.seek(0)
    o2.load_state_dict(torch.load(buf, weights_only=True))
    for _ in range(2):
        step(m1, o1)
        step(m2, o2)
    for (n, a), b in zip(m1.named_parameters(), m2.parameters()):
        assert torch.equal(a, b), n
    print("  state_dict: paused and resumed run equals the straight run")


def test_training_learns():
    m = tiny(seed=4)
    o = make_muon(m, lr=2e-3)
    pat = torch.tensor(list(b"def f(x):\n    return x + 1\n" * 4), dtype=torch.uint8)
    pat = pat[: (len(pat) // 3) * 3].view(1, -1, 3).repeat(4, 1, 1)
    losses = []
    for _ in range(40):
        o.zero_grad(set_to_none=True)
        loss = m(pat)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o.step()
        losses.append(loss.item())
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < 0.5 * losses[0], (losses[0], losses[-1])
    print(f"  tiny swiglu+conv on a repeated line: loss {losses[0]:.3f} -> {losses[-1]:.3f} in 40 steps")


def test_labels():
    a = SimpleNamespace(opt="adamw", lr=1e-3, preset="tiny", seed=0)
    assert label("swiglu+conv", a) == "swiglu+conv" and label("swiglu+conv@s3", a) == "swiglu+conv@s3"
    assert ckpt_path("swiglu+conv", a).name == "swiglu_conv_tiny_s0.pt"         # old names unchanged
    a.opt = "muon"
    assert label("swiglu+conv@s3", a) == "swiglu+conv~muon@s3"
    a.opt, a.lr = "adamw", 2e-3
    assert label("swiglu+conv", a) == "swiglu+conv~lr0.002"
    a.opt = "muon"
    assert label("swiglu+conv@s1", a) == "swiglu+conv~muon~lr0.002@s1"
    assert ckpt_path("swiglu+conv", a).name != "swiglu_conv_tiny_s0.pt"
    from experiments.stats import canon
    assert canon("swiglu+conv~muon@s3") == ("swiglu+conv~muon", 3)
    assert canon("swiglu+conv~muon@s3")[0] != canon("swiglu+conv@s3")[0]
    print("  labels: default unchanged; muon / lr runs tagged and kept apart in stats.py")


def test_queue_tags():
    """a queue line "spec~muon@s1" must train like --opt muon on "spec@s1" and keep the same name"""
    from experiments.blend_compare import kind_opts
    a = SimpleNamespace(opt="adamw", lr=1e-3, preset="tiny", seed=0)
    assert kind_opts("swiglu+conv~muon@s1", a) == ("swiglu+conv@s1", "muon", 1e-3)
    assert kind_opts("swiglu+conv~lr0.002@s3", a) == ("swiglu+conv@s3", "adamw", 2e-3)
    assert kind_opts("swiglu+conv@s2", a) == ("swiglu+conv@s2", "adamw", 1e-3)
    b = SimpleNamespace(opt="adamw", lr=2e-3, preset="tiny", seed=0)
    assert label("swiglu+conv@s1", b) == label("swiglu+conv~lr0.002@s1", a)    # queue name = CLI name
    assert ckpt_path("swiglu+conv@s1", b) == ckpt_path("swiglu+conv~lr0.002@s1", a)
    try:
        kind_opts("swiglu+conv~adam@s1", a)
        raise AssertionError("unknown tag accepted")
    except ValueError:
        pass
    print("  queue tags: ~muon / ~lr give the same run and name as --opt / --lr")


if __name__ == "__main__":
    torch.set_num_threads(4)
    for t in (test_newton_schulz, test_split, test_adamw_part_matches_torch, test_muon_update_size,
              test_state_dict_resume, test_training_learns, test_labels, test_queue_tags):
        t()
    print("ALL OK")
