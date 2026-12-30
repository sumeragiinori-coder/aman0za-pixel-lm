"""Idea 183: Muon for the hidden matrices, AdamW for everything else, in one optimizer.

Muon (K. Jordan, "Muon: An optimizer for hidden layers in neural networks", blog 2024-12,
kellerjordan.github.io/posts/muon) keeps a momentum buffer per 2-D weight and replaces the
update by its nearest semi-orthogonal matrix, found with 5 Newton-Schulz steps (the quintic
with coefficients 3.4445, -4.7750, 2.0315). "Muon is Scalable for LLM Training" (J. Liu et
al., Moonshot AI, arXiv:2502.16982) adds decoupled weight decay and scales the orthogonal
update by 0.2 * sqrt(max(rows, cols)), so its RMS matches AdamW's. With that scaling the
two parts can share one learning rate and one weight decay: the run keeps blend_compare's
lr schedule (warmup + cosine to 0.1x) and wd 0.1 unchanged.

Which weights go to Muon (fixed before results, 2026-12-30): 2-D weights inside model.blocks
(attention qkv / o, FFN w1 / w2 / w3, and any other 2-D matrix of a block, such as the conv
mixer's P / W). Everything else stays on AdamW: the embedding, the decoder (its per-channel
mlps and output heads), norms, 1-D parameters, the 3-D conv filters, and any parameter
marked no_decay (fmt_vqn's code book).

MuonAdamW is a single torch.optim.Optimizer, so blend_compare's lr loop over param_groups and
its pause / resume through state_dict() keep working.
"""
from __future__ import annotations

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)


@torch.no_grad()
def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately orthogonalise G (2-D): returns ~U V^T of G = U S V^T. As in Jordan's
    reference the iteration runs in bfloat16 on the GPU; the singular values end up near
    (not exactly at) 1, which is what Muon wants."""
    assert G.dim() == 2
    a, b, c = NS_COEFFS
    X = G.to(torch.bfloat16) if G.is_cuda else G.float()
    X = X / (X.norm() + eps)                      # spectral norm <= Frobenius norm <= 1
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if tall:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """param groups carry use_muon=True/False. Muon groups: momentum (Nesterov) ->
    Newton-Schulz -> scale 0.2*sqrt(max dim) -> decoupled weight decay. AdamW groups: the
    usual AdamW (bias-corrected, decoupled weight decay)."""

    def __init__(self, groups, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                 momentum=0.95, nesterov=True, ns_steps=5, rms_scale=0.2):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, momentum=momentum,
                        nesterov=nesterov, ns_steps=ns_steps, rms_scale=rms_scale, use_muon=False)
        super().__init__(groups, defaults)
        for g in self.param_groups:
            if g["use_muon"]:
                for p in g["params"]:
                    if p.dim() != 2:
                        raise ValueError(f"Muon needs 2-D weights, got shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr, wd = g["lr"], g["weight_decay"]
            if g["use_muon"]:
                mu = g["momentum"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p)
                    buf = st["momentum_buffer"]
                    buf.mul_(mu).add_(p.grad)
                    u = p.grad.add(buf, alpha=mu) if g["nesterov"] else buf
                    o = newton_schulz(u, g["ns_steps"])
                    o = o * (g["rms_scale"] * max(p.shape) ** 0.5)
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.add_(o, alpha=-lr)
            else:
                b1, b2 = g["betas"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = torch.zeros((), dtype=torch.float32)
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    t = st["step"].item()
                    m, v = st["exp_avg"], st["exp_avg_sq"]
                    m.lerp_(p.grad, 1 - b1)
                    v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    if wd:
                        p.mul_(1 - lr * wd)
                    denom = (v / (1 - b2 ** t)).sqrt_().add_(g["eps"])
                    p.addcdiv_(m, denom, value=-lr / (1 - b1 ** t))
        return loss


def split_params(model):
    """(muon, adam_decay, adam_no_decay) lists, by the rule in the module docstring."""
    in_blocks = {id(p) for p in model.blocks.parameters()} if hasattr(model, "blocks") else set()
    muon, decay, no_decay = [], [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        nd = getattr(p, "no_decay", False)
        if p.dim() == 2 and id(p) in in_blocks and not nd:
            muon.append(p)
        elif p.dim() >= 2 and not nd:
            decay.append(p)
        else:
            no_decay.append(p)
    return muon, decay, no_decay


def make_muon(model, lr, weight_decay=0.1, betas=(0.9, 0.95)):
    muon, decay, no_decay = split_params(model)
    groups = [{"params": muon, "use_muon": True, "weight_decay": weight_decay},
              {"params": decay, "use_muon": False, "weight_decay": weight_decay},
              {"params": no_decay, "use_muon": False, "weight_decay": 0.0}]
    return MuonAdamW([g for g in groups if g["params"]], lr=lr, betas=betas)
