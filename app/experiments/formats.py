"""Internal data formats (idea by 皇杞 禱璃 2026-12-11: "only the final output has to be
language; inside, the data should be in whatever format the processing mechanism
handles best"). The Pixel input and output stay the same; only the format of the
information flowing between the layers changes. Baseline: the usual real vectors
added up layer by layer (swiglu).

  fmt_phase  phase / rotation format: the state is a set of 2-D pairs whose LENGTHS are
             fixed by the input; a layer may only TURN the pairs (its output is read as
             angles), like the twist that worked best
  fmt_unit   amplitude format: the state is kept on a sphere of fixed radius after every
             layer (like a normalised quantum state; only directions carry information)
  fmt_cmul   complex multiplicative format: pairs are complex numbers and a layer
             multiplies them by exp(gain + i angle) instead of adding a vector
  fmt_vq     discrete format (an internal "language" of its own): after every layer the
             state is cut into 16 groups and each group is replaced by the nearest of 256
             learned code words (straight-through; codebook + commitment loss in training)
  fmt_vqn    fmt_vq fixed (2026-12-28): each group and each code word is normalised, so the
             nearest code is the one with the closest DIRECTION, and the output group has a
             fixed length (like fmt_unit). fmt_vq broke in training: the layer outputs grew
             from 0.4 to 38 while the code words stayed at 0.5, the code loss grew 600-fold
             and, with the gradient clipped to 1, the language gradient nearly vanished.
             Normalised codes as in Yu et al. 2021 (arXiv:2110.04627, "factorized and
             l2-normalized codes"); the code book is kept out of weight decay. Tried and
             removed: moving unused codes onto random layer outputs every 100 steps
             ("random restarts", Dhariwal et al. 2020, arXiv:2005.00341). On the CPU check
             (400 steps) layers 2-4 still chose only 5-10 codes per group, and the loss
             jumped right after each restart. The report counts the codes really chosen.
All act on each pixel separately (no information moves between pixels here).
"""
from __future__ import annotations

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

FORMATS = ("fmt_phase", "fmt_unit", "fmt_cmul", "fmt_vq", "fmt_vqn")


class _Fmt(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.blk = blk


class PhaseFmt(_Fmt):
    def __init__(self, blk, d):
        super().__init__(blk)
        self.ang = nn.Linear(d, d // 2, bias=False)
        nn.init.normal_(self.ang.weight, std=0.02)

    def forward(self, x, cos, sin, cache=None):
        y = self.blk(x, cos, sin, cache)
        xf = x.float()
        a = math.pi * torch.tanh(self.ang((y - x).float()))              # the layer's output -> angles
        c, s_ = a.cos(), a.sin()
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        return torch.stack((x1 * c - x2 * s_, x1 * s_ + x2 * c), -1).flatten(-2).to(x.dtype)


class UnitFmt(_Fmt):
    def __init__(self, blk, d):
        super().__init__(blk)
        self.r = math.sqrt(d)

    def forward(self, x, cos, sin, cache=None):
        y = self.blk(x, cos, sin, cache).float()
        return (y / y.norm(dim=-1, keepdim=True).clamp(min=1e-6) * self.r).to(x.dtype)


class CMulFmt(_Fmt):
    def __init__(self, blk, d):
        super().__init__(blk)
        self.gain = nn.Linear(d, d // 2, bias=False)
        self.ang = nn.Linear(d, d // 2, bias=False)
        nn.init.normal_(self.gain.weight, std=0.02)
        nn.init.normal_(self.ang.weight, std=0.02)

    def forward(self, x, cos, sin, cache=None):
        y = self.blk(x, cos, sin, cache)
        dlt = (y - x).float()
        g, a = 0.5 * torch.tanh(self.gain(dlt)), math.pi * torch.tanh(self.ang(dlt))
        xf = x.float()
        # .float(): under the bf16 autocast of training g, a are bfloat16 and torch.complex refuses them
        c = torch.complex(xf[..., 0::2], xf[..., 1::2]) * torch.exp(torch.complex(g.float(), a.float()))
        return torch.stack((c.real, c.imag), -1).flatten(-2).to(x.dtype)


class VQFmt(_Fmt):
    def __init__(self, blk, d, holder, groups=16, codes=256):
        super().__init__(blk)
        self.G, self.K, self._h = groups, codes, holder
        self.book = nn.Parameter(torch.randn(groups, codes, d // groups) * 0.5)
        self.register_buffer("usage", torch.zeros(groups, codes), persistent=False)

    def forward(self, x, cos, sin, cache=None):
        y = self.blk(x, cos, sin, cache).float()
        B, T, d = y.shape
        z = y.view(B, T, self.G, d // self.G)
        dist = ((z[..., None, :] - self.book[None, None]) ** 2).sum(-1)    # (B, T, G, K)
        idx = dist.argmin(-1)
        q = torch.gather(self.book[None, None].expand(B, T, -1, -1, -1), 3,
                         idx[..., None, None].expand(-1, -1, -1, 1, d // self.G)).squeeze(3)
        if self.training:
            self._h.setdefault("vq", []).append(F.mse_loss(q, z.detach()) + 0.25 * F.mse_loss(z, q.detach()))
        with torch.no_grad():
            self.usage.mul_(0.99).add_(0.01 * F.one_hot(idx, self.K).float().mean((0, 1)))
        out = z + (q - z).detach()                                       # straight-through
        return out.reshape(B, T, d).to(x.dtype)

    def vq_report(self):
        used = (self.usage > 1e-4).float().sum(-1).mean().item()
        return {"codes_in_use_per_group": round(used, 1), "of": self.K}


class VQNFmt(VQFmt):
    """fmt_vq with normalised groups and code words (see the top of this file)."""

    def __init__(self, blk, d, holder, groups=16, codes=256):
        super().__init__(blk, d, holder, groups, codes)
        self.book.no_decay = True                 # read by blend_compare: no weight decay
        self.r = math.sqrt(d / groups)            # every group gets this length: |out| = sqrt(d)
        self.calls = 0
        self.register_buffer("hits", torch.zeros(groups, codes), persistent=False)       # this window
        self.register_buffer("last_hits", torch.zeros(groups, codes), persistent=False)  # last window

    def forward(self, x, cos, sin, cache=None):
        y = self.blk(x, cos, sin, cache).float()
        B, T, d = y.shape
        z = F.normalize(y.view(B, T, self.G, d // self.G), dim=-1)
        bk = F.normalize(self.book.float(), dim=-1)                          # (G, K, c)
        idx = torch.einsum("btgc,gkc->btgk", z, bk).argmax(-1)               # closest direction
        q = bk[torch.arange(self.G, device=idx.device), idx]                 # (B, T, G, c)
        if self.training:
            self._h.setdefault("vq", []).append(F.mse_loss(q, z.detach()) + 0.25 * F.mse_loss(z, q.detach()))
        with torch.no_grad():
            self.usage.mul_(0.99).add_(0.01 * F.one_hot(idx, self.K).float().mean((0, 1)))
        if self.training:
            self.calls += 1
            with torch.no_grad():
                self.hits.add_(F.one_hot(idx, self.K).sum((0, 1)).float())
            if self.calls % 100 == 0:
                self.last_hits.copy_(self.hits)
                self.hits.zero_()
        out = (z + (q - z).detach()) * self.r                                # straight-through
        return out.reshape(B, T, d).to(x.dtype)

    def vq_report(self):
        """codes really chosen during the last 100 training steps, plus the share of the
        choices that go to the 16 most used codes."""
        h = self.last_hits if self.last_hits.sum() > 0 else self.hits
        used = (h > 0).float().sum(-1).mean().item()
        top = (h.topk(16, -1).values.sum(-1) / h.sum(-1).clamp(min=1)).mean().item()
        return {"codes_in_use_per_group": round(used, 1), "of": self.K, "top16_share": round(top, 3)}


def apply_formats(model, o, d, n):
    fm = [f for f in FORMATS if f in o]
    if not fm:
        return model
    if len(fm) > 1:
        raise ValueError(f"pick one internal format: {fm}")
    f = fm[0]
    holder = {}
    for i in range(n):
        if f == "fmt_phase":
            model.blocks[i] = PhaseFmt(model.blocks[i], d)
        elif f == "fmt_unit":
            model.blocks[i] = UnitFmt(model.blocks[i], d)
        elif f == "fmt_cmul":
            model.blocks[i] = CMulFmt(model.blocks[i], d)
        elif f == "fmt_vq":
            model.blocks[i] = VQFmt(model.blocks[i], d, holder)
        elif f == "fmt_vqn":
            model.blocks[i] = VQNFmt(model.blocks[i], d, holder)
    if f in ("fmt_vq", "fmt_vqn"):
        base_forward = model.forward

        def forward(self, pixels, loss_mask=None):
            holder["vq"] = []
            loss = base_forward(pixels, loss_mask)
            if self.training and holder["vq"]:
                loss = loss + torch.stack(holder["vq"]).mean()
            return loss
        model.forward = types.MethodType(forward, model)
    return model
