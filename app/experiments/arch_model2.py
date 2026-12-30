"""Whole-model parts for PixelLM, ideas 161, 162, 168, 171, 174 (2026-12-29 04:41-). They wrap a built
model (after swap_ffn / apply_arch2) instead of replacing one block's attention or FFN.
Kept out of the files the night queue reads.

  bg_prior  (idea 174) the data's byte distribution per colour is added to the decoder's
            logits as a fixed prior (the uniform "background radiation"); the layers learn
            only the deviations. Wraps decoder.channel_logits, which both training (forward)
            and generation (_next_pixel) use, also with qbyte.
  rg_share  (idea 168) renormalisation-group layers: all layers run the SAME block; each
            layer has only two learned couplings (how strongly attention and FFN add to the
            residual stream), the "flow" of the couplings.
  landauer  (idea 171) Landauer's principle as a regulariser: while training, the bits a
            SwiGLU gate erases (-log sigmoid(a) of its pre-activation a) are counted as heat
            and lambda times their mean is added to the training loss. Evaluation is untouched.
  surprise  (idea 161) the model observes its own previous prediction: pass 1 (no grad) gives
            each pixel's surprise and entropy under the prediction made one step earlier;
            pass 2 adds them (zero-initialised) after the embedding.
  postselect (idea 162) pass 1 guesses the next pixel; its probability-weighted embedding is
            added (zero-initialised) at the present in pass 2 (post-selection by the guess).

Check: python experiments/test_arch2.py (model2 section)
"""
import math
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL2 = ("bg_prior", "rg_share", "landauer", "surprise", "postselect")


def _byte_logprior(path=None, mb=8):
    """log p(byte) per colour channel from the first `mb` MB of pretrain.bin (add-one
    smoothing; the first MB are training data, the evaluation windows are the last 1 %).
    The file: `path`, else $N0A_BG_PRIOR_DATA, else DATASETS/main/pretrain.bin. A missing file
    raises: a silent uniform prior would change nothing and be logged as bg_prior (review)."""
    import os
    if path is None:
        path = os.environ.get("N0A_BG_PRIOR_DATA")
    if path is None:
        from paths import DATASETS
        path = DATASETS / "main" / "pretrain.bin"
    px = np.fromfile(path, dtype=np.uint8, count=mb * 2 ** 20 // 3 * 3).reshape(-1, 3)
    if len(px) < 1000:
        raise ValueError(f"bg_prior: too little data in {path}")
    cnt = np.stack([np.bincount(px[:, c], minlength=256) for c in range(3)]).astype(np.float64) + 1
    print(f"  (bg_prior: byte distribution from {path}, {len(px)} pixels)", flush=True)
    return torch.from_numpy(np.log(cnt / cnt.sum(-1, keepdims=True))).float()


class _RGLayer(nn.Module):
    """One layer of the shared block with its own two couplings."""

    def __init__(self, shared):
        super().__init__()
        self.shared = [shared]                       # a list: registered once, by the model
        self.a_attn = nn.Parameter(torch.ones(1))
        self.a_mlp = nn.Parameter(torch.ones(1))

    @property
    def attn(self):
        return self.shared[0].attn

    @property
    def mlp(self):
        return self.shared[0].mlp

    def forward(self, x, cos, sin, cache=None):
        b = self.shared[0]
        x = x + self.a_attn * b.attn(b.n1(x), cos, sin, cache)
        return x + self.a_mlp * b.mlp(b.n2(x))


def _surprise_feats(model, h_prev, px):
    """From the hidden states that PREDICT pixel t (h_prev at t - 1) and the pixel that came,
    per colour: log p(actual) and the entropy of the prediction (6 numbers per position)."""
    logits = model.decoder(h_prev, px).float()                              # (B, T, 3, 256)
    lp = torch.log_softmax(logits, -1)
    act = lp.gather(-1, px.long()[..., None])[..., 0]                      # (B, T, 3)
    ent = -(lp.exp() * lp).sum(-1)
    return torch.cat([act, ent], -1) / math.log(256.0)


def _add_surprise(model):
    """Idea 161: the model observes its own previous prediction. Pass 1 (no grad) is the
    plain model; from it, pixel t gets the surprise of its own arrival under the prediction
    made at t - 1 (and that prediction's entropy), projected by a zero-initialised linear map
    and added after the embedding in pass 2 (so at the start it is exactly the plain model).
    Decoding keeps pass 1's caches separately and the last pass-1 hidden state, so a prefix
    plus single steps equals one full pass."""
    d = model.cfg.d_model
    model.surprise_proj = nn.Linear(6, d, bias=False).to(next(model.parameters()).device)
    nn.init.zeros_(model.surprise_proj.weight)
    model._surprise_add = None

    def drop_hook(_m, _i, out):
        add = model._surprise_add
        return out if add is None else out + add.to(out.dtype)
    model.drop.register_forward_hook(drop_hook)
    plain_hidden = model.hidden

    def hidden(self, pixels, caches=None, start=0):
        B, T, _ = pixels.shape
        with torch.no_grad():
            self._surprise_add = None
            c1 = None if caches is None else [c.setdefault("_p1", {}) for c in caches]
            h1 = plain_hidden(pixels, c1, start)                            # pass 1
            last = None if caches is None else caches[0].get("_p1_last")
            prev = torch.cat([last if last is not None else torch.zeros_like(h1[:, :1]), h1[:, :-1]], 1)
            f = _surprise_feats(self, prev, pixels)
            if last is None:
                f[:, 0] = 0                                                 # nothing predicted pixel 0
            if caches is not None:
                caches[0]["_p1_last"] = h1[:, -1:].detach()
        # pass 1 ran under no_grad inside the same autocast region: its cached bf16 weight
        # casts carry no grad, and pass 2 would reuse them, so no block weight would learn
        # (torch 2.1.2: qkv / w1 grads were None; the stability check's loss stalled at 4.05)
        torch.clear_autocast_cache()
        self._surprise_add = self.surprise_proj(f.to(self.surprise_proj.weight.dtype))
        try:
            return plain_hidden(pixels, caches, start)                      # pass 2
        finally:
            self._surprise_add = None
    model.hidden = types.MethodType(hidden, model)
    return model


def _add_postselect(model):
    """Idea 162 (two-state vector, weak values): the present is re-made with the model's own
    guess of the NEXT pixel. Pass 1 (no grad) predicts pixel t + 1 from position t (R, then G
    given the likeliest R, then B), and the probability-weighted input embedding of that guess
    is projected (zero-initialised) and added after the embedding at t in pass 2. The real
    future is never used. Decoding needs no extra state: pass 1 runs on its own caches."""
    d = model.cfg.d_model
    model.post_proj = nn.Linear(d, d, bias=False).to(next(model.parameters()).device)
    nn.init.zeros_(model.post_proj.weight)
    model._post_add = None

    def drop_hook(_m, _i, out):
        add = model._post_add
        return out if add is None else out + add.to(out.dtype)
    model.drop.register_forward_hook(drop_hook)
    plain_hidden = model.hidden

    def hidden(self, pixels, caches=None, start=0):
        with torch.no_grad():
            self._post_add = None
            c1 = None if caches is None else [c.setdefault("_ps1", {}) for c in caches]
            h1 = plain_hidden(pixels, c1, start)
            prev = torch.zeros(*h1.shape[:-1], 3, dtype=torch.long, device=h1.device)
            guess = torch.zeros_like(h1, dtype=torch.float32)
            for c in range(3):
                pr = torch.softmax(self.decoder.channel_logits(h1, c, prev).float(), -1)
                guess = guess + pr @ self.embed.weight[256 * c:256 * (c + 1)].float()
                prev[..., c] = pr.argmax(-1)
        torch.clear_autocast_cache()                                        # see _add_surprise
        self._post_add = self.post_proj(guess.to(self.post_proj.weight.dtype))
        try:
            return plain_hidden(pixels, caches, start)
        finally:
            self._post_add = None
    model.hidden = types.MethodType(hidden, model)
    return model


def apply_model2(model, o, data_path=None, lam=1e-3):
    if "bg_prior" in o:
        dec = model.decoder
        dec.register_buffer("bg_logp", _byte_logprior(data_path).to(next(model.parameters()).device))
        orig = dec.channel_logits

        def channel_logits(h, c, prev=None, _orig=orig, _dec=dec):
            return _orig(h, c, prev) + _dec.bg_logp[c]
        dec.channel_logits = channel_logits
    if "rg_share" in o:
        shared = model.blocks[0]
        if not all(hasattr(shared, a) for a in ("n1", "attn", "n2", "mlp")):
            raise ValueError("rg_share needs plain blocks (no block wrappers)")
        model.rg_block = shared                                             # registered once
        model.blocks = nn.ModuleList([_RGLayer(shared) for _ in range(len(model.blocks))])
    if "landauer" in o:
        heat = []
        model._landauer_heat = heat
        hooked = 0
        for blk in model.blocks:
            mlp = blk.mlp
            if hasattr(mlp, "w1"):
                def hook(_m, _i, out, _heat=heat, _model=model):
                    if _model.training and torch.is_grad_enabled():   # not surprise/postselect's pass 1
                        _heat.append(F.softplus(-out.float()).mean())
                mlp.w1.register_forward_hook(hook)
                hooked += 1
        if not hooked:
            raise ValueError("landauer needs SwiGLU-like FFNs (a .w1 gate); none found")
        orig_forward = model.forward

        def forward(self, pixels, loss_mask=None, _orig=orig_forward, _lam=lam):
            heat.clear()
            loss = _orig(pixels, loss_mask)
            if self.training and heat:
                loss = loss + _lam * torch.stack(heat).mean() / math.log(2)   # in bits
            return loss
        model.forward = types.MethodType(forward, model)
    if "surprise" in o:
        _add_surprise(model)
    if "postselect" in o:
        _add_postselect(model)
    return model
