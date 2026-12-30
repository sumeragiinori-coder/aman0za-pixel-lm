"""Blend-mode layer: a drop-in replacement for the SwiGLU FFN of a PixelLM block.

Idea (proposal by 皇杞 禱璃): treat each hidden vector as a "pixel" (base colour a),
lay ONE colour layer on top of it, and composite with paint-software blend
modes (add, multiply, overlay, ...). The model learns
  * a palette of N_COLORS colours (each a d-dim vector),
  * which palette colour each token uses (a small router),
  * how strongly each of the 35 blend modes contributes (mode weights),
  * the layer opacity (per channel).
Blend modes themselves have no parameters, so this layer is tiny compared to
an FFN (about 21*d params vs 3*d*d_ff).

All values live in (0, 1): a = sigmoid(gain * x + bias). Non-separable modes
(hue, saturation, color, luminosity, colour-compare, darker-colour) work on
consecutive channel triplets treated as (R, G, B).

Blend-mode formulas follow the W3C Compositing spec where one exists. Modes
that are specific to CLIP STUDIO PAINT and whose exact formula is not public
(焼き込み(黒), 覆い焼き(発光), 覆い焼き(白), 加算(発光), 消去, 背景, 透明度置換,
消去(比較)) use documented approximations; see each function.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-4
N_COLORS = 10


def _c(x):
    return x.clamp(0.0, 1.0)


def _lum(c):  # c: (..., 3)
    return (c * c.new_tensor([0.3, 0.59, 0.11])).sum(-1, keepdim=True)


def _clip_color(c):
    l = _lum(c)
    n = c.min(-1, keepdim=True).values
    x = c.max(-1, keepdim=True).values
    c = torch.where(n < 0, l + (c - l) * l / (l - n + EPS), c)
    c = torch.where(x > 1, l + (c - l) * (1 - l) / (x - l + EPS), c)
    return c


def _set_lum(c, l):
    return _clip_color(c + (l - _lum(c)))


def _sat(c):
    return c.max(-1, keepdim=True).values - c.min(-1, keepdim=True).values


def _set_sat(c, s):
    mn = c.min(-1, keepdim=True).values
    mx = c.max(-1, keepdim=True).values
    return torch.where(mx > mn, (c - mn) * s / (mx - mn + EPS), torch.zeros_like(c))


# --------------------------------------------------------------- separable
def normal(a, b): return b
def darken(a, b): return torch.minimum(a, b)                       # 比較(暗)
def multiply(a, b): return a * b                                   # 乗算
def color_burn(a, b): return _c(1 - (1 - a) / (b + EPS))           # 焼き込みカラー
def linear_burn(a, b): return _c(a + b - 1)                        # 焼き込み(リニア)
def burn_black(a, b):                                              # 焼き込み(黒)
    # approx: colour burn that only acts where the layer is dark
    return torch.where(b < 0.5, color_burn(a, b), a)
def subtract(a, b): return _c(a - b)                               # 減算
def lighten(a, b): return torch.maximum(a, b)                      # 比較(明)
def screen(a, b): return 1 - (1 - a) * (1 - b)                     # スクリーン
def color_dodge(a, b): return _c(a / (1 - b + EPS))                # 覆い焼きカラー
def glow_dodge(a, b):                                              # 覆い焼き(発光)
    # approx: dodge that saturates smoothly instead of clipping
    return 1 - torch.exp(-a / (1 - b + EPS))
def dodge_white(a, b):                                             # 覆い焼き(白)
    # approx: colour dodge that only acts where the layer is light
    return torch.where(b > 0.5, color_dodge(a, b), a)
def add(a, b): return _c(a + b)                                    # 加算
def glow_add(a, b): return 1 - torch.exp(-(a + b))                 # 加算(発光) approx
def hard_light(a, b):                                              # ハードライト
    return torch.where(b <= 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))
def overlay(a, b): return hard_light(b, a)                         # オーバーレイ
def soft_light(a, b):                                              # ソフトライト
    d = torch.where(a <= 0.25, ((16 * a - 12) * a + 4) * a, torch.sqrt(a.clamp(min=0)))
    return torch.where(b <= 0.5, a - (1 - 2 * b) * a * (1 - a), a + (2 * b - 1) * (d - a))
def difference(a, b): return (a - b).abs()                         # 差の絶対値
def erase(a, b): return a * (1 - b)                                # 消去: layer acts as an eraser
def behind(a, b): return a + (1 - a) * b                           # 背景: layer goes under the base
def replace_alpha(a, b): return a * b + (1 - b) * 0.5              # 透明度置換 approx (over neutral grey)
def erase_compare(a, b): return a * (1 - F.relu(b - a))            # 消去(比較) approx: erase where layer > base
def vivid_light(a, b):                                             # ビビッドライト
    return torch.where(b <= 0.5, color_burn(a, 2 * b), color_dodge(a, 2 * b - 1))
def linear_light(a, b): return _c(a + 2 * b - 1)                   # リニアライト
def pin_light(a, b):                                               # ピンライト
    return torch.where(b <= 0.5, torch.minimum(a, 2 * b), torch.maximum(a, 2 * b - 1))
def hard_mix(a, b): return torch.sigmoid((a + b - 1) * 20)         # ハードミックス (smooth step: keeps a gradient)
def exclusion(a, b): return a + b - 2 * a * b                      # 除外
def divide(a, b): return _c(a / (b + EPS))                         # 除算


# --------------------------------------------------------------- triplets
def darker_color(a, b):                                            # 比較(濃度)
    return torch.where(_lum(b) < _lum(a), b, a)
def color_darken(a, b):                                            # カラー比較(暗)
    return torch.where(b.sum(-1, keepdim=True) < a.sum(-1, keepdim=True), b, a)
def color_lighten(a, b):                                           # カラー比較(明)
    return torch.where(b.sum(-1, keepdim=True) > a.sum(-1, keepdim=True), b, a)
def hue(a, b): return _set_lum(_set_sat(b, _sat(a)), _lum(a))      # 色相
def saturation(a, b): return _set_lum(_set_sat(a, _sat(b)), _lum(a))  # 彩度
def color(a, b): return _set_lum(b, _lum(a))                       # カラー
def luminosity(a, b): return _set_lum(a, _lum(b))                  # 輝度


# order = the dropdown in the user's screenshot (CLIP STUDIO PAINT)
MODES = [
    ("通常", normal, False), ("比較(暗)", darken, False), ("乗算", multiply, False),
    ("焼き込みカラー", color_burn, False), ("焼き込み(リニア)", linear_burn, False),
    ("焼き込み(黒)", burn_black, False), ("減算", subtract, False),
    ("比較(明)", lighten, False), ("スクリーン", screen, False),
    ("覆い焼きカラー", color_dodge, False), ("覆い焼き(発光)", glow_dodge, False),
    ("覆い焼き(白)", dodge_white, False), ("加算", add, False),
    ("加算(発光)", glow_add, False), ("オーバーレイ", overlay, False),
    ("ソフトライト", soft_light, False), ("ハードライト", hard_light, False),
    ("差の絶対値", difference, False), ("消去", erase, False), ("背景", behind, False),
    ("透明度置換", replace_alpha, False), ("比較(濃度)", darker_color, True),
    ("消去(比較)", erase_compare, False), ("ビビッドライト", vivid_light, False),
    ("リニアライト", linear_light, False), ("ピンライト", pin_light, False),
    ("ハードミックス", hard_mix, False), ("除外", exclusion, False),
    ("カラー比較(暗)", color_darken, True), ("カラー比較(明)", color_lighten, True),
    ("除算", divide, False), ("色相", hue, True), ("彩度", saturation, True),
    ("カラー", color, True), ("輝度", luminosity, True),
]


class BlendFFN(nn.Module):
    """One colour layer, N_COLORS palette colours, all MODES mixed by learned weights."""

    def __init__(self, d, n_colors=N_COLORS):
        super().__init__()
        self.d = d
        self.nt = d // 3                       # channels usable as RGB triplets
        self.gain = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.palette = nn.Parameter(torch.randn(n_colors, d) * 1.0)  # logits of colours
        self.router = nn.Linear(d, n_colors, bias=False)
        self.mode_logits = nn.Parameter(torch.zeros(len(MODES)))
        self.opacity = nn.Parameter(torch.zeros(d))   # sigmoid(0) = 50 %
        self.out_scale = nn.Parameter(torch.full((d,), 0.1))

    def forward(self, x):
        return (self.composite(x) * self.out_scale).to(x.dtype)  # residual update

    def composite(self, x):
        """(composited colour - base colour), fp32."""
        x = x.float()                                   # blend math in fp32
        a = torch.sigmoid(x * self.gain + self.bias)    # base colour
        p = F.softmax(self.router(x), dim=-1)           # which palette colour
        b = self.layer_color(p)                         # layer colour (..., d)
        w = F.softmax(self.mode_logits, dim=0)
        n3 = self.nt * 3
        at = a[..., :n3].unflatten(-1, (self.nt, 3))
        bt = b[..., :n3].unflatten(-1, (self.nt, 3))
        out = torch.zeros_like(a)
        for i, (_, fn, tri) in enumerate(MODES):
            if tri:
                r = fn(at, bt).flatten(-2)
                if n3 < self.d:  # leftover channels: fall back to normal
                    r = torch.cat([r, b[..., n3:]], dim=-1)
            else:
                r = fn(a, b)
            out = out + w[i] * r
        return self.apply_opacity(p, a, out)

    def layer_color(self, p):
        return p @ torch.sigmoid(self.palette)

    def apply_opacity(self, p, a, out):
        """Continuous opacity 0-100 %: comp - a."""
        return torch.sigmoid(self.opacity) * (out - a)

    def mode_report(self, top=10):
        w = F.softmax(self.mode_logits.detach().float(), 0).tolist()
        return sorted(((MODES[i][0], round(v, 4)) for i, v in enumerate(w)),
                      key=lambda t: -t[1])[:top]


class NegBlendFFN(BlendFFN):
    """Blend layer + an inverted (negative) layer, observed as a squared amplitude.

    qubit idea: amplitudes can be negative, so two contributions can cancel
    (interference). The positive 35-mode result is centred to a signed
    amplitude, a second "negative" palette colour is SUBTRACTED from it, and
    the observation point reads amp**2 (like |amplitude|^2 -> probability).
    Real signed amplitudes are enough for interference ("rebit" QM).
    """

    def __init__(self, d, n_colors=N_COLORS):
        super().__init__(d, n_colors)
        self.palette_neg = nn.Parameter(torch.randn(n_colors, d))
        self.router_neg = nn.Linear(d, n_colors, bias=False)
        self.neg_strength = nn.Parameter(torch.zeros(d))  # sigmoid -> 50 %
        self.obs_scale = nn.Parameter(torch.full((d,), 0.1))

    def forward(self, x):
        dt = x.dtype
        upd = self.composite(x)                                   # comp - a (positive layer)
        xf = x.float()
        n = F.softmax(self.router_neg(xf), -1) @ torch.sigmoid(self.palette_neg)
        amp = upd - torch.sigmoid(self.neg_strength) * n          # signed: can cancel to 0
        return (amp * self.out_scale + amp * amp * self.obs_scale).to(dt)


class StateBlendFFN(BlendFFN):
    """Opacity is not 0-100 % but a discrete state per channel (idea by 皇杞 禱璃).

    states=2: {0: no layer, 1: colour at 100 %}
    states=3: adds {2: alpha only} - the layer has no colour, only alpha. With
    opacity 1 and no colour it punches a fully transparent hole in the base
    (base -> 0), i.e. it removes the base without adding anything.
    Each palette colour carries its own per-channel state logits; a token's
    state comes from the palette colours its router picks. Discrete choices are
    trained with straight-through Gumbel-softmax (hard in the forward pass,
    soft gradients backward); at inference the most likely state is used.
    """

    def __init__(self, d, n_colors=N_COLORS, states=3, hard=True, free_opacity=False,
                 half=False):
        super().__init__(d, n_colors)
        self.states, self.hard, self.free_opacity = states, hard, free_opacity
        # half=True (idea by 皇杞 禱璃, 案27): a state that was measured once (hard,
        # one-hot) collides with an unmeasured one (soft mix of all states), and
        # the result keeps both, 50/50 at the start. The share of the measured
        # part is learned per channel ("how much of this channel is decided").
        self.half = half
        if half:
            self.decided_logit = nn.Parameter(torch.zeros(d))   # sigmoid(0) = 50 %
        if free_opacity:  # "unrestricted": colour / alpha-only get 0-100 % opacity
            self.opacity_alpha = nn.Parameter(torch.zeros(d))
        self._carry = None   # state 4 during token-by-token generation
        init = torch.zeros(n_colors, d, states)
        init[..., 1] = 1.0                       # start leaning to "colour"
        self.state_logits = nn.Parameter(init)
        self.register_buffer("state_usage", torch.zeros(states), persistent=False)

    def apply_opacity(self, p, a, out):
        logits = torch.einsum("...k,kds->...ds", p, self.state_logits)
        if self.half:          # measured part + unmeasured part
            soft = F.softmax(logits, dim=-1)
            hard = (F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1) if self.training
                    else F.one_hot(logits.argmax(-1), self.states).to(logits.dtype))
            r = torch.sigmoid(self.decided_logit)[..., None]
            s = r * hard + (1 - r) * soft
        elif not self.hard:    # unrestricted: states stay mixed, never collapsed
            s = F.softmax(logits, dim=-1)
        elif self.training:
            s = F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
        else:
            s = F.one_hot(logits.argmax(-1), self.states).to(logits.dtype)
        with torch.no_grad():
            self.state_usage.mul_(0.99).add_(0.01 * s.mean(dim=tuple(range(s.dim() - 1))))
        op_c = torch.sigmoid(self.opacity) if self.free_opacity else 1.0
        upd = s[..., 1] * op_c * (out - a)       # state 0 contributes nothing
        if self.states >= 3:
            op_a = torch.sigmoid(self.opacity_alpha) if self.free_opacity else 1.0
            upd = upd + s[..., 2] * op_a * (0.0 - a)   # alpha only: (partly) transparent hole
        if self.states == 4:
            # state 4 "split & carry" (idea by 皇杞 禱璃): halve the base, keep one
            # half here and hand the other half to the NEXT pixel. Nothing is
            # thrown away: the sum over the sequence is conserved.
            give = 0.5 * a * s[..., 3]                    # (B, T, d)
            if give.dim() == 3:
                prev = torch.zeros_like(give[:, :1])
                if not self.training and give.shape[1] == 1 and self._carry is not None:
                    prev = self._carry                    # decode step: last pixel's half
                got = torch.cat([prev, give[:, :-1]], dim=1)
                if not self.training:
                    self._carry = give[:, -1:].detach()   # prefill (T>1) restarts the chain
            else:
                got = torch.zeros_like(give)
            upd = upd - give + got
        return upd

    def state_report(self):
        names = ["なし", "色", "アルファのみ", "分割・持ち越し"][:self.states]
        rep = {n: round(v, 3) for n, v in zip(names, self.state_usage.tolist())}
        if self.half:
            rep["確定の割合"] = round(torch.sigmoid(self.decided_logit).mean().item(), 3)
        return rep


class MembraneBlendFFN(BlendFFN):
    """Blend layer + a special "membrane" layer between neighbouring pixels (idea by 皇杞 禱璃).

    The membrane sits between pixel t-1 and pixel t and lets information flow
    out of t-1 and into t, changing each pixel's "mass" (the size of its value).
    Its shape (one of N_COLORS learned shapes, picked by the same router as the
    colour) sets how heavy the effect is on each side:
      out  - how much of pixel t-1 leaves through the membrane (decided by t-1)
      perm - how much of that flow pixel t lets in (decided by t)
    What t does not let in is lost, so mass is NOT conserved: the membrane can
    make the sequence lighter. A language model writes left to right, so flow
    only goes forward in time: pixel t-1 must never be changed by pixel t
    (that would let it see the answer it is trying to predict).
    """

    def __init__(self, d, n_colors=N_COLORS):
        super().__init__(d, n_colors)
        self.shape_out = nn.Parameter(torch.full((n_colors, d), -1.0))  # ~27 % leaves
        self.shape_perm = nn.Parameter(torch.zeros(n_colors, d))        # 50 % let in
        self._carry = None
        self.register_buffer("mass_stats", torch.zeros(3), persistent=False)  # out, in, lost

    def forward(self, x):
        upd = self.composite(x)
        xf = x.float()
        a = torch.sigmoid(xf * self.gain + self.bias)
        p = F.softmax(self.router(xf), dim=-1)
        give = (p @ torch.sigmoid(self.shape_out)) * a          # leaves this pixel
        perm = p @ torch.sigmoid(self.shape_perm)                # receiver's permeability
        if give.dim() == 3:
            prev = torch.zeros_like(give[:, :1])
            if not self.training and give.shape[1] == 1 and self._carry is not None:
                prev = self._carry
            came = torch.cat([prev, give[:, :-1]], dim=1)        # what left the previous pixel
            if not self.training:
                self._carry = give[:, -1:].detach()
        else:
            came = torch.zeros_like(give)
        got = perm * came
        with torch.no_grad():
            self.mass_stats.mul_(0.99).add_(0.01 * torch.stack(
                [give.mean(), got.mean(), (came - got).mean()]))
        return ((upd - give + got) * self.out_scale).to(x.dtype)

    def mass_report(self):
        o, i, l = self.mass_stats.tolist()
        return {"流出": round(o, 4), "流入": round(i, 4), "消失": round(l, 4)}


class NoFFN(nn.Module):
    """Control: the block keeps only attention."""

    def forward(self, x):
        return torch.zeros_like(x)


N_CHAR_CLASSES = 12
SOURCES = ("noise", "charclass", "prev")


def char_class(px):
    """px: (..., 3) long bytes -> class id. ASCII pixels hold up to 3 chars,
    so they are classed by their first byte; 3-byte pixels by code point."""
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    cp = ((r & 0x0F) << 12) | ((g & 0x3F) << 6) | (b & 0x3F)
    cls = torch.full_like(r, 11)                                     # other
    is3 = (r >= 0xE0) & (r <= 0xEF)
    cls = torch.where(is3, torch.full_like(r, 10), cls)              # other 3-byte
    cls = torch.where(is3 & (cp >= 0x3000) & (cp < 0x3040), torch.full_like(r, 9), cls)  # CJK punctuation
    cls = torch.where(is3 & (cp >= 0x4E00) & (cp < 0xA000), torch.full_like(r, 8), cls)  # kanji
    cls = torch.where(is3 & (cp >= 0x30A0) & (cp < 0x3100), torch.full_like(r, 7), cls)  # katakana
    cls = torch.where(is3 & (cp >= 0x3040) & (cp < 0x30A0), torch.full_like(r, 6), cls)  # hiragana
    cls = torch.where((r >= 0xC2) & (r <= 0xDF), torch.full_like(r, 5), cls)            # 2-byte
    asc = r < 0x80
    cls = torch.where(asc, torch.full_like(r, 4), cls)                                  # ASCII symbol
    cls = torch.where(asc & ((r == 0x20) | (r == 0x09) | (r == 0x0A) | (r == 0x0D)),
                      torch.full_like(r, 3), cls)                                       # whitespace
    cls = torch.where(asc & (r >= 0x30) & (r <= 0x39), torch.full_like(r, 2), cls)      # digit
    letter = asc & (((r >= 0x41) & (r <= 0x5A)) | ((r >= 0x61) & (r <= 0x7A)))
    cls = torch.where(letter, torch.full_like(r, 1), cls)                               # letter
    return torch.where(r == 0xFE, torch.zeros_like(r), cls)                             # control


class AuxInputBlock(nn.Module):
    """A second input port in front of a middle / top block.

    It is not the bottom input fed again: it carries OTHER information, and its
    content is swappable. A router picks, per token, which source to listen to
    ("re-arranged to whatever fits at the moment"):
      noise     - fresh Gaussian noise every forward (also at inference)
      charclass - what kind of character this pixel is (kana/kanji/ASCII/...)
      prev      - the embedding of the previous pixel
    x += g * sum_s p_s * source_s. g starts at 0: training decides how much.
    """

    def __init__(self, blk, store, d, sources=SOURCES):
        super().__init__()
        self.blk, self.store, self.sources = blk, store, tuple(sources)
        self.g = nn.Parameter(torch.zeros(d))
        self.router = nn.Linear(d, len(self.sources), bias=False)
        if "noise" in self.sources:
            self.noise_scale = nn.Parameter(torch.ones(d))
        if "charclass" in self.sources:
            self.cls_emb = nn.Embedding(N_CHAR_CLASSES, d)
            nn.init.normal_(self.cls_emb.weight, 0.0, 0.02)
        self.register_buffer("usage", torch.zeros(len(self.sources)), persistent=False)

    def source(self, name, x, cache):
        x0, px = self.store["x0"], self.store["px"]
        if name == "noise":
            return torch.randn_like(x) * self.noise_scale
        if name == "charclass":
            return self.cls_emb(char_class(px))
        # prev: previous pixel's embedding (kept across decode steps in the cache)
        first = torch.zeros_like(x0[:, :1])
        if cache is not None and cache.get("aux_prev") is not None:
            first = cache["aux_prev"]
        if cache is not None:
            cache["aux_prev"] = x0[:, -1:]
        return torch.cat([first, x0[:, :-1]], dim=1)

    def forward(self, x, cos, sin, cache=None):
        p = F.softmax(self.router(x.float()), dim=-1)                 # (B, T, S)
        aux = sum(p[..., i:i + 1] * self.source(n, x, cache).float()
                  for i, n in enumerate(self.sources))
        with torch.no_grad():
            self.usage.mul_(0.99).add_(0.01 * p.mean(dim=(0, 1)))
        return self.blk(x + (self.g * aux).to(x.dtype), cos, sin, cache)

    def usage_report(self):
        return {n: round(v, 3) for n, v in zip(self.sources, self.usage.tolist())}


class GravityField(nn.Module):
    """Black-hole-like gravity points between layers (idea by 皇杞 禱璃).

    Gravity points ("wells") sit every `period` pixels at one layer (the layer
    is the "time" the well appears). Each well pulls information in from the
    pixels before it (horizontal) AND from the layers below it (vertical),
    rotating it as it falls in (spiral: the angle grows with distance), so the
    well holds a compressed mix of everything around it. The pull weakens with
    distance as (1 + distance) ** -G, G = gravity strength (learned).
    The pixels that were pulled from lose part of their content (drain); the
    pixels after the well and the layers above it receive the compressed
    information, weaker the farther they are. Language models write left to
    right, so a well only pulls from earlier pixels and lower layers.
    Knobs: layer (when), period/offset (where), strength G, radius (range in
    pixels), v_range (range in layers), direction (rotation sense). During
    training the offset is random each step (source of randomness).
    """

    def __init__(self, d, n_layer, layer, period=32, radius=32, v_range=2,
                 direction=1.0, random_offset=True, repel=False):
        super().__init__()
        # repel=True: a repulsion point (idea by 皇杞 禱璃). It drains the pixels
        # near it the same way, but pushes the content OUTWARD: delivery grows
        # with distance (1 - pull) and stops at the edge of the range, so what
        # is thrown beyond the range (or past the top layer) is lost.
        self.repel = repel
        self.d, self.layer, self.P, self.R, self.Kv = d, layer, period, radius, v_range
        self.direction, self.random_offset = direction, random_offset
        self.strength = nn.Parameter(torch.tensor(1.0))              # G = softplus(.) ~ 1.3
        self.omega = nn.Parameter(torch.linspace(0.02, 0.4, d // 2))  # spin per channel pair
        self.drain = nn.Parameter(torch.tensor(-2.0))                 # sigmoid -> 12 %
        self.gates = nn.Parameter(torch.zeros(n_layer, d))            # how much each layer takes in
        self.state = {}

    def G(self):
        return F.softplus(self.strength)

    def kernel(self, dp, dl):
        return (1 + torch.sqrt(dp.float() ** 2 + dl.float() ** 2)) ** (-self.G())

    def rotate(self, x, angle):
        """x: (..., d); angle broadcastable to x[..., 0]."""
        th = angle[..., None] * self.omega
        c, s_ = th.cos(), th.sin()
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s_, x1 * s_ + x2 * c), dim=-1).flatten(-2)

    def begin(self):
        off = int(torch.randint(0, self.P, ())) if (self.training and self.random_offset) else 0
        self.state = {"off": off, "hist": {}, "W": None}

    def make_wells(self, idx):
        st, H = self.state, self.state["hist"]
        Lh = H[idx].shape[1]
        dev = H[idx].device
        gpos = torch.arange(st["off"], Lh, self.P, device=dev)
        if len(gpos) == 0:
            return
        r = torch.arange(self.R, device=dev)
        pos = gpos[:, None] - r[None]                                 # (nW, R)
        valid = pos >= 0
        layers = list(range(max(0, idx - self.Kv), idx + 1))
        dl = torch.tensor([idx - l for l in layers], device=dev)      # (nL,)
        X = torch.stack([H[l].float()[:, pos.clamp(min=0)] for l in layers])  # (nL,B,nW,R,d)
        ang = self.direction * (r[None, :] + dl[:, None]).float()     # (nL, R)
        X = self.rotate(X, ang[:, None, None, :])
        w = self.kernel(r[None, :], dl[:, None])[:, None, :] * valid[None]   # (nL, nW, R)
        w = w / w.sum(dim=(0, 2), keepdim=True).clamp(min=1e-6)
        st["W"] = torch.einsum("lwr,lbwrd->bwd", w, X)                # compressed wells
        st["nW"] = len(gpos)

    def receive(self, idx, T, Lh, dev):
        st = self.state
        t = torch.arange(Lh - T, Lh, device=dev)
        k = torch.div(t - st["off"], self.P, rounding_mode="floor")
        dt = t - (st["off"] + k * self.P)
        ok = (t >= st["off"]) & (dt < self.R) & (k < st["nW"])
        k_ = self.kernel(dt, torch.tensor(idx - self.layer, device=dev))
        amt = ((1 - k_) if self.repel else k_) * ok
        return st["W"][:, k.clamp(0, st["nW"] - 1)] * amt[None, :, None]

    def drain_of(self, x, T, Lh):
        st = self.state
        t = torch.arange(Lh - T, Lh, device=x.device)
        nxt = st["off"] + torch.div(t - st["off"] + self.P - 1, self.P, rounding_mode="floor").clamp(min=0) * self.P
        dp = nxt - t
        amt = torch.sigmoid(self.drain) * self.kernel(dp, torch.zeros_like(dp)) * (dp < self.R)
        return x.float() * amt[None, :, None]

    def report(self):
        return {"type": "反発点" if self.repel else "重力点", "layer": self.layer,
                "G": round(self.G().item(), 3), "drain": round(torch.sigmoid(self.drain).item(), 3),
                "omega_mean": round(self.omega.abs().mean().item(), 3),
                "gate_by_layer": [round(v, 4) for v in self.gates.abs().mean(1).tolist()]}


class GravityBlock(nn.Module):
    """Wraps a block: records its input for the field, applies pull / drain / receive."""

    def __init__(self, blk, field_holder, idx):
        super().__init__()
        self.blk, self.idx = blk, idx
        self._f = field_holder            # list holding the field (not a submodule here)

    def forward(self, x, cos, sin, cache=None):
        i = self.idx
        H = x
        if cache is not None:
            if cache.get("g_hist") is not None:
                H = torch.cat([cache["g_hist"], x], dim=1)
            cache["g_hist"] = H.detach()
        T, Lh = x.shape[1], H.shape[1]
        total = torch.zeros_like(x, dtype=torch.float32)
        for f in self._f:
            if i == 0:
                f.begin()
            f.state["hist"][i] = H
            upd = torch.zeros_like(total)
            if i == f.layer:
                f.make_wells(i)
                upd = upd - f.drain_of(x, T, Lh)
            if f.state.get("W") is not None and f.layer <= i <= f.layer + f.Kv:
                upd = upd + f.receive(i, T, Lh, x.device)
            total = total + f.gates[i] * upd
        x = x + total.to(x.dtype)
        return self.blk(x, cos, sin, cache)


def add_gravity(model, v_range=2, points=("gravity",)):
    """points: sequence of "gravity" / "repel". Gravity sits at the middle layer;
    a repulsion point sits one layer lower when both are present."""
    n = len(model.blocks)
    d = model.cfg.d_model
    fields = []
    for kind in points:
        layer = n // 2 if (kind == "gravity" or len(points) == 1) else max(0, n // 2 - 1)
        fields.append(GravityField(d, n, layer=layer, v_range=v_range, repel=(kind == "repel")))
    model.gravity = nn.ModuleList(fields)   # registered once, so the optimizer sees them
    for i in range(n):
        model.blocks[i] = GravityBlock(model.blocks[i], list(fields), i)
    return model


def ffn_of(blk):
    while hasattr(blk, "blk"):
        blk = blk.blk
    return blk.mlp


def aux_layers(n_layer, where):
    return {"mid": [n_layer // 2], "top": [n_layer - 1],
            "all": list(range(1, n_layer))}[where]


class TwistField(nn.Module):
    """案29・30 (idea by 皇杞 禱璃): spin the state fast so it twists through the layers.

    At every layer each channel pair is rotated by an angle that depends on the
    pixel itself: speed = OMEGA_MAX * tanh(W_l x) (up to half a turn per layer,
    "fast"). Stacked layers turn the pair again and again, like twisting a rod.
    Two ways to read the answer at the top:
      angle - 案29: only the direction of every pair ("the angle of the surface")
              is read; its length is thrown away.
      depth - 案30: the total angle turned, NOT folded back into one turn
              ("how deep the twist goes", counted in turns). A full extra turn
              looks the same on the surface but gives a different depth,
              like a winding number.
    Speeds start at 0 and readout gates start at 0: training decides.
    Each pixel twists on its own, so no information moves between pixels.
    """
    OMEGA_MAX = math.pi

    def __init__(self, d, n_layer, read_angle=True, read_depth=False):
        super().__init__()
        self.d, self.read_angle, self.read_depth = d, read_angle, read_depth
        self.speed = nn.ModuleList([nn.Linear(d, d // 2, bias=False) for _ in range(n_layer)])
        for lin in self.speed:
            nn.init.zeros_(lin.weight)
        if read_angle:
            self.read_a = nn.Linear(d, d, bias=False)
            self.gate_a = nn.Parameter(torch.zeros(d))
        if read_depth:
            self.read_d = nn.Linear(d // 2, d, bias=False)
            self.gate_d = nn.Parameter(torch.zeros(d))
        self.phi = None
        self.register_buffer("turn_stats", torch.zeros(2), persistent=False)  # mean |turns|, max

    def twist(self, i, x):
        xf = x.float()
        ang = self.OMEGA_MAX * torch.tanh(self.speed[i](xf))         # (..., d/2)
        self.phi = ang if i == 0 else self.phi + ang
        c, s_ = ang.cos(), ang.sin()
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        return torch.stack((x1 * c - x2 * s_, x1 * s_ + x2 * c), -1).flatten(-2).to(x.dtype)

    def readout(self, x):
        xf = x.float()
        out = xf
        if self.read_angle:   # direction of each pair only (unit circle)
            pr = xf.unflatten(-1, (self.d // 2, 2))
            unit = (pr / pr.norm(dim=-1, keepdim=True).clamp(min=1e-6)).flatten(-2)
            out = out + self.gate_a * self.read_a(unit)
        if self.read_depth:   # unwrapped total angle, in turns
            turns = self.phi / (2 * math.pi)
            out = out + self.gate_d * self.read_d(turns)
            with torch.no_grad():
                self.turn_stats.mul_(0.99).add_(0.01 * torch.stack(
                    [turns.abs().mean(), turns.abs().max()]))
        return out.to(x.dtype)

    def report(self):
        rep = {"speed_mean_abs": [round(l.weight.abs().mean().item(), 5) for l in self.speed]}
        if self.read_angle:
            rep["angle_gate"] = round(self.gate_a.abs().mean().item(), 4)
        if self.read_depth:
            rep["depth_gate"] = round(self.gate_d.abs().mean().item(), 4)
            rep["turns_mean_abs"], rep["turns_max"] = [round(v, 3) for v in self.turn_stats.tolist()]
        return rep


class TwistBlock(nn.Module):
    """Twists the input of block i; the last block also reads the answer out."""

    def __init__(self, blk, holder, idx, last):
        super().__init__()
        self.blk, self.idx, self.last = blk, idx, last
        self._f = holder                    # [field], not a submodule here

    def forward(self, x, cos, sin, cache=None):
        f = self._f[0]
        y = self.blk(f.twist(self.idx, x), cos, sin, cache)
        return f.readout(y) if self.last else y


def add_twist(model, read_angle, read_depth):
    n = len(model.blocks)
    f = TwistField(model.cfg.d_model, n, read_angle, read_depth)
    model.twist = f
    for i in range(n):
        model.blocks[i] = TwistBlock(model.blocks[i], [f], i, i == n - 1)
    return model

class TwistField3(TwistField):
    """案70: the twist of 案29/30 in three dimensions (qutrit-like).

    Instead of turning channel PAIRS in a plane (a qubit phase), channel TRIPLETS
    are turned in 3-D space about an axis: a rotation in SO(3), the same group as
    the hue rotation of 案13 (120 deg about the grey axis = a qutrit X gate).
    Per layer, the angle comes from the pixel itself (OMEGA_MAX * tanh(W x), W
    starts at 0) and the axis of every triplet is learned (starts on the grey axis
    (1,1,1)/sqrt3). The total angle is accumulated and read out as depth (turns),
    like twist_depth. Leftover channels (d mod 3) are not turned."""

    def __init__(self, d, n_layer):
        nn.Module.__init__(self)
        self.d, self.nt = d, d // 3
        self.read_angle, self.read_depth = False, True
        self.speed = nn.ModuleList([nn.Linear(d, self.nt, bias=False) for _ in range(n_layer)])
        for lin in self.speed:
            nn.init.zeros_(lin.weight)
        self.axis = nn.Parameter(torch.ones(n_layer, self.nt, 3))
        self.read_d = nn.Linear(self.nt, d, bias=False)
        self.gate_d = nn.Parameter(torch.zeros(d))
        self.phi = None
        self.register_buffer("turn_stats", torch.zeros(2), persistent=False)

    def twist(self, i, x):
        xf = x.float()
        ang = self.OMEGA_MAX * torch.tanh(self.speed[i](xf))               # (..., nt)
        self.phi = ang if i == 0 else self.phi + ang
        k = self.axis[i] / self.axis[i].norm(dim=-1, keepdim=True).clamp(min=1e-6)   # (nt, 3)
        n3 = self.nt * 3
        v = xf[..., :n3].unflatten(-1, (self.nt, 3))
        c, s_ = ang.cos()[..., None], ang.sin()[..., None]
        kv = (k * v).sum(-1, keepdim=True)
        rot = v * c + torch.cross(k.expand_as(v), v, dim=-1) * s_ + k * kv * (1 - c)   # Rodrigues
        return torch.cat([rot.flatten(-2), xf[..., n3:]], -1).to(x.dtype)

    def report(self):
        rep = super().report()
        k = self.axis / self.axis.norm(dim=-1, keepdim=True)
        grey = torch.full((3,), 3 ** -0.5, device=k.device)
        rep["axis_cos_to_grey"] = [round(v, 3) for v in (k @ grey).abs().mean(-1).tolist()]
        return rep


def add_twist3(model):
    n = len(model.blocks)
    f = TwistField3(model.cfg.d_model, n)
    model.twist = f
    for i in range(n):
        model.blocks[i] = TwistBlock(model.blocks[i], [f], i, i == n - 1)
    return model



class ShatterRefine(nn.Module):
    """案32 (idea by 皇杞 禱璃): shatter the result that came from "the future", let the
    fragments denature it, and extract elements from the difference to the real future.

    1. draft  - a small head guesses the next pixel from the top hidden state
                (the result that "came out of the future": a guess of what comes next).
    2. shatter- the guess, as an expected embedding, is cut into K fragments; in
                training a random half of the fragments is destroyed each step.
    3. denature - the surviving fragments are mixed back into the hidden state:
                the final prediction is made from this changed state.
    4. extract - in training the REAL next pixel is known. The difference
                (real future - draft) is the "element" the draft missed. An
                extractor learns to predict that difference from the hidden state
                alone, and its guess is mixed in as well, so at generation time the
                model already carries what it usually gets wrong.
    The real future is used ONLY as a training target (a loss), never as an input,
    so nothing leaks: every step uses only the pixels before it.
    """

    def __init__(self, norm, embed, d, k=8):
        super().__init__()
        self.norm, self.embed, self.k = norm, embed, k     # embed: shared table (not owned)
        self.draft = nn.Linear(d, 3 * 256, bias=False)
        self.mix = nn.Sequential(nn.Linear(d, d, bias=False), nn.SiLU(), nn.Linear(d, d, bias=False))
        self.extract = nn.Sequential(nn.Linear(d, d, bias=False), nn.SiLU(), nn.Linear(d, d, bias=False))
        self.g_frag = nn.Parameter(torch.zeros(d))
        self.g_ext = nn.Parameter(torch.zeros(d))
        self.keep = 0.5
        self.last = {}
        self.register_buffer("stats", torch.zeros(3), persistent=False)  # draft CE, extract err, |diff|

    def expected_emb(self, logits):
        """(..., 3, 256) logits -> probability-weighted sum of pixel embeddings (..., d)."""
        w = self.embed.weight.float().view(3, 256, -1)
        return torch.einsum("...cv,cvd->...d", F.softmax(logits.float(), -1), w)

    def forward(self, x):
        h = self.norm(x)
        hf = h.float()
        logits = self.draft(hf).unflatten(-1, (3, 256))
        e = self.expected_emb(logits)                         # the draft, as one vector
        pieces = e.unflatten(-1, (self.k, -1))                # shatter into K fragments
        if self.training:
            alive = (torch.rand(pieces.shape[:-1] + (1,), device=x.device) < self.keep).float()
            pieces = pieces * alive / self.keep
        frag = pieces.flatten(-2)
        ext = self.extract(hf)
        self.last = {"logits": logits, "e": e, "ext": ext}
        out = hf + self.g_frag * self.mix(frag) + self.g_ext * ext
        return out.to(h.dtype)

    def aux_loss(self, target):
        """target: (B, T, 3) real next pixels. Draft CE + extraction error."""
        L = self.last
        ce = F.cross_entropy(L["logits"].reshape(-1, 256), target.reshape(-1).long())
        off = torch.arange(3, device=target.device) * 256
        real = self.embed(target.long() + off).sum(dim=2).float()
        diff = (real - L["e"]).detach()                       # what the draft missed
        err = F.mse_loss(L["ext"], diff)
        with torch.no_grad():
            self.stats.mul_(0.99).add_(0.01 * torch.stack([ce, err, diff.abs().mean()]))
        return ce + err

    def report(self):
        ce, err, dif = self.stats.tolist()
        return {"draft_ce": round(ce, 4), "extract_mse": round(err, 5), "diff_mean_abs": round(dif, 5),
                "frag_gate": round(self.g_frag.abs().mean().item(), 4),
                "extract_gate": round(self.g_ext.abs().mean().item(), 4)}


def add_shatter(model):
    import types
    d = model.cfg.d_model
    sh = ShatterRefine(model.norm, model.embed, d)
    model.norm = sh                       # hidden() ends with self.norm(x)
    model.shatter = sh
    base_forward = model.forward

    def forward(self, pixels, loss_mask=None):
        loss = base_forward(pixels, loss_mask)
        if self.training:                 # eval / reported bits-per-byte = main loss only
            loss = loss + 0.5 * sh.aux_loss(pixels[:, 1:])
        return loss

    model.forward = types.MethodType(forward, model)
    return model


class FoldMix(nn.Module):
    """案35・36 (idea by 皇杞 禱璃s): stretch, denature, bundle and fold.

    mode "fold" (案35): stretch the d channels to 2d, denature the two halves in
      DIFFERENT ways (one bent by tanh, one waved by sin), then fold the sheet in
      two: the second half is flipped (folding turns it over) and laid on the
      first, so parts that were changed differently overlap. Like kneading dough
      (the baker's map: stretch + fold, the classic mixing in chaos theory).
    mode "thick" (案36): keep folding. The d channels form a sheet of width d;
      each fold halves the width and doubles the thickness (sheets), and each
      fold denatures the turned-over half with its own strength. After n folds
      there are 2**n sheets: thickness grows exponentially, like the 2**n states
      of n qubits. The stacked sheets then interact through the thickness
      (a learned mix across sheets) and the sheet is unfolded back to d.
    Every pixel is folded on its own: no information moves between pixels.
    """

    def __init__(self, d, mode="fold", n_folds=4):
        super().__init__()
        self.mode, self.d = mode, d
        if mode == "fold":
            self.stretch = nn.Linear(d, 2 * d, bias=False)
            self.out = nn.Linear(d, d, bias=False)
        else:
            while d % (2 ** n_folds):
                n_folds -= 1
            self.n = n_folds
            S = 2 ** n_folds
            self.bend = nn.Parameter(torch.ones(n_folds))              # denaturing per fold
            self.sign = nn.Parameter(torch.linspace(-1, 1, n_folds))   # how the turned half is laid
            self.through = nn.Parameter(torch.eye(S) + 0.01 * torch.randn(S, S))  # mix across sheets
            self.out = nn.Linear(d, d, bias=False)
        self.g = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        xf = x.float()
        if self.mode == "fold":
            left, right = self.stretch(xf).chunk(2, dim=-1)
            v = torch.tanh(left) + torch.sin(right).flip(-1)            # fold: right half turned over
        else:
            sh = xf.unsqueeze(-2)                                       # (..., 1 sheet, d)
            for k in range(self.n):
                W = sh.shape[-1] // 2
                l, r = sh[..., :W], sh[..., W:].flip(-1)                # turn the far half over
                r = torch.tanh(self.bend[k] * r) * self.sign[k]         # this fold's own denaturing
                sh = torch.cat([l, r], dim=-2)                          # thickness x2, width /2
            sh = F.silu(torch.einsum("st,...tw->...sw", self.through, sh))  # through the thickness
            v = sh.flatten(-2)                                          # unfold back to d
        return x + (self.g * self.out(v)).to(x.dtype)

    def report(self):
        rep = {"mode": self.mode, "gate": round(self.g.abs().mean().item(), 4)}
        if self.mode == "thick":
            rep["sheets"] = 2 ** self.n
            rep["bend"] = [round(v, 3) for v in self.bend.tolist()]
            rep["sign"] = [round(v, 3) for v in self.sign.tolist()]
        return rep


class FoldBlock(nn.Module):
    def __init__(self, blk, folds):
        super().__init__()
        self.blk, self.folds = blk, nn.ModuleList(folds)

    def forward(self, x, cos, sin, cache=None):
        y = self.blk(x, cos, sin, cache)
        for f in self.folds:
            y = f(y)
        return y

    def fold_report(self):
        return [f.report() for f in self.folds]


class WrapBlock(nn.Module):
    """案38 (idea by 皇杞 禱璃): wrap measured (decided) information in undecided
    information, so the decided information becomes undecided again.

    Before the block, some channels are measured: snapped to +-1 (decided).
    Each decided bit is then wrapped in an undecided "shell": a key that flips
    the bit with probability q. q is not fixed: it comes from the rest of the
    state (the undecided part), q = 0.5 * sigmoid(W x), at most 50 %.
      training   - a real coin is tossed: the bit is flipped with probability q
      generation - the expected value is used: bit * (1 - 2q)
    With q = 0 the bit stays decided; with q = 0.5 it is completely undecided
    (it looks like a fair coin, like a bit hidden by a one-time pad).
    Which channels are measured and how strongly they are wrapped are learned.
    """

    def __init__(self, blk, d):
        super().__init__()
        self.blk = blk
        init = torch.full((d,), -2.0)
        init[: max(1, d // 16)] = 2.0
        self.mask_logit = nn.Parameter(init)
        self.scale = nn.Parameter(torch.ones(d))
        self.shell = nn.Linear(d, d, bias=True)
        nn.init.zeros_(self.shell.weight)
        nn.init.constant_(self.shell.bias, -2.0)          # q starts near 6 %
        self.register_buffer("q_mean", torch.zeros(()), persistent=False)

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        m = torch.sigmoid(self.mask_logit)
        m = (m > 0.5).to(m.dtype) + m - m.detach()
        bit = _STSign.apply(xf)                                   # decided
        q = 0.5 * torch.sigmoid(self.shell(xf * (1 - m)))         # shell from the undecided part
        if self.training:
            flip = (torch.rand_like(q) < q).float()
            key = 1 - 2 * flip                                     # +1 or -1
            key = key + (1 - 2 * q) - (1 - 2 * q).detach()         # gradient through q
        else:
            key = 1 - 2 * q
        with torch.no_grad():
            self.q_mean.mul_(0.99).add_(0.01 * (q * m).sum() / (m.sum() * q[..., 0].numel()).clamp(min=1))
        wrapped = bit * key
        x = (m * wrapped * self.scale + (1 - m) * xf).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def wrap_report(self):
        return {"measured_share": round((torch.sigmoid(self.mask_logit) > 0.5).float().mean().item(), 4),
                "mean_flip_prob": round(self.q_mean.item(), 4)}


class ShadowBlock(nn.Module):
    """案40 (idea by 皇杞 禱璃): transfer the SHADOW of a fluctuation. Nothing really
    fluctuates, but it looks as if it did, and that is what changes the state.

    A table of 4096 noise patterns is drawn once (fixed seed) and frozen. Which
    pattern is laid on the state is picked by the state itself: the signs of
    its first 12 channels form a 12-bit number (a different shuffle per layer).
    The pattern looks like fresh random noise, but the same state always gets
    the same "noise": it is deterministic, like the pseudo-random numbers of a
    computer or deterministic chaos. So training and generation see exactly the
    same thing (real noise, `noise_top`, differs between the two).
    How strongly the shadow is imprinted is learned per layer (starts at 0).
    """
    N_PAT, BITS = 4096, 12

    def __init__(self, blk, d, layer):
        super().__init__()
        self.blk = blk
        g = torch.Generator().manual_seed(1234 + layer)
        self.register_buffer("patterns", torch.randn(self.N_PAT, d, generator=g))
        self.register_buffer("weights", 2 ** torch.arange(self.BITS))
        self.salt = (layer * 977) % self.N_PAT
        self.g = nn.Parameter(torch.zeros(d))

    def forward(self, x, cos, sin, cache=None):
        bits = (x[..., :self.BITS] > 0).long()
        idx = ((bits * self.weights).sum(-1) + self.salt) % self.N_PAT
        shadow = self.patterns[idx]                                  # looks like noise
        x = x + (self.g * shadow).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def shadow_report(self):
        return round(self.g.abs().mean().item(), 4)


class RippleBlock(nn.Module):
    """案55 (idea by 皇杞 禱璃): the fluctuation caused by observing one result spreads
    like a butterfly effect; when the fluctuations of several observation points
    collide, do they cancel, combine, or stay undecided?

    Observation: k observables o = W x are measured (snapped to +-|scale|).
    The measurement kicks the state; the kick  delta = measured - o  is the
    "fluctuation". Where to observe is learned per position (m = sigmoid(...)),
    so many points can observe at once.
    Spreading: every kick leaves as a wave with its own phase theta and travels
    to all LATER pixels (never earlier ones), turning by omega and fading by rho
    each step:  w_t = rho e^{i omega} w_{t-1} + m_t delta_t e^{i theta_t}.
    Through the residual stream the waves change what later layers measure, and
    a measurement is a sign (a jump), so a tiny upstream ripple can flip a
    downstream result: that is where the butterfly effect comes from.
    Collision: at every pixel, waves from many sources meet. A qutrit per channel
    (softmax over 3, learned, starts at 1/3 each) chooses how they meet:
      cancel     - coherent sum, projected to the real axis: Re(w); phases can
                   annihilate each other (interference)
      combine    - incoherent sum: sum of |kick| with the same fading; never cancels
      undecided  - the full complex sum is kept, (Re w, Im w), not projected,
                   so later layers can still interfere it again
    The read-out starts at zero, so the block starts as the plain model.
    Generation keeps the waves in the cache (recurrent form) and gives exactly
    the same numbers as the full pass (kernel form)."""

    def __init__(self, blk, d):
        super().__init__()
        self.blk = blk
        self.k = k = max(1, d // 16)
        self.obs = nn.Linear(d, k, bias=False)
        self.scale = nn.Parameter(torch.ones(k))
        self.where = nn.Linear(d, 1)
        nn.init.zeros_(self.where.weight)
        nn.init.constant_(self.where.bias, -1.0)                 # observe ~27 % at start
        self.phase = nn.Linear(d, k, bias=False)
        nn.init.zeros_(self.phase.weight)
        self.rho_logit = nn.Parameter(torch.full((k,), 2.2))     # fade ~0.9 per pixel
        self.omega = nn.Parameter(torch.linspace(0.05, math.pi / 2, k))
        self.mode = nn.Linear(d, 3 * k)
        nn.init.zeros_(self.mode.weight)
        nn.init.zeros_(self.mode.bias)
        self.out = nn.Linear(4 * k, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.register_buffer("mode_mean", torch.full((3,), 1 / 3), persistent=False)

    def _kernels(self, T, device):
        n = torch.arange(T, device=device)
        lag = (n[:, None] - n[None, :]).float()                  # t - s
        low = lag >= 0
        lag = lag.clamp(min=0)
        rho = torch.sigmoid(self.rho_logit)
        decay = torch.exp(lag[None] * torch.log(rho)[:, None, None]) * low  # (k, T, T)
        ang = lag[None] * self.omega[:, None, None]
        return decay * ang.cos(), decay * ang.sin(), decay, rho

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        B, T, _ = xf.shape
        o = self.obs(xf)
        delta = _STSign.apply(o) * self.scale.abs() - o           # kick of the measurement
        amp = torch.sigmoid(self.where(xf)) * delta               # (B, T, k)
        th = math.pi * torch.tanh(self.phase(xf))
        zr, zi = amp * th.cos(), amp * th.sin()
        Kc, Ks, Kd, rho = self._kernels(T, xf.device)
        ein = lambda K, z: torch.einsum("kts,bsk->btk", K, z)
        wr = ein(Kc, zr) - ein(Ks, zi)
        wi = ein(Ks, zr) + ein(Kc, zi)
        u = ein(Kd, amp.abs())
        if cache is not None:
            st = cache.get("ripple")
            if st is not None:                                    # waves from earlier pixels
                w0r, w0i, u0 = st
                t1 = torch.arange(1, T + 1, device=xf.device, dtype=xf.dtype)[:, None]
                pw = rho ** t1                                    # (T, k)
                c_, s_ = (t1 * self.omega).cos() * pw, (t1 * self.omega).sin() * pw
                wr = wr + c_ * w0r - s_ * w0i
                wi = wi + s_ * w0r + c_ * w0i
                u = u + pw * u0
            cache["ripple"] = (wr[:, -1:].detach(), wi[:, -1:].detach(), u[:, -1:].detach())
        pm = F.softmax(self.mode(xf).unflatten(-1, (self.k, 3)), dim=-1)   # qutrit per channel
        feats = torch.cat([pm[..., 0] * wr, pm[..., 1] * u,
                           pm[..., 2] * wr, pm[..., 2] * wi], dim=-1)
        with torch.no_grad():
            self.mode_mean.mul_(0.99).add_(0.01 * pm.mean(dim=(0, 1, 2)))
        x = x + self.out(feats).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def ripple_report(self):
        cancel, combine, undecided = self.mode_mean.tolist()
        return {"cancel": round(cancel, 3), "combine": round(combine, 3),
                "undecided": round(undecided, 3),
                "fade": round(torch.sigmoid(self.rho_logit).mean().item(), 3),
                "out_gain": round(self.out.weight.abs().mean().item(), 5)}


class PeelBlock(nn.Module):
    """案57 (idea by 皇杞 禱璃): peel half of the observed / unobserved shell, expose the
    unobserved inside, observe it there so the information changes, and watch
    whether the changed inside also affects the shell. Does the observed shell
    change? Can the unobserved shell keep its undecided state?

    The state is split into a shell (first half of the channels) and an inside
    (second half); shell channel j covers inside channel j.
      shell    - half of it is observed (pulled toward +-scale = decided), the
                 other half is left as it is (undecided). Learned, starts 50/50.
      peel     - half of the shell is peeled off (learned, starts 50 %); where it
                 is peeled, the inside under it is exposed and observed, i.e.
                 pulled toward +-scale too. That is the change of the inside.
      back     - the change of the inside (after - before) is passed back to the
                 shell through C, with separate gates for the observed and the
                 unobserved shell (both start at 0 = no influence).
    How strongly to observe is learned (starts at 0.5), since snapping half of all
    channels at full strength would wreck the state.
    The report answers the two questions: how much the observed shell moved and
    how often its decided sign flipped; and whether the unobserved shell stayed
    undecided (uncertainty 4p(1-p), p = sigmoid(2x), after / before).
    Everything is per pixel: nothing moves between pixels."""

    def __init__(self, blk, d):
        super().__init__()
        self.blk = blk
        self.h = h = d // 2
        alt = torch.tensor([2.0, -2.0]).repeat((h + 1) // 2)[:h]
        self.obs_logit = nn.Parameter(alt.clone())               # which shell channels are observed
        # peel half, across both the observed and the unobserved shell
        self.peel_logit = nn.Parameter(torch.tensor([2.0, 2.0, -2.0, -2.0]).repeat((h + 3) // 4)[:h])
        self.obs_strength = nn.Parameter(torch.zeros(h))         # sigmoid -> 0.5
        self.in_strength = nn.Parameter(torch.zeros(h))
        self.scale_s = nn.Parameter(torch.ones(h))
        self.scale_i = nn.Parameter(torch.ones(h))
        self.back = nn.Linear(h, h, bias=False)
        self.g_obs = nn.Parameter(torch.zeros(h))
        self.g_unobs = nn.Parameter(torch.zeros(h))
        self.register_buffer("stats", torch.zeros(5), persistent=False)

    @staticmethod
    def _hard(logit):
        m = torch.sigmoid(logit)
        return (m > 0.5).to(m.dtype) + m - m.detach()

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        S, I = xf[..., :self.h], xf[..., self.h:2 * self.h]
        mo, mp = self._hard(self.obs_logit), self._hard(self.peel_logit)
        eo, ei = torch.sigmoid(self.obs_strength), torch.sigmoid(self.in_strength)
        # shell: observed half pulled toward a decided value
        S = S + mo * eo * (_STSign.apply(S) * self.scale_s.abs() - S)
        # peel: exposed inside is observed -> changed
        I2 = I + mp * ei * (_STSign.apply(I) * self.scale_i.abs() - I)
        push = self.back(I2 - I)
        S2 = S + mo * self.g_obs * push + (1 - mo) * self.g_unobs * push
        with torch.no_grad():
            un = (1 - mo).detach()
            unc = lambda v: (4 * torch.sigmoid(2 * v) * (1 - torch.sigmoid(2 * v)) * un).sum() \
                / (un.sum() * v[..., 0].numel()).clamp(min=1)
            od = mo.detach()
            flips = ((torch.sign(S2) != torch.sign(S)).float() * od).sum() / (od.sum() * S[..., 0].numel()).clamp(min=1)
            moved = ((S2 - S).abs() * od).sum() / (od.sum() * S[..., 0].numel()).clamp(min=1)
            changed = ((I2 - I).abs() * mp.detach()).sum() / (mp.detach().sum() * I[..., 0].numel()).clamp(min=1)
            self.stats.mul_(0.99).add_(0.01 * torch.stack(
                [changed, moved, flips, unc(S2), unc(S)]))
        x = torch.cat([S2, I2, xf[..., 2 * self.h:]], dim=-1).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def peel_report(self):
        changed, moved, flips, unc_after, unc_before = self.stats.tolist()
        return {"observed_share": round((torch.sigmoid(self.obs_logit) > 0.5).float().mean().item(), 3),
                "peeled_share": round((torch.sigmoid(self.peel_logit) > 0.5).float().mean().item(), 3),
                "obs_strength": round(torch.sigmoid(self.obs_strength).mean().item(), 3),
                "inside_strength": round(torch.sigmoid(self.in_strength).mean().item(), 3),
                "inside_change": round(changed, 4),
                "observed_shell_moved": round(moved, 4),
                "observed_shell_flip_rate": round(flips, 4),
                "unobserved_uncertainty_after_over_before": round(unc_after / max(unc_before, 1e-9), 4),
                "gate_to_observed": round(self.g_obs.abs().mean().item(), 4),
                "gate_to_unobserved": round(self.g_unobs.abs().mean().item(), 4)}


class DefineBlock(nn.Module):
    """案59 (idea by 皇杞 禱璃): observe with a strong definition ("this IS such-and-such")
    and see how much the state is bent by the definition; stack observations
    with different definitions and see how it changes; can a state that was
    observed and decided once be overturned?

    Quantum picture: a definition is a measurement basis. Measuring in basis A
    decides the A-answers; measuring afterwards in a different basis B can
    scramble them (z, then x, then z again gives a random z: Stern-Gerlach).
    Here: r = d/8 channels are taken out (z = P x). Three definitions A, B, C
    are three learned rotations Q_j of that space (A starts as "no rotation",
    B and C start turned away from it). Observing with definition j:
        c = Q_j z;  c <- c + s_j (sign(c) * a_j - c);  z = Q_j^T c
    s_j (0..1) is how strongly the definition is imposed (learned, starts 0.5),
    a_j the decided value. A, then B, then C are applied one after another.
    The change goes back into the state through a gate that starts at 0.
    Report: strengths, how far each definition moved the state, and the share
    of A's decided answers that were overturned after B and after C (re-read in
    A's basis, nothing applied)."""

    N_DEF = 3

    def __init__(self, blk, d):
        super().__init__()
        self.blk = blk
        self.r = r = max(2, d // 8)
        self.P = nn.Linear(d, r, bias=False)
        self.U = nn.Linear(r, d, bias=False)
        nn.init.zeros_(self.U.weight)                            # gate at 0: plain model at start
        g = torch.Generator().manual_seed(59)
        skew = torch.zeros(self.N_DEF, r, r)
        for j in range(1, self.N_DEF):
            a = torch.randn(r, r, generator=g) * 0.6
            skew[j] = a - a.T
        self.skew = nn.Parameter(skew)
        self.strength = nn.Parameter(torch.zeros(self.N_DEF))   # sigmoid -> 0.5
        self.value = nn.Parameter(torch.ones(self.N_DEF, r))
        self.register_buffer("stats", torch.zeros(2 + self.N_DEF), persistent=False)

    def bases(self):
        S = self.skew - self.skew.transpose(-1, -2)
        return torch.matrix_exp(0.5 * S)                         # orthogonal rotations

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        z0 = z = self.P(xf)
        Q = self.bases()
        s = torch.sigmoid(self.strength)
        moved, decided_A, over = [], None, []
        for j in range(self.N_DEF):
            c = z @ Q[j].T
            sign = _STSign.apply(c)
            if j == 0:
                decided_A = sign.detach()
            c = c + s[j] * (sign * self.value[j].abs() - c)
            zn = c @ Q[j]
            moved.append((zn - z).detach().abs().mean())
            z = zn
            if j > 0:
                reread = torch.sign((z.detach() @ Q[0].detach().T))
                over.append((reread != decided_A).float().mean())
        with torch.no_grad():
            self.stats.mul_(0.99).add_(0.01 * torch.stack(over + moved))
        x = x + self.U(z - z0).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def define_report(self):
        st = self.stats.tolist()
        n_over = self.N_DEF - 1
        return {"strength": [round(v, 3) for v in torch.sigmoid(self.strength).tolist()],
                "overturned_after": [round(v, 4) for v in st[:n_over]],
                "moved_by": [round(v, 4) for v in st[n_over:]],
                "gate": round(self.U.weight.abs().mean().item(), 5)}


# ---------------------------------------------------------------------------
# Combinations: any ideas from the ledger can be stacked with "+".
#   base (one):      swiglu | blend | none
#   blend options:   neg (案3), bin / tri / quad (案6・10), op (free opacity),
#                    soft (states never collapse, 案8), membrane (案18), hue (案13),
#                    half (measured + unmeasured state, 50/50 at start, 案27)
#   wrappers:        grav / gravh / repel (案20・22), aux_mid / aux_top / aux_all /
#                    noise_top (案4), zeno (案25), ternary (案17), born (案5)
# e.g. "blend+tri+neg+grav", "swiglu+ternary", "blend+quad+membrane+grav+repel".
# ---------------------------------------------------------------------------


def _rodrigues_grey(theta):
    """Rotation about the grey axis (1,1,1)/sqrt3 in RGB space = hue rotation.
    theta: (...,) -> (..., 3, 3). 120 deg maps R->G->B->R: a qutrit X gate."""
    c, s_ = torch.cos(theta), torch.sin(theta)
    k = 1.0 / 3.0
    r3 = 3 ** -0.5
    o = (1 - c) * k
    m = torch.stack([c + o, o - r3 * s_, o + r3 * s_,
                     o + r3 * s_, c + o, o - r3 * s_,
                     o - r3 * s_, o + r3 * s_, c + o], dim=-1)
    return m.unflatten(-1, (3, 3))


class ComboBlendFFN(StateBlendFFN):
    """Blend layer with any mix of: discrete opacity states, negative layer,
    membrane between pixels, hue rotation of the layer colour."""

    def __init__(self, d, n_colors=N_COLORS, states=0, hard=True, free_opacity=False,
                 neg=False, membrane=False, hue=False, half=False):
        super().__init__(d, n_colors, states=max(states, 2), hard=hard,
                         free_opacity=free_opacity, half=half)
        self.use_states, self.neg, self.membrane, self.hue = states, neg, membrane, hue
        if hue:   # each palette colour turns every RGB triplet by its own angle
            self.hue_angle = nn.Parameter(torch.zeros(n_colors, self.nt))
            self._p = None
        if neg:
            self.palette_neg = nn.Parameter(torch.randn(n_colors, d))
            self.router_neg = nn.Linear(d, n_colors, bias=False)
            self.neg_strength = nn.Parameter(torch.zeros(d))
            self.obs_scale = nn.Parameter(torch.full((d,), 0.1))
        if membrane:
            self.shape_out = nn.Parameter(torch.full((n_colors, d), -1.0))
            self.shape_perm = nn.Parameter(torch.zeros(n_colors, d))
            self._mcarry = None
            self.register_buffer("mass_stats", torch.zeros(3), persistent=False)

    def layer_color(self, p):
        b = p @ torch.sigmoid(self.palette)
        if not self.hue:
            return b
        n3 = self.nt * 3
        R = _rodrigues_grey(p @ self.hue_angle)                  # (..., nt, 3, 3)
        bt = b[..., :n3].unflatten(-1, (self.nt, 3))
        bt = (R @ bt[..., None]).squeeze(-1).clamp(0, 1)
        return torch.cat([bt.flatten(-2), b[..., n3:]], dim=-1)

    def apply_opacity(self, p, a, out):
        if self.use_states:
            return super().apply_opacity(p, a, out)
        return BlendFFN.apply_opacity(self, p, a, out)

    def hue_report(self):
        deg = torch.rad2deg(self.hue_angle.detach().float())
        return {"mean_abs_deg": round(deg.abs().mean().item(), 2),
                "near_120deg_share": round(((deg.abs() % 360 - 120).abs() < 15).float().mean().item(), 3)}

    def forward(self, x):
        dt = x.dtype
        upd = self.composite(x)
        xf = x.float()
        if self.membrane:
            a = torch.sigmoid(xf * self.gain + self.bias)
            p = F.softmax(self.router(xf), dim=-1)
            give = (p @ torch.sigmoid(self.shape_out)) * a
            perm = p @ torch.sigmoid(self.shape_perm)
            prev = torch.zeros_like(give[:, :1])
            if not self.training and give.shape[1] == 1 and self._mcarry is not None:
                prev = self._mcarry
            came = torch.cat([prev, give[:, :-1]], dim=1)
            if not self.training:
                self._mcarry = give[:, -1:].detach()
            got = perm * came
            with torch.no_grad():
                self.mass_stats.mul_(0.99).add_(0.01 * torch.stack(
                    [give.mean(), got.mean(), (came - got).mean()]))
            upd = upd - give + got
        if self.neg:
            n = F.softmax(self.router_neg(xf), -1) @ torch.sigmoid(self.palette_neg)
            amp = upd - torch.sigmoid(self.neg_strength) * n
            return (amp * self.out_scale + amp * amp * self.obs_scale).to(dt)
        return (upd * self.out_scale).to(dt)

    def mass_report(self):
        o, i, l = self.mass_stats.tolist()
        return {"流出": round(o, 4), "流入": round(i, 4), "消失": round(l, 4)}


class _STSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, g):
        return g


class ZenoBlock(nn.Module):
    """案25: some channels are "observed" (snapped to +-s) before and after every
    block. A small update cannot flip a snapped channel, so what is written there
    stays frozen across layers (Zeno effect as memory). Which channels are
    observed is learned (straight-through)."""

    def __init__(self, blk, d):
        super().__init__()
        self.blk = blk
        init = torch.full((d,), -2.0)
        init[: max(1, d // 16)] = 2.0          # start with 1/16 of channels observed
        self.mask_logit = nn.Parameter(init)
        self.scale = nn.Parameter(torch.ones(d))

    def mask(self):
        m = torch.sigmoid(self.mask_logit)
        return (m > 0.5).to(m.dtype) + m - m.detach()

    def observe(self, x):
        m = self.mask()
        return (m * _STSign.apply(x.float()) * self.scale + (1 - m) * x.float()).to(x.dtype)

    def forward(self, x, cos, sin, cache=None):
        return self.observe(self.blk(self.observe(x), cos, sin, cache))

    def zeno_report(self):
        return round((torch.sigmoid(self.mask_logit) > 0.5).float().mean().item(), 4)


class TernaryLinear(nn.Linear):
    """案17: weights are -1 / 0 / +1 (times one scale), BitNet b1.58 style.
    Full-precision shadow weights are trained through a straight-through estimator."""

    def forward(self, x):
        w = self.weight
        s = w.abs().mean().clamp(min=1e-5)
        q = (w / s).round().clamp(-1, 1) * s
        return F.linear(x, w + (q - w).detach(), self.bias)


def ternarize(module):
    for name, child in module.named_children():
        if type(child) is nn.Linear:
            t = TernaryLinear(child.in_features, child.out_features, bias=child.bias is not None)
            t.weight = child.weight
            if child.bias is not None:
                t.bias = child.bias
            setattr(module, name, t)
        else:
            ternarize(child)


class BornHead(nn.Module):
    """案5: the head outputs signed amplitudes; probability ~ amplitude**2
    (Born rule). Amplitudes from different features can cancel (interference)."""

    def __init__(self, lin):
        super().__init__()
        self.lin = lin

    def forward(self, z):
        amp = self.lin(z).float()
        return torch.log(amp * amp + 1e-6).to(z.dtype)


def _qfast_default():
    v = os.environ.get("N0A_QFAST")
    if v is None:
        f = Path(__file__).with_name("qfast_mode.txt")
        v = (f.read_text(encoding="utf-8").split() or [""])[0] if f.exists() else ""   # first word: line 2 is q4=...
    return v if v in ("kron4", "real") else False


def _qfast_q4_default():
    """q4 speed-up (prepared 2026-12-23 evening, OFF unless asked): N0A_QFAST_Q4 or a second
    line of qfast_mode.txt reading "q4=exp" / "q4=kron"; anything else = the old q4 path."""
    v = os.environ.get("N0A_QFAST_Q4")
    if v is None:
        f = Path(__file__).with_name("qfast_mode.txt")
        lines = f.read_text(encoding="utf-8").split() if f.exists() else []
        v = next((x[3:] for x in lines if x.startswith("q4=")), "")
    return v if v in ("exp", "kron") else False


def _first_default():
    v = os.environ.get("N0A_QFIRST")
    if v is None:
        f = Path(__file__).with_name("qfast_mode.txt")
        lines = f.read_text(encoding="utf-8").split() if f.exists() else []
        v = next((x[6:] for x in lines if x.startswith("first=")), "")
    return v == "prod"


def _q4_expm_default():
    v = os.environ.get("N0A_Q4_EXPM")
    if v is None:
        f = Path(__file__).with_name("qfast_mode.txt")
        lines = f.read_text(encoding="utf-8").split() if f.exists() else []
        v = next((x[5:] for x in lines if x.startswith("expm=")), "")
    return v if v in ("ps", "auto") else False


class QubitByteHead(nn.Module):
    """案61: one byte = 8 qubits. The 256 values of a colour byte are the 256 basis
    states of an 8-qubit register; the next byte is read by measuring it (Born
    rule). Exact state-vector simulation of a real circuit: superposition,
    interference and entanglement really happen in the maths (no speed-up).
      start     |00000000> (plus the link qubit of 案62, if any)
      layer x3  data re-uploading: each qubit turned by RZ(b) RY(a), a, b from the
                hidden state; then controlled-phase gates on the ring (learned)
      measure   p(byte) = |psi|^2   (qubit 0 = top bit of the byte)
    Added to the normal head: logits = W z + gate * log(p + eps), gate from 0 (案54).

    Quantum versions of earlier ideas (all exact, no sampling: a channel is a
    weighted set of branches; e.g. measuring a qubit without reading it =
    dephasing = (1 - g/2) * psi + (g/2) * Z psi as two branches):
      qhalf   (案27/9/58) after layer 2, qubits 0,1 are measured with strength g
              (learned, starts 0.5 = half measured, half left undecided)
      qzeno   (案25) qubit 0 is measured after layers 1 and 2 (strength learned,
              starts 0.95): repeated measurement should freeze it
      qwrap   (案38/39) after layer 2, qubits 0,1 are measured fully, then each is
              flipped with probability q (learned, <= 0.5): a quantum one-time pad
      qdefine (案59/60) qubit 0 is measured three times in three bases A, B, C
              (A = Z; B, C start as X and Y, mutually unbiased; learned after),
              each with its own strength: does a later definition overturn A?
      qpeel   (案57) after layer 2, the inner bits (qubits 6,7) are measured;
              report: does the shell (qubits 0-3) change? on average it cannot
              (no-signalling), for a given outcome it does
      link    (案62) one extra qubit shared R -> G -> B (set by link_decoder)."""

    NQ, LAYERS = 8, 3

    def __init__(self, lin, d, modes=(), n_link=0):
        super().__init__()
        self.lin, self.modes, self.n_link = lin, set(modes), n_link
        if len({"qmeta", "qfault", "qblur", "qslow", "qworlds", "qwall"} & self.modes) > 1:
            raise ValueError("qmeta / qfault / qblur / qslow / qworlds / qwall all use the observer qubit; pick one")
        self.observer = bool({"qmeta", "qfault", "qblur", "qslow", "qworlds", "qwall"} & self.modes)
        if self.observer:
            if n_link:
                raise ValueError("qmeta / qfault cannot be combined with qlink (both use the extra qubit)")
            self.n_link = n_link = 1          # 案72/75: the extra qubit is the observer ("observation point")
        self.nq = nq = self.NQ + n_link
        self.q4 = "q4" in self.modes
        if self.q4 and n_link:
            raise ValueError("q4 (ququarts) cannot be combined with qlink")
        # 案68 (q4): the same 256 states as 4 ququarts (d=4, 2 bits each); each layer applies
        # a general data-dependent SU(4)-like unitary exp(iH) to every ququart (16 numbers each)
        self.enc = nn.Linear(d, self.LAYERS * (4 * 16 if self.q4 else nq * 2))
        nn.init.normal_(self.enc.weight, std=0.02)
        nn.init.uniform_(self.enc.bias, -math.pi, math.pi)
        self.cphase = nn.Parameter(torch.full((self.LAYERS, nq), math.pi / 2))
        self.gate = nn.Parameter(torch.zeros(()))
        idx = torch.arange(2 ** nq)
        bits = ((idx[:, None] >> (nq - 1 - torch.arange(nq))) & 1).float()
        self.register_buffer("bits", bits, persistent=False)
        self.register_buffer("pairs", bits * bits.roll(-1, dims=1), persistent=False)
        if self.q4:   # value 0..3 of every ququart, and the ring of neighbour products
            vals = (bits[:, 0::2] * 2 + bits[:, 1::2])
            self.register_buffer("qpairs", vals * vals.roll(-1, dims=1), persistent=False)
            self.q4phase = nn.Parameter(torch.full((self.LAYERS, 4), math.pi / 8))
        if "qhalf" in self.modes:
            self.half_logit = nn.Parameter(torch.zeros(2))
        if "qzeno" in self.modes:
            self.zeno_logit = nn.Parameter(torch.full((2,), 3.0))
        if "qwrap" in self.modes:
            self.wrap_logit = nn.Parameter(torch.full((2,), -2.0))
        if "qdefine" in self.modes:
            # Euler angles of the bases: A = Z (identity), B = X (Hadamard-like), C = Y
            self.def_euler = nn.Parameter(torch.tensor([[0.0, 0.0, 0.0],
                                                        [0.0, math.pi / 2, 0.0],
                                                        [math.pi / 2, math.pi / 2, 0.0]]))
            self.def_logit = nn.Parameter(torch.zeros(3))
        if "qpeel" in self.modes:
            self.peel_logit = nn.Parameter(torch.full((2,), 3.0))
        # 案69 (qtwist): the accumulated twist angles of 案29/30 are written into the RZ
        # phases of the circuit (set up by swap_ffn; starts at zero = no effect)
        if "qmeta" in self.modes:
            # 案72: observe the observation point. Qubit 0 is recorded by an observer qubit
            # (CNOT, a von Neumann measurement); the OBSERVER is then measured (not read)
            # in a basis turned by phi (learned; 0 = the same basis = q0 decided,
            # pi/2 = the record is erased = q0 stays coherent) with strength s (learned)
            self.meta_phi = nn.Parameter(torch.zeros(()))
            self.meta_logit = nn.Parameter(torch.tensor(2.0))
            # feed-forward: what the observer showed is acted on: a phase chi on qubit 0
            # applied only where the observer (in its measured basis) reads 1. Without it,
            # measuring the observer could never change qubit 0 (no-signalling); with
            # phi = 90 deg and chi = 180 deg the record is erased and qubit 0 is coherent
            # again (quantum eraser with correction)
            self.meta_chi = nn.Parameter(torch.zeros(()))
        if "qfault" in self.modes:
            # 案75 (idea by 皇杞 禱璃): a DAMAGED observer. It records qubit 0 (CNOT) and its reading
            # becomes definite, but the damage flips the reading with probability eps
            # (learned, <= 0.5, starts ~5 %): a misrecognition. Then the system is decided BY
            # the corrupted recognition: a (partial) swap puts the observer's reading into
            # qubit 0 (theta = 90 deg: completely replaced; learned), the true value leaves
            # with the observer and is discarded.
            self.fault_logit = nn.Parameter(torch.tensor(-2.2))
            self.fault_theta = nn.Parameter(torch.tensor(math.pi / 2))
        if "qblur" in self.modes:
            # 案76 (idea by 皇杞 禱璃): an observer that saw a DECIDED value is damaged and cannot
            # recognise it correctly, so the decided information turns UNDECIDED again: the
            # damage is a coherent turn of the observer's record (RY(delta), learned, starts
            # small), the record is not made definite, and the system is then decided by the
            # damaged recognition (partial swap theta) -> a certain qubit becomes a superposition
            self.blur_delta = nn.Parameter(torch.tensor(0.3))
            self.blur_theta = nn.Parameter(torch.tensor(math.pi / 2))
        if "qab" in self.modes:
            # 案73: Aharonov-Bohm ring. Excitations hop between neighbouring byte qubits
            # (ring q, q+1 mod 8) with angle theta and a Peierls phase A_q on each link; only
            # the total flux Phi = sum A_q around the ring is physical
            self.ab_theta = nn.Parameter(torch.full((self.LAYERS, self.NQ), 0.3))
            self.ab_A = nn.Parameter(torch.zeros(self.NQ))
            b8 = bits[:, :self.NQ]
            i10, i01 = [], []
            for q in range(self.NQ):
                r = (q + 1) % self.NQ
                m10 = (b8[:, q] == 1) & (b8[:, r] == 0)
                src = torch.nonzero(m10).flatten()
                dst = src - (1 << (nq - 1 - q)) + (1 << (nq - 1 - r))      # same state, excitation moved to r
                i10.append(src); i01.append(dst)
            self.register_buffer("ab_i10", torch.stack(i10), persistent=False)
            self.register_buffer("ab_i01", torch.stack(i01), persistent=False)
        if "qgrover" in self.modes:
            # 案14 amplitude amplification: a data-dependent oracle (a phase on every
            # byte value, pi * sigmoid(.), starts near 0) and one Grover diffusion
            # (inversion about the mean amplitude) after the last layer
            self.oracle = nn.Linear(d, 256)
            nn.init.zeros_(self.oracle.weight)
            nn.init.constant_(self.oracle.bias, -4.0)
        # --- candidates prepared 2026-12-23 (not queued) ---------------------------------
        if "qshave" in self.modes:
            # 案78 (idea by 皇杞 禱璃): shave thin slices off the unobserved state: qubits 0-3 are
            # each measured WEAKLY (strength eps, starts ~18 %) in their own learned basis
            # (four different shapes of shavings); each slice really disturbs the state
            self.shave_euler = nn.Parameter(torch.tensor([[0.0, 0.0, 0.0], [0.0, math.pi / 2, 0.0],
                                                          [math.pi / 2, math.pi / 2, 0.0],
                                                          [math.pi / 4, math.pi / 3, 0.0]]))
            self.shave_logit = nn.Parameter(torch.full((4,), -1.5))
        if "qslow" in self.modes:
            # 案81 (idea by 皇杞 禱璃): a very slow observation. The observer qubit is coupled to
            # qubit 0 a little in EVERY layer (controlled-RY(theta_l), starts 0.3) and never
            # measured in between: it carries an afterimage of the whole run, read once at the end
            self.slow_theta = nn.Parameter(torch.full((self.LAYERS,), 0.3))
        if "qworlds" in self.modes:
            # 案83 (idea by 皇杞 禱璃): parallel worlds. A world qubit in superposition; world 0
            # turns qubit 0 by alpha, world 1 by beta (different observations), then the
            # worlds interfere (Hadamard on the world qubit): P(world = 0) = (1 + Re<A|B>) / 2
            self.worlds_ab = nn.Parameter(torch.tensor([0.2, -0.2]))
        if "qwall" in self.modes:
            # 案79 (idea by 皇杞 禱璃): the reader's record (observer qubit, turned by phi) is
            # entangled with qubit 0 and then UNDONE ("it never looked"). In between, the
            # record leaks to the environment with strength eta (learned, starts ~5 %):
            # eta = 0 -> exactly back; eta > 0 -> cannot fully go back
            self.wall_phi = nn.Parameter(torch.tensor(0.5))
            self.wall_logit = nn.Parameter(torch.tensor(-3.0))
        # 案20-23 as quantum circuits (prepared 2026-12-23, together with 案82 as decided
        # 2026-12-22): inside the byte register, qubit 0 is the singular point, qubit 7 the far edge
        if "qgrav" in self.modes:
            # 案20: pull every qubit's information toward qubit 0 while turning it (spiral):
            # from the edge inward, RZ(omega * distance), then a partial SWAP with the next
            # qubit inward of angle theta * (1 + distance)^-G (all learned)
            self.grav_G = nn.Parameter(torch.tensor(1.0))
            self.grav_theta = nn.Parameter(torch.tensor(0.3))
            self.grav_omega = nn.Parameter(torch.tensor(0.2))
        if "qrepel" in self.modes:
            # 案22: push information outward (partial SWAPs from qubit 0 toward qubit 7);
            # what flies off the field (qubit 7) is lost: amplitude damping to |0>, gamma learned
            self.rep_theta = nn.Parameter(torch.tensor(0.3))
            self.rep_logit = nn.Parameter(torch.tensor(-1.0))
        if "qworm" in self.modes:
            # 案23 (ER = EPR): a shortcut between the singular point and the far edge, a partial
            # SWAP of qubits 0 and 7 that skips everything in between
            self.worm_theta = nn.Parameter(torch.tensor(0.3))
        if "qhorizon" in self.modes or "qburst" in self.modes:
            # fixed scrambling circuit on qubits 0-3 (+ the link qubit for qburst + qlink):
            # 2 rounds of RY(s * a_q) and controlled phases CP(s * pi) on a ring; s = 0 -> identity
            g = torch.Generator().manual_seed(21)
            self.register_buffer("scr_ang", torch.rand(2, 5, generator=g) * math.pi, persistent=False)
        if "qhorizon" in self.modes:
            # 案21: inside the horizon (qubits 0-3) the information is scrambled: each qubit
            # alone looks random, the whole still holds it (strength learned, starts 0.5)
            self.hor_s = nn.Parameter(torch.tensor(0.5))
        if "qburst" in self.modes:
            # 案82 (idea by 皇杞 禱璃): an entropy burst chosen per pixel (strength from the hidden
            # state, starts small); with qlink the link qubit is scrambled too, so the burst
            # reaches the next colour
            self.burst = nn.Linear(d, 1)
            nn.init.zeros_(self.burst.weight)
            nn.init.constant_(self.burst.bias, -3.0)
        # speed-up (2026-12-23, off by default so the queued runs stay exactly as they were):
        # the RY of 4 qubits are applied as ONE 16x16 real matrix (their Kronecker product),
        # and all RZ are folded into the controlled-phase diagonal (both are diagonal), so a
        # layer is 2 small matrix products + 1 phase instead of 16 gates. The same unitary.
        # Chosen 2026-12-23 evening: the night queue uses "kron4" from that night on. The value comes
        # from the env var N0A_QFAST, else from qfast_mode.txt next to this file (read at build time,
        # so the running night_queue2.sh needs no change); "off" or anything else = the old path.
        self.fast_gates = _qfast_default()  # False / "kron4" (16x16 blocks) / "real" (real RY one by one)
        # q4 (ququarts) speed-up: "exp" = the 12 exp(iH) of a pixel (3 layers x 4 ququarts) in ONE
        # batched call before the layers (one GPU sync instead of 12); "kron" = that, and the two
        # ququart pairs applied as 16x16 Kronecker products (2 products per layer instead of 4)
        self.fast_q4 = _qfast_q4_default()
        # exp(iH) of q4 (prepared 2026-12-23 evening, OFF unless asked): N0A_Q4_EXPM or a line
        # "expm=ps" / "expm=auto" in qfast_mode.txt; see _herm_exp
        self.q4_expm = _q4_expm_default()
        # first layer as a product state (prepared 2026-12-23 22:20, OFF unless asked): N0A_QFIRST or
        # "first=prod" in qfast_mode.txt; used only on the fast paths (kron4 / real, q4 kron)
        self.first_prod = _first_default()
        rc = os.environ.get("N0A_QRECOMPUTE")
        if rc is None:
            f = Path(__file__).with_name("qfast_mode.txt")
            rc = next((x[10:] for x in (f.read_text(encoding="utf-8").split() if f.exists() else [])
                       if x.startswith("recompute=")), "")
        self.no_recompute = rc == "off"
        self.twist_ref = None
        if "qtwist" in self.modes:
            self.tw = nn.Linear(d // 2, self.LAYERS * nq, bias=False)
            nn.init.zeros_(self.tw.weight)
        self._snap = None

    # --- gates on psi: (N, Bn, 2**nq) -------------------------------------
    def _view(self, psi, q):
        return psi.reshape(*psi.shape[:-1], 2 ** q, 2, 2 ** (self.nq - 1 - q))

    def _u(self, psi, q, U):
        """U: (..., 2, 2) broadcast over (N, Bn)."""
        s = self._view(psi, q)
        return torch.einsum("...ij,...ajb->...aib", U, s).reshape(psi.shape)

    def _u4(self, psi, k, U):
        """4x4 unitary on ququart k (= qubits 2k, 2k+1). U: (..., 4, 4)."""
        s = psi.reshape(*psi.shape[:-1], 4 ** k, 4, 4 ** (3 - k) * 2 ** self.n_link)
        return torch.einsum("...ij,...ajb->...aib", U, s).reshape(psi.shape)

    @staticmethod
    def _ps_taylor(A, m):
        """sum_{k<=m} A^k / k! by Paterson-Stockmeyer (s = 3): the same polynomial with
        2 + m // 3 matrix products instead of m (A^2, A^3, then Horner in A^3)."""
        I = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device).expand_as(A)
        A2 = A @ A
        P, A3 = (I, A, A2), A2 @ A
        c = [1 / math.factorial(k) for k in range(m + 1)]

        def chunk(j):
            return sum(c[3 * j + i] * P[i] for i in range(3) if 3 * j + i <= m)

        U = chunk(m // 3)
        for j in range(m // 3 - 1, -1, -1):
            U = U @ A3 + chunk(j)
        return U

    @staticmethod
    def _expm_plan(nrm, tol=2.0 ** -24):
        """(sq, m) for exp(A), |A|_1 = nrm: the fewest products sq + 2 + m // 3 (squarings and
        a Paterson-Stockmeyer Taylor of degree m) whose truncation error, grown by the
        squarings, stays under float32 rounding: 2^sq * th^(m+1) / (m+1)! * e^th <= tol,
        th = nrm / 2^sq. Ties go to fewer squarings (less rounding grown by them)."""
        best = None
        for sq in range(0, 40):
            th = nrm / 2 ** sq
            if th > 6:
                continue
            m, term = 0, th                                        # term = th^(m+1) / (m+1)!
            while m < 30 and 2 ** sq * term * math.exp(th) > tol:
                m += 1
                term *= th / (m + 1)
            m = max(m, 2)
            if m < 30 and (best is None or sq + 2 + m // 3 < best[0]):
                best = (sq + 2 + m // 3, sq, m)
            if th < 1e-4:
                break
        return best[1], best[2]

    @staticmethod
    def _herm_exp(M, mode=False):
        """M: (..., 4, 4) real -> exp(iH), H = sym(M) + i*antisym(M) (Hermitian, 16 dof).
        mode (prepared 2026-12-23, off by default): "ps" = the same scaling and the same
        degree-10 Taylor polynomial, evaluated with 5 products instead of 10 (Paterson-Stockmeyer);
        "auto" = squarings and degree chosen from |A| (_expm_plan) with the truncation error
        kept under float32 rounding, also evaluated by Paterson-Stockmeyer."""
        # torch.linalg.matrix_exp (complex128) took ~44 s per forward+backward at batch 16x512
        # on the RTX 3060 (q4 ran at ~100 s/step). Same exp(iH), computed by scaling and
        # squaring with a Taylor series in complex64 (~100x faster), then two Newton-Schulz steps
        # U <- U (3I - U^H U) / 2 that pull it back onto the unitaries (float32 rounding grows
        # with each squaring; after the steps |U^H U - I| ~ 1e-7)
        M = M.float()
        A = 1j * torch.complex((M + M.transpose(-1, -2)) / 2, (M - M.transpose(-1, -2)) / 2)
        nrm = A.abs().sum(-2).amax().item()                     # max column-sum norm in the batch
        if mode == "auto":
            sq, m = QubitByteHead._expm_plan(nrm)
        else:
            sq, m = max(0, math.ceil(math.log2(max(nrm, 1e-12))) + 2), 10  # |A / 2^sq| <= 1/4
        A = A / (2 ** sq)
        if mode in ("ps", "auto"):
            U = QubitByteHead._ps_taylor(A, m)
        else:
            U = torch.eye(4, dtype=A.dtype, device=A.device).expand_as(A)
            T = U
            for k in range(1, 11):                              # error < (1/4)^11 / 11! ~ 1e-14
                T = (T @ A) / k
                U = U + T
        for _ in range(sq):
            U = U @ U
        I3 = 3 * torch.eye(4, dtype=U.dtype, device=U.device)
        for _ in range(2):
            U = U @ (I3 - U.conj().transpose(-1, -2) @ U) / 2
        return U

    @staticmethod
    def _rzry(a, b):
        ca, sa = torch.cos(a / 2), torch.sin(a / 2)
        em, ep = torch.polar(torch.ones_like(b), -b / 2), torch.polar(torch.ones_like(b), b / 2)
        return torch.stack([torch.stack([ca * em, -sa * em], -1),
                            torch.stack([sa * ep, ca * ep], -1)], -2)

    @staticmethod
    def _euler(e):
        """SU(2) from (phi, theta, lam): RZ(phi) RY(theta) RZ(lam)."""
        phi, th, lam = e
        c, s = torch.cos(th / 2), torch.sin(th / 2)
        P = lambda x: torch.polar(torch.ones_like(x), x)
        return torch.stack([torch.stack([c * P(-(phi + lam) / 2), -s * P(-(phi - lam) / 2)]),
                            torch.stack([s * P((phi - lam) / 2), c * P((phi + lam) / 2)])])

    def ab_hop(self, psi, l):
        """hopping on every link of the byte ring with the Peierls phases A_q."""
        for q in range(self.NQ):
            th, A = self.ab_theta[l, q], self.ab_A[q]
            c, s_ = torch.cos(th), torch.sin(th)
            e = torch.polar(torch.ones_like(A), A)
            a, b = psi[..., self.ab_i10[q]], psi[..., self.ab_i01[q]]
            na = c * a - 1j * s_ * e.conj() * b
            nb = -1j * s_ * e * a + c * b
            psi = psi.index_copy(-1, self.ab_i10[q], na).index_copy(-1, self.ab_i01[q], nb)
        return psi

    def _z(self, psi, q):
        return psi * (1 - 2 * self.bits[:, q]).to(psi.dtype)

    def _x(self, psi, q):
        return self._view(psi, q).flip(-2).reshape(psi.shape)

    def _branch(self, psi, w, op, q, g):
        """non-selective channel as two branches: keep (1-g') / apply op (g')."""
        other = self._z(psi, q) if op == "Z" else self._x(psi, q)
        gp = g / 2 if op == "Z" else g
        return torch.cat([psi, other], 1), torch.cat([w * (1 - gp), w * gp], dim=1)

    def _pswap(self, psi, a, b, th):
        """partial SWAP: cos(th) I - i sin(th) SWAP(a, b)."""
        diff = (self.bits[:, a] != self.bits[:, b])
        idx = torch.arange(psi.shape[-1], device=psi.device)
        partner = torch.where(diff, idx ^ ((1 << (self.nq - 1 - a)) | (1 << (self.nq - 1 - b))), idx)
        return torch.cos(th) * psi - 1j * torch.sin(th) * psi[..., partner]

    def _scramble(self, psi, qs, s):
        """s: scalar or (N,) strength; 2 rounds of RY(s a_q) and CP(s pi) on the ring of qs."""
        s = s if s.dim() == 0 else s[:, None]
        for r in range(2):
            for j, q in enumerate(qs):
                a = s * self.scr_ang[r, j]
                U = self._rzry(a, torch.zeros_like(a))
                psi = self._u(psi, q, U)                    # (2, 2) or (N, 1, 2, 2)
            ph = 0
            for j, q in enumerate(qs):
                q2 = qs[(j + 1) % len(qs)]
                ph = ph + self.bits[:, q] * self.bits[:, q2]
            ph = (s[..., None] if s.dim() else s) * math.pi * ph
            psi = psi * torch.polar(torch.ones_like(ph), ph)
        return psi

    def _singular(self, psi, w):
        m = self.modes
        if "qgrav" in m:
            self._snapG0 = (psi[:128].detach(), w[:128].detach())
            for dist in range(self.NQ - 1, 0, -1):
                om = self.grav_omega * dist
                psi = self._u(psi, dist, self._rzry(torch.zeros_like(om), om))
                psi = self._pswap(psi, dist, dist - 1, self.grav_theta * (1 + dist) ** (-self.grav_G))
            self._snapG1 = (psi[:128].detach(), w[:128].detach())
        if "qrepel" in m:
            for q in range(self.NQ - 1):
                psi = self._pswap(psi, q, q + 1, self.rep_theta)
            gm = torch.sigmoid(self.rep_logit)                               # off the field: lost
            q, one = self.NQ - 1, self.bits[:, self.NQ - 1].bool()
            keep = torch.where(one, torch.sqrt(1 - gm) * psi, psi)           # K0 = diag(1, sqrt(1-g))
            fell = torch.sqrt(gm) * torch.where(one, psi, torch.zeros_like(psi))
            fell = self._x(fell, q)                                          # K1 = sqrt(g) |0><1|
            psi, w = torch.cat([keep, fell], 1), torch.cat([w, w], 1)
        if "qworm" in m:
            psi = self._pswap(psi, 0, self.NQ - 1, self.worm_theta)
        if "qhorizon" in m:
            self._snapH0 = (psi[:128].detach(), w[:128].detach())
            psi = self._scramble(psi, (0, 1, 2, 3), self.hor_s)
            self._snapH1 = (psi[:128].detach(), w[:128].detach())
        if "qburst" in m:
            qs = (0, 1, 2, 3) + ((self.nq - 1,) if self.n_link and not self.observer else ())
            self._snapBu0 = (psi[:128].detach(), w[:128].detach())
            psi = self._scramble(psi, qs, self._burst_b)
            self._snapBu1 = (psi[:128].detach(), w[:128].detach())
        return psi, w

    def _channels(self, l, psi, w):
        m = self.modes
        if "qzeno" in m and l in (0, 1):
            psi, w = self._branch(psi, w, "Z", 0, torch.sigmoid(self.zeno_logit[l]))
        if "qslow" in m:                                                     # every layer
            a = self.nq - 1
            if l == 0:
                self._snapS0 = (psi[:128].detach(), w[:128].detach())
            th = self.slow_theta[l]
            turned = self._u(psi, a, self._rzry(th, torch.zeros_like(th)))
            psi = torch.where(self.bits[:, 0].bool(), turned, psi)           # only where qubit 0 = 1
        if l != 1:
            return psi, w
        if "qmeta" in m:
            a = self.nq - 1                                                  # observer qubit
            v = psi.reshape(*psi.shape[:-1], 2, 2 ** (self.nq - 2), 2)        # (q0, middle, observer)
            psi = torch.stack([v[..., 0, :, :], v[..., 1, :, :].flip(-1)], -3).reshape(psi.shape)   # CNOT q0 -> observer
            ph = self.meta_phi
            U = self._rzry(ph, torch.zeros_like(ph))
            psi = self._u(psi, a, U.conj().T)                                 # into the observer's basis
            psi, w = self._branch(psi, w, "Z", a, torch.sigmoid(self.meta_logit))
            chi = self.meta_chi
            ff = self.bits[:, a] * chi * (self.bits[:, 0] - 0.5)              # controlled-RZ(chi) on q0
            psi = psi * torch.polar(torch.ones_like(ff), ff)
            psi = self._u(psi, a, U)
            self._snapM = (psi[:128].detach(), w[:128].detach())
        if "qfault" in m:
            a = self.nq - 1
            self._snapF0 = (psi[:128].detach(), w[:128].detach())
            v = psi.reshape(*psi.shape[:-1], 2, 2 ** (self.nq - 2), 2)
            psi = torch.stack([v[..., 0, :, :], v[..., 1, :, :].flip(-1)], -3).reshape(psi.shape)   # record
            one = torch.ones((), device=psi.device)
            psi, w = self._branch(psi, w, "Z", a, one)                       # the reading is definite
            psi, w = self._branch(psi, w, "X", a, 0.5 * torch.sigmoid(self.fault_logit))  # damage
            v = psi.reshape(*psi.shape[:-1], 2, 2 ** (self.nq - 2), 2)
            sw = v.transpose(-3, -1).reshape(psi.shape)                       # SWAP(qubit 0, observer)
            th = self.fault_theta
            psi = torch.cos(th) * psi - 1j * torch.sin(th) * sw
            self._snapF1 = (psi[:128].detach(), w[:128].detach())
        if "qblur" in m:
            a = self.nq - 1
            self._snapB0 = (psi[:128].detach(), w[:128].detach())
            v = psi.reshape(*psi.shape[:-1], 2, 2 ** (self.nq - 2), 2)
            psi = torch.stack([v[..., 0, :, :], v[..., 1, :, :].flip(-1)], -3).reshape(psi.shape)   # record
            dl = self.blur_delta
            psi = self._u(psi, a, self._rzry(dl, torch.zeros_like(dl)))      # damage: the record is turned
            v = psi.reshape(*psi.shape[:-1], 2, 2 ** (self.nq - 2), 2)
            sw = v.transpose(-3, -1).reshape(psi.shape)
            th = self.blur_theta
            psi = torch.cos(th) * psi - 1j * torch.sin(th) * sw
            self._snapB1 = (psi[:128].detach(), w[:128].detach())
        if m & {"qgrav", "qrepel", "qworm", "qhorizon", "qburst"}:
            psi, w = self._singular(psi, w)
        if "qshave" in m:
            self._snapSh0 = (psi[:128].detach(), w[:128].detach())
            for q in range(4):
                V = self._euler(self.shave_euler[q])
                psi = self._u(psi, q, V.conj().T)
                psi, w = self._branch(psi, w, "Z", q, torch.sigmoid(self.shave_logit[q]))
                psi = self._u(psi, q, V)
            self._snapSh1 = (psi[:128].detach(), w[:128].detach())
        if "qworlds" in m:
            a = self.nq - 1
            Hd = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=psi.device) / math.sqrt(2)
            psi = self._u(psi, a, Hd.to(psi.dtype))
            al, be = self.worlds_ab[0], self.worlds_ab[1]
            pa = self._u(psi, 0, self._rzry(al, torch.zeros_like(al)))
            pb = self._u(psi, 0, self._rzry(be, torch.zeros_like(be)))
            psi = torch.where(self.bits[:, a].bool(), pb, pa)
            psi = self._u(psi, a, Hd.to(psi.dtype))
            self._snapW = (psi[:128].detach(), w[:128].detach())
        if "qwall" in m:
            a = self.nq - 1
            self._snapWl0 = (psi[:128].detach(), w[:128].detach())
            ph = self.wall_phi
            R = self._rzry(ph, torch.zeros_like(ph))
            cnot = lambda t: torch.where(self.bits[:, 0].bool(), self._x(t, a), t)
            psi = cnot(self._u(psi, a, R))                                  # the reader looks
            psi, w = self._branch(psi, w, "Z", a, torch.sigmoid(self.wall_logit))   # the record leaks
            psi = self._u(cnot(psi), a, R.conj().T)                         # "it never looked"
            self._snapWl1 = (psi[:128].detach(), w[:128].detach())
        if "qhalf" in m:
            for k, q in enumerate((0, 1)):
                psi, w = self._branch(psi, w, "Z", q, torch.sigmoid(self.half_logit[k]))
        if "qwrap" in m:
            one = torch.ones((), device=psi.device)
            for k, q in enumerate((0, 1)):
                psi, w = self._branch(psi, w, "Z", q, one)
                psi, w = self._branch(psi, w, "X", q, 0.5 * torch.sigmoid(self.wrap_logit[k]))
        if "qdefine" in m:
            for j in range(3):
                V = self._euler(self.def_euler[j])
                psi = self._u(psi, 0, V.conj().T)                       # into basis j
                psi, w = self._branch(psi, w, "Z", 0, torch.sigmoid(self.def_logit[j]))
                psi = self._u(psi, 0, V)                                # back
                if j == 0:
                    self._snapA = (psi[:128].detach(), w[:128].detach())
            self._snapC = (psi[:128].detach(), w[:128].detach())
        if "qpeel" in m:
            self._snapP = (psi[:128].detach(), w[:128].detach())
            for k, q in enumerate((6, 7)):
                psi, w = self._branch(psi, w, "Z", q, torch.sigmoid(self.peel_logit[k]))
            self._snapP2 = (psi[:128].detach(), w[:128].detach())
        return psi, w

    def circuit(self, z, link=None, rows=None):
        """z: (..., d). link: None or (states (N, Bl, 2**n_link), weights (N, Bl)),
        a mixture of start states of the link qubit(s).
        returns psi (N, Bn, 2**nq) and branch weights w (N, Bn) (sum 1 per pixel)."""
        zf = z.reshape(-1, z.shape[-1])
        N = zf.shape[0]
        if "qburst" in self.modes:
            self._burst_b = torch.sigmoid(self.burst(zf)).squeeze(-1)            # (N,)
        if self.q4:
            gen = self.enc(zf).view(N, self.LAYERS, 4, 4, 4)
        else:
            ang = self.enc(zf).view(N, self.LAYERS, self.nq, 2)
            if self.twist_ref is not None and self.twist_ref[0].phi is not None:
                phi = self.twist_ref[0].phi                        # (B, T, d/2) of the last hidden()
                B = phi.shape[0]
                if rows is not None:                               # one chunk of the pixels (run())
                    phi = phi.reshape(-1, phi.shape[-1])[rows[0]:rows[1]]
                elif phi.shape[0] * phi.shape[1] != N and N % B == 0:
                    phi = phi[:, -(N // B):]                       # generation: last position(s)
                extra = self.tw(phi.reshape(N, -1).float()).view(N, self.LAYERS, self.nq)
                ang = torch.stack([ang[..., 0], ang[..., 1] + extra], -1)
        if self.n_link and link is not None:
            ls, lw = link
            psi = torch.zeros(N, ls.shape[1], 2 ** self.nq, dtype=torch.complex64, device=z.device)
            psi[:, :, :2 ** self.n_link] = ls.to(psi.dtype)
            w = lw.float()
        else:
            psi = torch.zeros(N, 1, 2 ** self.nq, dtype=torch.complex64, device=z.device)
            psi[:, 0, 0] = 1
            w = torch.ones(N, 1, device=z.device)
        fast = self.fast_gates and not self.q4
        if self.q4 and self.fast_q4:
            U4 = self._herm_exp(gen, self.q4_expm)                                   # (N, LAYERS, 4, 4, 4) at once
        # first layer from |0...0> as a product state (prepared 2026-12-23, off unless asked):
        # no other qubit is touched before it, so the rotated state is (x)_q RY(a_q)|0>
        # (q4: (x)_k U_k|0>, the first columns), built directly instead of applying the gates
        prod0 = self.first_prod and not (self.n_link and link is not None)
        if fast:
            nrot = self.NQ if self.observer else self.nq
            assert nrot >= 8, "fast gates need the 8 byte qubits"
            rest = 2 ** (self.nq - 8)
            if not hasattr(self, "_rzsign"):
                self._rzsign = (self.bits[:, :nrot] - 0.5)                   # (2**nq, nrot): RZ phase / angle
        for l in range(self.LAYERS):
            if fast:
                a, b = ang[:, l, :nrot, 0], ang[:, l, :nrot, 1]
                c, s_ = torch.cos(a / 2), torch.sin(a / 2)
                ry = torch.stack([torch.stack([c, -s_], -1), torch.stack([s_, c], -1)], -2)   # (N, nrot, 2, 2)
            if fast and l == 0 and prod0:
                vq = torch.stack([c, s_], -1)                                    # (N, nrot, 2) = RY|0>
                out = vq[:, 0]
                for q in range(1, nrot):
                    out = (out[:, :, None] * vq[:, q, None, :]).flatten(1)
                out = out.reshape(N, 1, 2 ** nrot, 1)
                if self.nq > nrot:                                               # qubits left in |0>
                    out = torch.cat([out, out.new_zeros(N, 1, 2 ** nrot, 2 ** (self.nq - nrot) - 1)], -1)
                psi = out.reshape(N, 1, 2 ** self.nq).to(torch.complex64)
            elif fast and self.fast_gates == "real":
                v = torch.view_as_real(psi)
                for q in range(nrot):                                    # real 2x2 on (re, im) together
                    v = torch.einsum("nij,nbajrc->nbairc", ry[:, q],
                                     v.reshape(N, psi.shape[1], 2 ** q, 2, 2 ** (self.nq - 1 - q), 2))
                psi = torch.view_as_complex(v.reshape(N, psi.shape[1], -1, 2).contiguous())
            elif fast:
                G = []
                for g0 in (0, 4):
                    k = ry[:, g0]
                    for q in range(g0 + 1, g0 + 4):                    # Kronecker product of 4 RYs
                        k = torch.einsum("nij,nkl->nikjl", k, ry[:, q]).reshape(N, k.shape[1] * 2, -1)
                    G.append(k)                                          # (N, 16, 16) real
                v = torch.view_as_real(psi).view(N, psi.shape[1], 16, 16, rest, 2)
                v = torch.einsum("nij,nbjkrc->nbikrc", G[0], v)
                v = torch.einsum("nij,nbkjrc->nbkirc", G[1], v)
                if nrot > 8:                                             # an extra rotated qubit (qlink)
                    psi = torch.view_as_complex(v.reshape(N, psi.shape[1], -1, 2).contiguous())
                    for q in range(8, nrot):
                        U = self._rzry(a[:, q], torch.zeros_like(a[:, q])).to(psi.dtype)
                        psi = self._u(psi, q, U[:, None])
                else:
                    psi = torch.view_as_complex(v.reshape(N, psi.shape[1], -1, 2).contiguous())
            if fast:
                if self.observer:
                    pr = self.bits[:, :self.NQ] * self.bits[:, :self.NQ].roll(-1, dims=1)
                    cp = pr @ self.cphase[l, :self.NQ]
                else:
                    cp = self.pairs @ self.cphase[l]
                phase = (b @ self._rzsign.T + cp)[:, None, :]                # (N, 1, 2**nq)
            elif self.q4 and self.fast_q4 == "kron":
                U = U4[:, l]
                if l == 0 and prod0 and self.nq == 8:
                    out = U[:, 0, :, 0]                                          # U_0|0>
                    for k in range(1, 4):
                        out = (out[:, :, None] * U[:, k, None, :, 0]).flatten(1)
                    psi = out.reshape(psi.shape)
                else:
                    K01 = torch.einsum("nij,nkl->nikjl", U[:, 0], U[:, 1]).reshape(N, 16, 16)
                    K23 = torch.einsum("nij,nkl->nikjl", U[:, 2], U[:, 3]).reshape(N, 16, 16)
                    v = psi.reshape(N, psi.shape[1], 16, 16, -1)
                    v = torch.einsum("nij,nbjkr->nbikr", K01, v)
                    psi = torch.einsum("nij,nbkjr->nbkir", K23, v).reshape(psi.shape)
                phase = self.qpairs @ self.q4phase[l]
            elif self.q4:
                for k in range(4):
                    psi = self._u4(psi, k, (U4[:, l, k] if self.fast_q4 else self._herm_exp(gen[:, l, k], self.q4_expm))[:, None])
                phase = self.qpairs @ self.q4phase[l]
            else:
                nrot = self.NQ if self.observer else self.nq
                for q in range(nrot):
                    psi = self._u(psi, q, self._rzry(ang[:, l, q, 0], ang[:, l, q, 1])[:, None])
                if self.observer:
                    pr = self.bits[:, :self.NQ] * self.bits[:, :self.NQ].roll(-1, dims=1)
                    phase = pr @ self.cphase[l, :self.NQ]
                else:
                    phase = self.pairs @ self.cphase[l]
            psi = psi * torch.polar(torch.ones_like(phase), phase)
            if "qab" in self.modes:
                psi = self.ab_hop(psi, l)
            psi, w = self._channels(l, psi, w)
        L = 2 ** self.n_link
        if "qgrover" in self.modes:
            ph = math.pi * torch.sigmoid(self.oracle(zf))                     # (N, 256)
            v = psi.view(N, psi.shape[1], 256, L) * torch.polar(torch.ones_like(ph), ph)[:, None, :, None]
            psi = (2 * v.mean(-2, keepdim=True) - v).reshape(psi.shape)    # 2|u><u| - I
        if "qqft" in self.modes:
            # 案16: read the byte register in the Fourier basis (quantum Fourier transform)
            v = psi.view(N, psi.shape[1], 256, L)
            psi = torch.fft.fft(v, dim=-2, norm="ortho").reshape(psi.shape)
        return psi, w

    def run(self, z, link=None):
        """circuit(), recomputed in the backward pass when training (saves memory:
        branches x pixels x 256 complex numbers per gate would not fit otherwise)."""
        # idea 90 (prepared 2026-12-23, OFF unless asked; N0A_QRECOMPUTE=off or "recompute=off" in
        # qfast_mode.txt): skip the recomputation only for heads on a fast path with ONE branch and
        # no link (no measurement channels, no observer), whose memory is ~1 complex state per gate
        # block; heads with branches keep it (qhalf + qlink once overflowed the 12 GB card)
        if (self.no_recompute and self.fast_gates and not self.n_link
                and set(self.modes) <= {"q4", "qtwist", "qgrover", "qqft"}):
            return self.circuit(z, link)
        if torch.is_grad_enabled() and self.training:
            from torch.utils.checkpoint import checkpoint
            # in chunks of pixels: the backward pass recomputes one chunk at a time, so the
            # memory stays bounded even with many branches / extra qubits (qhalf + qlink
            # otherwise overflowed the 12 GB card into system memory and made the PC unstable)
            zf = z.reshape(-1, z.shape[-1])
            N = zf.shape[0]
            C = max(64, int(4_000_000 // (2 ** self.nq * 4)))            # ~4M complex amplitudes per chunk
            if N <= C:
                return checkpoint(self.circuit, zf, link, use_reentrant=False)
            outs, ws = [], []
            for c0 in range(0, N, C):
                lk = None if link is None else (link[0][c0:c0 + C], link[1][c0:c0 + C])
                p_, w_ = checkpoint(self.circuit, zf[c0:c0 + C], lk, (c0, min(N, c0 + C)), use_reentrant=False)
                outs.append(p_); ws.append(w_)
            return torch.cat(outs, 0), torch.cat(ws, 0)
        return self.circuit(z, link)

    def byte_probs(self, psi, w):
        p = (psi.real ** 2 + psi.imag ** 2)                             # (N, Bn, 2**nq)
        p = (p * w[:, :, None]).sum(1)
        return p.view(p.shape[0], 256, -1).sum(-1)                     # marginal over link

    def forward(self, z, link=None):
        base = self.lin(z)
        with torch.autocast(z.device.type, enabled=False):
            psi, w = self.run(z.float(), link)
            p = self.byte_probs(psi, w)
            self._snap = (psi[:128].detach(), w[:128].detach())
            if self.q4 or "qgrover" in self.modes:           # inputs of the reports of q4 / qgrover
                self._zsnap = z.reshape(-1, z.shape[-1])[:128].detach().float()
            out = base.float() + self.gate * torch.log(p.view(*z.shape[:-1], 256) + 1e-6)
        return out.to(base.dtype)

    # --- reports ------------------------------------------------------------
    @staticmethod
    def _entropy(rho):
        ev = torch.linalg.eigvalsh(rho).clamp(min=1e-12)
        return -(ev * torch.log2(ev)).sum(-1).mean().item()

    def _rho_cut(self, psi, w, a):
        """reduced density matrix of the first a qubits, mixing the branches."""
        s = psi.reshape(psi.shape[0], psi.shape[1], 2 ** a, -1)
        rho = torch.einsum("nbik,nbjk->nbij", s, s.conj())
        return (rho * w[:, :, None, None]).sum(1)

    def qubit_report(self):
        rep = {"gate": round(self.gate.item(), 4)}
        if self._snap is None:
            return rep
        psi, w = self._snap
        rep["entropy_top4_vs_rest"] = round(self._entropy(self._rho_cut(psi, w, 4)), 3)
        m = self.modes
        sg = lambda t: [round(v, 3) for v in torch.sigmoid(t).tolist()]
        if "qhalf" in m:
            rep["half_strength_q0q1"] = sg(self.half_logit)
        if "qzeno" in m:
            rep["zeno_strength_after_l1_l2"] = sg(self.zeno_logit)
        if "qwrap" in m:
            rep["wrap_flip_prob_q0q1"] = [round(0.5 * v, 3) for v in torch.sigmoid(self.wrap_logit).tolist()]
        if "qdefine" in m:
            rep["define_strength_ABC"] = sg(self.def_logit)
            rep["define_bases_euler"] = [[round(v, 3) for v in r] for r in self.def_euler.tolist()]
        if "qpeel" in m:
            rep["peel_strength_q6q7"] = sg(self.peel_logit)
        if "qmeta" in m:
            rep["observer_basis_deg"] = round(math.degrees(float(self.meta_phi)) % 360, 1)
            rep["observer_measure_strength"] = round(float(torch.sigmoid(self.meta_logit)), 3)
            rep["feed_forward_phase_deg"] = round(math.degrees(float(self.meta_chi)) % 360, 1)
            ps, ww = self._snapM if getattr(self, "_snapM", None) is not None else (psi, w)
            t = ps.reshape(ps.shape[0], ps.shape[1], 2, -1)
            r01 = (t[:, :, 0] * t[:, :, 1].conj()).sum(-1)                  # <0|rho_q0|1> per branch
            rep["q0_coherence_after_observing_observer"] = round(float((r01 * ww).sum(1).abs().mean()), 4)
        if "qfault" in m:
            rep["observer_damage_flip_prob"] = round(float(0.5 * torch.sigmoid(self.fault_logit)), 4)
            rep["override_by_recognition_deg"] = round(math.degrees(float(self.fault_theta)) % 360, 1)
            if getattr(self, "_snapF0", None) is not None:
                q1 = lambda t: (((t[0].real ** 2 + t[0].imag ** 2) * t[1][:, :, None]).sum(1)
                                .reshape(t[0].shape[0], 2, -1).sum(-1)[:, 1])        # P(qubit 0 = 1)
                rep["P_q0_is_1_before_after"] = [round(float(q1(self._snapF0).mean()), 4), round(float(q1(self._snapF1).mean()), 4)]
        if "qblur" in m:
            rep["observer_damage_turn_deg"] = round(math.degrees(float(self.blur_delta)) % 360, 1)
            rep["override_by_recognition_deg"] = round(math.degrees(float(self.blur_theta)) % 360, 1)
            if getattr(self, "_snapB0", None) is not None:
                def unc(t):                                                   # 4 p (1 - p) of qubit 0, 1 = fully undecided
                    p1 = (((t[0].real ** 2 + t[0].imag ** 2) * t[1][:, :, None]).sum(1).reshape(t[0].shape[0], 2, -1).sum(-1)[:, 1])
                    return float((4 * p1 * (1 - p1)).mean())
                rep["q0_undecidedness_before_after"] = [round(unc(self._snapB0), 4), round(unc(self._snapB1), 4)]
        coh0 = lambda t: float(((t[0].reshape(t[0].shape[0], t[0].shape[1], 2, -1)[:, :, 0]
                                 * t[0].reshape(t[0].shape[0], t[0].shape[1], 2, -1)[:, :, 1].conj()).sum(-1)
                                * t[1]).sum(1).abs().mean())                # |<0|rho_q0|1>|
        if "qshave" in m:
            rep["shave_strength_q0_q3"] = sg(self.shave_logit)
            if getattr(self, "_snapSh0", None) is not None:
                rep["entropy_top4_before_after_shaving"] = [round(self._entropy(self._rho_cut(*self._snapSh0, 4)), 3),
                                                            round(self._entropy(self._rho_cut(*self._snapSh1, 4)), 3)]
        if "qslow" in m:
            rep["slow_coupling_by_layer"] = [round(v, 3) for v in self.slow_theta.tolist()]
            rho_o = self._rho_cut(psi.reshape(psi.shape[0], psi.shape[1], -1, 2).transpose(-1, -2)
                                  .reshape(psi.shape), w, 1)                # observer alone
            rep["observer_entropy_bits"] = round(self._entropy(rho_o), 4)
        if "qworlds" in m:
            rep["worlds_alpha_beta_deg"] = [round(math.degrees(v), 1) for v in self.worlds_ab.tolist()]
            if getattr(self, "_snapW", None) is not None:
                pw, ww = self._snapW
                p0 = (((pw.real ** 2 + pw.imag ** 2) * ww[:, :, None]).sum(1).view(pw.shape[0], -1, 2)[..., 0]).sum(-1)
                rep["P_world0_after_interference"] = round(float(p0.mean()), 4)
        if "qwall" in m:
            rep["record_leak_eta"] = round(float(torch.sigmoid(self.wall_logit)), 4)
            rep["reader_turn_deg"] = round(math.degrees(float(self.wall_phi)) % 360, 1)
            if getattr(self, "_snapWl0", None) is not None:
                rep["q0_coherence_before_after"] = [round(coh0(self._snapWl0), 4), round(coh0(self._snapWl1), 4)]
        ent1 = lambda t: round(self._entropy(self._rho_cut(*t, 1)), 4)        # qubit 0 alone
        ent4 = lambda t: round(self._entropy(self._rho_cut(*t, 4)), 4)        # qubits 0-3 together
        if "qgrav" in m:
            rep["grav_G_theta_omega"] = [round(float(v), 4) for v in (self.grav_G, self.grav_theta, self.grav_omega)]
            if getattr(self, "_snapG0", None) is not None:
                rep["q0_entropy_before_after_pull"] = [ent1(self._snapG0), ent1(self._snapG1)]
        if "qrepel" in m:
            rep["repel_theta"] = round(float(self.rep_theta), 4)
            rep["lost_off_field_gamma"] = round(float(torch.sigmoid(self.rep_logit)), 4)
        if "qworm" in m:
            rep["wormhole_swap_deg"] = round(math.degrees(float(self.worm_theta)) % 360, 1)
        for key, name in (("_snapH0", "horizon"), ("_snapBu0", "burst")):
            if (name == "horizon" and "qhorizon" in m) or (name == "burst" and "qburst" in m):
                t0, t1 = getattr(self, key, None), getattr(self, key[:-1] + "1", None)
                if t0 is not None:
                    # Page / Hayden-Preskill: one qubit alone looks random (entropy up), the
                    # four together keep what they had (their joint entropy does not grow)
                    rep[f"{name}_q0_alone_before_after"] = [ent1(t0), ent1(t1)]
                    rep[f"{name}_q0to3_together_before_after"] = [ent4(t0), ent4(t1)]
        if "qhorizon" in m:
            rep["horizon_strength"] = round(float(self.hor_s), 4)
        if "qburst" in m and getattr(self, "_burst_b", None) is not None:
            rep["burst_strength_mean_max"] = [round(float(self._burst_b.mean()), 4), round(float(self._burst_b.max()), 4)]
        if "qab" in m:
            rep["ab_flux_rad"] = round(float(self.ab_A.sum()) % (2 * math.pi), 4)
            rep["ab_hopping_angle"] = round(float(self.ab_theta.abs().mean()), 4)
        prob = lambda ps, ww: ((ps.real ** 2 + ps.imag ** 2) * ww[:, :, None]).sum(1)  # (N, 2**nq)
        if "qdefine" in m and getattr(self, "_snapA", None) is not None:
            zsign = (1 - 2 * self.bits[:, 0])
            cert = lambda t: (prob(*t) @ zsign).abs().mean().item()
            rep["A_certainty_right_after_A"] = round(cert(self._snapA), 4)
            rep["A_certainty_after_B_and_C"] = round(cert(self._snapC), 4)
        if "qpeel" in m and getattr(self, "_snapP", None) is not None:
            shell = lambda pr: pr.view(pr.shape[0], 16, -1).sum(-1)       # qubits 0-3
            before, after = prob(*self._snapP), prob(*self._snapP2)
            rep["shell_change_on_average"] = round((shell(after) - shell(before)).abs().sum(-1).mean().item(), 6)
            pr = before.view(before.shape[0], 2 ** 6, 4, -1)              # qubits 6,7 = inner bits
            cond = []
            for k in range(4):
                pk = pr[:, :, k].reshape(before.shape[0], -1)
                tot = pk.sum(-1, keepdim=True).clamp(min=1e-9)
                full = torch.zeros_like(pr); full[:, :, k] = pr[:, :, k]
                ck = shell(full.reshape(before.shape[0], -1) / tot)
                cond.append(((ck - shell(before)).abs().sum(-1) * tot.squeeze(-1)).mean().item())
            rep["shell_change_for_a_given_outcome"] = round(sum(cond), 4)
        try:                       # never let a report end a finished run with an error
            with torch.no_grad():
                self._extra_report(rep, psi, w)
        except Exception as e:  # noqa: BLE001
            rep["report_error"] = repr(e)[:200]
        return rep

    def _extra_report(self, rep, psi, w):
        """reports of qlink / qtwist / q4 / qgrover (qqft has nothing learned of its own)."""
        m = self.modes
        if self.n_link and not self.observer:                 # qlink (its heads get n_link=1)
            # entropy (bits) of the link qubit, the last one: 0 = it carries nothing,
            # 1 = fully entangled with the byte (or fully mixed by the colour before)
            s = psi.reshape(psi.shape[0], psi.shape[1], 2 ** self.NQ, 2 ** self.n_link)
            rho = (torch.einsum("nbki,nbkj->nbij", s, s.conj()) * w[:, :, None, None]).sum(1)
            rep["link_qubit_entropy"] = round(self._entropy(rho), 4)
        if "qtwist" in m and self.twist_ref is not None and self.twist_ref[0].phi is not None:
            phi = self.twist_ref[0].phi
            ex = self.tw(phi.reshape(-1, phi.shape[-1])[:128].float())       # added RZ phases (rad)
            rep["twist_phase_added_deg_mean_max"] = [round(math.degrees(float(ex.abs().mean())), 3),
                                                     round(math.degrees(float(ex.abs().max())), 3)]
        if self.q4:
            rep["ququart_ring_phase_deg_by_layer"] = [round(math.degrees(float(v)), 2)
                                                      for v in self.q4phase.abs().mean(-1)]
            zs = getattr(self, "_zsnap", None)
            if zs is not None:
                g = self.enc(zs).view(zs.shape[0], self.LAYERS, 4, 4, 4)
                h = torch.complex((g + g.transpose(-1, -2)) / 2, (g - g.transpose(-1, -2)) / 2)
                rep["ququart_generator_norm"] = round(float(torch.linalg.matrix_norm(h).mean()), 4)
        if "qgrover" in m:
            zs = getattr(self, "_zsnap", None)
            if zs is not None:
                ph = torch.rad2deg(math.pi * torch.sigmoid(self.oracle(zs)))     # (N, 256)
                rep["oracle_phase_deg_mean_spread"] = [round(float(ph.mean()), 3), round(float(ph.std(-1).mean()), 3)]


def link_decoder(dec):
    """案62: one link qubit is shared R -> G -> B. R's circuit runs on 8+1 qubits;
    once the R byte is known (the real one in training, the sampled one when
    generating), the link qubit collapses to its state given that byte and
    becomes the start of G's link qubit, and so on. The colours of one pixel
    become quantum-correlated without simulating 24 qubits at once."""

    def zc(h, j, prev):
        z = h
        for i in range(j):
            z = z + dec.cond(prev[..., i].long() + 256 * i)
        z = z + dec.mlps[j](dec.norms[j](z))
        return dec.outn[j](z)

    def channel_logits(h, c, prev=None):
        link = None
        with torch.autocast(h.device.type, enabled=False):
            for j in range(c):
                head = dec.heads[j]
                if not hasattr(head, "run"):      # classical head (qgb: R): link starts at |0>
                    continue
                psi, w = head.run(zc(h, j, prev).float(), link)           # (N, Bn, 512)
                byte = prev[..., j].reshape(-1).long()
                amp = psi.view(psi.shape[0], psi.shape[1], 256, 2)
                amp = amp[torch.arange(amp.shape[0]), :, byte]            # (N, Bn, 2)
                # collapse: each branch's link state given the byte, and the branch
                # weights given the byte (exact conditioning of the mixed state)
                nrm = amp.abs().pow(2).sum(-1)                            # (N, Bn)
                lw = w * nrm
                lw = lw / lw.sum(-1, keepdim=True).clamp(min=1e-12)
                link = (amp / nrm.sqrt().clamp(min=1e-9)[..., None], lw)
        head = dec.heads[c]
        return head(zc(h, c, prev), link) if hasattr(head, "run") else head(zc(h, c, prev))

    dec.channel_logits = channel_logits
    return dec


from experiments.ideas_more import MORE_WRAPS, more_base, more_blend, more_wraps  # noqa: E402

# old names -> combination specs
KINDS = {
    "swiglu": "swiglu", "blend": "blend", "none": "none", "blend_neg": "blend+neg",
    "blend_bin": "blend+bin", "blend_tri": "blend+tri", "blend_tri_op": "blend+tri+op",
    "blend_tri_soft": "blend+tri+op+soft", "blend_quad": "blend+quad",
    "blend_membrane": "blend+membrane", "blend_gravity": "blend+grav",
    "blend_gravity_h": "blend+gravh", "blend_repel": "blend+repel",
    "blend_grav_repel": "blend+grav+repel", "blend_aux_mid": "blend+aux_mid",
    "blend_aux_top": "blend+aux_top", "blend_aux_all": "blend+aux_all",
    "blend_noise_top": "blend+noise_top",
}

# combinations of ledger ideas (each key is also its own spec)
COMBOS = [
    "blend+tri+neg",                       # 3 states + interference
    "blend+quad+membrane",                 # split-carry + membrane: two ways to pass mass on
    "blend+tri+grav",                      # 3 states + gravity point
    "blend+membrane+grav+repel",           # membrane + attraction + repulsion
    "blend+hue",                           # qutrit hue gate
    "blend+neg+hue",                       # interference + qutrit gate
    "blend+tri+hue",                       # qutrit gate + 3 opacity states
    "blend+zeno", "blend+tri+zeno", "swiglu+zeno",
    "blend+ternary", "swiglu+ternary",     # -1/0/+1 weights
    "blend+born", "swiglu+born", "blend+neg+born",   # amplitudes all the way to the output
    "blend+tri+op+soft+neg",               # unresolved states carried as signed amplitudes
    "blend+grav+aux_mid",                  # gravity + second input port
    "blend+tri+half", "blend+tri+op+half",  # 案27: half measured, half unmeasured
    "blend+tri+half+neg",                  # 案27 + interference (the unmeasured half can cancel)
    "blend+quad+half",                     # 案27 with the 4th state
    "blend+twist_angle", "blend+twist_depth", "blend+twist_angle+twist_depth",  # 案29・30
    "swiglu+twist_angle", "swiglu+twist_depth",
    "blend+hue+twist_depth",               # colour turns (hue) + state turns (twist)
    "blend+tri+half+twist_depth",          # half-decided states + twist depth
    "swiglu+shatter", "blend+shatter",     # 案32
    "blend+tri+half+shatter",              # half-decided states + shattered draft
    "blend+twist_depth+shatter",
    "blend+fold", "swiglu+fold", "blend+thick", "swiglu+thick",   # 案35・36
    "blend+fold+thick",                    # knead, then keep folding
    "blend+tri+half+thick",
    "blend+twist_depth+thick",             # twisting + folding
    "blend+wrap", "swiglu+wrap",           # 案38
    "blend+zeno+wrap",                     # freeze by measuring, then un-decide
    "blend+tri+half+wrap", "blend+thick+wrap",
    "blend+shadow", "swiglu+shadow",       # 案40 (compare with blend_noise_top = real noise)
    "blend+wrap+shadow",                   # undecided shell + fake fluctuation
    "blend+tri+half+shadow", "blend+thick+shadow",
    # 案55 (user): observation ripples spread and collide (cancel / combine / undecided)
    "blend+ripple", "swiglu+ripple", "blend+tri+half+ripple", "blend+neg+hue+ripple",
    "blend+zeno+ripple",
    # 案57 (user): peel half the shell, observe the exposed inside, watch the shell
    "blend+peel", "swiglu+peel", "blend+tri+half+peel", "blend+wrap+peel",
    "blend+ripple+peel",
    # 案59 (user): observe with strong definitions A, B, C one after another
    "blend+define", "swiglu+define", "blend+tri+half+define", "blend+peel+define",
    "blend+zeno+define",
    # 案61: one byte = 8 qubits, simulated circuit + Born-rule readout added to the head
    "swiglu+qbyte", "blend+qbyte", "blend+neg+hue+qbyte", "blend+tri+half+qbyte",
    # earlier ideas re-made as real quantum operations inside the 8-qubit circuit
    "swiglu+qbyte+qhalf", "swiglu+qbyte+qzeno", "swiglu+qbyte+qwrap",
    "swiglu+qbyte+qdefine", "swiglu+qbyte+qpeel", "swiglu+qbyte+qlink",
    "swiglu+qbyte+qhalf+qlink",
    # 案66: quantum circuits only for G and B
    "swiglu+qbyte+qgb", "swiglu+qbyte+qgb+qlink",
    # 案68: 4 ququarts instead of 8 qubits (same 256 states, qudit gates)
    "swiglu+qbyte+q4", "swiglu+qbyte+q4+qhalf",
    # 案69: twist angles written into the circuit phases (with controls)
    "swiglu+twist_depth+qbyte", "swiglu+twist_depth+qbyte+qtwist", "blend+twist_depth+qbyte+qtwist",
    # 案70: 3-D (qutrit-like) twist of channel triplets
    "swiglu+twist3", "blend+twist3",
    "blend+quad+membrane+grav+repel+noise_top",   # everything that moves information
]

BASES = ("swiglu", "blend", "none", "tt", "rev", "qffn")
BLEND_OPTS = ("neg", "bin", "tri", "quad", "op", "soft", "membrane", "hue", "half", "amp", "anneal")
WRAPS = ("grav", "gravh", "repel", "aux_mid", "aux_top", "aux_all", "noise_top",
         "zeno", "ternary", "born", "twist_angle", "twist_depth", "twist3", "shatter",
         "fold", "thick", "wrap", "shadow", "ripple", "peel", "define", "qbyte", "qhalf", "qzeno", "qwrap", "qdefine", "qpeel", "qlink", "qgb", "q4", "qtwist", "qgrover", "qqft", "qmeta", "qab", "qfault", "qblur",
         "qshave", "qslow", "qworlds", "qwall", "qgrav", "qrepel", "qworm", "qhorizon", "qburst") + MORE_WRAPS


def parse_spec(kind):
    kind = re.sub(r"@s\d+$", "", kind)        # "spec@s1" = the same kind trained with seed 1
    spec = KINDS.get(kind, kind)
    toks = spec.split("+")
    base, opts = toks[0], set(toks[1:])
    if base not in BASES:
        raise ValueError(f"unknown base {base!r} in {kind!r}")
    bad = opts - set(BLEND_OPTS) - set(WRAPS)
    if bad:
        raise ValueError(f"unknown parts {sorted(bad)} in {kind!r}")
    if base != "blend" and opts & set(BLEND_OPTS):
        raise ValueError(f"{sorted(opts & set(BLEND_OPTS))} need base 'blend' ({kind!r})")
    if len(opts & {"bin", "tri", "quad"}) > 1:
        raise ValueError(f"pick one of bin/tri/quad ({kind!r})")
    return base, opts


def swap_ffn(model, kind):
    """Build a variant of `model` from a kind name or a "+" spec."""
    base, o = parse_spec(kind)
    d = model.cfg.d_model
    n = len(model.blocks)
    if base == "none":
        for blk in model.blocks:
            blk.mlp = NoFFN()
    elif base == "blend":
        states = 2 if "bin" in o else 3 if "tri" in o else 4 if "quad" in o else 0
        simple = not (o & set(BLEND_OPTS))
        if o & {"amp", "anneal"} and not states:
            raise ValueError(f"amp / anneal need bin, tri or quad ({kind!r})")
        for blk in model.blocks:
            blk.mlp = BlendFFN(d) if simple else ComboBlendFFN(
                d, states=states, hard="soft" not in o, free_opacity="op" in o,
                neg="neg" in o, membrane="membrane" in o, hue="hue" in o, half="half" in o)
            if o & {"amp", "anneal"}:
                more_blend(blk.mlp, o)
    elif base in ("tt", "rev", "qffn"):
        for blk in model.blocks:
            blk.mlp = more_base(base, d)
    if "ternary" in o:            # before wrapping, so only the blocks' own linears change
        for blk in model.blocks:
            ternarize(blk)
    if "born" in o:
        dec = model.decoder
        for c in range(3):
            dec.heads[c] = BornHead(dec.heads[c])
    qmodes = {"qhalf", "qzeno", "qwrap", "qdefine", "qpeel", "q4", "qtwist", "qgrover", "qqft", "qmeta", "qab", "qfault", "qblur",
              "qshave", "qslow", "qworlds", "qwall", "qgrav", "qrepel", "qworm", "qhorizon", "qburst"} & o
    if "qtwist" in o and not o & {"twist_angle", "twist_depth", "twist3", "twist_pe"}:
        raise ValueError(f"qtwist needs twist_angle or twist_depth ({kind!r})")
    if (qmodes or o & {"qlink", "qgb"}) and "qbyte" not in o:
        raise ValueError(f"{sorted(qmodes | ({'qlink', 'qgb'} & o))} need 'qbyte' ({kind!r})")
    more_wraps(model, o, d, n, "inner")
    if "qbyte" in o:
        dec = model.decoder
        # 案66 (qgb): R stays classical, only G and B (predicted after R is known) get circuits
        for c in ((1, 2) if "qgb" in o else range(3)):
            dec.heads[c] = QubitByteHead(dec.heads[c], d, modes=qmodes,
                                         n_link=1 if "qlink" in o else 0)
        if "qlink" in o:
            link_decoder(dec)
    pts = tuple(p for p, t in (("gravity", "grav"), ("gravity", "gravh"), ("repel", "repel")) if t in o)
    if pts:
        add_gravity(model, v_range=0 if "gravh" in o else 2, points=pts)
    aux = [(w, SOURCES) for w in ("aux_mid", "aux_top", "aux_all") if w in o]
    if "noise_top" in o:
        aux.append(("aux_top", ("noise",)))
    if aux:
        store = {}
        off = torch.arange(3) * 256

        def hook(m, inp, out):
            store["x0"] = out.sum(dim=2)
            store["px"] = inp[0] - off.to(inp[0].device)

        model.embed.register_forward_hook(hook)
        for w, srcs in aux:
            for i in aux_layers(n, w[4:]):
                model.blocks[i] = AuxInputBlock(model.blocks[i], store, d, srcs)
    if "twist3" in o and o & {"twist_angle", "twist_depth"}:
        raise ValueError(f"pick twist3 or twist_angle/twist_depth ({kind!r})")
    if "twist_angle" in o or "twist_depth" in o:
        add_twist(model, "twist_angle" in o, "twist_depth" in o)
    if "twist3" in o:
        add_twist3(model)
    if "twist_pe" in o and o & {"twist_angle", "twist_depth", "twist3"}:
        raise ValueError(f"twist_pe is its own twist ({kind!r})")
    more_wraps(model, o, d, n, "mid")
    folds = [m for m in ("fold", "thick") if m in o]
    if folds:
        for i in range(n):
            model.blocks[i] = FoldBlock(model.blocks[i], [FoldMix(d, m) for m in folds])
    if "shadow" in o:
        for i in range(n):
            model.blocks[i] = ShadowBlock(model.blocks[i], d, i)
    if "define" in o:
        for i in range(n):
            model.blocks[i] = DefineBlock(model.blocks[i], d)
    if "peel" in o:
        for i in range(n):
            model.blocks[i] = PeelBlock(model.blocks[i], d)
    if "ripple" in o:
        for i in range(n):
            model.blocks[i] = RippleBlock(model.blocks[i], d)
    if "wrap" in o:
        for i in range(n):
            model.blocks[i] = WrapBlock(model.blocks[i], d)
    if "zeno" in o:
        for i in range(n):
            model.blocks[i] = ZenoBlock(model.blocks[i], d)
    more_wraps(model, o, d, n, "outer")
    if "shatter" in o:
        add_shatter(model)
    if "qtwist" in o:              # after add_twist: the heads read model.twist.phi
        width = model.twist.nt if "twist3" in o else d // 2
        for hd in model.decoder.heads:
            if hasattr(hd, "twist_ref"):
                hd.twist_ref = [model.twist]
                if hd.tw.in_features != width:
                    hd.tw = nn.Linear(width, hd.tw.out_features, bias=False)
                    nn.init.zeros_(hd.tw.weight)
    return model
