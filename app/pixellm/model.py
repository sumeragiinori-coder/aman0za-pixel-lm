"""AMAN0ZA PixelLM: an improved Pixel-style (RGB byte-triplet) language model.

Improvements over the original Pixel:
  * Input: per-channel byte embeddings (categorical) instead of Linear(3) on
    continuous RGB values.
  * Body: RMSNorm + RoPE + SwiGLU + SDPA attention with a KV cache.
  * Output: autoregressive channel decoder R -> G|R -> B|R,G instead of three
    independent heads (the main weakness reported in the Pixel README).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import codec


@dataclass
class PixelLMConfig:
    d_model: int = 768
    n_layer: int = 12
    n_head: int = 12
    d_ff: int = 2048
    max_pixels: int = 1024
    rope_theta: float = 10000.0
    dropout: float = 0.0
    arch: str = "aman0za-pixellm-v1"

    def save(self, path: Path):
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PixelLMConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


PRESETS = {
    "tiny":   dict(d_model=256, n_layer=4, n_head=4, d_ff=704, max_pixels=512),
    "small":  dict(d_model=512, n_layer=8, n_head=8, d_ff=1408),
    "base":   dict(d_model=768, n_layer=12, n_head=12, d_ff=2048),
    "medium": dict(d_model=1024, n_layer=16, n_head=16, d_ff=2816),
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


def rope_cache(T, hd, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(T, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x: B,H,T,hd
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2).type_as(x)


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Attention(nn.Module):
    def __init__(self, cfg: PixelLMConfig):
        super().__init__()
        self.h = cfg.n_head
        self.hd = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if cache.get("k") is not None:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        if T > 1 and S > T:
            # several new positions after a cache: SDPA's is_causal aligns its triangle to the
            # top-left of the longer key axis, so give the offset mask explicitly
            # (training and the prefix call keep S == T and the old is_causal path)
            mask = torch.arange(S, device=q.device)[None] <= (S - T + torch.arange(T, device=q.device))[:, None]
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0)
        else:
            causal = T > 1  # single-step decode attends to the whole cache
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=causal,
                dropout_p=self.dropout if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, cache)
        return x + self.mlp(self.n2(x))


class ChannelDecoder(nn.Module):
    """Predict R, then G given R, then B given R and G."""

    def __init__(self, d):
        super().__init__()
        self.cond = nn.Embedding(2 * 256, d)       # embeddings of R and G
        self.norms = nn.ModuleList([RMSNorm(d) for _ in range(3)])
        self.mlps = nn.ModuleList([SwiGLU(d, d) for _ in range(3)])
        self.outn = nn.ModuleList([RMSNorm(d) for _ in range(3)])
        self.heads = nn.ModuleList([nn.Linear(d, 256, bias=False) for _ in range(3)])

    def channel_logits(self, h, c, prev=None):
        """h: (..., d). prev: (..., c) byte values of earlier channels."""
        z = h
        for j in range(c):
            z = z + self.cond(prev[..., j].long() + 256 * j)
        z = z + self.mlps[c](self.norms[c](z))
        return self.heads[c](self.outn[c](z))

    def forward(self, h, target):
        """Teacher-forced logits for all channels: (..., 3, 256)."""
        return torch.stack([self.channel_logits(h, c, target) for c in range(3)], dim=-2)


class PixelLM(nn.Module):
    def __init__(self, cfg: PixelLMConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(3 * 256, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model)
        self.decoder = ChannelDecoder(cfg.d_model)
        self.grad_ckpt = False
        self.apply(self._init)
        for n, p in self.named_parameters():  # scaled init for residual outputs
            if n.endswith(("o.weight", "w2.weight")):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def hidden(self, pixels, caches=None, start=0):
        """pixels: (B, T, 3) uint8/long -> hidden (B, T, d)."""
        B, T, _ = pixels.shape
        off = torch.arange(3, device=pixels.device) * 256
        x = self.embed(pixels.long() + off).sum(dim=2)
        x = self.drop(x)
        cos, sin = rope_cache(start + T, self.cfg.d_model // self.cfg.n_head,
                              self.cfg.rope_theta, pixels.device)
        cos, sin = cos[start:], sin[start:]
        for i, blk in enumerate(self.blocks):
            cache = caches[i] if caches is not None else None
            if self.grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, cos, sin, None,
                                                      use_reentrant=False)
            else:
                x = blk(x, cos, sin, cache)
        return self.norm(x)

    def forward(self, pixels, loss_mask=None):
        """Next-pixel loss. pixels: (B, T, 3). loss_mask: (B, T) on targets."""
        h = self.hidden(pixels[:, :-1])
        target = pixels[:, 1:].long()
        logits = self.decoder(h, target)                       # B,T-1,3,256
        loss = F.cross_entropy(logits.float().reshape(-1, 256),
                               target.reshape(-1), reduction="none")
        loss = loss.view(target.shape)                         # B,T-1,3
        if loss_mask is not None:
            m = loss_mask[:, 1:].float().unsqueeze(-1).expand_as(loss)
            return (loss * m).sum() / m.sum().clamp(min=1.0)
        return loss.mean()

    # ------------------------------------------------------------ generation
    @staticmethod
    def _sample(logits, temperature, top_k, top_p):
        if temperature <= 0:
            return logits.argmax(-1)
        logits = logits.float() / temperature
        if top_k and top_k < logits.size(-1):
            kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        if top_p and top_p < 1.0:
            sp, si = torch.sort(probs, descending=True, dim=-1)
            drop = sp.cumsum(-1) - sp > top_p
            sp = sp.masked_fill(drop, 0.0)
            probs = torch.zeros_like(probs).scatter(-1, si, sp)
            probs = probs / probs.sum(-1, keepdim=True)
        return torch.multinomial(probs, 1).squeeze(-1)

    def _next_pixel(self, h, temperature, top_k, top_p):
        """h: (1, d) -> sampled pixel (1, 3)."""
        prev = torch.zeros(h.shape[0], 3, dtype=torch.long, device=h.device)
        for c in range(3):
            logits = self.decoder.channel_logits(h, c, prev)
            if c == 1:  # control pixels are always (0xFE, 0x00, id)
                is_ctrl = prev[:, 0] == codec.CTRL
                if is_ctrl.any():
                    forced = torch.full_like(logits, float("-inf"))
                    forced[:, 0] = 0.0
                    logits = torch.where(is_ctrl[:, None], forced, logits)
            prev[:, c] = self._sample(logits, temperature, top_k, top_p)
        return prev

    @torch.no_grad()
    def stream(self, prompt_pixels, max_new_pixels=256, temperature=0.8,
               top_k=40, top_p=0.95, stop=(codec.EOT,)):
        """Yield generated pixels one by one as (3,) uint8 numpy arrays."""
        self.eval()
        dev = next(self.parameters()).device
        ctx = torch.as_tensor(prompt_pixels, dtype=torch.long, device=dev)[None]
        ctx = ctx[:, -(self.cfg.max_pixels - 1):]
        caches = [dict() for _ in self.blocks]
        h = self.hidden(ctx, caches, 0)[:, -1]
        pos = ctx.shape[1]
        stop = {tuple(s) for s in stop}
        for _ in range(max_new_pixels):
            px = self._next_pixel(h, temperature, top_k, top_p)
            arr = px[0].to(torch.uint8).cpu().numpy()
            if tuple(int(v) for v in arr) in stop:
                return
            yield arr
            if pos >= self.cfg.max_pixels:
                # context full: re-prefill on the most recent window
                ctx = torch.cat([ctx, px[:, None]], dim=1)[:, -(self.cfg.max_pixels // 2):]
                caches = [dict() for _ in self.blocks]
                h = self.hidden(ctx, caches, 0)[:, -1]
                pos = ctx.shape[1]
            else:
                ctx = torch.cat([ctx, px[:, None]], dim=1)
                h = self.hidden(px[:, None], caches, pos)[:, -1]
                pos += 1

    # ------------------------------------------------------------ save/load
    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.cfg.save(out / "config.json")
        torch.save(self.state_dict(), out / "model.pt")

    @classmethod
    def load(cls, model_dir, device="cuda", dtype=torch.bfloat16):
        d = Path(model_dir)
        m = cls(PixelLMConfig.load(d / "config.json"))
        sd = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
        m.load_state_dict(sd)
        return m.to(device=device, dtype=dtype).eval()
