"""Idea 52 (qutrit): per-layer inputs built from the pixel's R, G, B as three bases.

Each decoder layer gets its own small tables  E_l^R, E_l^G, E_l^B  (256 x r each).
For a pixel (R, G, B) the layer-l extra input is

    x_l = up_l( E_l^R[R] + E_l^G[G] + E_l^B[B] ) * gate_l

and it is added to the residual stream right before layer l.  gate_l starts at
zero, so inserting the part leaves the base model's output unchanged (identity
test).  Tables are 768 rows per layer instead of a 250k-row token table.

Two ways to start:
  * zero gate + random tables       -> any base (Qwen3.5 etc.), learned from scratch
  * init_from_token_table(...)      -> base that already has per-layer token
                                       embeddings (Gemma 4 E-models): each colour
                                       value starts as the frequency-weighted
                                       superposition of the token rows whose UTF-8
                                       bytes contain that value in that channel
                                       (idea 50 applied per layer).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RGBLayerEmbed(nn.Module):
    def __init__(self, n_layers: int, d_model: int, rank: int = 64):
        super().__init__()
        self.n_layers, self.rank = n_layers, rank
        # [layer, channel(R,G,B), value, rank]
        self.table = nn.Parameter(torch.randn(n_layers, 3, 256, rank) * 0.02)
        self.up = nn.Parameter(torch.randn(n_layers, rank, d_model) * rank ** -0.5)
        self.gate = nn.Parameter(torch.zeros(n_layers))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: [B, T, 3] uint8/long -> [L, B, T, d] per-layer extra inputs."""
        px = pixels.long()
        # sum of the three bases, for every layer at once
        z = (self.table[:, 0][:, px[..., 0]]
             + self.table[:, 1][:, px[..., 1]]
             + self.table[:, 2][:, px[..., 2]])            # [L, B, T, r]
        out = torch.einsum("lbtr,lrd->lbtd", z, self.up)
        return out * self.gate.view(-1, 1, 1, 1)

    @torch.no_grad()
    def init_from_token_table(self, token_rows: torch.Tensor, token_bytes: list[bytes],
                              token_freq: torch.Tensor | None = None):
        """token_rows: [V, L, r] per-layer token embeddings already projected to rank r.

        A token's UTF-8 bytes are split into 3-byte pixels; every byte value seen
        in channel c (= byte position mod 3) collects that token's row, weighted
        by the token frequency.  Unseen values keep their random start.
        """
        V = token_rows.shape[0]
        w = torch.ones(V) if token_freq is None else token_freq.float()
        acc = torch.zeros(3, 256, self.n_layers, self.rank)
        cnt = torch.zeros(3, 256)
        for v, bs in enumerate(token_bytes):
            for i, b in enumerate(bs):
                acc[i % 3, b] += w[v] * token_rows[v]
                cnt[i % 3, b] += w[v]
        seen = cnt > 0
        mean = acc / cnt.clamp_min(1e-9)[..., None, None]      # [3, 256, L, r]
        tab = self.table.data.permute(1, 2, 0, 3)               # view [3, 256, L, r]
        tab[seen] = mean[seen]


def _selftest():
    torch.manual_seed(0)
    L, d = 4, 32
    m = RGBLayerEmbed(L, d, rank=8)
    px = torch.randint(0, 256, (2, 5, 3))
    out = m(px)
    assert out.shape == (L, 2, 5, d)
    assert out.abs().max().item() == 0.0, "zero gate must give zero (identity insert)"
    m.gate.data.fill_(1.0)
    out = m(px)
    # causality: each position depends only on its own pixel
    px2 = px.clone(); px2[:, 3:] = torch.randint(0, 256, (2, 2, 3))
    assert torch.equal(m(px2)[:, :, :3], out[:, :, :3])
    out.sum().backward()
    assert m.table.grad is not None and torch.isfinite(m.table.grad).all()
    # superposition init
    rows = torch.randn(3, L, 8)
    m.init_from_token_table(rows, ["あ".encode(), "あい".encode(), b"ab"])
    a = "あ".encode()
    exp = (rows[0] + 2 * rows[1]) / 3                   # E3 in R: once in tok0, twice in tok1
    assert torch.allclose(m.table.data[:, 0, a[0]], exp, atol=1e-6)
    print("rgb_ple selftest OK: identity insert, causality, grads, superposition init")


if __name__ == "__main__":
    _selftest()
