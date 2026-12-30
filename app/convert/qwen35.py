"""Qwen3.5 (text part) in plain PyTorch, so the base model can be used without
installing transformers (the project venv has torch 2.1; transformers for
Qwen3.5 would need a newer torch and could break the running experiments).

  load_safetensors   reads the .safetensors file directly (8-byte header length,
                     JSON header, raw little-endian data)
  Tokenizer          byte-level BPE from tokenizer.json (NFC, the Split regex,
                     GPT-2 byte-to-unicode map, merge ranks)
  Qwen35             the decoder: 24 layers, 3 linear-attention (Gated DeltaNet)
                     layers then 1 full-attention layer, repeated; zero-centred
                     RMSNorm x * (1 + w); SwiGLU MLP; tied output head
    Gated DeltaNet:  qkv -> causal depthwise conv (k=4) + SiLU; q, k L2-normalised;
                     beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias);
                     S_t = exp(g_t) S_{t-1};  S_t += k_t (beta_t (v_t - k_t^T S_t))^T;
                     o_t = q_t^T S_t / sqrt(dk);  out = RMSNormGated(o, z) -> out_proj
    full attention:  q_proj gives query and an output gate; per-head q/k RMSNorm;
                     rotary on the first 25 % of each head (theta 1e7, rotate-half);
                     8 query heads share 2 key/value heads; output * sigmoid(gate)
The vision tower and the multi-token-prediction head are not loaded.

Check: python convert/qwen35.py   (next-token loss on held-out Japanese text)
"""
from __future__ import annotations

import json
import math
import struct
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HF = Path(__file__).resolve().parents[2] / "models" / "_hf"


# ------------------------------------------------------------------ weights
def load_safetensors(path, prefix="", dtype=torch.float32, skip=()):
    out = {}
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
        base = 8 + n
        for k, m in hdr.items():
            if k == "__metadata__" or not k.startswith(prefix) or any(s in k for s in skip):
                continue
            a, b = m["data_offsets"]
            fh.seek(base + a)
            buf = bytearray(fh.read(b - a))
            dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[m["dtype"]]
            out[k[len(prefix):]] = torch.frombuffer(buf, dtype=dt).reshape(m["shape"]).to(dtype)
    return out


# ------------------------------------------------------------------ tokenizer
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class Tokenizer:
    def __init__(self, folder):
        import regex
        t = json.loads((Path(folder) / "tokenizer.json").read_text(encoding="utf-8"))
        self.vocab = t["model"]["vocab"]
        self.inv = {v: k for k, v in self.vocab.items()}
        for a in t["added_tokens"]:
            self.inv[a["id"]] = a["content"]
        self.ranks = {tuple(m.split(" ")) if isinstance(m, str) else tuple(m): i
                      for i, m in enumerate(t["model"]["merges"])}
        pat = t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        self.re = regex.compile(pat)
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.cache = {}

    def _bpe(self, word):
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, bi = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            parts = parts[:bi] + [parts[bi] + parts[bi + 1]] + parts[bi + 2:]
        ids = [self.vocab[p] for p in parts]
        self.cache[word] = ids
        return ids

    def encode(self, text):
        text = unicodedata.normalize("NFC", text)
        ids = []
        for piece in self.re.findall(text):
            ids += self._bpe("".join(self.b2u[b] for b in piece.encode("utf-8")))
        return ids

    def decode(self, ids):
        s = "".join(self.inv.get(i, "") for i in ids)
        return bytes(self.u2b[c] for c in s if c in self.u2b).decode("utf-8", errors="replace")


# ------------------------------------------------------------------ gated delta rule
def delta_rule_chunked(q, k, v, g, beta, S0=None, chunk=64):
    """the same recurrence as the token loop, computed chunk by chunk (WY form):
    inside a chunk everything is matrix products, only the chunks are sequential.
    q, k: (B, T, H, dk) already L2-normalised and q scaled; v: (B, T, H, dv);
    g, beta: (B, T, H). Returns o (B, T, H, dv) and the final state (B, H, dk, dv)."""
    B, T, H, dk = k.shape
    dv = v.shape[-1]
    q, k, v = (x.transpose(1, 2).float() for x in (q, k, v))       # (B, H, T, .)
    g, beta = g.transpose(1, 2).float(), beta.transpose(1, 2).float()
    pad = (chunk - T % chunk) % chunk
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))
    n = (T + pad) // chunk
    q, k, v = (x.reshape(B, H, n, chunk, -1) for x in (q, k, v))
    g, beta = g.reshape(B, H, n, chunk), beta.reshape(B, H, n, chunk)
    kb, vb = k * beta[..., None], v * beta[..., None]
    g = g.cumsum(-1)                                                  # decay inside each chunk
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()   # (B, H, n, C, C)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu()
    A = -((kb @ k.transpose(-1, -2)) * decay).masked_fill(upper, 0)
    rows = [A[..., 0, :]]
    for i in range(1, chunk):                                         # forward substitution
        row = A[..., i, :].clone()
        acc = row[..., :i, None] * torch.stack(rows, -2)[..., :i, :]
        rows.append(row + acc.sum(-2) * (torch.arange(chunk, device=q.device) < i))
    A = torch.stack(rows, -2) + torch.eye(chunk, device=q.device)
    u = A @ vb
    w = A @ (kb * g.exp()[..., None])
    S = torch.zeros(B, H, dk, dv, device=q.device) if S0 is None else S0.float()
    strict = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    out = []
    for c in range(n):
        qc, kc = q[:, :, c], k[:, :, c]
        attn = (qc @ kc.transpose(-1, -2) * decay[:, :, c]).masked_fill(strict, 0)
        vnew = u[:, :, c] - w[:, :, c] @ S
        out.append((qc * g[:, :, c, :, None].exp()) @ S + attn @ vnew)
        gl = g[:, :, c, -1]
        S = S * gl.exp()[..., None, None] + (kc * (gl[..., None] - g[:, :, c]).exp()[..., None]).transpose(-1, -2) @ vnew
    o = torch.stack(out, 2).reshape(B, H, n * chunk, dv)[:, :, :T]
    return o.transpose(1, 2), S


# ------------------------------------------------------------------ model
def rms(x, w=None, eps=1e-6, zero_centred=True):
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * ((1 + w.float()) if zero_centred else w.float())
    return y.to(x.dtype)


class Qwen35(nn.Module):
    def __init__(self, folder=HF / "Qwen3.5-0.8B-Base", dtype=torch.float32):
        super().__init__()
        cfg = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))["text_config"]
        self.cfg = cfg
        f = next(Path(folder).glob("model*.safetensors"))
        W = load_safetensors(f, prefix="model.language_model.", dtype=dtype)
        self.W = nn.ParameterDict({k.replace(".", "__"): nn.Parameter(v, requires_grad=False) for k, v in W.items()})
        self.types = cfg["layer_types"]
        self.eps = cfg["rms_norm_eps"]
        self.nq, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.rot = int(self.hd * cfg["rope_parameters"]["partial_rotary_factor"])
        self.theta = cfg["rope_parameters"]["rope_theta"]
        self.lk, self.lv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        self.nlk, self.nlv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
        self.kconv = cfg["linear_conv_kernel_dim"]
        self.token_loop = False          # True: the plain token-by-token recurrence (reference)

    def w(self, name):
        return self.W[name.replace(".", "__")]

    # -- full attention
    def rope(self, x, pos):
        r = self.rot
        inv = 1.0 / (self.theta ** (torch.arange(0, r, 2, device=x.device).float() / r))
        f = pos[:, None].float() * inv[None]                         # (T, r/2)
        cos = torch.cat([f.cos(), f.cos()], -1)[:, None, :]           # (T, 1, r): broadcast over heads
        sin = torch.cat([f.sin(), f.sin()], -1)[:, None, :]
        xr, xp = x[..., :r], x[..., r:]
        x1, x2 = xr[..., : r // 2], xr[..., r // 2:]
        rot = torch.cat([-x2, x1], -1)
        return torch.cat([xr * cos + rot * sin, xp], -1)

    def full_attn(self, i, x, pos, cache):
        p = f"layers.{i}.self_attn."
        B, T, _ = x.shape
        qg = F.linear(x, self.w(p + "q_proj.weight")).view(B, T, self.nq, 2 * self.hd)
        q, gate = qg[..., :self.hd], qg[..., self.hd:]
        k = F.linear(x, self.w(p + "k_proj.weight")).view(B, T, self.nkv, self.hd)
        v = F.linear(x, self.w(p + "v_proj.weight")).view(B, T, self.nkv, self.hd)
        q = rms(q, self.w(p + "q_norm.weight"), self.eps)
        k = rms(k, self.w(p + "k_norm.weight"), self.eps)
        q, k = self.rope(q, pos).transpose(1, 2), self.rope(k, pos).transpose(1, 2)
        v = v.transpose(1, 2)
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        rep = self.nq // self.nkv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.hd)
        Tq, Tk = s.shape[-2:]
        s = s.masked_fill(~torch.ones(Tq, Tk, dtype=torch.bool, device=x.device).tril(Tk - Tq), float("-inf"))
        o = (F.softmax(s.float(), -1).to(v.dtype) @ v).transpose(1, 2).reshape(B, T, self.nq, self.hd)
        o = o * torch.sigmoid(gate)
        return F.linear(o.reshape(B, T, -1), self.w(p + "o_proj.weight"))

    # -- Gated DeltaNet
    def linear_attn(self, i, x, cache):
        p = f"layers.{i}.linear_attn."
        B, T, _ = x.shape
        qkv = F.linear(x, self.w(p + "in_proj_qkv.weight"))            # (B, T, 2*Hk*dk + Hv*dv)
        cw = self.w(p + "conv1d.weight")                                 # (C, 1, K)
        prev = cache.get("conv") if cache is not None else None
        xin = qkv.transpose(1, 2)
        if prev is None:
            prev = torch.zeros(B, xin.shape[1], self.kconv - 1, dtype=x.dtype, device=x.device)
        full = torch.cat([prev, xin], -1)
        if cache is not None:
            cache["conv"] = full[..., -(self.kconv - 1):]
        qkv = F.silu(F.conv1d(full, cw, groups=cw.shape[0])).transpose(1, 2)  # (B, T, C)
        kd, vd = self.nlk * self.lk, self.nlv * self.lv
        q = qkv[..., :kd].view(B, T, self.nlk, self.lk)
        k = qkv[..., kd:2 * kd].view(B, T, self.nlk, self.lk)
        v = qkv[..., 2 * kd:].view(B, T, self.nlv, self.lv)
        z = F.linear(x, self.w(p + "in_proj_z.weight")).view(B, T, self.nlv, self.lv)
        beta = torch.sigmoid(F.linear(x, self.w(p + "in_proj_b.weight")).float())
        a = F.linear(x, self.w(p + "in_proj_a.weight")).float()
        g = -self.w(p + "A_log").float().exp() * F.softplus(a + self.w(p + "dt_bias").float())
        q = F.normalize(q.float(), dim=-1) / math.sqrt(self.lk)
        k = F.normalize(k.float(), dim=-1)
        v = v.float()
        rep = self.nlv // self.nlk
        if rep > 1:
            q, k = q.repeat_interleave(rep, 2), k.repeat_interleave(rep, 2)
        S = cache.get("S") if cache is not None else None
        if T > 1 and not self.token_loop:
            o, S = delta_rule_chunked(q, k, v, g, beta, S)
        else:
            if S is None:
                S = torch.zeros(B, self.nlv, self.lk, self.lv, device=x.device)
            outs = []
            for t in range(T):
                S = S * g[:, t].exp()[..., None, None]
                kt, vt, qt = k[:, t], v[:, t], q[:, t]
                mem = torch.einsum("bhk,bhkv->bhv", kt, S)
                delta = (vt - mem) * beta[:, t][..., None]
                S = S + kt[..., None] * delta[..., None, :]
                outs.append(torch.einsum("bhk,bhkv->bhv", qt, S))
            o = torch.stack(outs, 1)                                     # (B, T, Hv, dv)
        if cache is not None:
            cache["S"] = S
        o = rms(o, self.w(p + "norm.weight"), self.eps, zero_centred=False) * F.silu(z.float())
        return F.linear(o.reshape(B, T, -1).to(x.dtype), self.w(p + "out_proj.weight"))

    def hidden(self, ids=None, x=None, caches=None, start=0, layer_extra=None):
        """ids: (B, T) token ids, or x: (B, T, d) input vectors (for the Pixel input).
        layer_extra: optional (L, B, T, d) added to the input of every layer (案52)."""
        if x is None:
            x = F.embedding(ids, self.w("embed_tokens.weight"))
        T = x.shape[1]
        pos = torch.arange(start, start + T, device=x.device)
        states = []
        for i, kind in enumerate(self.types):
            c = caches[i] if caches is not None else None
            if layer_extra is not None:
                x = x + layer_extra[i].to(x.dtype)
            h = rms(x, self.w(f"layers.{i}.input_layernorm.weight"), self.eps)
            x = x + (self.full_attn(i, h, pos, c) if kind == "full_attention" else self.linear_attn(i, h, c))
            h = rms(x, self.w(f"layers.{i}.post_attention_layernorm.weight"), self.eps)
            p = f"layers.{i}.mlp."
            x = x + F.linear(F.silu(F.linear(h, self.w(p + "gate_proj.weight"))) * F.linear(h, self.w(p + "up_proj.weight")),
                             self.w(p + "down_proj.weight"))
            states.append(x)
        self.layer_states = states
        return rms(x, self.w("norm.weight"), self.eps)

    def logits(self, h):
        return F.linear(h, self.w("embed_tokens.weight"))


def _check(n_chars=300):
    import sys
    import time
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pixellm import codec
    folder = HF / "Qwen3.5-0.8B-Base"
    tok = Tokenizer(folder)
    sample = "日本の首都は東京である。東京は日本最大の都市であり、政治・経済・文化の中心地となっている。"
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample, "tokenizer round trip"
    data = np.fromfile(Path(__file__).resolve().parents[2] / "datasets/main/pretrain.bin", dtype=np.uint8).reshape(-1, 3)
    n_train = int(len(data) * 0.99)
    text = codec.unpack_pixels(data[n_train + 12345: n_train + 12345 + n_chars], stop_at_eot=False)
    ids = torch.tensor([tok.encode(text)])
    t0 = time.time()
    m = Qwen35(folder)
    print(f"loaded {sum(p.numel() for p in m.parameters()) / 1e6:.0f}M params in {time.time() - t0:.0f}s; "
          f"{ids.shape[1]} tokens for {len(text)} characters")
    with torch.no_grad():
        t0 = time.time()
        h = m.hidden(ids)
        loss = F.cross_entropy(m.logits(h[0, :-1]).float(), ids[0, 1:])
        print(f"full pass {time.time() - t0:.0f}s: next-token loss {loss.item():.3f} nats "
              f"(uniform guess would be {math.log(m.cfg['vocab_size']):.1f}); "
              f"bits per byte {loss.item() * (ids.shape[1] - 1) / math.log(2) / len(text[1:].encode('utf-8')):.3f}")
        # cache consistency: prefix + token by token
        caches = [dict() for _ in m.types]
        hp = m.hidden(ids[:, :20], caches=caches)
        hs = [hp] + [m.hidden(ids[:, t:t + 1], caches=caches, start=t) for t in range(20, 30)]
        print("token-by-token vs full pass:", (torch.cat(hs, 1) - h[:, :30]).abs().max().item())
        prompt = torch.tensor([tok.encode("日本の首都は")])
        caches = [dict() for _ in m.types]
        h = m.hidden(prompt, caches=caches)
        out = []
        for t in range(12):
            nxt = int(m.logits(h[0, -1]).argmax())
            out.append(nxt)
            h = m.hidden(torch.tensor([[nxt]]), caches=caches, start=prompt.shape[1] + t)
        print("greedy:", "日本の首都は" + tok.decode(out))


if __name__ == "__main__":
    _check()
