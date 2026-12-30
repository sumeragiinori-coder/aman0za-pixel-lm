"""Idea 112 (2026-12-24): fix the continuation bytes of UTF-8.

PixelLM's pixels are UTF-8 bytes packed character-aligned (pixellm/codec.py): PAD (0xFF) only
fills the end of a pixel, never the inside of a character. So after a lead byte of an n-byte
character (110xxxxx n=2, 1110xxxx n=3, 11110xxx n=4) the next n-1 bytes are ALWAYS
continuation bytes 10xxxxxx. Where the bytes already known say "a continuation byte must come
now", the two marker qubits of the byte can be fixed to |10>: only the 6 payload qubits are
left to predict.

  expected_cont(stream)   True where the bytes before it require a continuation byte
  --stats                 how often that happens in the data, and how often it is broken
  modes   quantum   the qubit head's distribution is conditioned on "continuation" at those
                    positions (the marker qubits projected onto |10>, then renormalised):
                    the classical part of the logits is left as it is
          full      the whole output: every non-continuation byte gets log(eps) at those
                    positions (eps = 1e-6), so the model cannot put mass on an invalid byte
  --eval  bits/byte of a trained model on the same eval windows (seed 123): as it is, with
          quantum, with full; also split into the fixed positions and the rest. No training:
          the constraint is exact.
  A model built for it could run only the 6 payload qubits at those positions (64 instead of
  256 amplitudes); that is for a from-scratch comparison after the report.
  idea 113 (--freed): the two freed marker qubits carry the position inside the character.
  python experiments/qutf8.py --check | --stats | --eval --ckpt ../models/_exp/X.pt | --freed --ckpt ...
GPU only 07-09 / 17-22."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.blend_ffn import QubitByteHead, swap_ffn  # noqa: E402
from pixellm import codec  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "datasets" / "main" / "pretrain.bin"


def is_cont(b):
    return (b >= 0x80) & (b < 0xC0)


def lead_len(b):
    """bytes in the character that this lead byte starts (1 if not a multi-byte lead)."""
    n = torch.ones_like(b)
    n = torch.where((b >= 0xC0) & (b < 0xE0), 2, n)
    n = torch.where((b >= 0xE0) & (b < 0xF0), 3, n)
    n = torch.where((b >= 0xF0) & (b < 0xF8), 4, n)
    return n


def expected_cont(stream):
    """stream (..., L) bytes -> bool (..., L): a lead byte k = 1..3 places back starts a
    character longer than k, and every byte between is a continuation byte."""
    s = stream.long()
    out = torch.zeros_like(s, dtype=torch.bool)
    for k in (1, 2, 3):
        lead = torch.zeros_like(out)
        lead[..., k:] = lead_len(s[..., :-k]) > k
        between = torch.ones_like(out)
        for j in range(1, k):
            ok = torch.zeros_like(out)
            ok[..., k:] = is_cont(s[..., k - j:-j]) if j else True
            between &= ok
        out |= lead & between
    return out


def target_flags(pixels):
    """pixels (B, T+1, 3) -> flags (B, T, 3) for the predicted pixels pixels[:, 1:]."""
    B = pixels.shape[0]
    f = expected_cont(pixels.reshape(B, -1)).reshape(B, -1, 3)
    return f[:, 1:]


# ----------------------------------------------------------------------------- the constraint
CONT = torch.zeros(256, dtype=torch.bool)
CONT[0x80:0xC0] = True


def attach(model, mode):
    """mode "quantum" or "full" (see the module text). The model's input pixels give the flags."""
    dec = model.decoder
    model._cf_flags = None

    def keep(mod, args):
        mod._cf_flags = target_flags(args[0])

    model.register_forward_pre_hook(keep)
    orig = dec.channel_logits

    def channel_logits(h, c, prev=None):
        fl = model._cf_flags
        flag = None
        if fl is not None and fl.shape[:2] == h.shape[:2]:
            flag = fl[..., c]
        hd = dec.heads[c]
        if isinstance(hd, QubitByteHead):
            hd._cf_flag = None if flag is None or mode != "quantum" else flag.reshape(-1)
        out = orig(h, c, prev)
        if mode == "full" and flag is not None:
            pen = torch.where(CONT.to(out.device), 0.0, math.log(1e-6))
            out = torch.where(flag[..., None], torch.log_softmax(out.float(), -1) + pen, out.float()).to(out.dtype)
        return out
    dec.channel_logits = channel_logits
    if mode == "quantum":
        for hd in dec.heads:
            if isinstance(hd, QubitByteHead):
                hd._cf_flag = None
                plain = hd.byte_probs

                def byte_probs(self, psi, w, plain=plain):
                    p = plain(psi, w)
                    f = self._cf_flag
                    if f is not None and f.shape[0] == p.shape[0]:
                        cond = p * CONT.to(p.device)                  # marker qubits projected onto |10>
                        cond = cond / cond.sum(-1, keepdim=True).clamp(min=1e-30)
                        p = torch.where(f[:, None].to(p.device), cond, p)
                    return p
                hd.byte_probs = types.MethodType(byte_probs, hd)


# ----------------------------------------------------------------------------- idea 113
# At a fixed position the two marker qubits are known (|10>) and need no measuring. Here they
# are given a job: they start in |r>, r = how many bytes of the character still follow this
# one (0, 1 or 2), the 8-qubit circuit runs, and only the 6 payload qubits are measured (the
# two are traced out). Byte = 0x80 | payload.
#   six   only the 6 payload qubits (64 amplitudes: the compute-saving baseline)
#   free  + the 2 qubits as plain workspace, always starting in |00> (no information)
#   reg   + the 2 qubits starting in |r> (the position inside the character)
# free vs reg separates "more qubits" from "the position put into them". Every layer is
# RY, RZ, ring phases, and the circuit ENDS with one more RY layer (the lesson of idea 103:
# phases right before the measurement are invisible).

def remaining_after(stream):
    """for each byte: how many bytes of its character still follow it (-1 if not inside a
    multi-byte character as a continuation byte)."""
    s = stream.long()
    out = torch.full_like(s, -1)
    for k in (1, 2, 3):
        lead = torch.zeros_like(s, dtype=torch.bool)
        n = torch.zeros_like(s)
        lead[..., k:] = lead_len(s[..., :-k]) > k
        n[..., k:] = lead_len(s[..., :-k])
        between = torch.ones_like(lead)
        for j in range(1, k):
            ok = torch.zeros_like(lead)
            ok[..., k:] = is_cont(s[..., k - j:-j])
            between &= ok
        hit = lead & between & (out < 0)
        out = torch.where(hit, n - k - 1, out)
    return out


class ContHead(torch.nn.Module):
    def __init__(self, d, mode="reg", layers=3):
        super().__init__()
        self.mode, self.L = mode, layers
        self.nq = 6 if mode == "six" else 8
        self.enc = torch.nn.Linear(d, layers * self.nq * 2 + self.nq)        # + the final RY layer
        torch.nn.init.normal_(self.enc.weight, std=0.02)
        torch.nn.init.uniform_(self.enc.bias, -math.pi, math.pi)
        self.ph = torch.nn.Parameter(torch.full((layers, self.nq), math.pi / 2))
        idx = torch.arange(2 ** self.nq)
        bits = ((idx[:, None] >> (self.nq - 1 - torch.arange(self.nq))) & 1).float()
        self.register_buffer("bits", bits, persistent=False)
        self.register_buffer("pairs", bits * bits.roll(-1, dims=1), persistent=False)

    def _ry_all(self, psi, a):
        N = psi.shape[0]
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        v = torch.view_as_real(psi)
        for q in range(self.nq):
            v = v.reshape(N, 2 ** q, 2, 2 ** (self.nq - 1 - q), 2)
            v0, v1 = v[:, :, 0], v[:, :, 1]
            cq, sq = c[:, q, None, None, None], s[:, q, None, None, None]
            v = torch.stack([cq * v0 - sq * v1, sq * v0 + cq * v1], 2)
        return torch.view_as_complex(v.reshape(N, -1, 2).contiguous())

    def probs(self, z, r):
        """(N, 64): p(payload) of the continuation byte; r (N,) in 0..2."""
        N = z.shape[0]
        out = self.enc(z.float())
        ang = out[:, :self.L * self.nq * 2].view(N, self.L, self.nq, 2)
        fin = out[:, self.L * self.nq * 2:]
        psi = torch.zeros(N, 2 ** self.nq, dtype=torch.complex64, device=z.device)
        if self.mode == "reg":
            psi[torch.arange(N), r.long().clamp(0, 3) * 64] = 1           # register |r>, payload |000000>
        else:
            psi[:, 0] = 1
        for l in range(self.L):
            psi = self._ry_all(psi, ang[:, l, :, 0])
            ph = ang[:, l, :, 1] @ (self.bits - 0.5).T + (self.pairs @ self.ph[l])[None]
            psi = psi * torch.polar(torch.ones_like(ph), ph)
        psi = self._ry_all(psi, fin)                                         # end with a rotation
        p = psi.real ** 2 + psi.imag ** 2
        return p.view(N, -1, 64).sum(1)                                      # trace out the 2 qubits

    def nll(self, z, r, byte):
        p = self.probs(z, r)
        return -torch.log(p[torch.arange(len(byte)), (byte.long() & 0x3F)].clamp(min=1e-30)).mean()


def check_freed():
    ok = True
    text = "量子の画素で文字を作る。Ünïcödé 😀 終わり"
    s = torch.from_numpy(codec.pack_text(text).astype(np.int64)).reshape(-1)
    r = remaining_after(s)
    truth, i, raw = [], 0, list(s.tolist())
    while i < len(raw):                                  # walk the characters directly
        b = raw[i]
        n = 1 if b < 0x80 or b >= 0xF8 else (2 if b < 0xE0 else 3 if b < 0xF0 else 4)
        truth.append(-1)
        for k in range(1, n):
            truth.append(n - k - 1)
        i += n
    good = r.tolist() == truth[:len(raw)]
    ok &= good
    print(f"{'OK ' if good else 'BAD'} remaining bytes inside the character: counted = walked character by character "
          f"({sum(1 for x in truth if x >= 0)} continuation bytes; values {sorted(set(x for x in truth if x >= 0))})")
    torch.manual_seed(0)
    d, N = 9, 7
    z = torch.randn(N, d)
    for mode in ("six", "free", "reg"):
        h = ContHead(d, mode, 2)
        with torch.no_grad():
            h.enc.weight.normal_(std=0.8)
        p0 = h.probs(z, torch.zeros(N))
        p2 = h.probs(z, torch.full((N,), 2))
        tot = (p0.sum(-1) - 1).abs().max().item()
        dep = (p0 - p2).abs().max().item()
        want_dep = mode == "reg"
        good = tot < 1e-5 and ((dep > 1e-4) if want_dep else (dep == 0.0))
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {mode:4s} {h.nq} qubits: sum p over the 64 payloads - 1 = {tot:.1e}; "
              f"changing r changes p by {dep:.1e} ({'uses the position' if want_dep else 'ignores it'})")
    # the final rotation makes the last phases matter (idea 103), and the gradient is right
    h = ContHead(d, "reg", 2)
    with torch.no_grad():
        h.enc.weight.normal_(std=0.8)
    rr, by = torch.randint(0, 3, (N,)), torch.randint(0x80, 0xC0, (N,))
    h.nll(z, rr, by).backward()
    last = h.ph.grad[-1].abs().max().item()
    worst = 0.0
    for name in ("enc.bias", "ph"):
        prm = dict(h.named_parameters())[name]
        flat, gf = prm.data.view(-1), prm.grad.view(-1)
        for i in (0, flat.numel() // 2, flat.numel() - 1):
            with torch.no_grad():
                flat[i] += 1e-3; up = h.nll(z, rr, by).item()
                flat[i] -= 2e-3; dn = h.nll(z, rr, by).item()
                flat[i] += 1e-3
            worst = max(worst, abs((up - dn) / 2e-3 - gf[i].item()))
    good = last > 1e-4 and worst < 2e-3
    ok &= good
    print(f"{'OK ' if good else 'BAD'} the last layer's phases have a gradient ({last:.1e}, ends with a rotation); "
          f"gradient vs finite differences worst {worst:.1e}")
    for mode in ("six", "free", "reg"):
        print(f"    parameters (d = 256, 3 layers): {mode:4s} {sum(p_.numel() for p_ in ContHead(256, mode, 3).parameters())}, "
              f"amplitudes {2 ** ContHead(256, mode, 3).nq}")
    return ok


def train_freed(a):
    h_ = dt.datetime.now().hour
    if not (7 <= h_ < 9 or 17 <= h_ < 22):
        print("GPU work is allowed only 07-09 and 17-22 (the night is for the queue). Not started.")
        sys.exit(2)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS[ck["preset"]])), ck["kind"])
    m.load_state_dict(ck["state_dict"])
    m.cuda().eval()
    dec = m.decoder
    px = np.fromfile(DATA, dtype=np.uint8).reshape(-1, 3)
    n_train, T = int(len(px) * 0.99), a.ctx
    rng = np.random.default_rng(113)

    def sample(n, lo, hi):
        """head inputs of G / B at continuation positions, with r and the true byte."""
        zs, rs, ys = [], [], []
        while sum(len(x) for x in ys) < n:
            st = rng.integers(lo, hi - T - 1, 8)
            x = torch.from_numpy(np.stack([px[i:i + T + 1] for i in st]).astype(np.int64)).cuda()
            rem = remaining_after(x.reshape(8, -1)).reshape(8, -1, 3)[:, 1:]
            with torch.no_grad():
                hdn = m.hidden(x[:, :-1])
                for c in (1, 2):
                    zc = hdn
                    for j in range(c):
                        zc = zc + dec.cond(x[:, 1:, j] + 256 * j)
                    zc = zc + dec.mlps[c](dec.norms[c](zc))
                    zc = dec.outn[c](zc)
                    sel = rem[..., c] >= 0
                    zs.append(zc[sel].float()); rs.append(rem[..., c][sel]); ys.append(x[:, 1:, c][sel])
        return torch.cat(zs)[:n], torch.cat(rs)[:n], torch.cat(ys)[:n]

    ztr, rtr, ytr = sample(a.train_bytes, 0, n_train)
    zev, rev, yev = sample(a.eval_bytes, n_train, len(px))
    res = {"ckpt": a.ckpt, "train_bytes": a.train_bytes, "eval_bytes": a.eval_bytes, "modes": {}}
    for mode in ("six", "free", "reg"):
        torch.manual_seed(0)
        head = ContHead(ztr.shape[-1], mode, a.layers).cuda()
        opt = torch.optim.Adam(head.parameters(), lr=a.lr)
        for ep in range(a.epochs):
            perm = torch.randperm(len(ztr), device=ztr.device)
            for i in range(0, len(ztr), a.batch):
                j = perm[i:i + a.batch]
                loss = head.nll(ztr[j], rtr[j], ytr[j])
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            ev = sum(head.nll(zev[i:i + 256], rev[i:i + 256], yev[i:i + 256]).item() * len(yev[i:i + 256])
                     for i in range(0, len(yev), 256)) / len(yev)
        res["modes"][mode] = {"eval_bits_per_continuation_byte": round(ev / math.log(2), 5),
                              "params": sum(p_.numel() for p_ in head.parameters())}
        print(mode, res["modes"][mode], flush=True)
    out = Path(a.out_freed)
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    out.write_text(json.dumps(old + [res], ensure_ascii=False, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------- check / stats
def check():
    ok = True
    text = "AMAN0ZA は量子の画素で文字を作る。Ünïcödé ½ 😀 and 漢字かな、終わり。"
    px = torch.from_numpy(codec.pack_text(text).astype(np.int64))
    s = px.reshape(-1)
    fl = expected_cont(s)
    truth = is_cont(s)
    good = torch.equal(fl, truth)
    ok &= good
    print(f"{'OK ' if good else 'BAD'} on packed text ({len(text)} characters, {s.numel()} bytes): flagged = the continuation "
          f"bytes exactly ({int(fl.sum())} of {s.numel()}); PAD / CTRL never flagged: {not bool((fl & (s >= 0xF8)).any())}")
    for mode in ("quantum", "full"):
        torch.manual_seed(0)
        m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), "swiglu+qbyte").eval()
        with torch.no_grad():
            for hd in m.decoder.heads:
                hd.gate.fill_(1.0)
                hd.enc.weight.normal_(std=0.3)
        x = torch.cat([torch.tensor([codec.BOS]), px], 0)[None]
        with torch.no_grad():
            base = m(x).item()
        attach(m, mode)
        with torch.no_grad():
            loss = m(x).item()
            h = m.hidden(x[:, :-1])
            flags = target_flags(x)
            worst_bad, worst_other = 0.0, 0.0
            for c in range(3):
                lg = m.decoder.channel_logits(h, c, x[:, 1:])
                p = torch.softmax(lg.float(), -1)
                f = flags[..., c]
                if f.any():
                    worst_bad = max(worst_bad, p[f][:, ~CONT].sum(-1).max().item())
        good = math.isfinite(loss) and loss <= base + 1e-6 if mode == "full" else math.isfinite(loss)
        if mode == "full":                         # 192 invalid bytes x 1e-6 at most (relative): <= 2e-4
            good &= worst_bad < 192 * 1e-6 * 1.01
        ok &= good
        print(f"{'OK ' if good else 'BAD'} mode {mode:7s}: loss {base:.4f} -> {loss:.4f} (finite); probability left on "
              f"invalid bytes at the fixed positions {worst_bad:.1e}")
    # quantum mode: the qubit head's own distribution has no mass outside 10xxxxxx where fixed
    torch.manual_seed(1)
    m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), "swiglu+qbyte").eval()
    attach(m, "quantum")
    hd = m.decoder.heads[1]
    z = torch.randn(6, hd.enc.in_features)
    hd._cf_flag = torch.tensor([True, False, True, False, True, True])
    with torch.no_grad():
        psi, w = hd.circuit(z)
        p = hd.byte_probs(psi, w)
        hd._cf_flag = None
        p0 = hd.byte_probs(psi, w)
    outside = p[[0, 2, 4, 5]][:, ~CONT].sum(-1).max().item()
    same = (p[[1, 3]] - p0[[1, 3]]).abs().max().item()
    tot = (p.sum(-1) - 1).abs().max().item()
    good = outside < 1e-7 and same == 0.0 and tot < 1e-5
    ok &= good
    print(f"{'OK ' if good else 'BAD'} quantum head: mass outside 10xxxxxx at fixed rows {outside:.1e}, other rows unchanged "
          f"{same:.1e}, sum p - 1 {tot:.1e}")
    ok &= check_freed()
    print("ALL OK" if ok else "FAILED")
    return ok


def stats(mb=60):
    raw = np.fromfile(DATA, dtype=np.uint8, count=mb * 2 ** 20 // 3 * 3)
    s = torch.from_numpy(raw.astype(np.int64))
    fl = expected_cont(s)
    c = is_cont(s)
    res = {"bytes": int(s.numel()), "flagged_share": round(fl.float().mean().item(), 4),
           "continuation_share": round(c.float().mean().item(), 4),
           "flagged_but_not_continuation": int((fl & ~c).sum()),
           "continuation_not_flagged": int((c & ~fl).sum()),
           "by_channel_flagged_share": [round(fl.view(-1, 3)[:, k].float().mean().item(), 4) for k in range(3)]}
    print(json.dumps(res, ensure_ascii=False))
    return res


# ----------------------------------------------------------------------------- eval
def evaluate(a):
    h_ = dt.datetime.now().hour
    if not (7 <= h_ < 9 or 17 <= h_ < 22):
        print("GPU work is allowed only 07-09 and 17-22 (the night is for the queue). Not started.")
        sys.exit(2)
    px = np.fromfile(DATA, dtype=np.uint8).reshape(-1, 3)
    n_train, T = int(len(px) * 0.99), a.ctx
    starts = np.random.default_rng(123).integers(n_train, len(px) - T - 1, a.eval_windows)
    win = lambda st: torch.from_numpy(np.stack([px[i:i + T + 1] for i in st]).astype(np.int64)).cuda()
    res = {"ckpt": a.ckpt}
    for mode in ("as_is", "quantum", "full"):
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
        m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS[ck["preset"]])), ck["kind"])
        m.load_state_dict(ck["state_dict"])
        m.cuda().eval()
        if mode != "as_is":
            attach(m, mode)
        tot = {"all": [0.0, 0], "fixed": [0.0, 0], "rest": [0.0, 0]}
        with torch.no_grad():
            for i in range(0, len(starts), a.batch):
                x = win(starts[i:i + a.batch])
                m._cf_flags = target_flags(x) if mode != "as_is" else None
                flags = target_flags(x)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = m.hidden(x[:, :-1])
                    for c in range(3):
                        lg = m.decoder.channel_logits(h, c, x[:, 1:]).float()
                        nll = -torch.log_softmax(lg, -1).gather(-1, x[:, 1:, c:c + 1]).squeeze(-1)
                        f = flags[..., c]
                        for key, sel in (("all", torch.ones_like(f)), ("fixed", f), ("rest", ~f)):
                            tot[key][0] += nll[sel].sum().item()
                            tot[key][1] += int(sel.sum())
        res[mode] = {k: round(v[0] / max(v[1], 1) / math.log(2), 5) for k, v in tot.items()}
        res[mode]["fixed_share"] = round(tot["fixed"][1] / max(tot["all"][1], 1), 4)
        print(mode, res[mode], flush=True)
    out = Path(a.out)
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    out.write_text(json.dumps(old + [res], ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval-windows", type=int, default=128)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "qutf8.json"))
    ap.add_argument("--freed", action="store_true", help="idea 113: train six / free / reg on continuation bytes")
    ap.add_argument("--train-bytes", type=int, default=20000)
    ap.add_argument("--eval-bytes", type=int, default=4000)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out-freed", default=str(Path(__file__).parent / "results" / "qutf8_freed.json"))
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    if a.stats:
        stats()
    if a.eval:
        evaluate(a)
    if a.freed:
        train_freed(a)
