"""Idea 104 (2026-12-23 night): an RY layer that starts as the identity, added in front of the
measurement of a TRAINED model's qubit heads, and trained alone (the model stays frozen).

Why: every layer of QubitByteHead ends with diagonal phases and the byte is read in the
computational basis, so the last layer's controlled phases (and its RZ) never change the
probabilities (their gradient is ~1e-8, idea 103). One RY per byte qubit after the last layer
(angles from the head's input z, weights 0 at the start) turns that phase information into
measurable probabilities. At the start the model's output is EXACTLY the same; the small
fine-tune shows whether the unused phases were worth anything.

The heads are wrapped from outside (blend_ffn.py is not changed): a forward pre-hook keeps z,
and the head's byte_probs is replaced on that one instance by "rotate, then byte_probs".
Heads with qlink are refused (G starts from R's measured state; the rotation would change
what is handed over).
  python experiments/qreadout.py --check
  python experiments/qreadout.py --ckpt ../models/_exp/swiglu_qbyte_qhalf.pt [--phase-too]
GPU only 07-09 / 17-22."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.blend_ffn import QubitByteHead, swap_ffn  # noqa: E402
from pixellm.model import PRESETS, PixelLM, PixelLMConfig  # noqa: E402


VARIANTS = ("ry", "prev", "split", "chain", "povm", "quart", "utf8")


# idea 111: UTF-8 byte classes by their marker bits (RFC 3629): 0xxxxxxx ASCII, 10xxxxxx
# continuation, 110xxxxx / 1110xxxx / 11110xxx lead bytes of 2 / 3 / 4, 11111xxx never valid.
UTF8_CLASSES = ("ascii", "cont", "lead2", "lead3", "lead4", "invalid")


def utf8_class_of_prefix(q):
    """for qubit q (bit q of the byte, 0 = top): the class decided by the bits 0..q-1, one entry
    per value of those bits, or -1 while the marker is not finished (then bit q is itself part
    of the marker and is left alone)."""
    out = []
    for p in range(2 ** q):
        bits = [(p >> (q - 1 - i)) & 1 for i in range(q)]
        ones = 0
        while ones < q and bits[ones] == 1:
            ones += 1
        if ones < q:                                   # the marker ends with the zero at 'ones'
            out.append({0: 0, 1: 1, 2: 2, 3: 3, 4: 4}.get(ones, 5))
        else:                                          # all ones so far
            out.append(5 if ones >= 5 else -1)
    return torch.tensor(out)


def utf8_class_of_byte():
    v = torch.arange(256)
    cls = torch.full((256,), 5)
    cls[v < 0x80] = 0
    cls[(v >= 0x80) & (v < 0xC0)] = 1
    cls[(v >= 0xC0) & (v < 0xE0)] = 2
    cls[(v >= 0xE0) & (v < 0xF0)] = 3
    cls[(v >= 0xF0) & (v < 0xF8)] = 4
    return cls


def _ry(psi, q, ang, nq):
    """RY on qubit q of psi (N, Bn, 2^nq); ang broadcasts to (N, Bn, 2^q, 2^(nq-1-q))
    (an angle per pixel, or per value of the qubits before q)."""
    N, Bn = psi.shape[0], psi.shape[1]
    v = psi.reshape(N, Bn, 2 ** q, 2, 2 ** (nq - 1 - q))
    c, s = torch.cos(ang / 2).to(psi.dtype), torch.sin(ang / 2).to(psi.dtype)
    v0, v1 = v[:, :, :, 0], v[:, :, :, 1]
    return torch.stack([c * v0 - s * v1, s * v0 + c * v1], 3).reshape(N, Bn, -1)


def attach_readout(head: QubitByteHead, d: int, variants=("ry",), c=0):
    """readout steps in front of the measurement, all starting as the identity (idea 104-110):
      ry     RY on each byte qubit, angles from z (idea 104)
      prev   + angles from the bytes of the EARLIER colours of this pixel (idea 105; G from R,
             B from R and G; R has none). They are known values, so nothing leaks.
      split  the low 4 bits rotated by angles that depend on the value of the high 4 bits:
             "measure the high half, then turn the basis of the low half" (idea 106)
      chain  bit k rotated by an angle that depends on the value of bits 0..k-1: the byte read
             one bit after another, each basis chosen by what was read before (idea 110)
      quart  a general 4x4 unitary exp(iH) on each pair of byte qubits (a ququart), H from z
             (idea 109)
      utf8   the marker bits of a UTF-8 byte (0, 10, 110, 1110, 11110) are read as they are;
             once they fix the class, only that class's payload bits are turned, by angles per
             (class, bit) from a table and from z (idea 111). The probability of each class is
             never changed, only how the payload is read inside the class
      povm   an ancilla qubit: RY(t) on it, then RY(f_q) on byte qubit q controlled by it, and
             the ancilla traced out: a mixture of two measurement bases (idea 107). t starts at
             0.6, f at 0, so it starts as the identity and still has a gradient
    The bytes measured in a rotated basis still sum to 1: every step is unitary."""
    if head.n_link and not head.observer:          # observer modes (qmeta ...) also set n_link = 1
        raise ValueError("qlink heads are not supported (the link hands over R's measured state)")
    bad = set(variants) - set(VARIANTS)
    if bad:
        raise ValueError(f"unknown readout {sorted(bad)}")
    dev = head.enc.weight.device
    ro = nn.ModuleDict()
    zero = lambda m: (nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)) and m
    if "ry" in variants or "prev" in variants:
        ro["ry"] = nn.Linear(d, 8)
        zero(ro["ry"])
    if "prev" in variants and c > 0:
        ro["prev"] = nn.ModuleList([nn.Embedding(256, 8) for _ in range(c)])
        for e in ro["prev"]:
            nn.init.zeros_(e.weight)
    if "split" in variants:
        ro["split"] = nn.Embedding(16, 4)                    # angle of low bit j for each high value
        nn.init.zeros_(ro["split"].weight)
    if "chain" in variants:
        ro["chain"] = nn.ParameterList([nn.Parameter(torch.zeros(2 ** k)) for k in range(1, 8)])
    if "quart" in variants:
        ro["quart"] = nn.Linear(d, 4 * 16)
        zero(ro["quart"])
    if "utf8" in variants:
        ro["utf8"] = nn.Linear(d, 6 * 8)
        zero(ro["utf8"])
        ro["utf8_t"] = nn.Embedding(6, 8)
        nn.init.zeros_(ro["utf8_t"].weight)
    if "povm" in variants:
        ro["povm_t"] = nn.Linear(d, 1)
        nn.init.zeros_(ro["povm_t"].weight)
        nn.init.constant_(ro["povm_t"].bias, 0.6)
        ro["povm_f"] = nn.Linear(d, 8)
        zero(ro["povm_f"])
    head.ro = ro.to(dev)
    head._ro_z, head._ro_prev, head._ro_c, head._ro_variants = None, None, c, tuple(variants)

    def keep_z(mod, args):
        mod._ro_z = args[0].reshape(-1, args[0].shape[-1]).float()

    head._ro_hook = head.register_forward_pre_hook(keep_z)
    plain = head.byte_probs

    def byte_probs(self, psi, w):
        z = self._ro_z
        if z is None or z.shape[0] != psi.shape[0]:
            return plain(psi, w)
        N, Bn, nq = psi.shape[0], psi.shape[1], self.nq
        R = 2 ** (nq - 8)
        ro = self.ro
        if "quart" in ro:                                     # idea 109
            H = ro["quart"](z).view(N, 4, 4, 4)
            U = QubitByteHead._herm_exp(H)                    # H = 0 -> U = I
            for k in range(4):
                v = psi.reshape(N, Bn, 4 ** k, 4, 4 ** (3 - k) * R)
                psi = torch.einsum("nij,nbajr->nbair", U[:, k].to(psi.dtype), v).reshape(N, Bn, -1)
        if "ry" in ro:                                        # ideas 104 / 105
            a = ro["ry"](z)
            if "prev" in ro and self._ro_prev is not None and self._ro_prev.shape[0] == N:
                for j, e in enumerate(ro["prev"]):
                    a = a + e(self._ro_prev[:, j])
            for q in range(8):
                psi = _ry(psi, q, a[:, q].view(N, 1, 1, 1), nq)
        if "split" in ro:                                     # idea 106
            for j in range(4):
                q = 4 + j
                hi = torch.arange(2 ** q, device=psi.device) >> j          # the high 4 bits of the prefix
                psi = _ry(psi, q, ro["split"].weight[hi, j].view(1, 1, -1, 1), nq)
        if "utf8" in ro:                                      # idea 111
            if not hasattr(self, "_utf8_cls"):
                self._utf8_cls = [utf8_class_of_prefix(q).to(psi.device) for q in range(8)]
            tab = ro["utf8"](z).view(N, 6, 8) + ro["utf8_t"].weight[None]        # (N, class, bit)
            for q in range(1, 8):
                cls = self._utf8_cls[q]
                ang = tab[:, cls.clamp(min=0), q] * (cls >= 0).to(tab.dtype)     # (N, 2^q)
                psi = _ry(psi, q, ang.view(N, 1, -1, 1), nq)
        if "chain" in ro:                                     # idea 110
            for k in range(1, 8):
                psi = _ry(psi, k, ro["chain"][k - 1].view(1, 1, -1, 1), nq)
        if "povm_t" in ro:                                    # idea 107
            t = ro["povm_t"](z).view(N, 1, 1)
            ext = torch.stack([psi * torch.cos(t / 2), psi * torch.sin(t / 2)], -1)   # RY(t) on the ancilla
            f = ro["povm_f"](z)
            on = ext[..., 1]
            for q in range(8):
                on = _ry(on, q, f[:, q].view(N, 1, 1, 1), nq)
            pr = ext[..., 0].abs() ** 2 + on.abs() ** 2                      # ancilla traced out
            pr = (pr * w[:, :, None]).sum(1)
            return pr.view(N, 256, -1).sum(-1)
        return plain(psi, w)

    head.byte_probs = types.MethodType(byte_probs, head)
    return head.ro


def attach_model(model, variants=("ry",)):
    """readouts on every qubit head; with "prev", the decoder hands each head the bytes of the
    earlier colours (prev[..., :c] only: what is already known when colour c is predicted)."""
    dec = model.decoder
    d = qubit_heads(model)[0].enc.in_features
    for c, h in enumerate(dec.heads):
        if isinstance(h, QubitByteHead):
            attach_readout(h, d, variants, c)
    if "prev" in variants:
        orig = dec.channel_logits

        def channel_logits(h, c, prev=None):
            hd = dec.heads[c]
            if isinstance(hd, QubitByteHead):
                hd._ro_prev = None if (prev is None or c == 0) else prev[..., :c].reshape(-1, c).long()
            return orig(h, c, prev)
        dec.channel_logits = channel_logits


def gray_index():
    """idea 108: p_byte[v] = p_basis[g(v)], g(v) = v xor (v >> 1) (Gray code), so bytes next to
    each other in value are one qubit flip apart in the circuit."""
    v = torch.arange(256)
    return v ^ (v >> 1)


def qubit_heads(model):
    return [h for h in model.decoder.heads if isinstance(h, QubitByteHead)]


def freeze_but_readout(model, phase_too=False):
    """only the readout layers (and, with phase_too, the LAST row of each head's cphase) learn."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for h in qubit_heads(model):
        for p in h.ro.parameters():
            p.requires_grad_(True)
            params.append(p)
        if phase_too:
            ph = last_phase(h)
            ph.requires_grad_(True)
            mask = torch.zeros_like(ph)
            mask[-1] = 1
            ph.register_hook(lambda g, m=mask: g * m)
            params.append(ph)
    return params


def last_phase(h):
    """the phase parameter of the head's layers (q4 heads use q4phase, the others cphase)."""
    return h.q4phase if h.q4 else h.cphase


# ----------------------------------------------------------------------------- check
def check():
    ok = True
    torch.manual_seed(0)
    for kind in ("swiglu+qbyte", "swiglu+qbyte+qhalf", "swiglu+qbyte+q4", "swiglu+qbyte+qmeta"):
        m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), kind).train()
        with torch.no_grad():
            for h in qubit_heads(m):
                h.gate.fill_(1.0)                       # the quantum part counts in the output
                h.enc.weight.normal_(std=0.3)
        x = torch.randint(0, 256, (2, 33, 3))
        before = m(x).item()
        d = m.decoder.heads[0].enc.in_features
        for h in qubit_heads(m):
            attach_readout(h, d)
        after = m(x).item()
        same = abs(before - after)
        params = freeze_but_readout(m, phase_too=True)
        m.zero_grad(set_to_none=True)
        m(x).backward()
        g_ro = max(h.ro["ry"].weight.grad.abs().max().item() for h in qubit_heads(m))
        g_ph0 = max(last_phase(h).grad[-1].abs().max().item() for h in qubit_heads(m))
        others = max(last_phase(h).grad[:-1].abs().max().item() for h in qubit_heads(m))
        frozen = all(p.grad is None for n_, p in m.named_parameters() if ".ro." not in n_ and not n_.endswith(("cphase", "q4phase")))
        # after the readout has turned a little, the last row of the phases matters
        with torch.no_grad():
            for h in qubit_heads(m):
                h.ro["ry"].bias.fill_(0.4)
        m.zero_grad(set_to_none=True)
        m(x).backward()
        g_ph1 = max(last_phase(h).grad[-1].abs().max().item() for h in qubit_heads(m))
        good = same == 0.0 and g_ro > 1e-6 and g_ph0 < 1e-6 and g_ph1 > 1e-5 and others == 0.0 and frozen
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {kind:20s} output unchanged when added: {same:.1e}; grad of the readout "
              f"{g_ro:.1e}; last phases' grad {g_ph0:.1e} at the start -> {g_ph1:.1e} once turned; other phases "
              f"{others:.0e}, rest of the model frozen: {frozen}; trainable {sum(p.numel() for p in params)}")
    try:
        m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), "swiglu+qbyte+qlink")
        attach_readout(m.decoder.heads[0], 256)
        refused = False
    except ValueError:
        refused = True
    ok &= refused
    print(f"{'OK ' if refused else 'BAD'} qlink heads refused: {refused}")
    ok &= check_variants()
    print("ALL OK" if ok else "FAILED")
    return ok


def check_variants():
    """ideas 105-110: each readout starts as the identity, has a gradient, keeps sum p = 1 once
    turned; prev never sees later colours; the Gray relabelling is a one-bit-step permutation."""
    ok = True
    for kind in ("swiglu+qbyte", "swiglu+qbyte+qhalf", "swiglu+qbyte+q4", "swiglu+qbyte+qmeta"):
        for var in (("prev",), ("split",), ("chain",), ("povm",), ("quart",), ("utf8",), VARIANTS):
            torch.manual_seed(1)
            m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), kind).train()
            with torch.no_grad():
                for h in qubit_heads(m):
                    h.gate.fill_(1.0)
                    h.enc.weight.normal_(std=0.3)
            x = torch.randint(0, 256, (2, 17, 3))
            before = m(x).item()
            attach_model(m, var)
            same = abs(m(x).item() - before)
            params = freeze_but_readout(m)
            m.zero_grad(set_to_none=True)
            m(x).backward()
            gmax = max((p.grad.abs().max().item() for p in params if p.grad is not None), default=0.0)
            # turn every readout parameter a little: the distributions must still sum to 1
            with torch.no_grad():
                for p in params:
                    p.add_(0.3 * torch.randn_like(p))
            tot = 0.0
            for c, h in enumerate(m.decoder.heads):
                z = torch.randn(5, h.enc.in_features)
                if "prev" in var and c > 0:
                    h._ro_prev = torch.randint(0, 256, (5, c))
                h._ro_z = z
                psi, w = h.circuit(z)
                tot = max(tot, (h.byte_probs(psi, w).sum(-1) - 1).abs().max().item())
            good = same == 0.0 and gmax > 1e-6 and tot < 1e-5
            ok &= good
            print(f"{'OK ' if good else 'BAD'} {kind:20s} {'+'.join(var):32s} identity at the start {same:.1e}, "
                  f"grad {gmax:.1e}, sum p - 1 after turning {tot:.1e}")
    # prev is causal: G's output depends on R's byte, never on B's
    torch.manual_seed(2)
    m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), "swiglu+qbyte").eval()
    attach_model(m, ("prev",))
    with torch.no_grad():
        for h in qubit_heads(m):
            h.gate.fill_(1.0)
            if "prev" in h.ro:
                for e in h.ro["prev"]:
                    e.weight.normal_(std=0.5)
        hid = torch.randn(4, m.decoder.heads[0].enc.in_features)
        t1 = torch.randint(0, 256, (4, 3))
        t2 = t1.clone(); t2[:, 2] = (t2[:, 2] + 77) % 256          # another B
        t3 = t1.clone(); t3[:, 0] = (t3[:, 0] + 77) % 256          # another R
        g1, g2, g3 = (m.decoder.channel_logits(hid, 1, t) for t in (t1, t2, t3))
    noleak = (g1 - g2).abs().max().item()
    uses_r = (g1 - g3).abs().max().item()
    good = noleak == 0.0 and uses_r > 1e-4
    ok &= good
    print(f"{'OK ' if good else 'BAD'} prev is causal: G's logits change with R ({uses_r:.1e}) and not at all with B ({noleak:.1e})")
    # idea 111: the prefix classes agree with the byte classes of RFC 3629, and turning the
    # payload never changes the probability of a class
    bc = utf8_class_of_byte()
    agree = True
    for q in range(1, 8):
        pc = utf8_class_of_prefix(q)
        for v in range(256):
            c_ = int(pc[v >> (8 - q)])
            if c_ >= 0 and c_ != int(bc[v]):
                agree = False
    torch.manual_seed(5)
    m = swap_ffn(PixelLM(PixelLMConfig(**PRESETS["tiny"])), "swiglu+qbyte").eval()
    attach_model(m, ("utf8",))
    worst_cls, moved = 0.0, 0.0
    with torch.no_grad():
        for h in qubit_heads(m):
            h.enc.weight.normal_(std=0.3)
            z = torch.randn(6, h.enc.in_features)
            h._ro_z = z
            psi, w = h.circuit(z)
            p0 = h.byte_probs(psi, w)
            h.ro["utf8"].weight.normal_(std=0.5)
            h.ro["utf8_t"].weight.normal_(std=1.0)
            p1 = h.byte_probs(psi, w)
            c0 = torch.zeros(6, 6).index_add_(1, bc, p0)
            c1 = torch.zeros(6, 6).index_add_(1, bc, p1)
            worst_cls = max(worst_cls, (c0 - c1).abs().max().item())
            moved = max(moved, (p0 - p1).abs().max().item())
    good = agree and worst_cls < 1e-6 and moved > 1e-3
    ok &= good
    print(f"{'OK ' if good else 'BAD'} UTF-8 readout (idea 111): prefix classes = RFC 3629 classes {agree}; "
          f"class probabilities unchanged {worst_cls:.1e} while the bytes inside move {moved:.1e}")
    g = gray_index()
    perm = torch.equal(torch.sort(g).values, torch.arange(256))
    steps = all(bin(int(g[v]) ^ int(g[v + 1])).count("1") == 1 for v in range(255))
    good = perm and steps
    ok &= good
    print(f"{'OK ' if good else 'BAD'} Gray relabelling (idea 108): a permutation of the 256 bytes {perm}; "
          f"neighbouring values one qubit apart {steps}")
    return ok


# ----------------------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--phase-too", action="store_true", help="also learn the last row of the phases")
    ap.add_argument("--variants", default="ry", help=f"comma list of {','.join(VARIANTS)} (ideas 104-110)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "qreadout.json"))
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    h_ = dt.datetime.now().hour
    if not (7 <= h_ < 9 or 17 <= h_ < 22):
        print("GPU work is allowed only 07-09 and 17-22 (the night is for the queue). Not started.")
        sys.exit(2)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = swap_ffn(PixelLM(PixelLMConfig(**PRESETS[ck["preset"]])), ck["kind"])
    model.load_state_dict(ck["state_dict"])
    model.cuda()
    px = np.fromfile(Path(__file__).resolve().parents[2] / "datasets" / "main" / "pretrain.bin", dtype=np.uint8).reshape(-1, 3)
    n_train, T = int(len(px) * 0.99), a.ctx
    ev_starts = np.random.default_rng(123).integers(n_train, len(px) - T - 1, a.eval_windows)
    rng = np.random.default_rng(104)
    win = lambda starts: torch.from_numpy(np.stack([px[i:i + T + 1] for i in starts]).astype(np.int64)).cuda()

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = 0.0
        for i in range(0, len(ev_starts), a.batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot += model(win(ev_starts[i:i + a.batch])).item() * len(ev_starts[i:i + a.batch])
        model.train()
        return tot / len(ev_starts) / math.log(2)

    base = evaluate()
    attach_model(model, tuple(a.variants.split(",")))
    same = evaluate()
    params = freeze_but_readout(model, a.phase_too)
    opt = torch.optim.Adam(params, lr=a.lr)
    t0, curve = time.time(), []
    for step in range(a.steps):
        x = win(rng.integers(0, n_train - T - 1, a.batch))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == a.steps - 1:
            ev = evaluate()
            curve.append({"step": step, "eval_bits_per_byte": round(ev, 5), "seconds": round(time.time() - t0)})
            print(curve[-1], flush=True)
    res = {"ckpt": a.ckpt, "kind": ck["kind"], "variants": a.variants, "phase_too": a.phase_too, "steps": a.steps,
           "eval_bits_per_byte_before": round(base, 5), "eval_with_readout_at_start": round(same, 5),
           "eval_after": curve[-1]["eval_bits_per_byte"], "trainable": sum(p.numel() for p in params), "curve": curve,
           "note": "bits/byte = the model's loss on the same eval windows (seed 123), bf16; only the readout learned"}
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}, ensure_ascii=False))
    out = Path(a.out)
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    out.write_text(json.dumps(old + [res], ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
