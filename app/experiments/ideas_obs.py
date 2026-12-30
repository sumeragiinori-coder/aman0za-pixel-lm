"""Classical versions of the candidate ideas 78, 79, 81, 82, 83, 84 (prepared 2026-12-23,
NOT in the queue: the queue is only extended after the formal report).

Same rules as blend_ffn.py / ideas_more.py: every part is causal (no pixel sees a later
pixel), token-by-token decoding gives the same numbers as the full pass, and every part
starts as the plain model (its output gates start at 0).

  shave        案78  shave thin slices off the state along K learned directions, one after
                     another (each slice really leaves the state), and read the slices
  wall         案79  "awareness" of the reader: a small reader predicts the next pixel; its
                     surprise and uncertainty are accumulated (kept with a learned share
                     lambda per pixel, starts 0.5 = forgetting) and added to the state.
                     No built-in irreversibility: whether it stays is what we measure
                     (wall_probe below, with a random stimulus as the control)
  afterimage   案81  a slow exposure over the layers: A <- (1-eps) A + eps P(h) after every
                     layer (eps learned, starts slow); the mean picture and its spread
                     (how much it moved) are added after the last layer
     _fast           control: the same read-out from the last layer only (a fast exposure)
     _shuf           control: the layers are exposed in reversed order
  entburst     案82  a learned gate picks pixels to "burst": their state is scrambled by a
                     fixed random rotation (unreadable on its own, not lost), and the burst
                     is passed to the next 4 pixels
     _keep           control: the burst stays in the pixel (nothing is passed on)
     _noise          control: a disorder of the same size that has nothing to do with the
                     content (a fixed direction scaled by the state's length)
  worlds       案83  two worlds made from the same state, observed by two projections that
                     start almost equal, run through the same small network; channels are
                     exchanged (both ways) and one world flows into the other (one way);
                     the answer is read from the DIFFERENCE of the worlds
     _mean           control: read the mean of the worlds (a plain ensemble)
  unitop       案84  every finished group of 8 pixels becomes a 16x16 rotation (its
                     "computation"); the last 3 finished units are chained in an order the
                     current pixel chooses (6 orders, soft), and applied to its state
     _fixed          control: always the order in which they were written
     _mean           control: the 3 rotations are averaged, not chained
  mps          案2   (as written in the ledger) the pixels are joined by a chain of matrices, a
                     matrix product state read from the left: every pixel's content picks its
                     core A(x_t) = sum_k phi_k(x_t) A_k (chi = 16), and the bond vector
                     v_t = normalise(A(x_t) v_(t-1)) carries everything before it. The existing
                     `tt` only stores the FFN weights as a tensor train; this is the chain itself
     _diag           control: diagonal cores (the bond channels never mix: no "entanglement")
  unitlib      案84  stage 1, a box of 8 small computers: every finished unit of 8 pixels
                     picks (softly) a first and a second computer from its content; the next
                     pixels run their state through that chain
"""
from __future__ import annotations

import itertools
import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.ideas_more import _PrevMixin, _Wrap

OBS_WRAPS = ("shave", "wall", "afterimage", "afterimage_fast", "afterimage_shuf",
             "entburst", "entburst_keep", "worlds", "worlds_mean",
             "unitop", "unitop_fixed", "unitop_mean", "unitlib", "entburst_noise", "mps", "mps_diag")


def _r(x, k=4):
    return round(float(x), k)


# =========================================================================== 案78
class ShaveBlock(_Wrap):
    def __init__(self, blk, d, K=8):
        super().__init__(blk)
        g = torch.Generator().manual_seed(78)
        self.u = nn.Parameter(torch.randn(K, d, generator=g) / math.sqrt(d))
        self.eps_logit = nn.Parameter(torch.full((K,), -2.2))       # ~10 % per slice
        self.a = nn.Parameter(torch.zeros(()))                       # how much the shaving removes
        self.W = nn.Linear(K, d, bias=False)
        nn.init.zeros_(self.W.weight)
        self._last = None

    def forward(self, x, cos, sin, cache=None):
        h = x.float()
        u = F.normalize(self.u, dim=-1)
        eps = torch.sigmoid(self.eps_logit)
        slices = []
        for k in range(u.shape[0]):
            c = h @ u[k]                                             # (B, T)
            cut = eps[k] * c
            h = h - cut[..., None] * u[k]
            slices.append(cut)
        s = torch.stack(slices, -1)
        self._last = (x.float().norm(dim=-1).mean().detach(), h.norm(dim=-1).mean().detach(), s.detach())
        x = x + (self.a * (h - x.float()) + self.W(torch.tanh(s))).to(x.dtype)
        return self.blk(x, cos, sin, cache)

    def obs_report(self):
        u = F.normalize(self.u.detach(), dim=-1)
        cs = (u @ u.T).abs()
        off = (cs.sum() - cs.diagonal().sum()) / (cs.numel() - cs.shape[0])
        rep = {"part": "shave", "eps": [_r(v, 3) for v in torch.sigmoid(self.eps_logit).tolist()],
               "remove_strength": _r(self.a), "slice_weight": [_r(v) for v in self.W.weight.norm(dim=0).tolist()],
               "mean_abs_cos_between_axes": _r(off)}
        if self._last is not None:
            rep["state_left_ratio"] = _r(self._last[1] / self._last[0].clamp(min=1e-9))
        return rep


# =========================================================================== 案79
class WallReader(nn.Module):
    """the reader outside the text: predicts pixel t from pixels t-4 .. t-1 (its own small
    model, trained with an extra loss, weight 0.1) and reacts to what actually came."""

    K = 4

    def __init__(self, d, m=64):
        super().__init__()
        self.P = nn.Linear(d, m, bias=False)
        self.conv = nn.Conv1d(m, m, self.K, groups=m, bias=False)
        self.out = nn.Linear(m, 3 * 256)
        self.lam_logit = nn.Parameter(torch.zeros(()))               # share kept per pixel, starts 0.5
        self.W = nn.Linear(2, d, bias=False)                         # awareness -> state, starts 0
        nn.init.zeros_(self.W.weight)
        self.register_buffer("last", torch.zeros(()), persistent=False)
        self.show = None             # probe: a (T,) multiplier of what the reader shows (None = all)
        self.inject = None           # probe: replace the reaction at some positions (T, 2) or None
        self.aux = None


def add_wall(model):
    d = model.cfg.d_model
    rd = WallReader(d)
    model.wall = rd
    off = torch.arange(3) * 256
    base_hidden = model.hidden
    base_forward = model.forward
    blk0 = model.blocks[0]

    class WallEntry(_Wrap):
        def forward(self, x, cos, sin, cache=None):
            add = getattr(rd, "_add", None)
            if add is not None:
                x = x + add.to(x.dtype)
            return self.blk(x, cos, sin, cache)

    model.blocks[0] = WallEntry(blk0)

    def hidden(self, pixels, caches=None, start=0):
        B, T, _ = pixels.shape
        e = self.embed(pixels.long() + off.to(pixels.device)).sum(2).float()       # (B, T, d)
        z = rd.P(e)
        st = caches[0] if caches is not None else None
        prev = st.get("wall_z") if st is not None else None
        if prev is None:
            prev = torch.zeros(B, rd.K, z.shape[-1], device=z.device)
        full = torch.cat([prev, z], 1)                                              # z of t-K .. t
        if st is not None:
            st["wall_z"] = full[:, -rd.K:].detach()
        ctx = rd.conv(full[:, :-1].transpose(1, 2)).transpose(1, 2)[:, -T:]         # pixels t-K .. t-1
        logit = rd.out(F.silu(ctx)).view(B, T, 3, 256)
        lp = F.log_softmax(logit.float(), -1)
        tgt = pixels.long()
        surprise = -lp.gather(-1, tgt[..., None]).squeeze(-1).mean(-1) / math.log(256)
        unsure = -(lp.exp() * lp).sum(-1).mean(-1) / math.log(256)
        f = torch.stack([surprise, unsure], -1)                                     # (B, T, 2)
        if self.training:
            rd.aux = -lp.gather(-1, tgt[..., None]).mean()
        if rd.show is not None:
            f = f * rd.show[start:start + T, None].to(f)
        if rd.inject is not None:
            f = torch.where(torch.isnan(rd.inject[start:start + T]), f, rd.inject[start:start + T].to(f))
        lam = torch.sigmoid(rd.lam_logit)
        a = (st.get("wall_a") if st is not None else None)
        a = torch.zeros(B, 2, device=f.device) if a is None else a
        outs = []
        for t in range(T):                                  # a_t = lam a_(t-1) + (1 - lam) f_t
            a = lam * a + (1 - lam) * f[:, t]
            outs.append(a)
        if st is not None:
            st["wall_a"] = a.detach()
        rd._add = rd.W(torch.stack(outs, 1))
        rd._a = torch.stack(outs, 1).detach()
        return base_hidden(pixels, caches, start)

    def forward(self, pixels, loss_mask=None):
        loss = base_forward(pixels, loss_mask)
        if self.training and rd.aux is not None:
            rd.last.fill_(rd.aux.detach())
            loss = loss + 0.1 * rd.aux
        return loss

    model.hidden = types.MethodType(hidden, model)
    model.forward = types.MethodType(forward, model)

    def obs_report():
        return {"part": "wall", "keep_share_lambda": _r(torch.sigmoid(rd.lam_logit)),
                "awareness_weight": _r(rd.W.weight.norm()), "reader_loss": _r(rd.last)}
    rd.obs_report = obs_report
    return model


@torch.no_grad()
def wall_probe(model, px, t0, seed=0):
    """Does one glimpse of the reader leave a lasting change? Runs the same text three
    times: the reader is never seen / seen only at t0 / a random reaction of the same size
    only at t0 (the control). Returns, for every position after t0, the mean |difference|
    of the hidden state from the never-seen run. A change is "caused by the awareness"
    only where it is larger and longer than the random one."""
    rd = model.wall
    T = px.shape[1]
    was = model.training
    model.eval()
    rd.show = torch.zeros(T)
    h0 = model.hidden(px)
    rd.show[t0] = 1
    h1 = model.hidden(px)
    real = rd._a  # noqa: F841  (kept for inspection)
    rd.show = torch.zeros(T)
    rd.show[t0] = 1
    g = torch.Generator().manual_seed(seed)
    inj = torch.full((T, 2), float("nan"))
    inj[t0] = torch.rand(2, generator=g)
    rd.inject = inj
    h2 = model.hidden(px)
    rd.show, rd.inject = None, None
    model.train(was)
    d1 = (h1 - h0).abs().mean((0, 2))[t0:]
    d2 = (h2 - h0).abs().mean((0, 2))[t0:]
    return {"after_t0_seen": d1.tolist(), "after_t0_random": d2.tolist()}


# =========================================================================== 案81
class AfterimageBlock(_Wrap):
    def __init__(self, blk, d, i, n, holder, mode):
        super().__init__(blk)
        self.i, self.n, self.holder, self.mode = i, n, holder, mode
        if i == 0:
            m = max(8, d // 8)
            holder["P"] = nn.Linear(d, m, bias=False)
            self.P = holder["P"]
            self.eps_logit = nn.Parameter(torch.tensor(-2.0))        # slow exposure (~12 %)
            holder["eps"] = self.eps_logit
        if i == n - 1:
            m = holder["P"].out_features
            self.Wm = nn.Linear(m, d, bias=False)
            self.Ws = nn.Linear(m, d, bias=False)
            nn.init.zeros_(self.Wm.weight)
            nn.init.zeros_(self.Ws.weight)

    def forward(self, x, cos, sin, cache=None):
        out = self.blk(x, cos, sin, cache)
        H = self.holder
        H.setdefault("frames", [])
        if self.i == 0:
            H["frames"] = []
        H["frames"].append(H["P"](out.float()))
        if self.i < self.n - 1:
            return out
        frames = H["frames"]
        if self.mode == "fast":
            frames = frames[-1:]
            eps = torch.ones((), device=out.device)
        else:
            eps = torch.sigmoid(H["eps"])
            if self.mode == "shuf":
                frames = frames[::-1]
        A = torch.zeros_like(frames[0])
        S = torch.zeros_like(frames[0])
        wsum = torch.zeros((), device=out.device)
        for f in frames:                                  # A <- (1-eps) A + eps f
            A = (1 - eps) * A + eps * f
            S = (1 - eps) * S + eps * f * f
            wsum = (1 - eps) * wsum + eps
        A, S = A / wsum, S / wsum
        spread = (S - A * A).clamp(min=0)
        self._last = spread.mean().detach()
        return out + (self.Wm(A) + self.Ws(spread)).to(out.dtype)

    def obs_report(self):
        if self.i != self.n - 1:
            return None
        return {"part": "afterimage", "mode": self.mode,
                "exposure_eps": _r(torch.sigmoid(self.holder["eps"])) if self.mode != "fast" else 1.0,
                "mean_weight": _r(self.Wm.weight.norm()), "spread_weight": _r(self.Ws.weight.norm()),
                "mean_spread": _r(getattr(self, "_last", 0.0), 6)}


# =========================================================================== 案82
class EntBurstBlock(_Wrap, _PrevMixin):
    K = 4

    def __init__(self, blk, d, keep=False, noise=False):
        super().__init__(blk)
        self.keep, self.noise = keep, noise
        g = torch.Generator().manual_seed(82)
        q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        self.register_buffer("R", q, persistent=False)               # fixed scrambling rotation
        self.register_buffer("v", q[0].clone(), persistent=False)    # _noise: content-free direction
        self.pick = nn.Linear(d, 1)
        nn.init.zeros_(self.pick.weight)
        nn.init.constant_(self.pick.bias, -3.0)                      # few pixels burst at first
        self.s = nn.Parameter(torch.zeros(()))                       # how much the pixel itself is scrambled
        m = max(8, d // 8)
        self.P = nn.Linear(d, m, bias=False)
        self.c = nn.Parameter(torch.full((self.K, m), 1.0 / self.K))
        self.W = nn.Linear(m, d, bias=False)
        nn.init.zeros_(self.W.weight)

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        b = torch.sigmoid(self.pick(xf))                             # (B, T, 1)
        scr = xf.norm(dim=-1, keepdim=True) * self.v if self.noise else xf @ self.R
        self._b = b.mean().detach()
        y = xf + self.s * b * (scr - xf)
        if not self.keep:
            msg = b * self.P(scr)                                    # (B, T, m)
            full = self.with_history(msg, cache, "burst_prev", self.K)
            T = msg.shape[1]
            past = torch.stack([full[:, self.K - k:self.K - k + T] for k in range(1, self.K + 1)], 2)
            y = y + self.W((past * self.c).sum(2))                    # from pixels t-1 .. t-K only
        return self.blk(y.to(x.dtype), cos, sin, cache)

    def obs_report(self):
        return {"part": "entburst", "keep": self.keep, "noise": self.noise, "burst_share": _r(getattr(self, "_b", 0.0)),
                "self_scramble": _r(self.s), "pass_on_weight": _r(self.W.weight.norm())}


# =========================================================================== 案83
class WorldsBlock(_Wrap):
    def __init__(self, blk, d, read="diff", steps=2):
        super().__init__(blk)
        m = max(8, d // 8)
        self.read, self.steps = read, steps
        self.Pa = nn.Linear(d, m, bias=False)
        self.Pb = nn.Linear(d, m, bias=False)
        with torch.no_grad():                                        # two observations, almost the same
            g = torch.Generator().manual_seed(83)
            self.Pb.weight.copy_(self.Pa.weight + 0.01 * torch.randn(self.Pa.weight.shape, generator=g))
        self.f = nn.Linear(m, m)
        self.swap_logit = nn.Parameter(torch.tensor(-4.0))           # exchange (both ways)
        self.flow = nn.Parameter(torch.zeros(()))                    # inflow A -> B (one way)
        self.W1 = nn.Linear(m, d, bias=False)
        self.W2 = nn.Linear(m, d, bias=False)
        nn.init.zeros_(self.W1.weight)
        nn.init.zeros_(self.W2.weight)

    def forward(self, x, cos, sin, cache=None):
        xf = x.float()
        A, B = self.Pa(xf), self.Pb(xf)
        h = A.shape[-1] // 2
        sw = torch.sigmoid(self.swap_logit)
        self._gap0 = (A - B).abs().mean().detach()
        for _ in range(self.steps):
            A, B = A + torch.tanh(self.f(A)), B + torch.tanh(self.f(B))
            A2 = torch.cat([(1 - sw) * A[..., :h] + sw * B[..., :h], A[..., h:]], -1)
            B2 = torch.cat([(1 - sw) * B[..., :h] + sw * A[..., :h], B[..., h:]], -1)
            A, B = A2, B2 + self.flow * A2
        self._gap = (A - B).abs().mean().detach()
        if self.read == "mean":
            add = self.W1((A + B) / 2)
        else:
            add = self.W1(A - B) + self.W2((A - B).abs())
        return self.blk(x + add.to(x.dtype), cos, sin, cache)

    def obs_report(self):
        return {"part": "worlds", "read": self.read, "exchange": _r(torch.sigmoid(self.swap_logit)),
                "inflow_A_to_B": _r(self.flow), "gap_start": _r(getattr(self, "_gap0", 0.0), 5),
                "gap_end": _r(getattr(self, "_gap", 0.0), 5), "read_weight": _r(self.W1.weight.norm())}


# =========================================================================== 案84
class UnitOpBlock(_Wrap):
    U, K, k = 8, 3, 16

    def __init__(self, blk, d, mode="choose"):
        super().__init__(blk)
        self.mode = mode
        k = self.k
        self.Pg = nn.Linear(d, k * k, bias=False)                    # a pixel's share of its unit's rotation
        nn.init.normal_(self.Pg.weight, std=0.01)
        self.Ps = nn.Linear(d, k, bias=False)
        self.order = nn.Linear(d, 6)                                 # which of the 6 orders (starts uniform)
        nn.init.zeros_(self.order.weight)
        nn.init.zeros_(self.order.bias)
        self.W = nn.Linear(k, d, bias=False)
        nn.init.zeros_(self.W.weight)
        self.register_buffer("perms", torch.tensor(list(itertools.permutations(range(3)))), persistent=False)

    def _rot(self, G):
        """Cayley map: skew S -> (I - S)^-1 (I + S), an exact rotation (length kept)."""
        S = (G - G.transpose(-1, -2)) / 2
        I = torch.eye(self.k, device=G.device).expand_as(S)
        return torch.linalg.solve(I - S, I + S)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        xf = x.float()
        g = self.Pg(xf).view(B, T, self.k, self.k)
        st = cache if cache is not None else {}
        p0 = st.get("unit_pos", 0)
        acc = st.get("unit_acc", torch.zeros(B, self.k, self.k, device=x.device))
        done = st.get("unit_done", [])                               # finished rotations, oldest first
        I = torch.eye(self.k, device=x.device).expand(B, self.k, self.k)
        lastK = []
        for t in range(T):                                           # group sums; a unit ends every U pixels
            acc = acc + g[:, t]
            if (p0 + t + 1) % self.U == 0:
                done = (done + [self._rot(acc / self.U)])[-self.K:]
                acc = torch.zeros_like(acc)
            have = ([I] * self.K + done)[-self.K:]                   # missing units = no computation
            lastK.append(torch.stack(have[::-1], 1))                 # newest first
        if cache is not None:
            st["unit_pos"], st["unit_acc"] = p0 + T, acc.detach()
            st["unit_done"] = [m.detach() for m in done]
        M = torch.stack(lastK, 1)                                    # (B, T, 3, k, k): newest first
        s = self.Ps(xf)
        if self.mode == "mean":
            y = (M.mean(2) @ s[..., None]).squeeze(-1)
        else:
            if self.mode == "fixed":
                w = torch.zeros(B, T, 6, device=x.device)
                w[..., 0] = 1
            else:
                w = torch.softmax(self.order(xf), -1)                # (B, T, 6)
            self._w = w.detach()
            ys = []
            for p in self.perms.tolist():                            # chain the three in this order
                v = s[..., None]
                for j in p:
                    v = M[:, :, j] @ v
                ys.append(v.squeeze(-1))
            y = (torch.stack(ys, 2) * w[..., None]).sum(2)
        return self.blk(x + self.W(y - s).to(x.dtype), cos, sin, cache)

    def obs_report(self):
        rep = {"part": "unitop", "mode": self.mode, "read_weight": _r(self.W.weight.norm())}
        w = getattr(self, "_w", None)
        if w is not None and self.mode == "choose":
            top = w.argmax(-1).flatten()
            rep["orders_used"] = int(top.unique().numel())
            rep["order_share"] = [_r(v, 3) for v in w.mean((0, 1)).tolist()]
        return rep


# =========================================================================== 案84 stage 1
class UnitLibBlock(_Wrap):
    U, E = 8, 8

    def __init__(self, blk, d):
        super().__init__(blk)
        m = max(8, d // 8)
        self.Ps = nn.Linear(d, m, bias=False)
        self.Pu = nn.Linear(d, m, bias=False)
        self.box = nn.ModuleList([nn.Linear(m, m) for _ in range(self.E)])   # the computers
        self.sel1 = nn.Linear(m, self.E)
        self.sel2 = nn.Linear(m, self.E)
        self.W = nn.Linear(m, d, bias=False)
        nn.init.zeros_(self.W.weight)

    def _run(self, s, a):
        """s (B, T, m), a (B, T, E): sum_e a_e tanh-computer_e(s) (+ s, a residual step)."""
        outs = torch.stack([torch.tanh(f(s)) for f in self.box], -2)          # (B, T, E, m)
        return s + (a[..., None] * outs).sum(-2)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        xf = x.float()
        u = self.Pu(xf)
        st = cache if cache is not None else {}
        p0 = st.get("lib_pos", 0)
        acc = st.get("lib_acc", torch.zeros(B, u.shape[-1], device=x.device))
        cur = st.get("lib_sel", None)                                # (a1, a2) of the last finished unit
        A1, A2, have = [], [], []
        zero = torch.zeros(B, self.E, device=x.device)
        for t in range(T):
            acc = acc + u[:, t]
            if (p0 + t + 1) % self.U == 0:
                mu = acc / self.U
                cur = (torch.softmax(self.sel1(mu), -1), torch.softmax(self.sel2(mu), -1))
                acc = torch.zeros_like(acc)
            A1.append(cur[0] if cur is not None else zero)
            A2.append(cur[1] if cur is not None else zero)
            have.append(1.0 if cur is not None else 0.0)
        if cache is not None:
            st["lib_pos"], st["lib_acc"] = p0 + T, acc.detach()
            st["lib_sel"] = None if cur is None else (cur[0].detach(), cur[1].detach())
        a1, a2 = torch.stack(A1, 1), torch.stack(A2, 1)
        self._a = a1.detach()
        s = self.Ps(xf)
        y = self._run(self._run(s, a1), a2)                          # first computer, then the second
        y = y * torch.tensor(have, device=x.device)[None, :, None] + s * (1 - torch.tensor(have, device=x.device))[None, :, None]
        return self.blk(x + self.W(y - s).to(x.dtype), cos, sin, cache)

    def obs_report(self):
        rep = {"part": "unitlib", "read_weight": _r(self.W.weight.norm())}
        a = getattr(self, "_a", None)
        if a is not None:
            used = a.flatten(0, 1)
            used = used[used.sum(-1) > 0]
            if used.numel():
                rep["first_computer_share"] = [_r(v, 3) for v in used.mean(0).tolist()]
                rep["computers_chosen"] = int(used.argmax(-1).unique().numel())
        return rep


# =========================================================================== 案2 (MPS chain)
class MPSBlock(_Wrap):
    def __init__(self, blk, d, chi=16, p=4, diag=False):
        super().__init__(blk)
        self.chi, self.p, self.diag = chi, p, diag
        self.phi = nn.Linear(d, p)
        g = torch.Generator().manual_seed(2)
        if diag:
            self.A = nn.Parameter(1.0 / p + 0.02 * torch.randn(p, chi, generator=g))
        else:
            self.A = nn.Parameter(torch.eye(chi).expand(p, chi, chi) / p + 0.02 * torch.randn(p, chi, chi, generator=g))
        self.W = nn.Linear(chi, d, bias=False)
        nn.init.zeros_(self.W.weight)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        f = torch.softmax(self.phi(x.float()), -1)                   # (B, T, p): feature map
        st = cache if cache is not None else {}
        v = st.get("mps_v")
        if v is None:
            v = torch.zeros(B, self.chi, device=x.device)
            v[:, 0] = 1
        out = []
        for t in range(T):
            if self.diag:
                v = (f[:, t] @ self.A) * v
            else:
                M = torch.einsum("bp,pij->bij", f[:, t], self.A)
                v = (M @ v[..., None]).squeeze(-1)
            v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            out.append(v)
        if cache is not None:
            st["mps_v"] = v.detach()
        V = torch.stack(out, 1)                                      # (B, T, chi)
        self._V = V[:1].detach()
        return self.blk(x + self.W(V).to(x.dtype), cos, sin, cache)

    def obs_report(self):
        rep = {"part": "mps", "diag": self.diag, "chi": self.chi, "read_weight": _r(self.W.weight.norm())}
        V = getattr(self, "_V", None)
        if V is not None:
            sv = torch.linalg.svdvals(V[0])
            q = sv ** 2 / (sv ** 2).sum()
            rep["bond_used_effective_rank"] = _r(torch.exp(-(q * torch.log(q.clamp(min=1e-12))).sum()), 3)
        return rep


# =========================================================================== hook
def apply_obs(model, o, d, n):
    if "shave" in o:
        for i in range(n):
            model.blocks[i] = ShaveBlock(model.blocks[i], d)
    ai = [m for m in ("afterimage", "afterimage_fast", "afterimage_shuf") if m in o]
    if len(ai) > 1:
        raise ValueError("pick one of afterimage / afterimage_fast / afterimage_shuf")
    if ai:
        holder = {}
        mode = {"afterimage": "slow", "afterimage_fast": "fast", "afterimage_shuf": "shuf"}[ai[0]]
        for i in range(n):
            model.blocks[i] = AfterimageBlock(model.blocks[i], d, i, n, holder, mode)
    eb = [m for m in ("entburst", "entburst_keep", "entburst_noise") if m in o]
    if len(eb) > 1:
        raise ValueError("pick one of entburst / entburst_keep / entburst_noise")
    if eb:
        for i in range(n):
            model.blocks[i] = EntBurstBlock(model.blocks[i], d, keep=eb[0] == "entburst_keep",
                                            noise=eb[0] == "entburst_noise")
    if "unitlib" in o:
        for i in range(n):
            model.blocks[i] = UnitLibBlock(model.blocks[i], d)
    if "worlds" in o or "worlds_mean" in o:
        for i in range(n):
            model.blocks[i] = WorldsBlock(model.blocks[i], d, read="mean" if "worlds_mean" in o else "diff")
    um = [m for m in ("unitop", "unitop_fixed", "unitop_mean") if m in o]
    if len(um) > 1:
        raise ValueError("pick one of unitop / unitop_fixed / unitop_mean")
    if um:
        mode = {"unitop": "choose", "unitop_fixed": "fixed", "unitop_mean": "mean"}[um[0]]
        for i in range(n):
            model.blocks[i] = UnitOpBlock(model.blocks[i], d, mode)
    if "mps" in o or "mps_diag" in o:
        if "mps" in o and "mps_diag" in o:
            raise ValueError("pick one of mps / mps_diag")
        for i in range(n):
            model.blocks[i] = MPSBlock(model.blocks[i], d, diag="mps_diag" in o)
    if "wall" in o:
        add_wall(model)          # last: it wraps the first block and the model's hidden()
    return model
