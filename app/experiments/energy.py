"""Energy and compute of one training run (goal A of APS, 2026-12-31).

PowerMeter reads the GPU board power from `nvidia-smi --query-gpu=timestamp,power.draw
--format=csv,noheader,nounits -lms 100` in a background thread and integrates it with the
trapezoid rule over the nvidia-smi timestamps. Before training, idle() records the idle power
for a while; the result has both the total energy and the net energy (total - idle power x time).
Evaluations inside the run (eval_begin / eval_end) are counted apart, so the training-only net
energy (energy_train_net_j) does not grow with the number of evaluations.
No package is added (the user chose nvidia-smi over pynvml).

flops() counts the training FLOPs of a PixelLM: 6 x (matmul parameters) per pixel position for
the dense layers, 6 x n_layer x T x d_model per position for the attention scores, and the
Newton-Schulz iterations of Muon (5 per matrix per step) separately. These are estimates.
"""
from __future__ import annotations

import subprocess
import threading
import time
from datetime import datetime

CMD = ["nvidia-smi", "--query-gpu=timestamp,power.draw", "--format=csv,noheader,nounits", "-lms", "100"]


def parse(line):
    """'2026/12/31 05:33:24.498, 38.81' -> (seconds since the epoch, watts), or None."""
    try:
        ts, w = [x.strip() for x in line.split(",")[:2]]
        return datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").timestamp(), float(w)
    except (ValueError, IndexError):
        return None


def integrate(samples, t0=None, t1=None):
    """trapezoid rule over (t, W) samples, cut exactly to [t0, t1] when given: an interval that
    crosses t0 or t1 is kept in part, with the power interpolated linearly. Returns joules."""
    s = sorted(samples)
    lo = s[0][0] if t0 is None else t0
    hi = s[-1][0] if t1 is None else t1
    j = 0.0
    for (ta, wa), (tb, wb) in zip(s, s[1:]):
        a, b = max(ta, lo), min(tb, hi)
        if b <= a or tb <= ta:
            continue
        w = lambda t: wa + (wb - wa) * (t - ta) / (tb - ta)
        j += (b - a) * (w(a) + w(b)) / 2
    return j


class PowerMeter:
    """with PowerMeter() as pm: pm.idle(30); pm.start(); ...train...; pm.stop(); pm.result()"""

    def __init__(self, cmd=None):
        self.cmd = cmd or CMD
        self.samples = []
        self.lock = threading.Lock()
        self.proc = None
        self.thread = None
        self.idle_w = None
        self.idle_s = 0.0
        self.t_start = self.t_stop = None
        self.evals = []            # (t0, t1) of every evaluation inside the run: kept out of the training J
        self._e0 = None

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        return False

    def _read(self):
        for line in self.proc.stdout:
            p = parse(line)
            if p:
                with self.lock:
                    self.samples.append(p)

    def _now_samples(self):
        with self.lock:
            return list(self.samples)

    def _wait_for(self, t):
        """wait until a sample at or after time t has arrived (at most 3 s)."""
        end = time.time() + 3
        while time.time() < end:
            s = self._now_samples()
            if s and s[-1][0] >= t:
                return
            time.sleep(0.05)

    def idle(self, seconds=30.0):
        """mean power while nothing of ours runs on the GPU, over `seconds`."""
        t0 = time.time()
        time.sleep(seconds)
        t1 = time.time()
        self._wait_for(t1)
        j = integrate(self._now_samples(), t0, t1)
        self.idle_s = t1 - t0
        self.idle_w = j / self.idle_s if self.idle_s > 0 else None
        return self.idle_w

    def start(self):
        self.t_start = time.time()

    def eval_begin(self):
        self._e0 = time.time()

    def eval_end(self):
        if self._e0 is not None:
            self.evals.append((self._e0, time.time()))
            self._e0 = None

    def stop(self):
        self.t_stop = time.time()
        self._wait_for(self.t_stop)

    def result(self):
        s = self._now_samples()
        run = [p for p in s if self.t_start <= p[0] <= self.t_stop]
        total = integrate(s, self.t_start, self.t_stop)
        dur = self.t_stop - self.t_start
        out = {"energy_total_j": round(total, 1), "seconds_measured": round(dur, 1),
               "samples": len(run), "mean_w": round(total / dur, 2) if dur > 0 else None,
               "max_w": round(max((p[1] for p in run), default=0.0), 2),
               "idle_w": round(self.idle_w, 2) if self.idle_w is not None else None,
               "idle_seconds": round(self.idle_s, 1), "method": "nvidia-smi power.draw every 100 ms, trapezoid"}
        ev_j = sum(integrate(s, a, b) for a, b in self.evals)
        ev_s = sum(b - a for a, b in self.evals)
        out.update({"eval_count": len(self.evals), "eval_seconds": round(ev_s, 1), "energy_eval_total_j": round(ev_j, 1),
                    "train_seconds": round(dur - ev_s, 1), "energy_train_total_j": round(total - ev_j, 1)})
        if self.idle_w is not None:
            out["energy_net_j"] = round(total - self.idle_w * dur, 1)
            out["energy_eval_net_j"] = round(ev_j - self.idle_w * ev_s, 1)
            out["energy_train_net_j"] = round((total - ev_j) - self.idle_w * (dur - ev_s), 1)   # compare this one
        return out


def ns_flops(shape, steps=5):
    """FLOPs of one Newton-Schulz orthogonalisation of an m x n matrix (m <= n after the transpose):
    per iteration A = X X^T (2 m^2 n), A @ A (2 m^3), (bA + cA^2) X (2 m^2 n)."""
    m, n = sorted(shape)
    return steps * (4 * m * m * n + 2 * m ** 3)


def flops(model, steps, batch, T, muon_shapes=(), ns_steps=5):
    """training FLOPs estimate: dense 6 N per position, attention 6 L T d per position, Muon NS."""
    import torch.nn as nn
    n_mat = 0
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            n_mat += mod.weight.numel()
    cfg = getattr(model, "cfg", None) or getattr(model, "config", None)
    L = getattr(cfg, "n_layer", 0)
    d = getattr(cfg, "d_model", 0)
    positions = steps * batch * T
    dense = 6 * n_mat * positions
    attn = 6 * L * T * d * positions            # QK^T and AV, forward + backward (causal: about half used)
    muon = steps * sum(ns_flops(s, ns_steps) for s in muon_shapes)
    return {"flops_dense": float(dense), "flops_attention": float(attn), "flops_muon_ns": float(muon),
            "flops_total": float(dense + attn + muon), "matmul_params": int(n_mat), "positions": int(positions)}
