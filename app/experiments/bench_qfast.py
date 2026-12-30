"""Speed test of the fused rotations (QubitByteHead.fast_gates): the same circuit with the
switch off and on; checks that the byte probabilities and the gradients agree, then times
forward + backward. GPU only in the allowed hours (07-09, 17-22).
  python experiments/bench_qfast.py [--device cpu|cuda] [--pixels 2048] [--modes qhalf ...]"""
import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.blend_ffn import QubitByteHead  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--pixels", type=int, default=2048)
ap.add_argument("--repeat", type=int, default=3)
ap.add_argument("--sets", default="plain,qhalf,qmeta,qlink")
a = ap.parse_args()
if a.device == "cuda" and not (7 <= dt.datetime.now().hour < 9 or 17 <= dt.datetime.now().hour < 22):
    sys.exit("GPU only 07-09 and 17-22")
d = 256
for name in a.sets.split(","):
    modes = () if name in ("plain", "qlink") else (name,)
    torch.manual_seed(0)
    H = QubitByteHead(torch.nn.Linear(d, 256, bias=False), d, modes=modes, n_link=1 if name == "qlink" else 0).to(a.device)
    with torch.no_grad():
        H.enc.weight.normal_(std=0.3)
    z = torch.randn(a.pixels, d, device=a.device)
    out = {}
    for fast in (False, "kron4", "real"):
        H.fast_gates = fast
        z1 = z.clone().requires_grad_()
        p = H.byte_probs(*H.circuit(z1))
        loss = -(p[:, :17] + 1e-6).log().mean()
        g = torch.autograd.grad(loss, [z1, H.enc.weight, H.cphase])
        ts = []
        for _ in range(a.repeat):
            if a.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pp = H.byte_probs(*H.circuit(z1))
            torch.autograd.grad(-(pp[:, :17] + 1e-6).log().mean(), [z1, H.enc.weight, H.cphase])
            if a.device == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        out[fast] = (p.detach(), [x.detach() for x in g], min(ts))
    row = f"{name:6s} {a.device} {a.pixels} px: now {out[False][2]*1000:7.1f} ms"
    ok = True
    for v in ("kron4", "real"):
        dp = (out[v][0] - out[False][0]).abs().max().item()
        dg = max(((x - y).abs().max() / y.abs().max().clamp(min=1e-12)).item() for x, y in zip(out[v][1], out[False][1]))
        ok &= dp < 1e-5 and dg < 1e-4
        row += f" | {v} {out[v][2]*1000:7.1f} ms x{out[False][2] / out[v][2]:.2f} (diff {dp:.0e}/{dg:.0e})"
    print(("OK  " if ok else "BAD ") + row, flush=True)
