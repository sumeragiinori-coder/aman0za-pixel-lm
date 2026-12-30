"""CPU tests of experiments/energy.py: nvidia-smi is replaced by a fake that prints the same
line format, so the integration and the idle subtraction can be checked without a GPU.
run (from app/): python experiments/test_energy.py"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.energy import PowerMeter, flops, integrate, ns_flops, parse  # noqa: E402

FAKE = r'''
import sys, time
from datetime import datetime
switch = float(sys.argv[1])          # watts: 40 before this time (epoch s), 100 after
while True:
    t = time.time()
    w = 40.0 if t < switch else 100.0
    print(datetime.fromtimestamp(t).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3] + f", {w:.2f}", flush=True)
    time.sleep(0.1)
'''


def test_parse():
    t, w = parse("2026/12/31 05:33:24.498, 38.81")
    assert abs(w - 38.81) < 1e-9 and abs(t % 1 - 0.498) < 1e-3
    assert parse("garbage") is None and parse("2026/12/31 05:33:24.498, [N/A]") is None
    print("  parse: nvidia-smi line -> (epoch s, W); bad lines skipped")


def test_integrate():
    s = [(i * 0.1, 50.0) for i in range(11)]                     # 50 W for 1.0 s
    assert abs(integrate(s) - 50.0) < 1e-9
    ramp = [(i * 0.1, 10.0 * i) for i in range(11)]              # 0 -> 100 W linear over 1 s
    assert abs(integrate(ramp) - 50.0) < 1e-9                     # trapezoid is exact for a ramp
    assert abs(integrate(s, 0.25, 0.75) - 50.0 * 0.5) < 1e-9      # cut exactly to [0.25, 0.75]
    assert abs(integrate(ramp, 0.25, 0.75) - 25.0) < 1e-9          # ramp: mean 50 W over 0.5 s
    print("  integrate: constant and ramp exact; cut exactly at the edges (interpolated)")


def test_meter_with_fake():
    with tempfile.TemporaryDirectory() as d:
        fake = Path(d) / "fake_smi.py"
        fake.write_text(FAKE, encoding="utf-8")
        switch = time.time() + 1.6
        with PowerMeter([sys.executable, str(fake), str(switch)]) as pm:
            time.sleep(0.3)
            idle = pm.idle(1.0)                                  # 40 W
            while time.time() < switch + 0.15:
                time.sleep(0.02)
            pm.start()
            time.sleep(0.8)                                      # 100 W
            pm.eval_begin(); time.sleep(0.4); pm.eval_end()      # an evaluation inside the run
            time.sleep(0.8)
            pm.stop()
            r = pm.result()
    assert abs(idle - 40.0) < 2.0, idle
    assert abs(r["mean_w"] - 100.0) < 3.0, r
    assert abs(r["energy_total_j"] - 100.0 * r["seconds_measured"]) < 0.12 * 100.0 + 1, r
    assert abs(r["energy_net_j"] - 60.0 * r["seconds_measured"]) < 0.12 * 100.0 + 1, r
    assert r["samples"] >= 15
    assert r["eval_count"] == 1 and abs(r["eval_seconds"] - 0.4) < 0.05, r
    assert abs(r["energy_eval_total_j"] - 100.0 * r["eval_seconds"]) < 2.0, r
    assert abs(r["energy_train_total_j"] + r["energy_eval_total_j"] - r["energy_total_j"]) < 0.2, r
    assert abs(r["energy_train_net_j"] - 60.0 * r["train_seconds"]) < 3.0, r
    print(f"  meter (fake nvidia-smi): idle {idle:.1f} W, run {r['mean_w']} W over {r['seconds_measured']} s, "
          f"total {r['energy_total_j']} J, net {r['energy_net_j']} J; eval {r['energy_eval_total_j']} J apart, "
          f"training-only net {r['energy_train_net_j']} J")


def test_flops():
    import torch.nn as nn
    assert ns_flops((4, 8), 1) == 4 * 16 * 8 + 2 * 64 and ns_flops((8, 4), 1) == ns_flops((4, 8), 1)

    class Cfg:
        n_layer, d_model = 2, 16

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = Cfg()
            self.a = nn.Linear(16, 32, bias=False)
            self.b = nn.Linear(32, 16, bias=False)
            self.e = nn.Embedding(256, 16)                       # lookups are not counted

    f = flops(M(), steps=10, batch=2, T=8, muon_shapes=[(16, 32)])
    pos = 10 * 2 * 8
    assert f["matmul_params"] == 1024 and f["flops_dense"] == 6 * 1024 * pos
    assert f["flops_attention"] == 6 * 2 * 8 * 16 * pos and f["flops_muon_ns"] == 10 * ns_flops((16, 32))
    assert f["flops_total"] == f["flops_dense"] + f["flops_attention"] + f["flops_muon_ns"]
    print("  flops: dense 6N per position, attention 6LTd, Muon Newton-Schulz per matrix per step")


if __name__ == "__main__":
    for t in (test_parse, test_integrate, test_meter_with_fake, test_flops):
        t()
    print("ALL OK")
