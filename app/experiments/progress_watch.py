"""Writes the progress of the kind that is being trained to results/blend_progress.json
every 20 seconds, read from the run log, so the progress page can draw a bar in the
running row (the page server only reads results/blend_*.json).
Kept alive by autorun.ps1 (started detached, like the night runner)."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
LOG = RES / "run_quantum.log"
OUT = RES / "blend_progress.json"
STEPS = 3000


def tail(path, n=400):
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 64 * 1024))
        return f.read().decode("utf-8", errors="replace").splitlines()[-n:]


def snapshot():
    if not LOG.exists():
        return {"progress": None}
    lines = tail(LOG)
    kind, step, ev, sec, state = None, None, None, None, "unknown"
    for ln in lines:
        m = re.match(r"^=== (\S+): .*params", ln)
        if m:
            kind, step, ev, sec = m.group(1), 0, None, 0
            state = "running"
            continue
        m = re.match(r"^\s+step\s+(\d+)\s+train\s+\S+\s+eval\s+([\d.]+) bits/byte\s+(\d+)s", ln)
        if m and kind:
            step, ev, sec = int(m.group(1)), float(m.group(2)), int(m.group(3))
            continue
        if ln.startswith("... waiting for the"):
            state = "waiting"
        elif ln.startswith("  ... paused at step") or " paused for tonight" in ln:
            state = "paused"
        elif ln.startswith("=== stopped"):
            state = "stopped"
        elif ln.startswith("=== night run"):
            state = "starting"
    mt = os.path.getmtime(LOG)
    eta = None
    if kind and step and sec:
        eta = round(sec / max(step, 1) * (STEPS - step))
    return {"progress": {"kind": kind, "step": step, "steps": STEPS, "eval_bpb": ev, "elapsed_s": sec,
                         "eta_s": eta, "state": state,
                         "log_updated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt)),
                         "written": time.strftime("%Y-%m-%d %H:%M:%S")}}


def main():
    while True:
        try:
            tmp = OUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(snapshot(), ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, OUT)
        except Exception:
            pass
        time.sleep(20)


if __name__ == "__main__":
    main()
