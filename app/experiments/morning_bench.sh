#!/usr/bin/env bash
# All the speed tests prepared on 2026-12-23 evening, in one go (GPU test window 07-09 / 17-22).
# Each script refuses to run outside the window. Output: experiments/results/bench_<date>.txt
# usage (from app/): bash experiments/morning_bench.sh
cd "$(dirname "$0")/.." || exit 1
OUT="experiments/results/bench_$(date +%Y%m%d_%H%M).txt"
PY=../.venv/Scripts/python.exe
# N0A_GPU_NOW=1 bash experiments/morning_bench.sh  -> run outside the windows (only when the user asks)
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
{
  echo "=== $(date '+%F %H:%M')  GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  echo "--- ideas 89 / 90: qbyte head (first layer product state, no recomputation)"
  $PY experiments/bench_qhead.py
  echo "--- ideas 87 / 88: quantum mixers (qffn kron, qsann lite, qrnn scan)"
  $PY experiments/bench_qmix.py
  $PY experiments/bench_qmix.py --kinds swiglu+arch_qsann+qbyte --qsann lite2
  echo "--- idea 91: the three colour heads as one batch"
  $PY experiments/qheads3.py --bench
  echo "=== done $(date '+%F %H:%M')"
} 2>&1 | grep -v "Warning\|warn(" | tee "$OUT"
