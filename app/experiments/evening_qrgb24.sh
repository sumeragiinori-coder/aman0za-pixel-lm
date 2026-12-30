#!/usr/bin/env bash
# Ideas 112-113 (UTF-8), ideas 93-96 on the 24-qubit head, then ideas 100-111 (prepared 2026-12-23): a short pilot that trains each
# colour layout on the same frozen model and the same pixels, to see the time per pixel and
# a first bits/byte, before any long run. GPU test window only (qrgb24.py refuses otherwise).
# usage (from app/): bash experiments/evening_qrgb24.sh [train_pixels] [epochs]
cd "$(dirname "$0")/.." || exit 1
N="${1:-512}"; EP="${2:-1}"
CK=../models/_exp/swiglu_qbyte_qlink.pt
PY=../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
STAMP=$(date +%Y%m%d_%H%M)
# start nothing new after 21:30 (morning: after 08:30), so no run spills past the window
late() { m=$((10#$(date +%H) * 60 + 10#$(date +%M))); { [ "$m" -ge 1290 ] && [ "$m" -lt 1320 ]; } || { [ "$m" -ge 510 ] && [ "$m" -lt 540 ]; } || [ "$m" -ge 1320 ] || [ "$m" -lt 420 ]; }
PY_RUN="$PY"
PY() { if late; then echo "=== stopped: too late to start another run ($(date '+%H:%M'))"; exit 0; fi; "$PY_RUN" "$@"; }
echo "=== idea 112: fixing the UTF-8 continuation bytes (evaluation only, no training)  $(date '+%H:%M')"
for M in swiglu_qbyte_qhalf blend_qbyte; do
  PY experiments/qutf8.py --eval --ckpt "../models/_exp/$M.pt" --out "experiments/results/qutf8_${STAMP}.json" || exit 1
done
echo "=== idea 113: the two freed marker qubits (six / free / reg)  $(date '+%H:%M')"
PY experiments/qutf8.py --freed --ckpt ../models/_exp/swiglu_qbyte_qhalf.pt \
    --out-freed "experiments/results/qutf8_freed_${STAMP}.json" || exit 1
for MODE in joint tri_bits tri_sym tri_lc; do
  echo "=== $MODE  $(date '+%H:%M')"
  PY experiments/qrgb24.py --ckpt "$CK" --mode "$MODE" --train-pixels "$N" --epochs "$EP" \
      --out "experiments/results/qrgb24_${MODE}_${STAMP}.json" || exit 1
done
echo "=== tri_lc with the hue-layer skip (idea 96)  $(date '+%H:%M')"
PY experiments/qrgb24.py --ckpt "$CK" --mode tri_lc --skip-eps 0.01 --train-pixels "$N" --epochs "$EP" \
    --out "experiments/results/qrgb24_tri_lc_skip_${STAMP}.json"
echo "=== idea 100: the next two pixels together (qpair.py), the same frozen model  $(date '+%H:%M')"
for MODE in indep pair pair_sym pair_lc; do
  echo "--- $MODE  $(date '+%H:%M')"
  PY experiments/qpair.py --ckpt "$CK" --mode "$MODE" --train-pixels "$((N * 4))" --epochs "$EP" \
      --out "experiments/results/qpair_${MODE}_${STAMP}.json" || exit 1
done
echo "=== idea 103: basis rotation before the measurement  $(date '+%H:%M')"
for RO in local sym; do
  echo "--- pair_sym + readout $RO  $(date '+%H:%M')"
  PY experiments/qpair.py --ckpt "$CK" --mode pair_sym --readout "$RO" --train-pixels "$((N * 4))" --epochs "$EP" \
      --out "experiments/results/qpair_pair_sym_ro_${RO}_${STAMP}.json" || exit 1
done
echo "=== idea 104: an identity-start RY readout on trained models (only the readout learns)  $(date '+%H:%M')"
for M in swiglu_qbyte_qhalf blend_qbyte swiglu_peel_qbyte; do
  for PT in "" "--phase-too"; do
    echo "--- $M $PT  $(date '+%H:%M')"
    PY experiments/qreadout.py --ckpt "../models/_exp/$M.pt" $PT --steps 300 \
        --out "experiments/results/qreadout_${STAMP}.json" || exit 1
  done
done
echo "=== ideas 105-111: other readouts on one trained model (only the readout learns)  $(date '+%H:%M')"
for V in utf8 prev split chain povm quart "ry,prev,split,chain,povm,quart,utf8"; do
  echo "--- swiglu_qbyte_qhalf readout $V  $(date '+%H:%M')"
  PY experiments/qreadout.py --ckpt ../models/_exp/swiglu_qbyte_qhalf.pt --variants "$V" --steps 300 \
      --out "experiments/results/qreadout_${STAMP}.json" || exit 1
done
echo "=== done $(date '+%H:%M')"
