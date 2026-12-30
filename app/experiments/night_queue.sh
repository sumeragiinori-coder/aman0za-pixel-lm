#!/usr/bin/env bash
# Run a comparison queue only in the cheap night hours (default 23-7), resuming
# the same results file every night until every kind is done.
# usage: bash experiments/night_queue.sh <results.json> <kinds-file> [window]
cd "$(dirname "$0")/.." || exit 1
OUT="$1"; KINDS="$(cat "$2")"; WIN="${3:-23-7}"
A=${WIN%-*}; B=${WIN#*-}
inwin() { h=$((10#$(date +%H))); if [ "$A" -lt "$B" ]; then [ "$h" -ge "$A" ] && [ "$h" -lt "$B" ]; else [ "$h" -ge "$A" ] || [ "$h" -lt "$B" ]; fi; }
while true; do
  until inwin; do sleep 60; done
  echo "=== night run $(date '+%F %H:%M') ==="
  PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe experiments/blend_compare.py \
    --kinds "$KINDS" --resume "$OUT" --window "$WIN" --exit-when-closed     --save-models "../models/_exp=qbyte"
  code=$?
  echo "=== stopped $(date '+%F %H:%M') (exit $code) ==="
  [ "$code" -eq 0 ] && break          # every kind done
  [ "$code" -ne 3 ] && sleep 600      # crashed: retry later, do not spin
  while inwin; do sleep 60; done      # window over (or not enough time left): wait for tonight
done
echo "=== all done $(date '+%F %H:%M') ==="
