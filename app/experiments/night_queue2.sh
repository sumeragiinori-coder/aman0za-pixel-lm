#!/usr/bin/env bash
# Same as night_queue.sh, but the list of kinds is read again every night, so kinds
# appended to the list file are picked up without restarting.
# usage: bash experiments/night_queue2.sh <results.json> <kinds-file> [window]
cd "$(dirname "$0")/.." || exit 1
OUT="$1"; LIST="$2"; WIN="${3:-23-7}"
A=${WIN%-*}; B=${WIN#*-}
inwin() { h=$((10#$(date +%H))); if [ "$A" -lt "$B" ]; then [ "$h" -ge "$A" ] && [ "$h" -lt "$B" ]; else [ "$h" -ge "$A" ] || [ "$h" -lt "$B" ]; fi; }
while true; do
  until inwin; do sleep 60; done
  KINDS="$(tr -d '\r\n' < "$LIST")"
  echo "=== night run $(date '+%F %H:%M') ==="
  PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe experiments/blend_compare.py \
    --kinds "$KINDS" --resume "$OUT" --window "$WIN" --exit-when-closed --save-models "../models/_exp=qbyte"
  code=$?
  echo "=== stopped $(date '+%F %H:%M') (exit $code) ==="
  [ "$code" -eq 0 ] && break
  [ "$code" -ne 3 ] && sleep 600
  while inwin; do sleep 60; done
done
echo "=== all done $(date '+%F %H:%M') ==="
