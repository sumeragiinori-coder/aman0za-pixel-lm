#!/usr/bin/env bash
# After the comparison queue has finished, train the Pixel-converted Qwen3.5-0.8B
# (app/convert/pixel_qwen.py) in the cheap night hours only, resuming every night.
# usage: bash experiments/night_convert.sh <comparison results.json> [window] [steps]
cd "$(dirname "$0")/.." || exit 1
RES="$1"; WIN="${2:-23-7}"; STEPS="${3:-3000}"
A=${WIN%-*}; B=${WIN#*-}
inwin() { h=$((10#$(date +%H))); if [ "$A" -lt "$B" ]; then [ "$h" -ge "$A" ] && [ "$h" -lt "$B" ]; else [ "$h" -ge "$A" ] || [ "$h" -lt "$B" ]; fi; }
echo "=== waiting for the comparison queue to finish ($(date '+%F %H:%M')) ==="
until ../.venv/Scripts/python.exe -c "import json,sys; sys.exit(0 if 'finished' in json.load(open(r'$RES',encoding='utf-8')).get('state',{}) else 1)"; do sleep 600; done
while true; do
  until inwin; do sleep 60; done
  echo "=== convert night run $(date '+%F %H:%M') ==="
  PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe convert/pixel_qwen.py --steps "$STEPS" --window "$WIN"
  code=$?
  echo "=== stopped $(date '+%F %H:%M') (exit $code) ==="
  [ "$code" -eq 0 ] && break
  [ "$code" -ne 3 ] && sleep 600
  while inwin; do sleep 60; done
done
echo "=== conversion done $(date '+%F %H:%M') ==="
