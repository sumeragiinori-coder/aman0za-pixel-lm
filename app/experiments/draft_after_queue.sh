#!/usr/bin/env bash
# Train the draft heads (idea 176) of a model once the night queue is all done, inside the
# night window, so the GPU is never shared with the queue's training.
#   bash experiments/draft_after_queue.sh <results.json> <kinds-file> <model> [latest-start HH:MM]
# Waits while night_queue2.sh runs. Starts only when (1) no night_queue2.sh / blend_compare.py
# process is left, (2) every kind of the list is in the results file, and (3) the clock is in
# 23:00-07:00 and not past the latest start (default 06:30). Past it: gives up (exit 4).
cd "$(dirname "$0")/.." || exit 1
OUT="$1"; LIST="$2"; MODEL="$3"; LAST="${4:-06:30}"
PY=../.venv/Scripts/python.exe
running() {
  powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'night_queue2\.sh|blend_compare\.py' -and \$_.CommandLine -notmatch 'draft_after_queue|Get-CimInstance' }).Count" | tr -d '\r'
}
all_done() {
  PYTHONIOENCODING=utf-8 "$PY" - "$OUT" "$LIST" <<'EOF'
import json, sys
res = json.load(open(sys.argv[1], encoding="utf-8"))
rows = res["results"] if isinstance(res, dict) else res
done = {r.get("kind") for r in rows}
want = [k for k in open(sys.argv[2], encoding="utf-8").read().replace("\n", "").split(",") if k.strip()]
left = [k for k in want if k not in done]
print(len(left))
EOF
}
inwin() { h=$((10#$(date +%H))); [ "$h" -ge 23 ] || [ "$h" -lt 7 ]; }
late() { now=$(date +%H%M); lim=${LAST/:/}; h=$((10#$(date +%H))); [ "$h" -lt 7 ] && [ "$((10#$now))" -ge "$((10#$lim))" ]; }
echo "=== waiting for the night queue $(date '+%F %H:%M') (model $MODEL, latest start $LAST) ==="
while true; do
  if inwin && late; then echo "=== past $LAST, queue not done: not trained $(date '+%F %H:%M') ==="; exit 4; fi
  if inwin && [ "$(running)" = "0" ]; then
    left=$(all_done)
    if [ "$left" = "0" ]; then break; fi
    echo "  $(date '+%H:%M') queue process gone but $left kinds left: waiting"
  fi
  sleep 120
done
echo "=== queue all done; training draft heads $(date '+%F %H:%M') ==="
PYTHONIOENCODING=utf-8 "$PY" experiments/train_draft.py --model "$MODEL" --steps 3000 --batch 16 --len 256
code=$?
echo "=== finished $(date '+%F %H:%M') (exit $code) ==="
exit $code
