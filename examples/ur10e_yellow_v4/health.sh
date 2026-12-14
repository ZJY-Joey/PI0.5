#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source remote.env
exec 8>health.lock; flock -n 8
while true; do
 date -Is
 done_count=0
 for gpu in 6 7; do
   status=$(cat "ppu0$gpu.status")
   echo "$status"
   if [[ $status =~ (completed|failed|already_finished) ]]; then
     done_count=$((done_count+1))
   elif ! kill -0 "${status##*pid=}" 2>/dev/null; then
     echo 'launcher no longer present'
     done_count=$((done_count+1))
   fi
   tail -c 200000 "ppu0$gpu.log" | tr '\r' '\n' | grep -E 'Step [0-9]+|Training:|validation:|Error|Exception|NaN' | tail -2 | cut -c1-450 || true
   tail -c 200000 "ppu0$gpu.log" | tr '\r' '\n' | grep -Ei 'loss[=: ]+(nan|inf)|traceback|out of memory|runtimeerror' | tail -3 | cut -c1-450 || true
 done
 python3 "$YELLOW_SCRIPTS/report.py" || echo "report pending"
 if ((done_count==2)); then break; fi
 sleep 1800
done
