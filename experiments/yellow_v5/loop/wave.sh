#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
step=$1
groups=$2
sequence=${3:-0}
mkdir -p "$RUN/logs" "$RUN/rounds/$step"
python -c 'from shared import validate_checkpoint; import sys;print(validate_checkpoint(int(sys.argv[1])))' "$step"
pids=()
if [[ $groups == *D* ]]; then
  CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=2 python "$RUN/loop/replay_queue.py" "$step" >"$RUN/logs/$step.$sequence.expert.log" 2>&1 &
  replay=$!
fi
# Same checkpoint on each worker, disjoint scene ids. Release all workers before torchrun.
jobs=5
if [[ $groups == H ]]; then jobs=2; fi
run_policy_worker() {
  local gpu=$1 worker=$2 rank=$3 attempt result
  # Each worker owns disjoint scene IDs. collect.py verifies and skips any completed case.
  for attempt in 1 2 3; do
    if CUDA_VISIBLE_DEVICES=$gpu WORKER=$worker WORKERS=$jobs LP_NUM_THREADS=4 \
      python -u "$RUN/loop/collect.py" "$step" "$rank" "$groups"; then
      return 0
    else
      result=$?
    fi
    if ((result != 139 || attempt == 3)); then return "$result"; fi
    echo "Retry after SIGSEGV on device $gpu, worker $worker, attempt $attempt at $(date -Is)"
    sleep "$((attempt * 5 + rank))"
  done
}
for ((w=0; w<jobs; w++)); do
  for i in 0 1 2 3; do
    gpu=$((i+4))
    run_policy_worker "$gpu" "$w" "$i" >"$RUN/logs/$step.$sequence.$groups.$gpu.$w.log" 2>&1 &
    pids+=("$!")
  done
  if ((w+1 < jobs)); then sleep 8; fi
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
if [[ $groups == *D* ]]; then
  if ((rc!=0)); then kill "$replay" 2>/dev/null || true; fi
  wait "$replay" || rc=1
fi
test "$rc" = 0
date -Is > "$RUN/rounds/$step/$groups.wave-done"
