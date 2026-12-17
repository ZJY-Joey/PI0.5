#!/usr/bin/env bash
set -eo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd -P)"
run=${YELLOW_V5_RUN:?}
test "$(hostname)" = "${YELLOW_V5_HOST:?}"
test "$(findmnt -n -T "$here" -o FSTYPE)" = overlay
test -s "$here/plan.json"
exec 9>>"$here/job.lock"
flock -n 9
exec 8>>"$run/job.lock"
flock -n 8
exec 7>>"$run/recap_rounds_v2/job.lock"
flock -n 7
(cd "$run"; sha256sum --quiet -c active.sha256)
(cd "$run/recap_rounds_v2"; sha256sum --quiet -c pipeline.sha256)
(cd "$here"; sha256sum --quiet -c frozen.sha256)
for id in 4 5 6 7; do
  used=$(/usr/local/cuda/bin/nvidia-smi -i "$id" --query-gpu=memory.used --format=csv,noheader,nounits)
  ((used<500)) || { echo "PPU $id occupied, $used MiB"; exit 76; }
done
mkdir -p "$here/logs"
ulimit -Sn 16384
ulimit -c 0
case "$here" in
  "$run/paired100") models=(dagger round1 round2) ;;
  "$run/paired100/extra_8000") models=(dagger) ;;
  *) exit 1 ;;
esac
worker(){
  local id=$1 model=$2 code
  if [[ $model == dagger ]]; then
    source "$run/loop/env.sh"
  else
    source "$run/recap_rounds_v2/env.sh"
  fi
  export CUDA_VISIBLE_DEVICES="$id" LP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
  for attempt in 1 2 3;do
    if python -B -u "$here/worker.py" "$model" "$id";then return 0;else code=$?;fi
    echo "EXIT $code on card $id model $model attempt $attempt"
    if (( code!=139 || attempt==3 ));then return "$code"; fi
    sleep "$((attempt*5+id))"
  done
}
echo "START $(date -Is)"
printf '%s\n' "$$" >"$here/controller.pid"
pids=()
for ((j=0; j<20; j++)); do
  model=${models[j % ${#models[@]}]}
  card=$((4+j%4))
  echo "slot $j model $model card $card"
  worker "$card" "$model" >>"$here/logs/$model-$j.log" 2>&1 &
  pids+=("$!")
  if (( j%4==3 && j<19 ));then sleep 8;fi
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
for model in "${models[@]}";do
  count=$(find "$here/trials/$model" -mindepth 2 -maxdepth 2 -name verification.json |wc -l)
  echo "VERIFIED $model $count"
  ((count==100)) || rc=1
done
echo "END $(date -Is) rc=$rc"
exit "$rc"
