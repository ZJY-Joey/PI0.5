#!/bin/bash
set -euo pipefail
source code/env.sh
[[ "$PWD" == /home/dekc/outputs/recap6a-20261230 ]]
while [[ ! -e chain.rc ]]; do sleep 5; done
test "$(cat chain.rc)" = 0
test "$(cat train.rc)" = 0
test -f policy/2000/receipt.json
test -f diagnosis/ready
exec 6>>diagnosis/lock
flock -n 6
exec 9<"$REF/gpu.lock"
flock -w 120 9
exec 7<"${OVERLAY%/overlay}/gpu.lock"
flock -w 120 7
sha256sum -c train.sha256 --quiet
gpu="GPU-35063bfa-6529-19da-8858-ac5585091ea6"
for i in {1..40};do
    if test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" &&
       nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits |awk -F, 'NR==1 && $1+0<500 && $2+0<=5 && $3+0<80 {ok=1} END{exit !ok}'; then break; fi
    test "$i" -lt 40 || exit 79
    sleep 4
done
date -Is
CUDA_VISIBLE_DEVICES="$gpu" python -Bu diagnosis/paired.py
date -Is
