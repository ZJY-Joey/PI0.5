#!/bin/bash
# Execute from the guarded job directory on 105. Only one of probe/train may use these cards.
set -euo pipefail
source code/env.sh
exec 9>>"$REF/gpu.lock"
flock -n 9 || exit 73
exec 8>>"$ROOT/train.lock"
flock -n 8 || exit 74
mode=$1
[[ $mode == probe || $mode == train || $mode == resume ]]
test "$(cat demos.rc)" = 0
test "$(df -B1 --output=avail . | tail -1)" -gt 52000000000
if [[ $mode != probe ]]; then
    test "$(cat rollouts.rc)" = 0
    test "$(cat probe.rc)" = 0
    sha256sum -c plan.sha256
    sha256sum -c train.sha256
    [[ $mode != train || ! -e policy5 ]]
fi
export GPU_UUIDS='GPU-22da2ba1-16f0-d272-e8a6-8ff2a4937145,GPU-766b0499-2fe5-1733-2621-98702584b17a,GPU-8c499b2b-b2ef-0556-0144-b22c5a32a4d7,GPU-e488de63-7bf4-0317-ed5b-29679edf28c9'
date -Is
nvidia-smi -i 0,1,2,3 --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits | tee "$mode.gpus" | awk -F', ' -v ids="$GPU_UUIDS" 'BEGIN {split(ids,u,",")} {if ($1!=NR-1 || $2!=u[NR] || $3!="NVIDIA GeForce RTX 3090" || $4!~/^[0-9]+$/ || $4>=128 || $5!~/^0$/) bad=1} END {exit (bad || NR!=4)}'
test -z "$(nvidia-smi -i 0,1,2,3 --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)"
export CUDA_VISIBLE_DEVICES="$GPU_UUIDS"
if [[ -f "$REF/disable_p2p" || -f "$DEMOS/disable_p2p" ]]; then export NCCL_P2P_DISABLE=1; fi
exec taskset -c 0-63,128-191 python -Bu -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 code/train.py "$mode"
