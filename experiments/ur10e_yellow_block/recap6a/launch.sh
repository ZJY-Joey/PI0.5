#!/bin/bash
set -euo pipefail
source code/env.sh
exec 8>>"$ROOT/train.lock"
flock -n 8 || exit 74
exec 9<"$REF/gpu.lock"
flock -n 9 || exit 73
exec 7<"${OVERLAY%/overlay}/gpu.lock"
flock -n 7 || exit 73
test "$(cat gate.rc)" = 0
test "$(df -B1 --output=avail . | tail -1)" -gt 45000000000
export GPU_UUIDS='GPU-e23120aa-488c-335f-c64e-b37c00c9cac1,GPU-35063bfa-6529-19da-8858-ac5585091ea6,GPU-0fd74cde-15e7-2d67-ac7b-eff7377ee59d,GPU-7e53a46d-a145-b256-17b4-c46f45889d65'
verify_cards() {
    local out="$1.gpus"
    nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits >"$out"
    awk -F', ' -v ids="$GPU_UUIDS" 'BEGIN {split(ids,u,",")} {if ($1!=NR-1 || $2!=u[NR] || $3!="NVIDIA GeForce RTX 3090" || $4!~/^[0-9]+$/ || $4>=500 || $5!~/^[0-9]+$/ || $5>5) bad=1} END {exit (bad || NR!=4)}' "$out" && test -z "$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)"
}
run_step() {
    local mode=$1 rc
    sha256sum --quiet -c train.sha256 || exit 70
    for i in {1..18}; do
        if verify_cards "$mode"; then break; fi
        test "$i" -lt 18 || exit 75
        sleep 5
    done
    date -Is
    echo "starting $mode"
    if CUDA_VISIBLE_DEVICES="$GPU_UUIDS" python -Bu -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --max-restarts=0 code/train.py "$mode" >"$mode.log" 2>&1; then rc=0; else rc=$?; fi
    echo "$rc" >"$mode.rc"; date -Is
    return "$rc"
}
case "$1" in
   full) test ! -e policy && test ! -e train.log || exit 71; run_step probe; run_step train;;
   train) test "$(cat probe.rc)" = 0 && test ! -e policy || exit 72; run_step train;;
   resume) test "$(cat probe.rc)" = 0 && test -d policy || exit 72; run_step resume;;
   *) exit 2;;
esac
