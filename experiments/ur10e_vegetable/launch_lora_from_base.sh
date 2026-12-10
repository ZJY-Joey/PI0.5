#!/usr/bin/env bash
set -eo pipefail

run=$(realpath "${1:?LoRA launcher directory is required}")
project=$(realpath "$run/../../..")
code=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cfg=pi05_ur10e_vegetable_v3_vlm_lora_from_base
checkpoints="$project/runs/v3_lora_checkpoints"

status() {
    printf '%s\t%s\n' "$(date -Is)" "$1" > "$run/status.tmp"
    mv -f -- "$run/status.tmp" "$run/status"
}
phase=preflight
trap 'rc=$?; if ((rc != 0)); then status "failed $phase exit=$rc"; fi' EXIT
status "$phase"

exec 9>"$project/datasets/.action_expert_ppu_5.lock"
flock -n 9
IFS=, read -r used busy < <(
    /usr/local/cuda/bin/nvidia-smi --id=5 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
)
((used < 500 && busy == 0))

source "$project/environment/activate-pi05.sh"
export PYTHONPATH="$code/src:$code/packages/openpi-client/src"
export HF_LEROBOT_HOME="$project/data/pi_recording/lerobot" HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TMPDIR=/tmp
base="$PI05_STORAGE/cache/openpi/openpi-assets/checkpoints/pi05_base_torch"
test -s "$base/model.safetensors"
cd -- "$run"

phase=normalization
status "$phase"
CUDA_VISIBLE_DEVICES='' python -u "$code/scripts/compute_norm_stats.py" --config-name "$cfg"
test -s "$run/assets/$cfg/vegetable_v21_h10/train/norm_stats.json"

phase=training_4000
status "$phase"
CUDA_VISIBLE_DEVICES=5 python -u "$code/scripts/train_pytorch.py" "$cfg" \
    --exp-name "${run##*/}" --pytorch-weight-path "$base" \
    --assets-base-dir "$run/assets" --checkpoint-base-dir "$checkpoints" --no-wandb-enabled
status "completed $checkpoints/$cfg/${run##*/}/4000"
