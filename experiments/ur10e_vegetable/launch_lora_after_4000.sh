#!/usr/bin/env bash
set -eo pipefail

baseline_run=$(realpath "${1:?baseline launcher directory is required}")
run=$(realpath "${2:?LoRA launcher directory is required}")
project=$(realpath "$baseline_run/../../..")
code=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cfg=pi05_ur10e_vegetable_v3_vlm_lora
checkpoints="$project/runs/v3_all157_checkpoints"
source_ckpt="$checkpoints/pi05_ur10e_vegetable_v3_finetune_from_cbr/${baseline_run##*/}/4000"
norm="$source_ckpt/assets/vegetable_v21_h10/train/norm_stats.json"

status() {
    printf '%s\t%s\n' "$(date -Is)" "$1" > "$run/status.tmp"
    mv -f -- "$run/status.tmp" "$run/status"
}
phase=waiting_for_baseline_4000
trap 'rc=$?; if ((rc != 0)); then status "failed $phase exit=$rc"; fi' EXIT
status "$phase"
printf 'source_checkpoint=%s\n' "$source_ckpt"
while [[ ! -s "$source_ckpt/model.safetensors" || ! -s "$norm" ]]; do
    IFS=$'\t' read -r _ baseline_status < "$baseline_run/status"
    case "$baseline_status" in
        failed*|completed*)
            printf 'Baseline status is %s and checkpoint 4000 is incomplete.\n' "$baseline_status" >&2
            exit 1
            ;;
    esac
    if ! kill -0 "$(<"$baseline_run/launcher.pid")" 2>/dev/null; then
        printf 'Baseline launcher exited before checkpoint 4000.\n' >&2
        exit 1
    fi
    sleep 20
done

phase=waiting_for_ppu05
status "$phase"
ppu_idle() {
    local used busy
    IFS=, read -r used busy < <(
        /usr/local/cuda/bin/nvidia-smi --id=5 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
    )
    [[ $used =~ ^[[:space:]]*[0-9]+[[:space:]]*$ && $busy =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] &&
        ((used < 500 && busy == 0))
}
exec 9>"$project/datasets/.action_expert_ppu_5.lock"
until flock -n 9 && ppu_idle; do
    flock -u 9
    sleep 20
done

phase=training_2000
status "$phase"
source "$project/environment/activate-pi05.sh"
export PYTHONPATH="$code/src:$code/packages/openpi-client/src"
export HF_LEROBOT_HOME="$baseline_run/lerobot" HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TMPDIR=/tmp
export CUDA_VISIBLE_DEVICES=5
mkdir -p -- "$run/assets"
ln -s -- "$source_ckpt/assets" "$run/assets/$cfg"
python -u "$code/scripts/train_pytorch.py" "$cfg" \
    --exp-name "${run##*/}" --pytorch-weight-path "$source_ckpt" \
    --assets-base-dir "$run/assets" --checkpoint-base-dir "$checkpoints" --no-wandb-enabled
status "completed $checkpoints/$cfg/${run##*/}/2000"
