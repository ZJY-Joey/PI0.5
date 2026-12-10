#!/usr/bin/env bash
set -eo pipefail

baseline_run=$(realpath "${1:?baseline launcher directory is required}")
run=$(realpath "${2:?LoRA launcher directory is required}")
project=$(realpath "$baseline_run/../../..")
code=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cfg=pi05_ur10e_vegetable_v3_vlm_lora
checkpoints="$project/runs/v3_all157_checkpoints"
baseline_cfg=pi05_ur10e_vegetable_v3_finetune_from_cbr
source_ckpt="$checkpoints/$baseline_cfg/${baseline_run##*/}/4000"
norm="$source_ckpt/assets/vegetable_v21_h10/train/norm_stats.json"
baseline_pid=$(<"$baseline_run/launcher.pid")

status() {
    printf '%s\t%s\n' "$(date -Is)" "$1" > "$run/status.tmp"
    mv -f -- "$run/status.tmp" "$run/status"
}
phase=waiting_for_baseline_4000
trap 'rc=$?; if ((rc != 0)); then status "failed $phase exit=$rc"; fi' EXIT
status "$phase"
printf 'source_checkpoint=%s\n' "$source_ckpt"
checkpoint_ready() {
    [[ -s "$source_ckpt/model.safetensors" && -s "$source_ckpt/metadata.pt" && -s "$norm" ]]
}
while ! checkpoint_ready; do
    if ! kill -0 "$baseline_pid" 2>/dev/null; then
        checkpoint_ready && break
        printf 'Baseline launcher exited before checkpoint 4000.\n' >&2
        exit 1
    fi
    sleep 1
done

# The running baseline was launched with a 6,000-step limit. Its 4,000-step
# directory is published atomically after saving, so the trainer can stop here.
phase=stopping_baseline
status "$phase"
for pid in $(pgrep -P "$baseline_pid" || true); do
    mapfile -d '' -t args < "/proc/$pid/cmdline" 2>/dev/null || continue
    if [[ ${args[2]} == "$baseline_run/code/scripts/train_pytorch.py" &&
        ${args[3]} == "$baseline_cfg" && ${args[5]} == "${baseline_run##*/}" ]]; then
        if kill -TERM "$pid"; then
            printf 'Stopped baseline trainer pid=%s after checkpoint %s\n' "$pid" "$source_ckpt"
        elif kill -0 "$pid" 2>/dev/null; then
            exit 1
        fi
        break
    fi
done

phase=waiting_for_ppu04
status "$phase"
ppu_idle() {
    local used busy
    IFS=, read -r used busy < <(
        /usr/local/cuda/bin/nvidia-smi --id=4 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
    )
    [[ $used =~ ^[[:space:]]*[0-9]+[[:space:]]*$ && $busy =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] &&
        ((used < 500 && busy == 0))
}
exec 9>"$project/datasets/.action_expert_ppu_4.lock"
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
export CUDA_VISIBLE_DEVICES=4
mkdir -p -- "$run/assets"
ln -s -- "$source_ckpt/assets" "$run/assets/$cfg"
python -u "$code/scripts/train_pytorch.py" "$cfg" \
    --exp-name "${run##*/}" --pytorch-weight-path "$source_ckpt" \
    --assets-base-dir "$run/assets" --checkpoint-base-dir "$checkpoints" --no-wandb-enabled
status "completed $checkpoints/$cfg/${run##*/}/2000"
