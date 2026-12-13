#!/usr/bin/env bash
set -eo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
project=/mnt/data/nas/B_zone_nas/mayukai/jiayi/pi05_ur10e_vegetable
config_prefix=pi05_ur10e_yellow_block_slot1_rtc_52_12_12
baseline_config="${config_prefix}_action_expert"
capture_name=ur10e_yellow_block_slot_20261210
dataset_name="${capture_name}_rtc_52_12_12"
raw="$project/data/$capture_name/training_raw"
transfer_marker="$project/data/$capture_name/TRANSFER_COMPLETE"
run_root="$project/runs/yellow_block_slot_20261210_rtc_52_12_12"
run_name=yellow-block-slot1-rtc-52-12-12
case "${1:-ppu04}" in
    ppu04)
        gpu=4
        config="${config_prefix}_vlm_lora"
        status_file="$run_root/status"
        launcher="$run_root/launcher"
        final_step=2000
        ;;
    ppu05)
        gpu=5
        config="${config_prefix}_vlm_lora_from_base"
        status_file="$run_root/ppu05.status"
        launcher="$run_root/ppu05"
        final_step=4000
        ;;
    *) printf 'Usage: %s [ppu04|ppu05]\n' "$0" >&2; exit 2 ;;
esac

mkdir -p -- "$run_root"
exec 8>"$launcher.lock"
flock -n 8
exec >>"$launcher.log" 2>&1

write_status() {
    printf '%s\t%s\n' "$(date -Is)" "$1" > "$status_file.next"
    mv -f -- "$status_file.next" "$status_file"
}

finish() {
    local result=$?
    if (( result )); then
        write_status "failed: $phase (exit $result)"
    fi
}

phase=initializing
trap finish EXIT
write_status "$phase"
cd "$run_root"
source "$project/environment/activate-pi05.sh"
export PYTHONPATH="$repo/src:$repo/packages/openpi-client/src"
export HF_LEROBOT_HOME="$project/datasets"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
dataset="$HF_LEROBOT_HOME/$dataset_name"
stats="$run_root/assets/$baseline_config/$dataset_name/train/norm_stats.json"
base_weights="$PI05_STORAGE/cache/openpi/openpi-assets/checkpoints/pi05_base_torch"
checkpoint_base="$PI05_STORAGE/outputs/ur10e_vegetable/$dataset_name"
baseline_checkpoint="$checkpoint_base/$baseline_config/$run_name/2000"
baseline_final="$checkpoint_base/$baseline_config/$run_name/4000"
final_checkpoint="$checkpoint_base/$config/$run_name/$final_step"
test -s "$base_weights/model.safetensors"
revision=$(git -C "$repo" rev-parse HEAD)
printf 'revision=%s physical_ppu=%s\n' "$revision" "$gpu"

if [[ -s "$final_checkpoint/model.safetensors" ]]; then
    write_status "completed $final_checkpoint"
    exit 0
fi

phase=waiting_for_transfer
write_status "$phase"
printf 'Waiting for transfer completion marker: %s\n' "$transfer_marker"
while [[ ! -f "$transfer_marker" ]]; do
    sleep 30
done

phase=waiting_for_dataset
write_status "$phase"
exec 7>"$run_root/dataset.lock"
flock 7
if [[ ! -s "$dataset/COMPLETE" ]]; then
    phase=exporting
    write_status "$phase"
    CUDA_VISIBLE_DEVICES='' python -u "$repo/examples/ur10e_vegetable/prepare_yellow_block.py" \
        --raw "$raw" --output "$dataset" --config-name "$baseline_config" --holdout-size 12
fi
test -s "$dataset/COMPLETE"
cat "$dataset/summary.json"
python - "$dataset/summary.json" <<'PY'
import json
from pathlib import Path
import sys

splits = json.loads(Path(sys.argv[1]).read_text())["splits"]
if {name: row["episodes"] for name, row in splits.items()} != {"train": 52, "val": 12, "test": 12}:
    raise SystemExit("Expected exactly 52 train, 12 validation, and 12 test episodes")
PY

phase=normalization
write_status "$phase"
if [[ ! -s "$stats" ]]; then
    CUDA_VISIBLE_DEVICES='' python -u "$repo/scripts/compute_norm_stats.py" --config-name "$baseline_config"
fi
test -s "$stats"
if [[ ! -L "$run_root/assets/$config" ]]; then
    ln -s -- "$baseline_config" "$run_root/assets/$config"
fi
test "$run_root/assets/$config/$dataset_name/train/norm_stats.json" -ef "$stats"
exec 7>&-

phase="waiting_for_ppu0$gpu"
write_status "$phase"
exec 9>"$project/datasets/.action_expert_ppu_${gpu}.lock"
smi=$(command -v nvidia-smi || printf '%s\n' /usr/local/cuda/bin/nvidia-smi)
while true; do
    if flock -n 9; then
        reading=$("$smi" --id="$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
        IFS=, read -r used utilization <<< "$reading"
        if (( used < 500 && utilization == 0 )); then
            break
        fi
        flock -u 9
    fi
    sleep 30
done
export CUDA_VISIBLE_DEVICES="$gpu"
phase="ppu0${gpu}_preflight"
write_status "$phase"
python - <<'PY'
import torch

assert torch.cuda.device_count() == 1
torch.manual_seed(42)
x = torch.randn(8, 8, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
print(f"PPU witness: {torch.cuda.get_device_name(0)}")
PY

train() {
    local config_name=$1 weights=$2 checkpoint
    local -a resume=()
    for checkpoint in "$checkpoint_base/$config_name/$run_name"/[0-9]*; do
        if [[ -s "$checkpoint/model.safetensors" && -s "$checkpoint/optimizer.pt" ]]; then
            resume=(--resume)
            break
        fi
    done
    python -u "$repo/scripts/train_pytorch.py" "$config_name" --exp-name "$run_name" \
        --pytorch-weight-path "$weights" --checkpoint-base-dir "$checkpoint_base" --no-wandb-enabled "${resume[@]}"
}

source_weights="$base_weights"
if [[ "$gpu" == 4 ]]; then
    if [[ ! -s "$baseline_final/model.safetensors" ]]; then
        phase=training_action_expert_4000
        write_status "$phase"
        train "$baseline_config" "$base_weights"
    fi
    test -s "$baseline_final/model.safetensors"
    test -s "$baseline_final/metadata.pt"
    test -s "$baseline_checkpoint/model.safetensors"
    test -s "$baseline_checkpoint/metadata.pt"
    source_weights="$baseline_checkpoint"
fi
phase="training_lora_$final_step"
write_status "$phase"
train "$config" "$source_weights"
test -s "$final_checkpoint/model.safetensors"
write_status "completed $final_checkpoint"
