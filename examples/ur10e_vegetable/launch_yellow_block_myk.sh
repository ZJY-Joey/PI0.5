#!/usr/bin/env bash
set -eo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
project=/mnt/data/nas/B_zone_nas/mayukai/jiayi/pi05_ur10e_vegetable
baseline_config=pi05_ur10e_yellow_block_slot1_action_expert
dataset_name=ur10e_yellow_block_slot_20261210
raw="$project/data/$dataset_name/training_raw"
transfer_marker="$project/data/$dataset_name/TRANSFER_COMPLETE"
run_root="$project/runs/yellow_block_slot_20261210"
run_name=yellow-block-slot1-20261210
checkpoint_base="$run_root/checkpoints"
baseline_checkpoint="$checkpoint_base/$baseline_config/$run_name/4000"
baseline_final="$checkpoint_base/$baseline_config/$run_name/6000"
case "${1:-ppu06}" in
    ppu06)
        gpu=6
        config=pi05_ur10e_yellow_block_slot1_vlm_lora
        status_file="$run_root/status"
        launcher="$run_root/launcher"
        final_step=2000
        ;;
    ppu07)
        gpu=7
        config=pi05_ur10e_yellow_block_slot1_vlm_lora_from_base
        status_file="$run_root/ppu07.status"
        launcher="$run_root/ppu07"
        final_step=4000
        ;;
    *) printf 'Usage: %s [ppu06|ppu07]\n' "$0" >&2; exit 2 ;;
esac
final_checkpoint="$checkpoint_base/$config/$run_name/$final_step"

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
test -s "$base_weights/model.safetensors"
printf 'revision=%s physical_ppu=%s\n' "$(git rev-parse HEAD)" "$gpu"

if [[ -s "$final_checkpoint/model.safetensors" ]]; then
    write_status completed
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
        --raw "$raw" --output "$dataset"
fi
test -s "$dataset/COMPLETE"
cat "$dataset/summary.json"
python - "$dataset/summary.json" <<'PY'
import json
from pathlib import Path
import sys

splits = json.loads(Path(sys.argv[1]).read_text())["splits"]
if (splits["val"]["episodes"], splits["test"]["episodes"]) != (24, 24) or splits["train"]["episodes"] < 1:
    raise SystemExit("Expected 24 validation episodes, 24 test episodes, and a nonempty train split")
PY

compute_stats() {
    local config_name=$1 stats_path=$2
    if [[ ! -s "$stats_path" ]]; then
        CUDA_VISIBLE_DEVICES='' python -u "$repo/scripts/compute_norm_stats.py" --config-name "$config_name"
    fi
    test -s "$stats_path"
}

phase=normalization
write_status "$phase"
compute_stats "$baseline_config" "$stats"
if [[ "$gpu" == 7 ]]; then
    if [[ ! -L "$run_root/assets/$config" ]]; then
        ln -s -- "$baseline_config" "$run_root/assets/$config"
    fi
    test "$run_root/assets/$config/$dataset_name/train/norm_stats.json" -ef "$stats"
fi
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
if [[ "$gpu" == 6 ]]; then
    if [[ ! -s "$baseline_final/model.safetensors" ]]; then
        phase=training_action_expert_6000
        write_status "$phase"
        train "$baseline_config" "$base_weights"
    fi
    test -s "$baseline_final/model.safetensors"
    test -s "$baseline_final/metadata.pt"
    test -s "$baseline_checkpoint/model.safetensors"
    test -s "$baseline_checkpoint/metadata.pt"
    source_weights="$baseline_checkpoint"

    all_dataset_name="${dataset_name}_all"
    all_dataset="$HF_LEROBOT_HOME/$all_dataset_name"
    phase=exporting_all_train
    write_status "$phase"
    if [[ ! -s "$all_dataset/COMPLETE" ]]; then
        CUDA_VISIBLE_DEVICES='' python -u "$repo/examples/ur10e_vegetable/prepare_yellow_block.py" \
            --raw "$raw" --output "$all_dataset" --all-train
    fi
    test -s "$all_dataset/COMPLETE"
    cat "$all_dataset/summary.json"

    phase=normalization_all_train
    write_status "$phase"
    compute_stats "$config" "$run_root/assets/$config/$all_dataset_name/train/norm_stats.json"
fi
phase="training_lora_$final_step"
write_status "$phase"
train "$config" "$source_weights"
test -s "$final_checkpoint/model.safetensors"
write_status "completed $final_checkpoint"
