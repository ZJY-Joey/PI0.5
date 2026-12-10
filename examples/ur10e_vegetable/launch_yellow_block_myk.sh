#!/usr/bin/env bash
set -eo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
project=/mnt/data/nas/B_zone_nas/mayukai/jiayi/pi05_ur10e_vegetable
config=pi05_ur10e_yellow_block_slot1_action_expert
dataset_name=ur10e_yellow_block_slot_20261210
raw="$project/data/$dataset_name/training_raw"
transfer_marker="$project/data/$dataset_name/TRANSFER_COMPLETE"
run_root="$project/runs/yellow_block_slot_20261210"
run_name=yellow-block-slot1-20261210
checkpoint_base="$run_root/checkpoints"
final_checkpoint="$checkpoint_base/$config/$run_name/2000"
gpu=5

mkdir -p -- "$run_root"
exec 8>"$run_root/launcher.lock"
flock -n 8
exec >>"$run_root/launcher.log" 2>&1

write_status() {
    printf '%s\t%s\n' "$(date -Is)" "$1" > "$run_root/status.next"
    mv -f -- "$run_root/status.next" "$run_root/status"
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
cd "$repo"
source "$project/environment/activate-pi05.sh"
export PYTHONPATH="$repo/src:$repo/packages/openpi-client/src"
export HF_LEROBOT_HOME="$project/datasets"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
dataset="$HF_LEROBOT_HOME/$dataset_name"
stats="$repo/assets/$config/$dataset_name/train/norm_stats.json"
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

if [[ ! -s "$dataset/COMPLETE" ]]; then
    phase=exporting
    write_status "$phase"
    CUDA_VISIBLE_DEVICES='' python -u examples/ur10e_vegetable/prepare_yellow_block.py \
        --raw "$raw" --output "$dataset"
fi
test -s "$dataset/COMPLETE"
cat "$dataset/summary.json"

phase=normalization
write_status "$phase"
if [[ ! -s "$stats" ]]; then
    CUDA_VISIBLE_DEVICES='' python -u scripts/compute_norm_stats.py --config-name "$config"
fi
test -s "$stats"

phase=waiting_for_ppu05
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
phase=ppu05_preflight
write_status "$phase"
python - <<'PY'
import torch

assert torch.cuda.device_count() == 1
torch.manual_seed(42)
x = torch.randn(8, 8, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
print(f"PPU witness: {torch.cuda.get_device_name(0)}")
PY

phase=training
write_status "$phase"
python -u scripts/train_pytorch.py "$config" --exp-name "$run_name" \
    --pytorch-weight-path "$base_weights" --checkpoint-base-dir "$checkpoint_base" --no-wandb-enabled
test -s "$final_checkpoint/model.safetensors"
write_status completed
