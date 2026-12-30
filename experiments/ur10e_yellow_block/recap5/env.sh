#!/bin/bash
set -euo pipefail
umask 077
export ROOT=/mnt/nvme0/joey-atec/recap5-20261228
export DEMOS=/mnt/nvme0/joey-atec/v2-teleop220-6k-20261223-2135-105
export REF=/mnt/nvme0/joey-atec/ur10e_pi05_rtc_full200
export PARENT="$DEMOS/checkpoints/pi05_ur10e_yellow_block_slot1_rtc_full76_vlm_lora_from_base/${DEMOS##*/}/6000"
[[ $(hostname -s) == ubuntu-System-Product-Name && $(id -un) == joey ]]
[[ $(findmnt -rn -T "$ROOT" -o TARGET,UUID,FSTYPE) == "/mnt/nvme0 ac16461a-e2f4-4f8f-99fe-88657faa4e4d ext4" ]]
cd "$ROOT"
test "$(pwd -P)" = "$ROOT"
export RUN_DIR="$ROOT/input"
export HOME="$ROOT/home" TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/cache"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
export VIRTUAL_ENV=$REF/venv PATH=$REF/venv/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONPATH="$ROOT/code:$ROOT/input:$ROOT/repo/src:$ROOT/repo/packages/openpi-client/src:$ROOT/repo:$DEMOS/local_overlay"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export JAX_PLATFORMS=cpu OPENPI_DATA_HOME="$DEMOS/cache/openpi" TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=''
export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
unset PYTHONOPTIMIZE
