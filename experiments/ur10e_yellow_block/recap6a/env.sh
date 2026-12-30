#!/bin/bash
set -euo pipefail
umask 077
export ROOT=/home/dekc/outputs/recap6a-20261230
export SOURCE=/home/dekc/outputs/recap-view220-20261224
export PARENT=/home/dekc/outputs/recap-overnight-20261224/parent3
export REF=/home/dekc/code/ur10e_pi05_rtc_full200_3090_20261223
export OVERLAY=/home/dekc/code/v2-full200-joint-6k-20261222-1750-3090/overlay
export BASE=/mnt/data/dekc/foundation_suffix_adapters_20261111/pi05_fallback_3090
[[ $(hostname -s) == ubuntu-3090 && $(id -un) == dekc ]]
[[ $(findmnt -rn -T "$ROOT" -o TARGET,UUID,FSTYPE) == "/ a7fef090-9563-4c50-9fbb-1ae80fdf277e ext4" ]]
[[ $(findmnt -rn -T "$BASE" -o TARGET,UUID,FSTYPE) == "/mnt/data e92415ea-0b33-4b4e-862d-7ed8d33aa365 ext4" ]]
cd "$ROOT"
test "$(pwd -P)" = "$ROOT"
export DEMOS="$ROOT/demos" RUN_DIR="$ROOT/clean/input"
export HOME="$ROOT/home" TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/cache"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
export VIRTUAL_ENV=$BASE/envs/openpi PATH=$BASE/envs/openpi/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONPATH="$ROOT/code:$RUN_DIR:$ROOT/repo/src:$ROOT/repo/packages/openpi-client/src:$ROOT/repo:$OVERLAY"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export JAX_PLATFORMS=cpu OPENPI_DATA_HOME="$BASE/openpi_cache" TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=''
export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
unset PYTHONOPTIMIZE
