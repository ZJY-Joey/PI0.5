#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source remote.env
exec 8>preflight.lock;flock -n 8

export CUDA_VISIBLE_DEVICES=''

python -u "$YELLOW_SCRIPTS/preflight.py"
sha256sum manifest.json openpi/src/openpi/training/{yellow_v3,config}.py openpi/scripts/train_pytorch.py >preflight.tmp
mv preflight.tmp preflight.ok
