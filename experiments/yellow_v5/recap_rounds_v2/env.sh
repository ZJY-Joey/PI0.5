#!/usr/bin/env bash
# Isolated code and datasets. The controller itself never initializes an accelerator.
export JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ "$JOB" == "${YELLOW_V5_RUN:?}/recap_rounds_v2" ]] || return 1
source "$JOB/../loop/env.sh" || return 1
[[ "$RUN/recap_rounds_v2" == "$JOB" ]] || return 1
export PYTHONPATH="$JOB/code/src:$JOB/code/packages/openpi-client/src:$JOB/code:$JOB:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
ulimit -Sn 16384
umask 077
cd "$RUN/sim"
