#!/usr/bin/env bash
# Run only in the isolated MYK value-model directory, leaving the DAgger workers alone.
set -eo pipefail
umask 077
here="$(realpath "$(dirname "$0")")"
[[ "$here" == "${YELLOW_V5_RUN:?}/recap_fit_v2" ]] || exit 1
source "$here/../recap_rounds_v2/env.sh"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH="$RUN/recap_value_v2:$PYTHONPATH"
ulimit -Sn 16384
[[ "$RUN/recap_fit_v2" == "$here" && ! -e "$here/STOP" ]] || exit 1
cd "$here"
exec ionice -c 3 nice -n 15 python -B -u follow.py
