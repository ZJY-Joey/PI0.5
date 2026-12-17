#!/usr/bin/env bash
# Run only in MYK's dedicated subdirectory. Never acquire the training lock.
set -eo pipefail
umask 077
here="$(realpath "$(dirname "$0")")"
[[ "$here" == "${YELLOW_V5_RUN:?}/recap_value_v2" ]] || exit 1
source "$here/../recap_rounds_v2/env.sh"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ "$RUN/recap_value_v2" == "$here" && ! -e "$here/STOP" ]] || exit 1
exec ionice -c 3 nice -n 10 python -B -u "$here/watch.py" --run "$RUN" --watch
