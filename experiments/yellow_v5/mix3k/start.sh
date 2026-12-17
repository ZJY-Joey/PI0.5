#!/usr/bin/env bash
set -eo pipefail
umask 077
source "$(dirname "$0")/env.sh"
cd "$RUN"
[[ "$RUN" == "${YELLOW_V5_RUN:?}" && "$CUDA_VISIBLE_DEVICES" == "4,5,6,7" ]]
exec 9>"$RUN/job.lock"
flock -n 9 || exit 75
grep -Fqx "verified Mix 3k and 670 finite AdamW states" logs/seed-check.log
grep -Fqx "PREFLIGHT PASSED" logs/preflight.log
echo $$ > "$RUN/controller.pid"
exec python -B -u "$RUN/dagger_pipeline/through_8000.py"
