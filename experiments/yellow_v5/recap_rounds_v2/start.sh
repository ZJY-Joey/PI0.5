#!/usr/bin/env bash
set -eo pipefail
umask 077
here="$(realpath "$(dirname "$0")")"
source "$here/env.sh"
[[ "$here" == "$JOB" && ! -f "$JOB/STOP" && ! -e "$JOB/results.json" ]]
(cd "$JOB" && sha256sum --quiet -c pipeline.sha256)
exec python -B -u "$JOB/chain.py"
