#!/usr/bin/env bash
# Wait for the bootstrap collection if present. Re-running is safe for verified rounds.
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$RUN"
exec 9>"$RUN/job.lock"
flock -w 3600 9 || exit 75
echo $$ > "$RUN/controller.pid"
sha256sum --quiet -c active.sha256
exec python -u "$RUN/loop/controller.py"
