#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"

exec "$TELEOP_ROOT/scripts/start_gello_to_ur.sh" "$@"
