#!/usr/bin/env bash
# Shared by the pi0.5 launchers. Resolve the physical path when invoked via datasets/.
CAPTURE_DIR="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TELEOP_ROOT="${TELEOP_ROOT:-$HOME/code/teleopration-gello}"
if [[ ! -x "$TELEOP_ROOT/scripts/start_gello_to_ur.sh" ]]; then
  echo "找不到 feature/gello-teleop 工作区，请将 TELEOP_ROOT 指向该工作区。" >&2
  exit 1
fi
export PYTHONPATH="$CAPTURE_DIR:$TELEOP_ROOT:$TELEOP_ROOT/robots/ur10e_rtde${PYTHONPATH:+:$PYTHONPATH}"
