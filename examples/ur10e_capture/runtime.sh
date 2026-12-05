#!/usr/bin/env bash
# Shared by the pi0.5 launchers. Resolve the physical path when invoked via datasets/.
CAPTURE_DIR="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TELEOP_ROOT="${TELEOP_ROOT:-$HOME/code/teleopration}"
if [[ ! -f "$TELEOP_ROOT/scripts/lib/training_storage.sh" ]]; then
  echo "找不到遥操作基础仓库，请设置 TELEOP_ROOT。" >&2
  exit 1
fi
export PYTHONPATH="$CAPTURE_DIR:$TELEOP_ROOT:$TELEOP_ROOT/robots/ur10e_rtde${PYTHONPATH:+:$PYTHONPATH}"
