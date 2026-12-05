#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
cd "$TELEOP_ROOT"
if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "请先执行 mamba activate fast" >&2
  exit 1
fi
if [[ -f config/training_capture.env ]]; then
  source config/training_capture.env
fi
exec "${PYTHON_BIN:-python}" -m ur_capture.publish_gello \
  --telemetry-topic "${TRAINING_TELEMETRY_TOPIC:-Training_Telemetry}" \
  --init-service "${ROBOT_CAPTURE_INIT_SERVICE:-Initialize_Capture}" "$@"
