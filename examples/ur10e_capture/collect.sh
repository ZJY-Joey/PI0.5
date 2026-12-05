#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"

REPO_ROOT="$TELEOP_ROOT"
CONFIG_FILE="${TRAINING_CAPTURE_CONFIG:-${REPO_ROOT}/config/training_capture.env}"

usage() {
  echo "用法：$0 <task> <object> [--teleop avp|gello] [--data-root <目录>]"
}
if [[ "$#" -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
  usage
  exit 0
fi
if [[ "$#" -lt 2 ]]; then
  usage >&2
  exit 2
fi
if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "缺少 ${CONFIG_FILE}；先复制并填写 config/training_capture.env.example。" >&2
  exit 1
fi
if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "运行环境未激活：请先执行 mamba activate fast" >&2
  exit 1
fi

set -a
source "${CONFIG_FILE}"
set +a
task="$1"
object="$2"
shift 2
teleop=gello
while (( $# )); do
  if [[ -z "${2:-}" ]]; then usage >&2; exit 2; fi
  case "$1" in
    --data-root)
      TRAINING_DATA_DIR="$(realpath -m -- "$2")"
      export TRAINING_DATA_DIR
      ;;
    --teleop)
      case "$2" in avp|gello) teleop="$2" ;; *) usage >&2; exit 2 ;; esac
      ;;
    *) usage >&2; exit 2 ;;
  esac
  shift 2
done
source "${TELEOP_ROOT}/scripts/lib/training_storage.sh"
resolve_training_storage "${REPO_ROOT}"
print_training_storage

cd "${REPO_ROOT}"
exec python -m ur_capture.collect_training_session \
  "$task" "$object" --teleop "$teleop" \
  --init-service "${ROBOT_CAPTURE_INIT_SERVICE:-Initialize_Capture}" \
  --telemetry-topic "${TRAINING_TELEMETRY_TOPIC:-Training_Telemetry}"
