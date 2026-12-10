#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "用法：$0 [<task> <object>] [--prompt <任务描述>] [--teleop avp|gello] [--data-root <目录>]"
  echo "默认使用 GELLO，任务为把黄色长方块依次放入空槽。"
  exit 0
fi

if (( $# == 0 )) || [[ "$1" == --* ]]; then
  set -- place_yellow_block_in_empty_slot yellow_rectangular_block --teleop gello \
    --prompt "Put a yellow block into an empty slot in the tray." "$@"
else
  if (( $# < 2 )); then
    echo "自定义任务需提供 <task> 和 <object>，可用 --help 查看用法。" >&2
    exit 2
  fi
  task="$1"
  object="$2"
  shift 2
  set -- "$task" "$object" --teleop gello "$@"
fi

REPO_ROOT="$TELEOP_ROOT"
CONFIG_FILE="$(realpath -m -- "${TRAINING_CAPTURE_CONFIG:-${REPO_ROOT}/config/training_capture.env}")"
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
export TRAINING_CAPTURE_CONFIG="$CONFIG_FILE"
task="$1"
object="$2"
shift 2
teleop=avp
prompt_args=()
while (( $# )); do
  case "${1}:${2:-}" in
    --teleop:avp|--teleop:gello)
      teleop="$2"
      ;;
    --data-root:?*)
      # Resolve relative command-line paths before changing to the repository.
      TRAINING_DATA_DIR="$(realpath -m -- "$2")"
      export TRAINING_DATA_DIR
      ;;
    --prompt:?*)
      prompt_args=(--prompt "$2")
      ;;
    *)
      echo "无效或缺少值的采集参数：$1" >&2
      exit 2
      ;;
  esac
  shift 2
done
source "${TELEOP_ROOT}/scripts/lib/training_storage.sh"
resolve_training_storage "${REPO_ROOT}"
print_training_storage

cd "${REPO_ROOT}"
exec "${PYTHON_BIN:-python}" -m ur_capture.collect_training_session \
  "$task" "$object" --teleop "$teleop" "${prompt_args[@]}" \
  --init-service "${ROBOT_CAPTURE_INIT_SERVICE:-Initialize_Capture}" \
  --telemetry-topic "${TRAINING_TELEMETRY_TOPIC:-Training_Telemetry}"
