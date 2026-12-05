#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"

REPO_ROOT="$TELEOP_ROOT"
CONFIG_FILE="${TRAINING_CAPTURE_CONFIG:-${REPO_ROOT}/config/training_capture.env}"

if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "缺少 ${CONFIG_FILE}；先复制 config/training_capture.env.example。" >&2
  exit 1
fi
set -a
source "${CONFIG_FILE}"
set +a
source "${TELEOP_ROOT}/scripts/lib/training_storage.sh"
resolve_training_storage "${REPO_ROOT}"

# This wrapper is intentionally private to collect.sh. The collection console
# is what requests backend initialization and establishes capture_init_state=ready.
if [[ "${COLLECT_MANAGED_RECORDING:-0}" != "1" ]]; then
  echo "record_training_episode.sh 是 collect.sh 的内部录制器，不能直接启动。" >&2
  echo "请使用：./scripts/collect.sh <task> <object>，先按 q 初始化，再按 r 录制。" >&2
  exit 2
fi

is_auto_identity() {
  local value="${1:-}"
  [[ -z "${value}" || "${value}" == "AUTO" || "${value}" == "auto" || "${value}" == CONFIRM_* ]]
}

default_operator() {
  local git_identity
  git_identity="$(git -C "${REPO_ROOT}" config --get user.name 2>/dev/null || true)"
  if [[ -n "${git_identity}" ]]; then
    printf '%s\n' "${git_identity}"
  else
    id -un
  fi
}

if is_auto_identity "${OPERATOR:-}"; then
  OPERATOR="$(default_operator)"
fi
if is_auto_identity "${SESSION:-}"; then
  SESSION="${COLLECTION_SESSION:-$(date +%Y%m%d_%H%M%S)}"
fi

required=(OPST_SERIAL WRIST_SERIAL CAPTURE_WIDTH CAPTURE_HEIGHT CAPTURE_FPS OPST_CALIBRATION OPERATOR SESSION)
for name in "${required[@]}"; do
  value="${!name:-}"
  if [[ -z "${value}" ]]; then
    echo "${name} 尚未确认：${value:-<empty>}" >&2
    exit 1
  fi
done
if [[ $# -lt 2 ]]; then
  echo "内部用法：$0 <task> <object> [额外录制器参数]" >&2
  exit 2
fi
TASK="$1"
OBJECT_NAME="$2"
shift 2

echo "Capture identity: operator=${OPERATOR} session=${SESSION}"
print_training_storage

cd "${REPO_ROOT}"
args=(
  --opst-serial "${OPST_SERIAL}"
  --wrist-serial "${WRIST_SERIAL}"
  --capture-width "${CAPTURE_WIDTH}"
  --capture-height "${CAPTURE_HEIGHT}"
  --capture-fps "${CAPTURE_FPS}"
  --training-contract-fps "${TRAINING_CONTRACT_FPS:-${CAPTURE_FPS}}"
  --max-camera-skew-ms "${MAX_CAMERA_SKEW_MS:-20}"
  --camera-pair-timeout-ms "${CAMERA_PAIR_TIMEOUT_MS:-50}"
  --camera-service-host "${CAMERA_SERVICE_HOST:-127.0.0.1}"
  --camera-service-port "${CAMERA_SERVICE_PORT:-8023}"
  --camera-service-authkey "${CAMERA_SERVICE_AUTHKEY:-teleoperation-camera-v1}"
  --camera-service-connect-timeout "${CAMERA_SERVICE_CONNECT_TIMEOUT_SEC:-5}"
  --output-root "${TRAINING_RAW_ROOT:-recordings/training_raw}"
  --task "${TASK}"
  --object "${OBJECT_NAME}"
  --operator "${OPERATOR}"
  --session "${SESSION:-}"
  --opst-calibration "${OPST_CALIBRATION}"
  --telemetry-topic "${TRAINING_TELEMETRY_TOPIC:-Training_Telemetry}"
)
if [[ -n "${ROBOT_INITIAL_JOINTS_RAD:-}" && "${ROBOT_INITIAL_JOINTS_RAD}" != CONFIRM_* ]]; then
  IFS=',' read -r -a initial_joint_values <<< "${ROBOT_INITIAL_JOINTS_RAD}"
  if [[ ${#initial_joint_values[@]} -ne 6 ]]; then
    echo "ROBOT_INITIAL_JOINTS_RAD 必须是6个逗号分隔的关节角。" >&2
    exit 1
  fi
  args+=(
    --required-start-joints "${initial_joint_values[@]}"
    --start-joint-tolerance-rad "${ROBOT_INITIAL_JOINT_TOLERANCE_RAD:-0.015}"
    --start-gripper-open-min "${ROBOT_INITIAL_GRIPPER_OPEN_MIN:-0.88}"
  )
fi
if [[ -n "${WRIST_CALIBRATION:-}" ]]; then
  args+=(--wrist-calibration "${WRIST_CALIBRATION}")
fi
if [[ -n "${OPST_EXPOSURE_US:-}" ]]; then args+=(--opst-exposure-us "${OPST_EXPOSURE_US}"); fi
if [[ -n "${OPST_GAIN:-}" ]]; then args+=(--opst-gain "${OPST_GAIN}"); fi
if [[ -n "${OPST_WHITE_BALANCE:-}" ]]; then args+=(--opst-white-balance "${OPST_WHITE_BALANCE}"); fi
if [[ -n "${WRIST_EXPOSURE_US:-}" ]]; then args+=(--wrist-exposure-us "${WRIST_EXPOSURE_US}"); fi
if [[ -n "${WRIST_GAIN:-}" ]]; then args+=(--wrist-gain "${WRIST_GAIN}"); fi
if [[ -n "${WRIST_WHITE_BALANCE:-}" ]]; then args+=(--wrist-white-balance "${WRIST_WHITE_BALANCE}"); fi
"${PYTHON_BIN:-python}" -m ur_capture.record_training_episode "${args[@]}" "$@"
