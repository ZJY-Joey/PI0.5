#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
REPO_ROOT="$TELEOP_ROOT"
CONFIG_FILE="$(realpath -m -- "${TRAINING_CAPTURE_CONFIG:-${REPO_ROOT}/config/training_capture.env}")"
cd "${REPO_ROOT}"

for config_file in config/teleop.env "${CONFIG_FILE}" config/gello.env; do
  if [[ -f "${config_file}" ]]; then
    set -a
    source "${config_file}"
    set +a
  fi
done

PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-python}}"
ROBOT_IP="${ROBOT_IP:-192.168.56.2}"
MAX_POSITION_DELTA="${MAX_POSITION_DELTA:-0.05}"
MAX_ANGULAR_DELTA="${MAX_ANGULAR_DELTA:-0.25}"
MAX_TARGET_STEP="${MAX_TARGET_STEP:-0.03}"
MAX_TARGET_SPEED="${MAX_TARGET_SPEED:-0.0}"
MAX_ANGULAR_STEP="${MAX_ANGULAR_STEP:-0.08}"
MAX_ANGULAR_SPEED="${MAX_ANGULAR_SPEED:-0.0}"
# A site-configured X boundary takes precedence in every mode. The slot
# operator can use the controller's envelope only for confirmed RECAP handoffs.
export PI05_RECAP_CONTROLLER_X=0
if [[ -n ${PI05_SLOT_TMUX_SESSION:-} && -n ${PI05_RECAP_DIR:-} && -z ${MAX_TCP_X:-} ]]; then
  export PI05_RECAP_CONTROLLER_X=1
  echo "黄块 RECAP 人工接管经确认后按 UR 安全配置及任务工作区检查 X，模型仍受固定 X 上限约束。"
fi
MAX_TCP_X="${MAX_TCP_X:--0.5}"
MAX_DOWNWARD_DELTA="${ROBOT_MAX_DOWNWARD_DELTA_M:-0.32}"
SPEED="${SPEED:-0.02}"
MAX_SPEED="${MAX_SPEED:-0.05}"
ACCELERATION="${ACCELERATION:-0.1}"
MAX_ACCELERATION="${MAX_ACCELERATION:-0.5}"
TRAINING_TELEMETRY_TOPIC="${TRAINING_TELEMETRY_TOPIC:-Training_Telemetry}"
TRAINING_TELEMETRY_RATE="${TRAINING_TELEMETRY_RATE:-30}"

# Inference launchers must not interrupt an existing controller session.
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--no-stop" ) ]]; then
  echo "用法：$0 [--no-stop]" >&2
  echo "机械臂初始化按键已统一移至 scripts/collect.sh。" >&2
  exit 2
fi

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "运行环境未激活：请先执行 mamba activate <env>" >&2
  exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "找不到 Python 命令：${PYTHON_BIN}" >&2
  exit 1
fi

# Resolve this checkout's backend even when the fast environment has master installed.
export PYTHONPATH="${REPO_ROOT}/robots/ur10e_rtde${PYTHONPATH:+:${PYTHONPATH}}"

INITIAL_JOINTS="${ROBOT_INITIAL_JOINTS_RAD:-}"
if [[ -z "${INITIAL_JOINTS}" || "${INITIAL_JOINTS}" == CONFIRM_* ]]; then
  echo "ROBOT_INITIAL_JOINTS_RAD 尚未配置，不能提供采集初始化服务。" >&2
  exit 1
fi
IFS=',' read -r -a initial_joint_values <<< "${INITIAL_JOINTS}"
if [[ ${#initial_joint_values[@]} -ne 6 ]]; then
  echo "ROBOT_INITIAL_JOINTS_RAD 必须是6个逗号分隔的关节角。" >&2
  exit 1
fi

echo "UR10e safety: speed=${SPEED}m/s, max_speed=${MAX_SPEED}m/s, acceleration=${ACCELERATION}m/s^2, max_acceleration=${MAX_ACCELERATION}m/s^2, max_position=${MAX_POSITION_DELTA}m, max_angle=${MAX_ANGULAR_DELTA}rad, max_step=${MAX_TARGET_STEP}m, max_target_speed=${MAX_TARGET_SPEED}m/s, max_angular_step=${MAX_ANGULAR_STEP}rad, max_angular_speed=${MAX_ANGULAR_SPEED}rad/s, max_tcp_x=${MAX_TCP_X}m, vision_pro_max_downward_delta=${MAX_DOWNWARD_DELTA}m"

if [[ $# -eq 0 ]]; then
  "${PYTHON_BIN}" -m ur_capture.stop_dashboard "${ROBOT_IP}"
fi

"${PYTHON_BIN}" -m teleop_ur10e_rtde.preflight \
  --robot-ip "${ROBOT_IP}" \
  --require-gripper

backend_args=(
  --robot-ip "${ROBOT_IP}"
  --topic Target_Pose
  --gripper-topic Gripper_Command
  --enable-gripper
  --speed "${SPEED}"
  --max-speed "${MAX_SPEED}"
  --acceleration "${ACCELERATION}"
  --max-acceleration "${MAX_ACCELERATION}"
  --max-position-delta "${MAX_POSITION_DELTA}"
  --max-angular-delta "${MAX_ANGULAR_DELTA}"
  --max-target-step "${MAX_TARGET_STEP}"
  --max-target-speed "${MAX_TARGET_SPEED}"
  --max-angular-step "${MAX_ANGULAR_STEP}"
  --max-angular-speed "${MAX_ANGULAR_SPEED}"
  --max-tcp-x "${MAX_TCP_X}"
  --max-downward-delta "${MAX_DOWNWARD_DELTA}"
  --stale-after 0.25
  --gripper-speed "${ROBOT_INITIAL_GRIPPER_SPEED:-0.5}"
  --gripper-force "${ROBOT_INITIAL_GRIPPER_FORCE:-0.5}"
  --gripper-deadband 0.05
  --gripper-min-interval 0.1
  --training-telemetry-topic "${TRAINING_TELEMETRY_TOPIC}"
  --training-telemetry-rate "${TRAINING_TELEMETRY_RATE}"
  --capture-init-service "${ROBOT_CAPTURE_INIT_SERVICE:-Initialize_Capture}"
  --initial-joints "${initial_joint_values[@]}"
  --initial-joint-speed "${ROBOT_INITIAL_JOINT_SPEED:-0.10}"
  --initial-joint-acceleration "${ROBOT_INITIAL_JOINT_ACCELERATION:-0.20}"
  --initial-max-joint-delta "${ROBOT_INITIAL_MAX_JOINT_DELTA_RAD:-1.0}"
  --initial-joint-tolerance "${ROBOT_INITIAL_JOINT_TOLERANCE_RAD:-0.015}"
  --initial-gripper-open-max-pos "${ROBOT_INITIAL_GRIPPER_OPEN_MAX_POS:-15}"
)
echo "UR 后端保持运行。采集时由 collect.sh 的 q 执行回位。"
exec "${PYTHON_BIN}" -m ur_capture.ros2_node "${backend_args[@]}"
