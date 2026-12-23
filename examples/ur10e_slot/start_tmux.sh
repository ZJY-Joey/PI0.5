#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
script="$script_dir/start_tmux.sh"
repo="$(cd -- "$script_dir/../.." && pwd -P)"
session="${PI05_SLOT_TMUX_SESSION:-pi05-ur10e-slot}"
robot_ip="${ROBOT_IP:-192.168.56.2}"

v3_checkpoint_root='/media/changan/RTL9210C/pi0.5微调权重/黄块训练-v3'
default_checkpoint_name='ppu06-sim-8000-best'
default_prompt='Insert the yellow block into the first slot of the tray.'

rtc_version="${PI05_RTC_VERSION:-}"
checkpoint_name="${PI05_CHECKPOINT_NAME:-$default_checkpoint_name}"
checkpoint="${PI05_CHECKPOINT:-}"
policy_config="${PI05_POLICY_CONFIG:-}"
max_steps="${PI05_MAX_STEPS:-900}"
prompt="${PI05_PROMPT:-$default_prompt}"

detect_checkpoint_meta() {
    local ckpt_dir="$1"
    local meta_file="$ckpt_dir/metadata.pt"
    [[ -f $meta_file ]] || return 0
    UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/home/changan/code/PI0.5/examples/ur10e_slot/.venv}" \
        "$repo/run-python" - "$meta_file" <<'PY' 2>/dev/null || true
import sys
import torch

meta = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
cfg = meta.get("config", {}) if isinstance(meta, dict) else {}
name = cfg.get("name", "") if isinstance(cfg, dict) else ""
model = cfg.get("model", {}) if isinstance(cfg, dict) else {}
max_delay = int(model.get("rtc_training_max_delay", 0) or 0) if isinstance(model, dict) else 0
rtc = "v2" if max_delay > 0 else "v1"
print(f"{name}|{rtc}")
PY
}

resolve_defaults() {
    checkpoint="${checkpoint:-$v3_checkpoint_root/$checkpoint_name}"
    if [[ -z $policy_config || -z $rtc_version ]]; then
        local detected detected_cfg detected_rtc
        detected="$(detect_checkpoint_meta "$checkpoint")"
        IFS='|' read -r detected_cfg detected_rtc <<< "$detected"
        policy_config="${policy_config:-${detected_cfg:-pi05_ur10e_yellow_v3_sim}}"
        rtc_version="${rtc_version:-${detected_rtc:-v2}}"
    fi
    case "$rtc_version" in
        v2|v1) ;;
        *)
            printf '不支持的 RTC 版本：%s（仅支持 v2 或 v1）\n' "$rtc_version" >&2
            exit 2
            ;;
    esac
}

usage() {
    cat <<EOF
用法：$script [--name DIRNAME] [--checkpoint DIR] [--config NAME] [--prompt TEXT] [--rtc-version v2|v1] [--max-steps N] [--detach] | --quit

黄色方块插槽任务 OpenPI RTC 真机推理四窗格启动器（默认使用黄块训练-v3）：
  checkpoint:  $v3_checkpoint_root/$default_checkpoint_name（可用 --name 快速选择同目录权重）
  config:      自动从权重 metadata.pt 识别（如 pi05_ur10e_yellow_v3_sim / pi05_ur10e_yellow_v3_mix）
  prompt:      $default_prompt
  rtc_version: 自动按权重识别（RTC 权重用 v2，非 RTC 权重用 v1）
  max_steps:   $max_steps（30 Hz 下约 30 s；设为 0 表示不限制）

示例：
  # 默认启动黄块 V3 sim 8000 best
  $script

  # 快速切换黄块 V3 目录内其他权重（自动匹配 sim / mix 配置）
  $script --name ppu06-sim-5000
  $script --name ppu06-sim-7000
  $script --name ppu07-mix-1500
  $script --name ppu07-mix-5000

  # 指定任意 OpenPI 黄块权重目录
  $script --checkpoint '/media/changan/RTL9210C/pi0.5微调权重/myk-PPU04-07-20261211/PPU07/YellowBlock-LoRA-fromBase/4000'
EOF
}

validate_checkpoint() {
    if [[ ! -f "$checkpoint/model.safetensors" ]]; then
        printf '未找到权重文件：%s/model.safetensors\n' "$checkpoint" >&2
        if [[ -d "$v3_checkpoint_root" ]]; then
            printf '可用黄块 V3 权重目录（%s）：\n' "$v3_checkpoint_root" >&2
            ls -1 "$v3_checkpoint_root" >&2 || true
        fi
        exit 1
    fi
}

load_robot_environment() {
    set +u
    source /opt/ros/humble/setup.bash
    source /home/changan/miniforge3/etc/profile.d/conda.sh
    conda activate fast
    set -u
}

source "$repo/examples/ur10e_common/tmux.sh"
window_name=slot
session_var=PI05_SLOT_TMUX_SESSION
robot_env=(ROBOT_IP="$robot_ip")
busy_message='已有相机或模型服务占用 8023/8765。请先关闭旧会话再启动（例如 tmux kill-session -t pi05-ur10e）。'

warn_reuse() {
    printf '警告：tmux 会话 %s 已存在，将直接复用原会话。若需切换权重，可在回位窗格按空格→s，或先运行 %s --quit 再重新启动。\n' "$session" "$script" >&2
}

select_checkpoint() {
    if (( $# < 2 )); then
        printf '参数 %s 需要一个权重子目录名（如 ppu06-sim-8000-best / ppu07-mix-5000）\n' "$1" >&2
        exit 2
    fi
    checkpoint_name="$2"
    checkpoint="$v3_checkpoint_root/$checkpoint_name"
}

run_pane() {
    case "$1" in
        camera)
            load_robot_environment
            exec ./examples/ur10e_capture/start_camera_service.sh
            ;;
        model)
            resolve_defaults
            validate_checkpoint
            export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/home/changan/code/PI0.5/examples/ur10e_slot/.venv}"
            export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4
            rtc_args=()
            if [[ $rtc_version == v2 ]]; then
                rtc_args=(--rtc-denoise-steps "${PI05_RTC_DENOISE_STEPS:-10}")
            fi
            printf '启动黄块 OpenPI RTC %s 推理服务:\n  config:     %s\n  checkpoint: %s\n' "${rtc_version^^}" "$policy_config" "$checkpoint"
            exec ./run-python scripts/serve_policy.py --port 8765 --rtc --rtc-version "$rtc_version" "${rtc_args[@]}" policy:checkpoint \
                --policy.config="$policy_config" --policy.dir="$checkpoint"
            ;;
        backend)
            load_robot_environment
            export PI05_SLOT_HOMING=1
            stop_ur_dashboard
            exec ./examples/ur10e_capture/start_ur10e_backend.sh
            ;;
        rollout)
            load_robot_environment
            resolve_defaults
            export PI05_PANE_LAUNCHER="$script" PI05_SLOT_TMUX_SESSION="$session" ROBOT_IP="$robot_ip"
            export PI05_RTC_VERSION="$rtc_version" PI05_CHECKPOINT="$checkpoint" PI05_POLICY_CONFIG="$policy_config" PI05_MAX_STEPS="$max_steps" PI05_PROMPT="$prompt"
            export PYTHONPATH="$repo/.venv/ur10e-client-deps:$repo/src:$repo/packages/openpi-client/src:/home/changan/code/teleopration-gello${PYTHONPATH:+:$PYTHONPATH}"
            printf '当前权重：%s（config=%s, rtc=%s）\n' "$checkpoint" "$policy_config" "$rtc_version"
            printf '当前 prompt：%s\n' "$prompt"
            wait_for_services
            exec python examples/ur10e_basket/manual_chunk_ur10e.py robot --direct --rtc --init-first --max-steps "$max_steps" --prompt "$prompt"
            ;;
        *)
            printf '%s\n' "未知窗格：$1" >&2
            exit 2
            ;;
    esac
}

switch_checkpoint() {
    if (( $# < 2 )); then
        printf '参数 --switch-checkpoint 需要一个权重目录路径\n' >&2
        exit 2
    fi
    checkpoint="$2"
    # Re-detect matching config and RTC version from the newly selected checkpoint's metadata.pt.
    policy_config=""
    rtc_version=""
    resolve_defaults
    validate_checkpoint
    local model_pane
    model_pane="$(find_model_pane)"
    printf '正在切换权重并重载模型窗格（%s）：\n  checkpoint: %s\n  config:     %s\n  rtc:        %s\n' \
        "$model_pane" "$checkpoint" "$policy_config" "$rtc_version"
    tmux set-option -p -t "$model_pane" @slot_title "OpenPI RTC ${rtc_version^^}"
    reload_model_and_rollout "$model_pane" PI05_PROMPT="$prompt" PI05_SLOT_TMUX_SESSION="$session" ROBOT_IP="$robot_ip"
}

launch_tmux "$@"
