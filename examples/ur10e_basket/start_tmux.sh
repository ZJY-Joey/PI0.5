#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
script="$script_dir/start_tmux.sh"
repo="$(cd -- "$script_dir/../.." && pwd -P)"
session="${PI05_TMUX_SESSION:-pi05-ur10e}"
robot_ip="${ROBOT_IP:-192.168.56.2}"

v2_checkpoint_root='/media/changan/RTL9210C/pi0.5微调权重/pi05-all157-rtc-action-expert-20261209T155326Z'
v1_default_checkpoint='/media/changan/RTL9210C/pi0.5微调权重/pi05-stage1-action-expert-20261208T153205Z/5000'

rtc_version="${PI05_RTC_VERSION:-v2}"
checkpoint_step="${PI05_CHECKPOINT_STEP:-20000}"
checkpoint="${PI05_CHECKPOINT:-}"
policy_config="${PI05_POLICY_CONFIG:-}"
max_steps="${PI05_MAX_STEPS:-900}"
prompt="${PI05_PROMPT:-}"

resolve_defaults() {
    case "$rtc_version" in
        v2)
            checkpoint="${checkpoint:-$v2_checkpoint_root/$checkpoint_step}"
            policy_config="${policy_config:-pi05_ur10e_vegetable_all157_action_expert_rtc}"
            ;;
        v1)
            checkpoint="${checkpoint:-$v1_default_checkpoint}"
            policy_config="${policy_config:-pi05_ur10e_vegetable_stage1_action_expert}"
            ;;
        *)
            printf '不支持的 RTC 版本：%s（仅支持 v2 或 v1）\n' "$rtc_version" >&2
            exit 2
            ;;
    esac
}

usage() {
    cat <<EOF
用法：$script [--rtc-version v2|v1] [--step 10000|15000|20000] [--checkpoint DIR] [--config NAME] [--prompt TEXT] [--max-steps N] [--detach] | --quit

默认使用 V2 RTC（训练时前缀条件 + 延迟自适应）：
  rtc_version: v2
  config:      pi05_ur10e_vegetable_all157_action_expert_rtc
  checkpoint:  $v2_checkpoint_root/20000（可用 --step 10000|15000|20000 切换）
  max_steps:   $max_steps（30 Hz 下约 30 s；设为 0 表示不限制）

兼容 V1 RTC（推理时梯度引导，Stage 1 权重）：
  $script --rtc-version v1
EOF
}

validate_checkpoint() {
    if [[ ! -f "$checkpoint/model.safetensors" ]]; then
        printf '未找到权重文件：%s/model.safetensors\n' "$checkpoint" >&2
        if [[ $rtc_version == v2 && -d "$v2_checkpoint_root" ]]; then
            printf '可用 V2 权重目录（%s）：\n' "$v2_checkpoint_root" >&2
            ls -1 "$v2_checkpoint_root" >&2 || true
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
window_name=stage1
session_var=PI05_TMUX_SESSION
robot_env=()
busy_message='已有相机或模型服务占用 8023/8765。请继续使用原会话，或停止对应服务后再启动四窗格。'

warn_reuse() {
    printf '警告：tmux 会话 %s 已存在，将直接复用原会话。若需切换版本或权重，请先关闭旧会话（tmux kill-session -t %s）再重新启动。\n' "$session" "$session" >&2
}

select_checkpoint() {
    if [[ $1 != --step ]]; then
        usage >&2
        exit 2
    fi
    if (( $# < 2 )); then
        printf '参数 --step 需要一个步数（如 10000 / 15000 / 20000）\n' >&2
        exit 2
    fi
    checkpoint_step="$2"
    checkpoint="$v2_checkpoint_root/$checkpoint_step"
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
            printf '启动 RTC %s 推理服务:\n  config:     %s\n  checkpoint: %s\n' "${rtc_version^^}" "$policy_config" "$checkpoint"
            exec ./run-python scripts/serve_policy.py --port 8765 --rtc --rtc-version "$rtc_version" "${rtc_args[@]}" policy:checkpoint \
                --policy.config="$policy_config" --policy.dir="$checkpoint"
            ;;
        backend)
            load_robot_environment
            stop_ur_dashboard
            exec ./examples/ur10e_capture/start_ur10e_backend.sh
            ;;
        rollout)
            load_robot_environment
            resolve_defaults
            export PI05_PANE_LAUNCHER="$script" PI05_TMUX_SESSION="$session"
            export PI05_RTC_VERSION="$rtc_version" PI05_CHECKPOINT="$checkpoint" PI05_POLICY_CONFIG="$policy_config" PI05_MAX_STEPS="$max_steps" PI05_PROMPT="$prompt" PI05_TMUX_SESSION="$session"
            export PYTHONPATH="$repo/.venv/ur10e-client-deps:$repo/src:$repo/packages/openpi-client/src:/home/changan/code/teleopration-gello${PYTHONPATH:+:$PYTHONPATH}"
            printf '当前权重：%s（config=%s）\n' "$checkpoint" "$policy_config"
            prompt_args=()
            if [[ -n $prompt ]]; then
                printf '当前 prompt：%s\n' "$prompt"
                prompt_args=(--prompt "$prompt")
            fi
            wait_for_services
            exec python examples/ur10e_basket/manual_chunk_ur10e.py robot --direct --rtc --init-first --max-steps "$max_steps" "${prompt_args[@]}"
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
    resolve_defaults
    validate_checkpoint
    local model_pane
    model_pane="$(find_model_pane)"
    printf '正在切换权重并重载模型窗格（%s）：%s\n' "$model_pane" "$checkpoint"
    reload_model_and_rollout "$model_pane" PI05_TMUX_SESSION="$session"
}

launch_tmux "$@"
