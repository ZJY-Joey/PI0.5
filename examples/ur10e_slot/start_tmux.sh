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

listening() {
    [[ -n "$(ss -H -ltn "sport = :$1")" ]]
}

stop_ur_dashboard() {
    python3 - "$robot_ip" <<'PY'
import socket
import sys
import time

host = sys.argv[1]
try:
    with socket.create_connection((host, 29999), timeout=3.0) as sock:
        sock.settimeout(3.0)
        sock.recv(1024)
        sock.sendall(b"stop\n")
        reply = sock.recv(1024).decode("utf-8", errors="replace").strip()
        print(f"[UR Dashboard] {host}:29999 stop -> {reply}", flush=True)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            sock.sendall(b"running\n")
            state = sock.recv(1024).decode("utf-8", errors="replace").strip()
            if "false" in state.lower():
                break
            time.sleep(0.2)
except OSError as exc:
    print(f"[UR Dashboard] 跳过 stop（无法连接 {host}:29999：{exc}）", flush=True)
PY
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
            printf '%s\n' "等待相机和 OpenPI 模型服务就绪…"
            deadline=$((SECONDS + 240))
            until listening 8023 && curl --noproxy 127.0.0.1 -fsS --max-time 1 http://127.0.0.1:8765/healthz >/dev/null 2>&1; do
                if (( SECONDS >= deadline )); then
                    printf '%s\n' "相机或模型服务未就绪，请查看对应窗格。" >&2
                    exit 1
                fi
                sleep 1
            done
            exec python examples/ur10e_basket/manual_chunk_ur10e.py robot --direct --rtc --init-first --max-steps "$max_steps" --prompt "$prompt"
            ;;
        *)
            printf '%s\n' "未知窗格：$1" >&2
            exit 2
            ;;
    esac
}

if [[ ${1:-} == --quit ]]; then
    target_session="$session"
    if [[ -n ${TMUX_PANE:-} ]]; then
        target_session="$(tmux display-message -p -t "$TMUX_PANE" '#{session_name}')"
    fi
    if tmux has-session -t "=$target_session" 2>/dev/null; then
        backend_pane="$(tmux list-panes -t "=$target_session" -F '#{pane_id}|#{@slot_title}' | awk -F'|' '$2 == "UR10e backend" {print $1; exit}')"
        if [[ -n $backend_pane ]]; then
            tmux send-keys -t "$backend_pane" C-c || true
            sleep 0.5
        fi
    fi
    stop_ur_dashboard
    if tmux has-session -t "=$target_session" 2>/dev/null; then
        tmux kill-session -t "=$target_session"
    fi
    exit 0
fi

if [[ ${1:-} == --switch-checkpoint ]]; then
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
    target_window=""
    if [[ -n ${TMUX_PANE:-} ]]; then
        target_window="$(tmux display-message -p -t "$TMUX_PANE" '#{session_name}:#{window_index}')"
    else
        target_window="$session:slot"
    fi
    model_pane="$(tmux list-panes -t "$target_window" -F '#{pane_id}|#{@slot_title}' | awk -F'|' '$2 ~ /^OpenPI / {print $1; exit}')"
    if [[ -z $model_pane ]]; then
        printf '未在当前 tmux 窗口（%s）找到模型窗格。\n' "$target_window" >&2
        exit 1
    fi
    printf '正在切换权重并重载模型窗格（%s）：\n  checkpoint: %s\n  config:     %s\n  rtc:        %s\n' \
        "$model_pane" "$checkpoint" "$policy_config" "$rtc_version"
    tmux set-option -p -t "$model_pane" @slot_title "OpenPI RTC ${rtc_version^^}"
    tmux respawn-pane -k -t "$model_pane" env \
        PI05_RTC_VERSION="$rtc_version" \
        PI05_CHECKPOINT="$checkpoint" \
        PI05_POLICY_CONFIG="$policy_config" \
        bash "$script" --pane model
    # Wait for the previous server to release port 8765 before rollout polls /healthz.
    for _ in $(seq 1 40); do
        listening 8765 || break
        sleep 0.2
    done
    if [[ -n ${TMUX_PANE:-} ]]; then
        exec tmux respawn-pane -k -t "$TMUX_PANE" env \
            PI05_RTC_VERSION="$rtc_version" \
            PI05_CHECKPOINT="$checkpoint" \
            PI05_POLICY_CONFIG="$policy_config" \
            PI05_MAX_STEPS="$max_steps" \
            PI05_PROMPT="$prompt" \
            PI05_SLOT_TMUX_SESSION="$session" \
            ROBOT_IP="$robot_ip" \
            bash "$script" --pane rollout
    fi
    exec env \
        PI05_RTC_VERSION="$rtc_version" \
        PI05_CHECKPOINT="$checkpoint" \
        PI05_POLICY_CONFIG="$policy_config" \
        PI05_MAX_STEPS="$max_steps" \
        PI05_PROMPT="$prompt" \
        PI05_SLOT_TMUX_SESSION="$session" \
        ROBOT_IP="$robot_ip" \
        bash "$script" --pane rollout
fi

if [[ ${1:-} == --pane || ${1:-} == --shell ]]; then
    role=${2:-}
    case "$role" in
        camera|model|backend|rollout) ;;
        *) printf '未知窗格：%s\n' "$role" >&2; exit 2 ;;
    esac
    resolve_defaults
    cd "$repo"
    if [[ $1 == --pane ]]; then
        # Ctrl+C reaches the service. Keep the parent alive to open a usable prompt.
        trap ':' INT
        set +e
        (set -e; run_pane "$role")
        status=$?
        set -e
        trap - INT
        printf '\n当前进程已退出（状态 %s）。输入 restart 重启本窗格，或输入 quit 停止 UR 并关闭全部窗格。\n' "$status"
    else
        printf '%s\n' '这个窗格已恢复。输入 restart 启动，或输入 quit 停止 UR 并关闭全部窗格。'
    fi

    export PI05_PANE_LAUNCHER="$script" PI05_PANE_ROLE="$role" ROBOT_IP="$robot_ip"
    export PI05_RTC_VERSION="$rtc_version" PI05_CHECKPOINT="$checkpoint" PI05_POLICY_CONFIG="$policy_config" PI05_MAX_STEPS="$max_steps" PI05_PROMPT="$prompt" PI05_SLOT_TMUX_SESSION="$session"
    restart() {
        exec bash "$PI05_PANE_LAUNCHER" --pane "$PI05_PANE_ROLE"
    }
    quit() {
        exec bash "$PI05_PANE_LAUNCHER" --quit
    }
    export -f restart quit
    exec bash --noprofile --norc -i
fi

detach=0
override_requested=0
while (( $# > 0 )); do
    case "$1" in
        --detach)
            detach=1
            shift
            ;;
        --name|--step)
            if (( $# < 2 )); then
                printf '参数 %s 需要一个权重子目录名（如 ppu06-sim-8000-best / ppu07-mix-5000）\n' "$1" >&2
                exit 2
            fi
            checkpoint_name="$2"
            checkpoint="$v3_checkpoint_root/$checkpoint_name"
            override_requested=1
            shift 2
            ;;
        --checkpoint)
            if (( $# < 2 )); then
                printf '参数 --checkpoint 需要一个权重目录路径\n' >&2
                exit 2
            fi
            checkpoint="$2"
            override_requested=1
            shift 2
            ;;
        --config)
            if (( $# < 2 )); then
                printf '参数 --config 需要一个训练配置名\n' >&2
                exit 2
            fi
            policy_config="$2"
            override_requested=1
            shift 2
            ;;
        --prompt)
            if (( $# < 2 )) || [[ -z "${2// }" ]]; then
                printf '参数 --prompt 需要一个非空任务指令\n' >&2
                exit 2
            fi
            prompt="$2"
            override_requested=1
            shift 2
            ;;
        --rtc-version)
            if (( $# < 2 )); then
                printf '参数 --rtc-version 需要 v2 或 v1\n' >&2
                exit 2
            fi
            rtc_version="$2"
            override_requested=1
            shift 2
            ;;
        --max-steps)
            if (( $# < 2 )) || [[ ! "$2" =~ ^[0-9]+$ ]]; then
                printf '参数 --max-steps 需要一个非负整数（例如 900 表示 30 s，0 表示不限制）\n' >&2
                exit 2
            fi
            max_steps="$2"
            override_requested=1
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done

resolve_defaults
validate_checkpoint
model_title="OpenPI RTC ${rtc_version^^}"

if ! tmux has-session -t "=$session" 2>/dev/null; then
    if listening 8023 || listening 8765; then
        printf '%s\n' "已有相机或模型服务占用 8023/8765。请先关闭旧会话再启动（例如 tmux kill-session -t pi05-ur10e）。" >&2
        exit 1
    fi

    camera=$(tmux new-session -d -s "$session" -n slot -c "$repo" -P -F '#{pane_id}')
    tmux set-option -w -t "$camera" remain-on-exit on
    tmux set-option -w -t "$camera" pane-border-status top
    tmux set-option -w -t "$camera" pane-border-format '#{@slot_title}'
    model=$(tmux split-window -hd -t "$camera" -P -F '#{pane_id}' -c "$repo")
    backend=$(tmux split-window -vd -t "$camera" -P -F '#{pane_id}' -c "$repo")
    rollout=$(tmux split-window -vd -t "$model" -P -F '#{pane_id}' -c "$repo")

    tmux set-option -p -t "$camera" @slot_title '双相机'
    tmux set-option -p -t "$model" @slot_title "$model_title"
    tmux set-option -p -t "$backend" @slot_title 'UR10e backend'
    tmux set-option -p -t "$rollout" @slot_title '回位与推理确认'
    tmux respawn-pane -k -t "$camera" bash "$script" --pane camera
    tmux respawn-pane -k -t "$model" env \
        PI05_RTC_VERSION="$rtc_version" \
        PI05_CHECKPOINT="$checkpoint" \
        PI05_POLICY_CONFIG="$policy_config" \
        bash "$script" --pane model
    tmux respawn-pane -k -t "$backend" env ROBOT_IP="$robot_ip" bash "$script" --pane backend
    tmux respawn-pane -k -t "$rollout" env \
        PI05_RTC_VERSION="$rtc_version" \
        PI05_CHECKPOINT="$checkpoint" \
        PI05_POLICY_CONFIG="$policy_config" \
        PI05_MAX_STEPS="$max_steps" \
        PI05_PROMPT="$prompt" \
        PI05_SLOT_TMUX_SESSION="$session" \
        ROBOT_IP="$robot_ip" \
        bash "$script" --pane rollout
    tmux select-pane -t "$rollout"
else
    if (( override_requested )); then
        printf '警告：tmux 会话 %s 已存在，将直接复用原会话。若需切换权重，可在回位窗格按空格→s，或先运行 %s --quit 再重新启动。\n' "$session" "$script" >&2
    fi
    while IFS='|' read -r pane dead title; do
        [[ $dead == 1 ]] || continue
        case "$title" in
            双相机) role=camera ;;
            'OpenPI RTC V2'|'OpenPI RTC V1') role=model ;;
            'UR10e backend') role=backend ;;
            回位与推理确认) role=rollout ;;
            *) continue ;;
        esac
        tmux respawn-pane -t "$pane" env \
            PI05_RTC_VERSION="$rtc_version" \
            PI05_CHECKPOINT="$checkpoint" \
            PI05_POLICY_CONFIG="$policy_config" \
            PI05_MAX_STEPS="$max_steps" \
            PI05_PROMPT="$prompt" \
            PI05_SLOT_TMUX_SESSION="$session" \
            ROBOT_IP="$robot_ip" \
            bash "$script" --shell "$role"
    done < <(tmux list-panes -t "$session:slot" -F '#{pane_id}|#{pane_dead}|#{@slot_title}')
fi

tmux set -g mouse on

if (( detach )); then
    printf 'tmux attach -t %s\n' "$session"
elif [[ -n ${TMUX:-} ]]; then
    exec tmux switch-client -t "$session"
else
    exec tmux attach-session -t "$session"
fi