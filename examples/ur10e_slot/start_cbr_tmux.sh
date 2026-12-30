#!/usr/bin/env bash
# Three-pane launcher for the original CBR runner and an OpenPI full76 export.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
script="$here/start_cbr_tmux.sh"
step="${1:-5000}"
mode="${2:---dry-run}"
role="${3:-}"
if [[ ! $step =~ ^[1-9][0-9]*$ || ! $mode =~ ^--(live|observe-only|check|dry-run)$ || $# -gt 3 ]]; then
    echo "Usage: $0 [step] [--live|--observe-only|--check|--dry-run]" >&2
    exit 2
fi
session=pi05-ur10e-cbr-full76
port=8000
if [[ $mode == --dry-run ]]; then
    session+=-dry
    port=18076
fi
cbr="${PI05_CBR_ROOT:-$HOME/code/ur10e_pi05_rtc}"
teleop="${UR10E_TELEOP_REPO:-$HOME/code/teleopration}"
weights="${PI05_WEIGHT_ROOT:-/media/changan/RTL9210C/pi0.5微调权重}"
source_dir="${PI05_V2_ROOT:-$weights/黄块训练-v2-full76}/$step"
python="$HOME/code/PI0.5/examples/ur10e_slot/.venv/bin/python"
fast="$HOME/miniforge3/envs/fast/bin/python"
url="http://127.0.0.1:$port"
prompt='Insert the yellow block into the first slot of the tray.'

listening() { [[ -n "$(ss -H -ltn "sport = :$1")" ]]; }

camera_status() {
    bash "$here/camera_status.sh" "$teleop" "$fast" "$1"
}

model_ready() {
    local pid
    pid="$(tmux show-options -qv -t "$session" @cbr_pid)"
    [[ $pid =~ ^[0-9]+$ && "$(ss -H -ltnp "sport = :$port")" == *"pid=$pid,"* ]] &&
        curl --noproxy '*' -fsS --max-time 1 "$url/health" >/dev/null 2>&1
}

check_cbr_services() {
    camera_status check && model_ready &&
        [[ $(tmux show-options -qv -t "$session" @cbr_pid) == "$CBR_RECAP_SERVER_PID" ]]
}

run_pane() {
    cd "$cbr"
    case "$role" in
        camera)
            if [[ $mode == --dry-run ]]; then
                echo '离线测试，使用模拟双相机。'
                return
            fi
            if listening 8023; then
                echo '复用现有双相机服务 8023'
                camera_status monitor
                return
            fi
            set +u
            source /opt/ros/humble/setup.bash
            source "$HOME/miniforge3/etc/profile.d/conda.sh"
            conda activate fast
            exec "$teleop/scripts/start_camera_service.sh"
            ;;
        model)
            echo "CBR trained RTC | V2 full76 | $source_dir"
            if listening "$port"; then echo "端口 $port 已占用" >&2; exit 1; fi
            export OMP_NUM_THREADS=4 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
            run="$("$python" "$here/full76_cbr.py" "$source_dir" "$cbr/models/pi05_base/model.safetensors")"
            tmux set-option -t "$session" @cbr_pid "$BASHPID"
            export RUN_DIR="$run" CHECKPOINT=full76.safetensors HOST=127.0.0.1 PORT="$port" PYTHON_BIN="$python"
            export RTC_MODE=trained EXECUTION_HORIZON=15 NUM_STEPS=10
            exec ./scripts/start_rtc_server.sh
            ;;
        control)
            echo "黄块 V2 full76/$step | 30 Hz | 15 步 | $mode"
            echo '等待模型和相机就绪…'
            deadline=$((SECONDS + 600))
            until model_ready && { [[ $mode == --dry-run ]] || listening 8023; }; do
                if (( SECONDS >= deadline )); then echo '启动超时，请查看上方窗格。' >&2; exit 1; fi
                sleep 1
            done
            flags=(--dry-run --max-steps 48)
            if [[ $mode != --dry-run ]]; then
                camera_status check
                flags=(--observe-only --max-steps 48)
                if [[ $mode == --live ]]; then
                    source "$here/cbr_live.sh"
                    CBR_RECAP_SERVER_PID="$(tmux show-options -qv -t "$session" @cbr_pid)"
                    CBR_RECAP_SESSION="$(tmux show-options -qv -t "$session" @cbr_recap_id)"
                    if [[ -z $CBR_RECAP_SESSION ]]; then
                        CBR_RECAP_SESSION="$("$fast" "$here/../ur10e_capture/ur_capture/recap_labels.py")"
                        tmux set-option -t "$session" @cbr_recap_id "$CBR_RECAP_SESSION"
                    fi
                    run_cbr_live "$source_dir" "$CBR_RECAP_SERVER_PID" "$CBR_RECAP_SESSION"
                    return
                fi
                if listening 8765 || tmux has-session -t '=pi05-ur10e-slot' 2>/dev/null; then
                    echo '请先正常退出 OpenPI 会话。' >&2
                    exit 1
                fi
            fi
            model_ready || { echo 'CBR 模型服务已更换或退出。' >&2; exit 1; }
            exec "$fast" scripts/run_ur10e_rtc.py --teleop-repo "$teleop" --server-url "$url" \
                --prompt "$prompt" --rtc-mode trained --execution-horizon 15 "${flags[@]}"
            ;;
    esac
}

if [[ -n $role ]]; then
    [[ $role =~ ^(control|camera|model)$ && -n ${TMUX_PANE:-} && $mode != --check ]] || exit 2
    trap ':' INT
    set +e
    (set -e; run_pane)
    status=$?
    set -e
    trap - INT
    printf '\n当前窗格已退出（%s），输入 restart 重新启动。\n' "$status"
    export CBR_SCRIPT="$script" CBR_STEP="$step" CBR_MODE="$mode" CBR_ROLE="$role"
    restart() { exec bash "$CBR_SCRIPT" "$CBR_STEP" "$CBR_MODE" "$CBR_ROLE"; }
    export -f restart
    exec bash --noprofile --norc -i
fi

"$here/start_cbr_full76.sh" "$step" --check
[[ $mode != --check ]] || exit 0
if tmux has-session -t "=$session" 2>/dev/null; then
    if [[ $(tmux show-options -qv -t "$session" @cbr_target) != "$source_dir $mode" ]]; then
        echo '已有其他 CBR 会话，未切换权重或模式。' >&2
        exit 1
    fi
else
    if listening "$port" || listening 8765 || tmux has-session -t '=pi05-ur10e-slot' 2>/dev/null; then
        echo '请先正常退出已有模型或控制会话。' >&2
        exit 1
    fi
    if [[ $mode != --dry-run ]] && listening 8023; then camera_status check; fi
    pane=(env "PI05_CBR_ROOT=$cbr" "UR10E_TELEOP_REPO=$teleop" "PI05_V2_ROOT=${source_dir%/*}" bash "$script" "$step" "$mode")
    camera=$(tmux new-session -d -s "$session" -n slot -P -F '#{pane_id}' -c "$here" "${pane[@]}" camera)
    tmux set-option -t "$session" @cbr_target "$source_dir $mode"
    tmux set-option -t "$session" mouse on
    tmux set-option -w -t "$camera" pane-border-status top
    tmux set-option -w -t "$camera" pane-border-format '#{@slot_title}'
    control=$(tmux split-window -vd -t "$camera" -P -F '#{pane_id}' -c "$here" "${pane[@]}" control)
    model=$(tmux split-window -hd -t "$camera" -P -F '#{pane_id}' -c "$here" "${pane[@]}" model)
    tmux set-option -p -t "$camera" @slot_title '双相机'
    tmux set-option -p -t "$model" @slot_title "CBR full76/$step (trained)"
    tmux set-option -p -t "$control" @slot_title 'UR10e 30Hz RTC 控制'
    tmux select-pane -t "$control"
fi
if [[ -n ${TMUX:-} ]]; then
    exec tmux switch-client -t "$session"
elif [[ -t 0 ]]; then
    exec tmux attach-session -t "$session"
else
    printf 'tmux attach -t %s\n' "$session"
fi
