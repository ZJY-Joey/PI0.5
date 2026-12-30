#!/usr/bin/env bash
# Shared by the tmux and single-terminal full76 launchers.
# The launcher owns the camera and model. Each child owns one RTDE connection and one RECAP trial.

run_cbr_live() {
    local source_path=$1 server_pid=$2 session_id=$3
    local max_steps=1800 answer status
    local prompt='Insert the yellow block into the first slot of the tray.'
    export PYTHONPATH="$here:$here/../ur10e_capture${PYTHONPATH:+:$PYTHONPATH}"
    export CBR_RECAP_ROOT="${PI05_RECAP_ROOT:-/media/changan/RTL9210C/pi_recording/training_raw/recap}"
    export CBR_RECAP_SOURCE="$source_path" CBR_RECAP_SERVER_PID="$server_pid" CBR_RECAP_SESSION="$session_id"

    while true; do
        "$fast" "$here/cbr_recap.py" || return 1
        printf '单轮上限 %d 秒（%d 步，30 Hz）\n' "$((max_steps / 30))" "$max_steps"
        echo '回位会打开夹爪。请确认夹爪为空、路径无障碍、无其他控制器。'
        IFS= read -r -p '按 Enter 确认回位，输入 q 回车退出测试：' answer || return 0
        case "$answer" in
            q|Q) return 0 ;;
            '') ;;
            *) echo '未确认回位。'; continue ;;
        esac

        # Recheck after the operator wait, including when starting a subsequent round.
        if listening 8765 || tmux has-session -t '=pi05-ur10e-slot' 2>/dev/null; then
            echo '请先正常退出 OpenPI 会话。' >&2
            return 1
        fi
        check_cbr_services || { echo '相机或模型状态已变化，未执行回位。' >&2; return 1; }
        status=0
        "$fast" scripts/run_ur10e_rtc.py --teleop-repo "$teleop" --server-url "$url" \
            --prompt "$prompt" --rtc-mode trained --fps 30 --execution-horizon 15 \
            --home-first --recap --max-steps "$max_steps" || status=$?
        if (( status != 0 )); then
            printf '本轮未正常完成（%d），请先检查上方提示。\n' "$status" >&2
        fi
        printf '\n下一轮测试\n'
    done
}
