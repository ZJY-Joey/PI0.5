#!/usr/bin/env bash
# Sourced by the basket and slot launchers. Task scripts own their defaults,
# checkpoint selection, environment and the four pane commands.

# The same local Python environment must inspect and load the checkpoint.
model_command() {
    local candidate
    if [[ -z ${UV_PROJECT_ENVIRONMENT:-} ]]; then
        for candidate in "$repo/examples/ur10e_slot/.venv" "${HOME:-}/code/PI0.5/examples/ur10e_slot/.venv" "$repo/.venv"; do
            if [[ -x "$candidate/bin/python" ]]; then
                export UV_PROJECT_ENVIRONMENT="$candidate"
                break
            fi
        done
    fi
    export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4
    local -a options=(--port 8765 --rtc --ur10e-task "$ur10e_task")
    if [[ -n $rtc_version ]]; then
        options+=(--rtc-version "$rtc_version")
    fi
    if [[ $rtc_version == v2 ]]; then
        options+=(--rtc-denoise-steps "${PI05_RTC_DENOISE_STEPS:-10}")
    fi
    if [[ $1 == check ]]; then
        options+=(--check-only)
    fi
    options+=(policy:checkpoint --policy.dir="$checkpoint")
    if [[ -n $policy_config ]]; then
        options+=(--policy.config="$policy_config")
    fi
    exec "$repo/run-python" scripts/serve_policy.py "${options[@]}"
}

prepare_checkpoint() {
    resolve_defaults
    validate_checkpoint
    # run-python and tmux both change directory to the repository root.
    if [[ $checkpoint != /* ]]; then
        checkpoint="$PWD/$checkpoint"
    fi
    local result
    result="$(model_command check)" || return 1
    read -r policy_config rtc_version _ <<< "$result"
    if [[ $policy_config != pi05_ur10e_* || ! $rtc_version =~ ^v[12]$ ]]; then
        printf '无法确认权重的训练配置和 RTC 版本，请检查模型环境。\n' >&2
        return 1
    fi
    if [[ $rtc_version == v2 && ! ${PI05_RTC_DENOISE_STEPS:-10} =~ ^[1-9][0-9]*$ ]]; then
        printf 'PI05_RTC_DENOISE_STEPS 需要正整数。\n' >&2
        return 1
    fi
    model_env=(
        PI05_RTC_VERSION="$rtc_version" PI05_CHECKPOINT="$checkpoint" PI05_POLICY_CONFIG="$policy_config"
        PI05_RTC_DENOISE_STEPS="${PI05_RTC_DENOISE_STEPS:-10}"
    )
}

run_model_pane() {
    if [[ -z $policy_config || -z $rtc_version ]]; then
        prepare_checkpoint
    fi
    printf '启动 OpenPI RTC %s 推理服务\n  config: %s\n  checkpoint: %s\n' "${rtc_version^^}" "$policy_config" "$checkpoint"
    model_command serve
}

switch_checkpoint() {
    if (( $# < 2 )); then
        printf '参数 --switch-checkpoint 需要一个权重目录路径\n' >&2
        exit 2
    fi
    checkpoint="$2"
    # Do not reuse the outgoing model's config or RTC version.
    policy_config=""
    rtc_version=""
    shift 2
    parse_options "$@"
    prepare_checkpoint

    local model_pane
    model_pane="$(find_model_pane)"
    printf '正在切换权重（%s）\n  checkpoint: %s\n  config: %s\n  rtc: %s\n' \
        "$model_pane" "$checkpoint" "$policy_config" "$rtc_version"
    tmux set-option -p -t "$model_pane" "@${window_name}_title" "OpenPI RTC ${rtc_version^^}"
    reload_model_and_rollout "$model_pane" PI05_PROMPT="$prompt" "${session_var}=$session" "${robot_env[@]}"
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

wait_for_services() {
    printf '%s\n' "等待相机和 OpenPI 模型服务就绪…"
    local deadline=$((SECONDS + 240))
    until listening 8023 && curl --noproxy 127.0.0.1 -fsS --max-time 1 http://127.0.0.1:8765/healthz >/dev/null 2>&1; do
        if (( SECONDS >= deadline )); then
            printf '%s\n' "相机或模型服务未就绪，请查看对应窗格。" >&2
            exit 1
        fi
        sleep 1
    done
}

quit_session() {
    local target_session backend_pane
    target_session="$session"
    if [[ -n ${TMUX_PANE:-} ]]; then
        target_session="$(tmux display-message -p -t "$TMUX_PANE" '#{session_name}')"
    fi
    if tmux has-session -t "=$target_session" 2>/dev/null; then
        backend_pane="$(tmux list-panes -t "=$target_session" -F "#{pane_id}|#{@${window_name}_title}" | awk -F'|' '$2 == "UR10e backend" {print $1; exit}')"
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
}

find_model_pane() {
    local target_window model_pane
    if [[ -n ${TMUX_PANE:-} ]]; then
        target_window="$(tmux display-message -p -t "$TMUX_PANE" '#{session_name}:#{window_index}')"
    else
        target_window="$session:$window_name"
    fi
    model_pane="$(tmux list-panes -t "$target_window" -F "#{pane_id}|#{@${window_name}_title}" |
        awk -F'|' '$2 ~ /^OpenPI / {print $1; exit}')"
    if [[ -z $model_pane ]]; then
        printf '未在当前 tmux 窗口（%s）找到模型窗格。\n' "$target_window" >&2
        return 1
    fi
    printf '%s\n' "$model_pane"
}

reload_model_and_rollout() {
    local model_pane=$1
    shift
    tmux respawn-pane -k -t "$model_pane" env "${model_env[@]}" bash "$script" --pane model
    # Wait for the previous server to release port 8765 before rollout polls /healthz.
    for _ in $(seq 1 40); do
        listening 8765 || break
        sleep 0.2
    done
    local -a rollout_env=("${model_env[@]}" PI05_MAX_STEPS="$max_steps" "$@")
    if [[ -n ${TMUX_PANE:-} ]]; then
        exec tmux respawn-pane -k -t "$TMUX_PANE" env "${rollout_env[@]}" bash "$script" --pane rollout
    fi
    exec env "${rollout_env[@]}" bash "$script" --pane rollout
}

open_pane() {
    local role status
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
    export PI05_RTC_VERSION="$rtc_version" PI05_CHECKPOINT="$checkpoint" PI05_POLICY_CONFIG="$policy_config"
    export PI05_MAX_STEPS="$max_steps" PI05_PROMPT="$prompt" "${session_var}=$session"
    restart() {
        exec bash "$PI05_PANE_LAUNCHER" --pane "$PI05_PANE_ROLE"
    }
    quit() {
        exec bash "$PI05_PANE_LAUNCHER" --quit
    }
    export -f restart quit
    exec bash --noprofile --norc -i
}

parse_options() {
    detach=0
    override_requested=0
    while (( $# > 0 )); do
        case "$1" in
            --detach)
                detach=1
                shift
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
            --step|--name)
                select_checkpoint "$@"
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
}

start_session() {
    local camera model backend rollout
    local title_key="@${window_name}_title"
    local -a backend_env=()
    if listening 8023 || listening 8765; then
        printf '%s\n' "$busy_message" >&2
        exit 1
    fi
    camera=$(tmux new-session -d -s "$session" -n "$window_name" -c "$repo" -P -F '#{pane_id}')
    tmux set-option -w -t "$camera" remain-on-exit on
    tmux set-option -w -t "$camera" pane-border-status top
    tmux set-option -w -t "$camera" pane-border-format "#{$title_key}"
    model=$(tmux split-window -hd -t "$camera" -P -F '#{pane_id}' -c "$repo")
    backend=$(tmux split-window -vd -t "$camera" -P -F '#{pane_id}' -c "$repo")
    rollout=$(tmux split-window -vd -t "$model" -P -F '#{pane_id}' -c "$repo")

    tmux set-option -p -t "$camera" "$title_key" '双相机'
    tmux set-option -p -t "$model" "$title_key" "OpenPI RTC ${rtc_version^^}"
    tmux set-option -p -t "$backend" "$title_key" 'UR10e backend'
    tmux set-option -p -t "$rollout" "$title_key" '回位与推理确认'
    if (( ${#robot_env[@]} )); then
        backend_env=(env "${robot_env[@]}")
    fi
    tmux respawn-pane -k -t "$camera" bash "$script" --pane camera
    tmux respawn-pane -k -t "$model" env "${model_env[@]}" bash "$script" --pane model
    tmux respawn-pane -k -t "$backend" "${backend_env[@]}" bash "$script" --pane backend
    tmux respawn-pane -k -t "$rollout" env "${rollout_env[@]}" bash "$script" --pane rollout
    tmux select-pane -t "$rollout"
}

restore_session() {
    local pane dead title role
    if (( override_requested )); then
        warn_reuse
    fi
    # A dead pane gets a shell. Services restart only on an explicit request.
    while IFS='|' read -r pane dead title; do
        [[ $dead == 1 ]] || continue
        case "$title" in
            双相机) role=camera ;;
            'OpenPI RTC V2'|'OpenPI RTC V1') role=model ;;
            'OpenPI All157 RTC'|'OpenPI Stage 1 RTC')
                [[ $window_name == stage1 ]] || continue
                role=model
                ;;
            'UR10e backend') role=backend ;;
            回位与推理确认) role=rollout ;;
            *) continue ;;
        esac
        tmux respawn-pane -t "$pane" env "${rollout_env[@]}" bash "$script" --shell "$role"
    done < <(tmux list-panes -t "$session:$window_name" -F "#{pane_id}|#{pane_dead}|#{@${window_name}_title}")
}

launch_tmux() {
    case "${1:-}" in
        --quit) quit_session ;;
        --switch-checkpoint) switch_checkpoint "$@" ;;
        --pane|--shell) open_pane "$@" ;;
    esac

    parse_options "$@"
    prepare_checkpoint
    local -a rollout_env=(
        "${model_env[@]}" PI05_MAX_STEPS="$max_steps" PI05_PROMPT="$prompt"
        "${session_var}=$session" "${robot_env[@]}"
    )
    if tmux has-session -t "=$session" 2>/dev/null; then
        restore_session
    else
        start_session
    fi
    tmux set -g mouse on

    if (( detach )); then
        printf 'tmux attach -t %s\n' "$session"
    elif [[ -n ${TMUX:-} ]]; then
        exec tmux switch-client -t "$session"
    else
        exec tmux attach-session -t "$session"
    fi
}
