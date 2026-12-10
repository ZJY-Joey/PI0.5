#!/usr/bin/env bash
# tmux runs this file as the interactive bash startup file in each new pane.
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    [[ ! -r ~/.bashrc ]] || source ~/.bashrc
    source /opt/ros/humble/setup.bash && source ~/miniforge3/etc/profile.d/conda.sh && conda activate fast || return 1
    PS1='(fast) \W $ '
    _wait_capture_ready() {
        local deadline=$((SECONDS + 60))
        printf '等待相机服务 (8023) 和 UR 后端就绪…\n'
        while (( SECONDS < deadline )); do
            if [[ -n "$(ss -H -ltn 'sport = :8023')" ]] \
                && ros2 service list 2>/dev/null | grep -qx '/Initialize_Capture_Gello_Record'; then
                return 0
            fi
            sleep 1
        done
        printf '等待相机或 UR 后端超时，请检查上方窗格后手动运行 ./collect.sh。\n' >&2
        return 1
    }
    printf '\033[2J\033[H'
    return
fi

set -euo pipefail
session=ur10e-capture
capture=/media/changan/RTL9210C/VLA/pi05/datasets/ur10e_capture
launcher=$(realpath -- "$0")
shell=(bash --rcfile "$launcher" -i)
scripts=(
    './start_camera_service.sh'
    './start_ur10e_backend.sh'
    './start_gello_to_ur.sh'
    './collect.sh'
)
commands=(
    './start_camera_service.sh'
    './start_ur10e_backend.sh'
    './start_gello_to_ur.sh'
    '_wait_capture_ready && ./collect.sh --data-root /media/changan/RTL9210C/pi_recording'
)
names=(Camera UR-backend GELLO Collect)

# Serialize creation only. Attaching must not hold the lock.
(
    flock -x 9
    tmux() { command tmux "$@" 9>&-; }
    if tmux has-session -t "=$session" 2>/dev/null; then exit 0; fi
    for rel in "${scripts[@]}"; do
        path="$capture/$rel"
        [[ -x $path ]] || { echo "找不到可执行文件 $path" >&2; exit 1; }
    done
    rows=40 cols=150
    if [[ -n ${TMUX_PANE:-} ]]; then
        read -r rows cols < <(tmux display-message -p -t "$TMUX_PANE" '#{window_height} #{window_width}')
    elif [[ -t 0 ]]; then
        read -r rows cols < <(stty size)
    fi
    target=(-c "$capture" -P -F '#{pane_id}')
    top=$(tmux new-session -d -s "$session" -n capture -x "$cols" -y "$rows" "${target[@]}" "${shell[@]}")
    trap 'tmux kill-session -t "=$session"' ERR
    bottom=$(tmux split-window -d -v -l 50% -t "$top" "${target[@]}" "${shell[@]}")
    middle=$(tmux split-window -d -h -l 67% -t "$top" "${target[@]}" "${shell[@]}")
    right=$(tmux split-window -d -h -l 50% -t "$middle" "${target[@]}" "${shell[@]}")
    panes=("$top" "$middle" "$right" "$bottom")
    for i in "${!panes[@]}"; do
        tmux select-pane -t "${panes[i]}" -T "${names[i]}"
        tmux send-keys -t "${panes[i]}" -l "${commands[i]}"
        tmux send-keys -t "${panes[i]}" C-m
    done
    tmux select-pane -t "$bottom"
    trap - ERR
) 9>"${XDG_RUNTIME_DIR:-/tmp}/ur10e-capture-$UID.lock"

if [[ -n ${TMUX:-} ]]; then
    exec tmux switch-client -t "=$session"
elif [[ -t 0 ]]; then
    exec tmux attach-session -t "=$session"
fi