#!/usr/bin/env bash
# Run the original CBR HTTP server and UR10e client. No hardware is opened in dry-run.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cbr="${PI05_CBR_ROOT:-$HOME/code/ur10e_pi05_rtc}"
teleop="${UR10E_TELEOP_REPO:-$HOME/code/teleopration}"
weights="${PI05_WEIGHT_ROOT:-/media/changan/RTL9210C/pi0.5微调权重}"
source_dir="${PI05_V2_ROOT:-$weights/黄块训练-v2-full76}"
python="$HOME/code/PI0.5/examples/ur10e_slot/.venv/bin/python"
fast="$HOME/miniforge3/envs/fast/bin/python"
step="${1:-5000}"
mode="${2:---dry-run}"
if [[ $# -gt 2 || ! $step =~ ^[1-9][0-9]*$ || ! $mode =~ ^--(check|dry-run|observe-only|live)$ ]]; then
    echo "Usage: $0 [step] [--check|--dry-run|--observe-only|--live]" >&2
    exit 2
fi
cd "$cbr"
[[ -x "$python" && -x "$fast" && -x scripts/start_rtc_server.sh && -f scripts/run_ur10e_rtc.py ]] ||
    { echo "缺少 CBR 代码或 Python 环境" >&2; exit 1; }
config="$(python3 "$here/checkpoint.py" "$source_dir/$step")"
[[ $config == pi05_ur10e_yellow_block_slot1_rtc_full76_vlm_lora_from_base ]] || exit 2
printf 'CBR trained RTC | 30 Hz | 15 steps | %s/%s\n' "$source_dir" "$step"
[[ $mode != --check ]] || exit 0

listening() { [[ -n "$(ss -H -ltn "sport = :$1")" ]]; }
if listening 8000 || listening 8765 || listening 8023 || tmux has-session -t '=pi05-ur10e-slot' 2>/dev/null; then
    echo '请先在现场正常退出已有模型、相机及机械臂控制会话。' >&2
    exit 1
fi

export OMP_NUM_THREADS=4 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
run="$("$python" "$here/full76_cbr.py" "$source_dir/$step" "$cbr/models/pi05_base/model.safetensors")"
server=""
camera=""
cleanup() {
    if [[ -n $camera ]]; then
        kill -TERM -- "-$camera" 2>/dev/null || true
        wait "$camera" 2>/dev/null || true
    fi
    if [[ -n $server ]]; then
        kill -TERM "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

RUN_DIR="$run" CHECKPOINT=full76.safetensors HOST=127.0.0.1 PORT=8000 PYTHON_BIN="$python" \
    RTC_MODE=trained EXECUTION_HORIZON=15 NUM_STEPS=10 ./scripts/start_rtc_server.sh &
server=$!
url=http://127.0.0.1:8000
deadline=$((SECONDS + 420))
until curl --noproxy '*' -fsS --max-time 1 "$url/health" >/dev/null 2>&1; do
    kill -0 "$server" 2>/dev/null && (( SECONDS < deadline )) || { echo 'CBR 服务未就绪' >&2; exit 1; }
    sleep 0.5
done

check_cbr_services() {
    kill -0 "$camera" && kill -0 "$server" && listening 8023 &&
        curl --noproxy '*' -fsS --max-time 1 "$url/health" >/dev/null
}

flags=(--dry-run --max-steps 48)
if [[ $mode != --dry-run ]]; then
    [[ -t 0 ]] || { echo '请在现场交互终端运行' >&2; exit 1; }
    if listening 8023 || listening 8765; then echo '相机或 OpenPI 已被占用' >&2; exit 1; fi
    # Keep the camera process group separate so cleanup only stops the service we started.
    setsid bash -ec '
        source /opt/ros/humble/setup.bash
        source "$HOME/miniforge3/etc/profile.d/conda.sh"
        conda activate fast
        exec "$1/scripts/start_camera_service.sh"
    ' camera "$teleop" &
    camera=$!
    deadline=$((SECONDS + 60))
    until listening 8023; do
        kill -0 "$camera" 2>/dev/null && (( SECONDS < deadline )) || { echo '双相机未就绪' >&2; exit 1; }
        sleep 0.5
    done
    flags=(--observe-only --max-steps 48)
    if [[ $mode == --live ]]; then
        source "$here/cbr_live.sh"
        session_id="$("$fast" "$here/../ur10e_capture/ur_capture/recap_labels.py")"
        run_cbr_live "$source_dir/$step" "$server" "$session_id"
        exit 0
    fi
    kill -0 "$camera"
fi
kill -0 "$server"
"$fast" scripts/run_ur10e_rtc.py --server-url "$url" --teleop-repo "$teleop" \
    --prompt 'Insert the yellow block into the first slot of the tray.' "${flags[@]}"
