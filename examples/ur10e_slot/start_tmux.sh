#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
script="$script_dir/start_tmux.sh"
repo="$(cd -- "$script_dir/../.." && pwd -P)"

if [[ ${1:-} == --rlt ]]; then
    shift
    exec bash "$repo-rlt/examples/ur10e_slot/rlt_tmux.sh" "$@"
fi
# Simulator must dispatch before any checkpoint, tmux, ROS or hardware operations.
if [[ ${1:-} == --mujoco ]]; then
    shift
    sim_python="${PI05_SIM_PYTHON:-python3}"
    if [[ -z ${PI05_SIM_PYTHON:-} && -x "$repo/../萌萌的数采/.venv/bin/python" ]]; then
        sim_python="$repo/../萌萌的数采/.venv/bin/python"
    fi
    export MUJOCO_GL="${MUJOCO_GL:-egl}" OPENBLAS_NUM_THREADS=1
    if [[ $MUJOCO_GL == egl ]]; then export PYOPENGL_PLATFORM=egl; fi
    exec "$sim_python" "$script_dir/rehearse.py" "$@"
fi
for option in "$@"; do
    if [[ $option == --mujoco ]]; then
        echo '--mujoco 必须作为第一个参数' >&2
        exit 2
    fi
done
session="${PI05_SLOT_TMUX_SESSION:-pi05-ur10e-slot}"
robot_ip="${ROBOT_IP:-192.168.56.2}"

weights_root="${PI05_WEIGHT_ROOT:-/media/changan/RTL9210C/pi0.5微调权重}"
cbr_root="${PI05_CBR_ROOT:-$HOME/code/ur10e_pi05_rtc}"
cbr_checkpoint="${PI05_CBR_DIR:-$weights_root/黄块权重v1/ur10e_yellow_block_vlm_lora_rtc_full76_4090d_v1}"
cbr_config=pi05_ur10e_yellow_cbr_full76_4000
cbr_hz="${PI05_CBR_HZ:-30}"
control_hz="${PI05_SLOT_CONTROL_HZ:-30}"
ref_pos="${PI05_SLOT_HOLD_POS:-}"
v2_checkpoint_root="${PI05_V2_ROOT:-$weights_root/黄块训练-v2-full76}"
v3_checkpoint_root="${PI05_V3_ROOT:-$weights_root/黄块训练-v3}"
v4_checkpoint_root="${PI05_V4_ROOT:-$weights_root/黄块训练-v4/新环境重训}"
if [[ -z ${PI05_WEIGHT_ROOT:-} && -z ${PI05_V4_ROOT:-} && ! -d $v4_checkpoint_root && -d '/media/zjy/Extreme SSD/暂时存放权重/黄块训练-v4/新环境重训' ]]; then
    v4_checkpoint_root='/media/zjy/Extreme SSD/暂时存放权重/黄块训练-v4/新环境重训'
fi
v5_checkpoint_root="${PI05_V5_ROOT:-$weights_root/黄块训练-v5}"
# Same data root as ur10e_capture/capture-tmux.sh. Keep RECAP out of episode_*.
capture_mount=/media/changan/RTL9210C
default_record_dir="$capture_mount/pi_recording/training_raw/recap"
record_dir="${PI05_RECAP_DIR:-}"
labels="$repo/examples/ur10e_capture/ur_capture/recap_labels.py"
session_name="${PI05_RECAP_SESSION:-}"
test_session_id="${PI05_RECAP_SESSION_ID:-}"
weight_name="${PI05_RECAP_WEIGHT_NAME:-}"
leader="${PI05_GELLO_PORT:-}"
split="${PI05_RECAP_SPLIT:-train}"
check_only=0
cfg_scale="${PI05_RECAP_CFG_SCALE:-}"
default_checkpoint_name='ppu06-sim-8000-best'
default_prompt='Insert the yellow block into the first slot of the tray.'

rtc_version="${PI05_RTC_VERSION:-}"
checkpoint_name="${PI05_CHECKPOINT_NAME:-$default_checkpoint_name}"
checkpoint="${PI05_CHECKPOINT:-}"
policy_config="${PI05_POLICY_CONFIG:-}"
max_steps_override="${PI05_MAX_STEPS:-}"
prompt="${PI05_PROMPT:-$default_prompt}"

resolve_defaults() {
    if [[ -z "$checkpoint" ]]; then
        case "$checkpoint_name" in
            v2/*)
                step="${checkpoint_name#v2/}"
                [[ $step =~ ^[1-9][0-9]*$ ]] || { echo '需要 v2/步数，例如 v2/5000' >&2; exit 2; }
                checkpoint="$v2_checkpoint_root/$step"
                ;;
            cbr/4000)
                [[ -z $policy_config || $policy_config == "$cbr_config" ]] || { echo "CBR 配置冲突" >&2; exit 2; }
                checkpoint="$cbr_checkpoint"
                policy_config="$cbr_config"
                ;;
            cbr/*) echo '当前支持 --name cbr/4000' >&2; exit 2 ;;
            v5/*) checkpoint="$v5_checkpoint_root/${checkpoint_name#v5/}" ;;
            v4/*) checkpoint="$v4_checkpoint_root/${checkpoint_name#v4/}" ;;
            sim/*|mix/*|ft-sim[46]k/*|ft-mix[46]k/*) checkpoint="$v4_checkpoint_root/$checkpoint_name" ;;
            *) checkpoint="$v3_checkpoint_root/$checkpoint_name" ;;
        esac
    fi
    checkpoint="$(realpath -e -- "$checkpoint")"
    policy_config="$(python3 "$script_dir/checkpoint.py" "$checkpoint" "$policy_config")"
    rtc_version="${rtc_version:-v2}"
    [[ $control_hz == 30 || $control_hz == 60 ]] || { echo 'OpenPI 控制频率只支持 30 或 60 Hz' >&2; exit 2; }
    if [[ $control_hz == 60 && ( $policy_config == "$cbr_config" || $rtc_version != v2 ) ]]; then
        echo '普通 OpenPI 60 Hz 需要 RTC v2。CBR 请使用 --cbr-hz。' >&2
        exit 2
    fi
    if [[ -n $ref_pos ]]; then
        [[ $policy_config == pi05_ur10e_yellow_block_slot1_rtc_full76_vlm_lora_from_base && $rtc_version == v2 ]] ||
            { echo '夹爪兼容仅用于已核对的 V3 / V3.1 纯仿真权重' >&2; exit 2; }
        python3 "$script_dir/check_hold_reference.py" "$checkpoint" "$ref_pos"
    fi
    cfg_scale="$(python3 "$repo/src/openpi/policies/recap5.py" "$checkpoint" "$policy_config" "$rtc_version" "$cfg_scale")" || return 1
    if [[ -n "$cfg_scale" && "$prompt" != "$default_prompt" ]]; then
        echo 'RECAP-5 需要原始黄块任务指令，条件由服务端提供。' >&2
        return 2
    fi
    # Carry only explicit overrides between panes. A checkpoint switch reselects its budget.
    max_steps="${max_steps_override:-900}"
    if [[ $policy_config == "$cbr_config" ]]; then
        max_steps="${max_steps_override:-1800}"
        [[ $cbr_hz == 30 || $cbr_hz == 60 ]] || { echo 'CBR 控制频率只支持 30 或 60 Hz' >&2; exit 2; }
        if [[ $cbr_hz == 30 && ! -f "$cbr_root/src/ur10e_pi05_rtc/async_controller.py" ]]; then
            echo "找不到 CBR 原版 RTC 队列 $cbr_root" >&2
            exit 2
        fi
        [[ $rtc_version == v2 ]] || { echo 'CBR full76 需要 RTC v2' >&2; exit 2; }
        [[ -f "$cbr_root/scripts/serve_rtc_policy.py" && -f "$cbr_root/src/ur10e_pi05_rtc/model_rtc.py" ]] ||
            { echo "缺少 CBR 推理代码 $cbr_root" >&2; exit 2; }
    fi
    [[ $rtc_version == v2 || $rtc_version == v1 ]] || { echo 'RTC 应为 v1 或 v2' >&2; exit 2; }
    if [[ $policy_config == pi05_ur10e_yellow_real_recap ]]; then
        if [[ $rtc_version != v2 || $prompt != "$default_prompt" ]]; then
            echo '真机 RECAP 需要 RTC v2 和黄块第一格原始指令，服务端自动添加正优势条件' >&2
            exit 2
        fi
        if [[ ! ${PI05_RTC_DENOISE_STEPS:-10} =~ ^[1-9][0-9]*$ ]]; then
            echo 'RTC 去噪步数必须为正整数' >&2
            exit 2
        fi
    fi
    [[ $max_steps =~ ^(0|[1-9][0-9]*)$ ]] || { echo '无效步数' >&2; exit 2; }
    [[ $split == train || $split == val ]] || { echo '只接受 --split train 或 val' >&2; exit 2; }
    if [[ -n "$record_dir" ]]; then
        record_dir="$(realpath -m -- "$record_dir")"
        if [[ $rtc_version != v2 || $prompt != "$default_prompt" || $max_steps == 0 ]]; then
            echo '录制要求 RTC v2、黄块第一格原始指令与有限步数' >&2
            exit 2
        fi
    fi
}

share_environment() {
    shared=(
        "PI05_SLOT_CONTROL_HZ=$control_hz" "PI05_SLOT_HOLD_POS=$ref_pos"
        "PI05_CHECKPOINT=$checkpoint" "PI05_POLICY_CONFIG=$policy_config"
        "PI05_RTC_VERSION=$rtc_version" "PI05_RTC_DENOISE_STEPS=${PI05_RTC_DENOISE_STEPS:-10}"
        "PI05_SLOT_TMUX_SESSION=$session" "ROBOT_IP=$robot_ip" "PI05_PROMPT=$prompt" "PI05_MAX_STEPS=$max_steps_override"
        "PI05_RECAP_DIR=$record_dir" "PI05_RECAP_SPLIT=$split" "PI05_GELLO_PORT=$leader"
        "PI05_RECAP_SESSION=$session_name" "PI05_RECAP_SESSION_ID=$test_session_id"
        "PI05_RECAP_WEIGHT_NAME=$weight_name" "PI05_RECAP_CFG_SCALE=$cfg_scale"
        "PI05_AUDIT_PYTHON=${PI05_AUDIT_PYTHON:-}"
        "PI05_CBR_ROOT=$cbr_root" "PI05_CBR_DIR=$cbr_checkpoint" "PI05_CBR_HZ=$cbr_hz"
        "PI05_V4_ROOT=$v4_checkpoint_root" "PI05_V5_ROOT=$v5_checkpoint_root"
        "TELEOP_ROOT=${TELEOP_ROOT:-$HOME/code/teleopration-gello}"
        "PI05_CONDA_SH=${PI05_CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
        "UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/code/PI0.5/examples/ur10e_slot/.venv}"
    )
}

remember_recording() {
    tmux set-option -t "$session" @slot_recap_session_id "$test_session_id"
    tmux set-option -t "$session" @slot_recap_session_name "$session_name"
    tmux set-option -t "$session" @slot_recap_weight_name "$weight_name"
    tmux set-option -t "$session" @slot_recap_checkpoint "$checkpoint"
    tmux set-option -t "$session" @slot_recap_cfg_scale "$cfg_scale"
}

usage() {
    cat <<EOF
RLT    $script --rlt --train [--no-rtc] [--max-steps N] [--eager-vla] [--detach]
       $script --rlt [--trial] | --rlt --quit
       --train 默认连续 RTC 训练。--no-rtc 使用块间停稳模式。
用法：$script [--check] [--recap [DIR]] [--session NAME] [--weight-name NAME] [--split train|val] [--gello-port DEVICE] [--name DIRNAME] [--checkpoint DIR] [--config NAME] [--prompt TEXT] [--rtc-version v2|v1] [--max-steps N] [--cbr-hz 30|60] [--detach] | --quit

黄色方块插槽任务 OpenPI RTC 真机推理四窗格启动器（默认使用黄块训练-v3）：
  checkpoint:  $v3_checkpoint_root/$default_checkpoint_name（可用 --name 快速选择同目录权重）
  config:      自动从 metadata.pt 和 V5 sources.json 识别（如 pi05_ur10e_yellow_v3_sim / pi05_ur10e_yellow_v3_mix）
  prompt:      $default_prompt
  rtc_version: 默认 v2，录制仅支持 v2
  max_steps:   cbr/4000 默认 1800 帧（60 秒），其他权重默认 900 帧（30 秒）。仅非录制模式可设为 0。

--mujoco [--case M4|M8|S6] [--port 8768] [--output DIR] 纯仿真浏览器演练，必须放在首个参数
--name v2/5000 选择纯真机 full76 的 OpenPI 完整权重
--name cbr/4000 默认使用旧版 CBR 的 30 Hz 控制和 15 步异步 RTC
普通 OpenPI 可选 --control-hz 60，使用 7 Hz 推理、12 拍首段和 9–10 拍自适应提前量。默认 30 Hz
仅旧纯仿真权重可选 --measured-hold-pos N，N 取当次独立确认正夹的稳定读数，默认不转换
--cbr-hz 60 可切回 60 Hz 控制和 7 Hz 推理。两种模式均按 30 Hz 录制
--cfg-scale S 用于 RECAP-5，默认读取训练配置，1 仅用正条件，0 用无条件分支。
--check 只验证权重和配置，不启动 tmux、相机或机器人
--recap [DIR] 启用录制，默认保存到 $default_record_dir，可用 PI05_RECAP_DIR 覆盖。
--session NAME 为本次 RECAP 测试命名。新会话自动分配唯一编号，切换权重或回位时保留。
--weight-name NAME 为当前权重添加显示名。切换权重后恢复自动命名。
i 标硬摁开始，再按 i 标结束，支持多段，录制和控制继续。已标硬摁的回合复核后记为失败。
h 请求接管，GELLO 扳机匹配后按回车确认，空格结束，结束后复核标签。
V4 根目录 $v4_checkpoint_root
V5 根目录 $v5_checkpoint_root

示例：
  $script --name sim/6000 --check
  $script --name mix/4000 --recap --session "黄块第一轮" --weight-name "Mix 4k"
  $script --checkpoint /path/to/round2_filtered/500 --check  # 真机 RECAP 推理，正优势由服务端添加
  $script --name ft-mix6k/1500 --recap --split train
  $script --name v5/pi05_ur10e_yellow_v5_joint/round1-joint/1000 --recap

  # 默认启动黄块 V3 sim 8000 best
  $script

  # 快速切换黄块 V3 目录内其他权重（自动匹配 sim / mix 配置）
  $script --name ppu06-sim-5000
  $script --name ppu06-sim-7000
  $script --name ppu07-mix-1500
  $script --name ppu07-mix-5000

  # 直接指定含模型和归一化的黄块 V3/V4/V5 权重目录
  $script --checkpoint "$v4_checkpoint_root/mix/4000" --check
EOF
}

load_robot_environment() {
    set +u
    source /opt/ros/humble/setup.bash
    source "$PI05_CONDA_SH"
    conda activate fast
    set -u
}

listening() {
    [[ -n "$(ss -H -ltn "sport = :$1")" ]]
}

camera_status() {
    bash "$script_dir/camera_status.sh" "${TELEOP_ROOT:-$HOME/code/teleopration-gello}" "$1" "$2"
}

check_service_conflicts() {
    if listening 8765; then
        echo 'OpenPI 模型端口 8765 已占用，请先退出原模型服务。' >&2
        return 1
    fi
    if tmux has-session -t '=pi05-ur10e-cbr-full76' 2>/dev/null ||
        tmux has-session -t '=ur10e-capture' 2>/dev/null ||
        pgrep -u "$UID" -f '(^|[ /])run_ur10e_rtc[.]py( |$)' >/dev/null; then
        echo 'CBR 或录制会话仍在运行，请先退出该会话。' >&2
        return 1
    fi
    if listening 8023; then
        if [[ -n $(ss -H -tn state established 'sport = :8023') ]]; then
            echo '双相机可能仍由 CBR 或其他客户端使用，请先退出原控制程序。' >&2
            return 1
        fi
        (
            PI05_CONDA_SH="${PI05_CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
            load_robot_environment
            camera_status python check
        )
        echo '复用现有双相机服务 8023，退出本会话时保留该服务。'
    fi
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
            if listening 8023; then
                echo '监控已有双相机服务 8023'
                camera_status python monitor
                return
            fi
            exec ./examples/ur10e_capture/start_camera_service.sh
            ;;
        model)
            resolve_defaults
            export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/code/PI0.5/examples/ur10e_slot/.venv}"
            export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4
            rtc_args=()
            if [[ $rtc_version == v2 ]]; then
                rtc_args=(--rtc-denoise-steps "${PI05_RTC_DENOISE_STEPS:-10}")
            fi
            printf '启动黄块 OpenPI RTC %s 推理服务:\n  config:     %s\n  checkpoint: %s\n' "${rtc_version^^}" "$policy_config" "$checkpoint"
            if [[ $policy_config == "$cbr_config" ]]; then
                exec ./run-python -u "$script_dir/serve_cbr.py" --root "$cbr_root" --checkpoint "$checkpoint" \
                    --port 8765 --control-hz "$cbr_hz" --denoise-steps "${PI05_RTC_DENOISE_STEPS:-10}"
            fi
            if [[ -n $cfg_scale ]]; then
                printf 'RECAP-5 CFG scale=%s\n' "$cfg_scale"
                rtc_args+=(--cfg-scale "$cfg_scale")
            fi
            server=scripts/serve_policy.py
            if [[ -n $ref_pos ]]; then
                server=scripts/serve_pos224.py
                rtc_args+=(--measured-hold-pos "$ref_pos")
            fi
            exec ./run-python "$server" --port 8765 --control-hz "$control_hz" --rtc --rtc-version "$rtc_version" "${rtc_args[@]}" policy:checkpoint \
                --policy.config="$policy_config" --policy.dir="$checkpoint"
            ;;
        backend)
            load_robot_environment
            export PI05_SLOT_HOMING=1
            export PYTHONPATH="$cbr_root/src${PYTHONPATH:+:$PYTHONPATH}"
            exec ./examples/ur10e_capture/start_ur10e_backend.sh
            ;;
        rollout)
            load_robot_environment
            resolve_defaults
            export PI05_SLOT_CONTROL_HZ="$control_hz"
            export PI05_CBR_HZ="$cbr_hz"
            export PI05_PANE_LAUNCHER="$script" PI05_SLOT_TMUX_SESSION="$session" ROBOT_IP="$robot_ip"
            export PI05_RTC_VERSION="$rtc_version" PI05_CHECKPOINT="$checkpoint" PI05_POLICY_CONFIG="$policy_config" PI05_MAX_STEPS="$max_steps_override" PI05_PROMPT="$prompt"
            export PYTHONPATH="$repo/.venv/ur10e-client-deps:$repo/src:$repo/packages/openpi-client/src:$repo/examples/ur10e_capture:$TELEOP_ROOT${PYTHONPATH:+:$PYTHONPATH}"
            if [[ -n "$record_dir" ]]; then
                python examples/ur10e_capture/ur_capture/recap_recovery.py "$record_dir"
            fi
            printf '当前权重：%s（config=%s, rtc=%s）\n' "$checkpoint" "$policy_config" "$rtc_version"
            printf '当前 prompt：%s\n' "$prompt"
            printf '%s\n' "等待相机和 OpenPI 模型服务就绪…"
            deadline=$((SECONDS + 900))
            until listening 8023 && curl --noproxy 127.0.0.1 -fsS --max-time 1 http://127.0.0.1:8765/healthz >/dev/null 2>&1; do
                if (( SECONDS >= deadline )); then
                    printf '%s\n' "相机或模型服务未就绪，请查看对应窗格。" >&2
                    exit 1
                fi
                sleep 1
            done
            camera_status python check
            record_args=()
            if [[ -n "$record_dir" ]]; then
                printf 'RECAP 录制目录 %s（%s）\n' "$record_dir" "$split"
                record_args=(--recap "$record_dir" --split "$split")
                if [[ -n $session_name ]]; then record_args+=("--session=$session_name"); fi
                if [[ -n $weight_name ]]; then record_args+=("--weight-name=$weight_name"); fi
                if [[ -n $leader ]]; then record_args+=(--gello-port "$leader"); fi
            fi
            exec python examples/ur10e_basket/manual_chunk_ur10e.py robot --direct --rtc --init-first \
                --robot-ip "$robot_ip" --max-steps "$max_steps" --prompt "$prompt" "${record_args[@]}"
            ;;
        *)
            printf '%s\n' "未知窗格：$1" >&2
            exit 2
            ;;
    esac
}

if [[ ${1:-} == --quit ]]; then
    target_session="$session"
    if tmux has-session -t "=$target_session" 2>/dev/null; then
        backend_pane="$(tmux list-panes -t "=$target_session" -F '#{pane_id}|#{@slot_title}' | awk -F'|' '$2 == "UR10e backend" {print $1; exit}')"
        if [[ -n $backend_pane ]]; then
            tmux send-keys -t "$backend_pane" C-c || true
            sleep 0.5
        fi
    fi
    if tmux has-session -t "=$target_session" 2>/dev/null; then
        stop_ur_dashboard
        # Get the actual session directory, even for --quit from a fresh terminal. Never wait for video decoding.
        audit_root="$(tmux show-option -qv -t "=$target_session:" @slot_recap_dir 2>/dev/null || true)"
        if [[ -n "$audit_root" ]]; then
            python3 "$repo/examples/ur10e_recap/exit_audit.py" --exit "$audit_root" ||
                echo '后台验收未启动，原始数据仍可离线验收。' >&2
        fi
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
    # A manually supplied name belongs only to the previous checkpoint.
    weight_name=""
    ref_pos=""
    cfg_scale=""  # Never carry an override to another checkpoint.
    # Re-detect matching config and RTC version from the newly selected checkpoint's metadata.pt.
    policy_config=""
    rtc_version=""
    resolve_defaults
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
    if [[ -n $record_dir ]]; then
        test_session_id="$(tmux show-option -qv -t "$session" @slot_recap_session_id)"
        session_name="$(tmux show-option -qv -t "$session" @slot_recap_session_name)"
        [[ -n $test_session_id ]] || { echo '旧会话缺少测试场次编号，请正常退出后重新开始。' >&2; exit 1; }
        remember_recording
    fi
    share_environment
    printf '正在切换权重并重载模型窗格（%s）：\n  checkpoint: %s\n  config:     %s\n  rtc:        %s\n' \
        "$model_pane" "$checkpoint" "$policy_config" "$rtc_version"
    tmux set-option -t "$session" @slot_recap_active_config "$policy_config"
    tmux set-option -t "$session" @slot_recap_cbr_hz "$cbr_hz"
    tmux set-option -p -t "$model_pane" @slot_title "OpenPI RTC ${rtc_version^^}"
    tmux respawn-pane -k -t "$model_pane" env "${shared[@]}" bash "$script" --pane model
    # Wait for the previous server to release port 8765 before rollout polls /healthz.
    for _ in $(seq 1 40); do
        listening 8765 || break
        sleep 0.2
    done
    if [[ -n ${TMUX_PANE:-} ]]; then
        exec tmux respawn-pane -k -t "$TMUX_PANE" env "${shared[@]}" bash "$script" --pane rollout
    fi
    exec env "${shared[@]}" bash "$script" --pane rollout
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
    export PI05_RTC_VERSION="$rtc_version" PI05_CHECKPOINT="$checkpoint" PI05_POLICY_CONFIG="$policy_config" PI05_MAX_STEPS="$max_steps_override" PI05_PROMPT="$prompt" PI05_SLOT_TMUX_SESSION="$session"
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
        --cfg-scale)
            [[ -n ${2:-} ]] || { echo "需要 CFG 系数" >&2; exit 2; }
            cfg_scale="$2"
            override_requested=1
            shift 2
            ;;
        --check)
            check_only=1
            shift
            ;;
        --recap)
            record_dir="${PI05_RECAP_DIR:-$default_record_dir}"
            override_requested=1
            shift
            if (( $# )) && [[ $1 != -* ]]; then
                [[ -n $1 ]] || { usage >&2; exit 2; }
                record_dir="$1"
                shift
            fi
            ;;
        --split|--gello-port|--session|--weight-name)
            [[ -n ${2:-} && $2 != --* ]] || { usage >&2; exit 2; }
            if [[ $1 == --session || $1 == --weight-name ]]; then
                [[ $2 =~ [^[:space:]] && $2 != *[[:cntrl:]]* ]] || { echo '场次和权重名需为非空单行文本。' >&2; exit 2; }
            fi
            case "$1" in
                --split) split="$2" ;;
                --gello-port) leader="$2" ;;
                --session) session_name="$2" ;;
                --weight-name) weight_name="$2" ;;
            esac
            override_requested=1
            shift 2
            ;;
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
            checkpoint=""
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
        --control-hz)
            [[ ${2:-} == 30 || ${2:-} == 60 ]] || { echo '需要 --control-hz 30 或 60' >&2; exit 2; }
            control_hz="$2"
            override_requested=1
            shift 2
            ;;
        --measured-hold-pos)
            [[ -n ${2:-} ]] || { echo '缺少独立确认的正夹读数' >&2; exit 2; }
            ref_pos="$2"
            override_requested=1
            shift 2
            ;;
        --cbr-hz)
            [[ ${2:-} == 30 || ${2:-} == 60 ]] || { echo '需要 --cbr-hz 30 或 60' >&2; exit 2; }
            cbr_hz="$2"
            override_requested=1
            shift 2
            ;;
        --max-steps)
            if (( $# < 2 )) || [[ ! "$2" =~ ^[0-9]+$ ]]; then
                printf '参数 --max-steps 需要一个非负整数（例如 900 表示 30 s，0 表示不限制）\n' >&2
                exit 2
            fi
            max_steps_override="$2"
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

if [[ -z "$record_dir" && ( -n "$session_name" || -n "$weight_name" ) ]]; then
    echo '请配合 --recap 使用 --session 和 --weight-name。' >&2
    exit 2
fi
resolve_defaults
if (( check_only )); then
    printf 'max_steps=%s\n' "$max_steps"
    if [[ $policy_config != "$cbr_config" ]]; then
        printf 'control_hz=%s\n' "$control_hz"
        if [[ $control_hz == 60 ]]; then
            printf '%s\n' 'native_action_hz=30' 'recording_hz=30' 'inference_hz=7' 'first_ticks=12' 'lead_ticks=9..10' 'prefix_frames=5'
        fi
        [[ -z $ref_pos ]] || printf 'measured_hold_pos=%s\n' "$ref_pos"
    fi
    if [[ $policy_config == "$cbr_config" ]]; then
        printf 'checkpoint_file=best_action_expert.safetensors\ncontrol_hz=%s\n' "$cbr_hz"
        if [[ $cbr_hz == 30 ]]; then
            printf '%s\n' 'rtc_queue=AsyncRTCActionQueue' 'execution_horizon=15' 'lead_steps=adaptive'
        else
            printf '%s\n' 'inference_hz=7' 'first_ticks=12' 'lead_ticks=9..10'
        fi
    fi
    printf 'checkpoint=%s\nconfig=%s\nrtc=%s\nrecap=%s\nsplit=%s\n' "$checkpoint" "$policy_config" "$rtc_version" "${record_dir:-off}" "$split"
    if [[ -n $record_dir ]]; then
        printf 'session=%s\nweight_name=%s\n' "${session_name:-自动生成}" "${weight_name:-$(python3 "$labels" "$checkpoint" "$policy_config")}"
    fi
    if [[ -n "$cfg_scale" ]]; then
        printf 'recap_policy=5\ncfg_scale=%s\nrtc_denoise_steps=%s\n' "$cfg_scale" "${PI05_RTC_DENOISE_STEPS:-10}"
    fi
    if [[ $policy_config == pi05_ur10e_yellow_real_recap ]]; then
        printf 'default_advantage=positive\nrtc_denoise_steps=%s\n' "${PI05_RTC_DENOISE_STEPS:-10}"
    fi
    exit 0
fi
if [[ -n "$record_dir" ]]; then
    if [[ $record_dir == "$capture_mount"/* ]] && ! mountpoint -q -- "$capture_mount"; then
        printf '采集盘 %s 未挂载，已取消启动，避免写入系统盘。\n' "$capture_mount" >&2
        exit 1
    fi
    mkdir -p -- "$record_dir"/{pending,reviewed}
    for folder in "$record_dir"/{pending,reviewed}; do
        probe="$(mktemp -- "$folder/.recap-write.XXXXXXXX")"
        rm -- "$probe"
    done
fi
model_title="OpenPI RTC ${rtc_version^^}"

if ! tmux has-session -t "=$session" 2>/dev/null; then
    check_service_conflicts

    if [[ -n "$record_dir" ]]; then
        test_session_id="$(python3 "$labels")"
        session_name="${session_name:-$test_session_id}"
    fi
    share_environment
    camera=$(tmux new-session -d -s "$session" -n slot -c "$repo" -P -F '#{pane_id}')
    tmux set-option -t "$session" @slot_recap_active_config "$policy_config"
    tmux set-option -t "$session" @slot_recap_cbr_hz "$cbr_hz"
    tmux set-option -t "$session" @slot_recap_dir "$record_dir"
    tmux set-option -t "$session" @slot_recap_split "$split"
    if [[ -n $record_dir ]]; then remember_recording; fi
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
    tmux respawn-pane -k -t "$camera" env "${shared[@]}" bash "$script" --pane camera
    tmux respawn-pane -k -t "$model" env "${shared[@]}" bash "$script" --pane model
    tmux respawn-pane -k -t "$backend" env "${shared[@]}" bash "$script" --pane backend
    tmux respawn-pane -k -t "$rollout" env "${shared[@]}" bash "$script" --pane rollout
    tmux select-pane -t "$rollout"
else
    active_config="$(tmux show-option -qv -t "$session" @slot_recap_active_config)"
    if (( override_requested )) && [[ $active_config == "$cbr_config" && $policy_config == "$cbr_config" ]]; then
        if [[ $(tmux show-option -qv -t "$session" @slot_recap_cbr_hz) != "$cbr_hz" ]]; then
            echo '当前 CBR 会话的控制模式不同或版本较旧。请正常退出后重新启动。' >&2
            exit 1
        fi
    fi
    if (( override_requested )) && [[ $active_config != "$policy_config" && ( $active_config == "$cbr_config" || $policy_config == "$cbr_config" ) ]]; then
        echo "已有会话使用其他权重。请在回位窗格按 s 切换，或正常退出后重新启动。" >&2
        exit 1
    fi
    if [[ -n "$record_dir" && ( $(tmux show-option -qv -t "$session" @slot_recap_dir) != "$record_dir" || $(tmux show-option -qv -t "$session" @slot_recap_split) != "$split" ) ]]; then
        echo "已有会话的录制目录或划分不同。请先正常结束旧会话，避免误录。" >&2
        exit 1
    fi
    if [[ -n $(tmux show-option -qv -t "$session" @slot_recap_dir) ]]; then
        # Reattaching, including recovery of a dead pane, must never relabel a live session.
        active_name="$(tmux show-option -qv -t "$session" @slot_recap_session_name)"
        active_weight="$(tmux show-option -qv -t "$session" @slot_recap_weight_name)"
        if [[ ( -n $session_name && $session_name != "$active_name" ) || ( -n $weight_name && $weight_name != "$active_weight" ) ]]; then
            echo "已有录制场次 $active_name，不能修改场次或权重名。请先正常退出旧会话。" >&2
            exit 1
        fi
        session_name="$active_name"
        weight_name="$active_weight"
        test_session_id="$(tmux show-option -qv -t "$session" @slot_recap_session_id)"
        if [[ -n $test_session_id ]]; then
            record_dir="$(tmux show-option -qv -t "$session" @slot_recap_dir)"
            split="$(tmux show-option -qv -t "$session" @slot_recap_split)"
            checkpoint="$(tmux show-option -qv -t "$session" @slot_recap_checkpoint)"
            policy_config=""
            cfg_scale="$(tmux show-option -qv -t "$session" @slot_recap_cfg_scale)"
            resolve_defaults
            printf '复用场次 %s (%s)，当前权重 %s\n' "$session_name" "$test_session_id" "$checkpoint"
        fi
    fi
    share_environment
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
        tmux respawn-pane -t "$pane" env "${shared[@]}" bash "$script" --shell "$role"
    done < <(tmux list-panes -t "$session:slot" -F '#{pane_id}|#{pane_dead}|#{@slot_title}')
fi

tmux set-option -t "$session" mouse on

if (( detach )); then
    printf 'tmux attach -t %s\n' "$session"
elif [[ -n ${TMUX:-} ]]; then
    exec tmux switch-client -t "$session"
else
    exec tmux attach-session -t "$session"
fi
