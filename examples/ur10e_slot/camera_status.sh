#!/usr/bin/env bash
# Check the local dual-camera service without starting, configuring or stopping it.
set -euo pipefail
teleop=$1
python_bin=$2
mode=$3
[[ $mode == check || $mode == monitor ]] || exit 2
listener="$(ss -H -ltnp 'sport = :8023')"
if [[ ! $listener =~ pid=([0-9]+), ]] ||
    ! grep -Fxzq 'teleoperation.cli.start_dual_camera_service' "/proc/${BASH_REMATCH[1]}/cmdline"; then
    echo '8023 未检测到可复用的双相机服务。' >&2
    exit 1
fi
cd "$teleop"
set +u -a
source "${TRAINING_CAPTURE_CONFIG:-config/training_capture.env}"
set +a
exec "$python_bin" -u - "$mode" <<'PY'
import os
import sys
import time
from teleoperation.capture.camera_service import CameraServiceClient, validate_camera_service_contract

env = os.environ
client = CameraServiceClient(host="127.0.0.1", port=8023, authkey=env.get("CAMERA_SERVICE_AUTHKEY", "teleoperation-camera-v1"))
client.connect(timeout_sec=3)
try:
    validate_camera_service_contract(
        client.describe(), opst_serial=env["OPST_SERIAL"], wrist_serial=env["WRIST_SERIAL"],
        width=int(env["CAPTURE_WIDTH"]), height=int(env["CAPTURE_HEIGHT"]), fps=int(env["CAPTURE_FPS"]),
    )
    previous = client.status()["latest_pair_sequence"]
    while True:
        time.sleep(0.25 if sys.argv[1] == "check" else 2)
        status = client.status()
        seq = status["latest_pair_sequence"]
        if not status["ready"] or seq <= previous:
            raise SystemExit("双相机未就绪或画面未更新")
        print(f"双相机就绪  帧号 {seq}  同步偏差 {status['latest_camera_skew_ms']:.2f} ms")
        if sys.argv[1] == "check":
            break
        previous = seq
finally:
    client.close()
PY
