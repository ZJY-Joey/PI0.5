from __future__ import annotations

import argparse
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import threading
import time

from teleoperation.capture.camera_service import CAMERA_SERVICE_SCHEMA_VERSION
from teleoperation.capture.camera_service import DEFAULT_CAMERA_SERVICE_AUTHKEY
from teleoperation.capture.camera_service import DEFAULT_CAMERA_SERVICE_HOST
from teleoperation.capture.camera_service import DEFAULT_CAMERA_SERVICE_PORT
from teleoperation.capture.camera_service import CameraServiceClient
from teleoperation.capture.camera_service import validate_camera_service_contract
from teleoperation.capture.episode import EpisodeRecord
from teleoperation.capture.episode import RawEpisodeWriter
from teleoperation.cli.record_training_episode import SingleKeyReader
from teleoperation.cli.record_training_episode import _load_calibration
from teleoperation.cli.record_training_episode import _prompt_outcome
from teleoperation.cli.record_training_episode import _validate_capture_start_state
from teleoperation.cli.record_training_episode import _validate_color_controls
from teleoperation.ros2.training_telemetry import TrainingTelemetryBuffer
from teleoperation.ros2.training_telemetry import make_training_telemetry_node

from ur_capture.recording_gate import start_following


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record a synchronized UR10e + dual-D435 raw training episode."
    )
    parser.add_argument("--opst-serial", required=True, help="Fixed third-person D435 serial.")
    parser.add_argument("--wrist-serial", required=True, help="Wrist-mounted D435 serial.")
    parser.add_argument("--capture-width", type=int, default=640)
    parser.add_argument("--capture-height", type=int, default=480)
    parser.add_argument(
        "--capture-fps",
        type=int,
        required=True,
        help="An exact color profile reported by teleop-list-realsense.",
    )
    parser.add_argument(
        "--training-contract-fps",
        type=float,
        default=None,
        help=(
            "Target training timeline. Defaults to the native capture FPS; set 25 "
            "explicitly only for an existing 25 Hz checkpoint/export contract."
        ),
    )
    parser.add_argument("--opst-exposure-us", type=float, default=None)
    parser.add_argument("--opst-gain", type=float, default=None)
    parser.add_argument("--opst-white-balance", type=float, default=None)
    parser.add_argument("--wrist-exposure-us", type=float, default=None)
    parser.add_argument("--wrist-gain", type=float, default=None)
    parser.add_argument("--wrist-white-balance", type=float, default=None)
    parser.add_argument("--camera-service-host", default=DEFAULT_CAMERA_SERVICE_HOST)
    parser.add_argument("--camera-service-port", type=int, default=DEFAULT_CAMERA_SERVICE_PORT)
    parser.add_argument("--camera-service-authkey", default=DEFAULT_CAMERA_SERVICE_AUTHKEY)
    parser.add_argument("--camera-service-connect-timeout", type=float, default=5.0)
    parser.add_argument("--output-root", default="recordings/training_raw")
    parser.add_argument("--episode-name", default=None)
    parser.add_argument("--task", required=True, help="Task label, e.g. moving_lemon_pick.")
    parser.add_argument("--prompt", help="Natural-language task instruction for training.")
    parser.add_argument("--operator", required=True, help="Operator identifier.")
    parser.add_argument("--object", dest="object_name", required=True, help="Object/category label.")
    parser.add_argument("--session", default="", help="Collection session identifier.")
    parser.add_argument(
        "--opst-calibration",
        required=True,
        help="AprilTag board calibration JSON for the fixed opst_cam.",
    )
    parser.add_argument(
        "--wrist-calibration",
        default=None,
        help="Optional wrist camera calibration/hand-eye JSON; a one-pose board estimate is diagnostic only.",
    )
    parser.add_argument("--expected-teleop-source", choices=("avp", "gello"))
    parser.add_argument("--expected-capture-seq", type=int)
    parser.add_argument("--telemetry-topic", default="Training_Telemetry")
    parser.add_argument(
        "--dataset-role",
        choices=("human_expert_visited", "simulation_mock"),
        default="human_expert_visited",
        help="Keep mock pipeline checks separate from real expert demonstrations.",
    )
    parser.add_argument("--pre-roll-sec", type=float, default=0.6)
    parser.add_argument("--post-roll-sec", type=float, default=0.8)
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Automatic active duration. Use 0 for interactive stop operation.",
    )
    parser.add_argument(
        "--single-key-control",
        action="store_true",
        help="Start immediately, stop with Space, and select outcome with s/f/d.",
    )
    parser.add_argument("--outcome", choices=("success", "failure", "discard"), default=None)
    parser.add_argument("--failure-reason", default="")
    parser.add_argument("--max-camera-skew-ms", type=float, default=20.0)
    parser.add_argument(
        "--camera-pair-timeout-ms",
        type=float,
        default=50.0,
        help="Maximum wait for a future wrist frame before choosing the nearest buffered frame.",
    )
    parser.add_argument("--max-telemetry-age-ms", type=float, default=80.0)
    parser.add_argument(
        "--required-start-joints",
        type=float,
        nargs=6,
        default=None,
        metavar="Q",
        help="Require this six-joint capture start pose before recording.",
    )
    parser.add_argument("--start-joint-tolerance-rad", type=float, default=0.015)
    parser.add_argument("--start-gripper-open-min", type=float, default=0.88)
    parser.add_argument("--min-frames", type=int, default=21)
    parser.add_argument("--png-compression", type=int, default=3)
    return parser.parse_args()


def _git_revision() -> dict[str, object]:
    repo = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"revision": revision, "dirty": dirty}
    except Exception:
        return {"revision": "unknown", "dirty": None}


def _read_recording_line(fd: int, *, wait: bool) -> bool:
    """Read one control line without buffering the collector's next command."""
    if not wait and not select.select([fd], [], [], 0.0)[0]:
        return False
    while True:
        byte = os.read(fd, 1)
        if byte == b"\n":
            return True
        if not byte:
            raise EOFError("录制控制输入已关闭")


def main() -> None:
    args = parse_args()
    if args.training_contract_fps is None:
        args.training_contract_fps = float(args.capture_fps)
    is_mock = args.dataset_role == "simulation_mock"
    if args.opst_serial == args.wrist_serial:
        raise ValueError("opst_cam and wrist_cam must use different RealSense serials")
    if args.capture_fps <= 0 or args.training_contract_fps <= 0:
        raise ValueError("capture and training FPS must be positive")
    if args.pre_roll_sec < 0 or args.post_roll_sec < 0 or args.duration < 0:
        raise ValueError("roll and duration values must be non-negative")
    if (
        args.max_camera_skew_ms <= 0
        or args.camera_pair_timeout_ms <= 0
        or args.max_telemetry_age_ms <= 0
        or args.camera_service_connect_timeout <= 0
    ):
        raise ValueError("timing limits must be positive")

    opst_calibration, opst_calibration_source = _load_calibration(
        args.opst_calibration,
        expected_camera_name="opst_cam",
        serial=args.opst_serial,
    )
    wrist_calibration, wrist_calibration_source = _load_calibration(
        args.wrist_calibration,
        expected_camera_name="wrist_cam",
        serial=args.wrist_serial,
    )

    try:
        import rclpy
    except ImportError as exc:
        raise RuntimeError("ROS2 rclpy is required; source ROS2 before recording") from exc

    telemetry_buffer = TrainingTelemetryBuffer()
    rclpy.init()
    try:
        telemetry_node = make_training_telemetry_node(telemetry_buffer, args.telemetry_topic)
    except BaseException:
        if rclpy.ok():
            rclpy.shutdown()
        raise
    spin_thread = threading.Thread(
        target=rclpy.spin,
        args=(telemetry_node,),
        name="training-telemetry-spin",
        daemon=True,
    )
    spin_thread.start()

    camera_client = CameraServiceClient(
        host=args.camera_service_host,
        port=args.camera_service_port,
        authkey=args.camera_service_authkey,
    )
    gate_name = None
    follow_connection = None
    camera_description = None
    writer = None
    final_path = None
    report = None
    stop_requested = False
    stop_input_fd = None
    active_key_reader = None
    try:
        camera_client.connect(timeout_sec=args.camera_service_connect_timeout)
        camera_description = camera_client.describe()
        validate_camera_service_contract(
            camera_description,
            opst_serial=args.opst_serial,
            wrist_serial=args.wrist_serial,
            width=args.capture_width,
            height=args.capture_height,
            fps=args.capture_fps,
        )
        service_cameras = camera_description.get("cameras") or {}
        _validate_color_controls(
            service_cameras.get("opst_cam") or {},
            camera_name="opst_cam",
            exposure_us=args.opst_exposure_us,
            gain=args.opst_gain,
            white_balance=args.opst_white_balance,
        )
        _validate_color_controls(
            service_cameras.get("wrist_cam") or {},
            camera_name="wrist_cam",
            exposure_us=args.wrist_exposure_us,
            gain=args.wrist_gain,
            white_balance=args.wrist_white_balance,
        )
        service_pairing = camera_description.get("pairing") or {}
        service_pair_timeout_ms = float(service_pairing.get("pair_timeout_ms", -1.0))
        service_max_skew_ms = float(service_pairing.get("max_camera_skew_ms", -1.0))
        if abs(service_pair_timeout_ms - args.camera_pair_timeout_ms) > 1e-9:
            raise ValueError(
                f"camera service pair timeout {service_pair_timeout_ms} ms differs from "
                f"recording contract {args.camera_pair_timeout_ms} ms"
            )
        if abs(service_max_skew_ms - args.max_camera_skew_ms) > 1e-9:
            raise ValueError(
                f"camera service max skew {service_max_skew_ms} ms differs from "
                f"recording contract {args.max_camera_skew_ms} ms"
            )
        camera_status = camera_client.status()
        if not camera_status.get("ready"):
            raise RuntimeError(f"persistent camera service is not ready: {camera_status}")
        print("Waiting for capture-ready UR state and gripper telemetry...")
        capture_start_telemetry = telemetry_buffer.wait_for_capture_state(
            timeout_sec=10.0,
            require_gripper_actual=not is_mock,
        )
        if not is_mock:
            capture_state = capture_start_telemetry.payload
            if (
                args.expected_capture_seq is not None
                and capture_state.get("capture_init_seq") != args.expected_capture_seq
            ):
                raise RuntimeError("采集初始化序号已改变，请重新按 q")
            if (
                args.expected_teleop_source is not None
                and capture_state.get("teleop_source", "avp") != args.expected_teleop_source
            ):
                raise RuntimeError("遥操作来源与采集会话不符，请重新按 q")
            _validate_capture_start_state(
                capture_state,
                required_joints=args.required_start_joints,
                joint_tolerance_rad=args.start_joint_tolerance_rad,
                gripper_open_min=args.start_gripper_open_min,
            )
            if capture_state.get("teleop_source") == "gello":
                gate_name = capture_state.get("gello_recording_gate")
                if not gate_name:
                    raise RuntimeError("GELLO 采集后端未就绪，请重启新版 UR 后端并用 collect 按 q")
        print("Using persistent dual D435 camera service...")
        camera_client.latest_pair()

        metadata = {
            "dataset_role": args.dataset_role,
            "data_origin": (
                "live_cameras_live_read_only_robot_state_synthetic_action"
                if is_mock
                else "live_human_teleoperation"
            ),
            "eligible_for_training_export": not is_mock,
            "task": args.task,
            **({"prompt": args.prompt} if args.prompt else {}),
            "operator": args.operator,
            "object": args.object_name,
            "session": args.session,
            "capture_fps": args.capture_fps,
            "training_contract_fps": args.training_contract_fps,
            "required_start_state": {
                "joint_positions_rad": args.required_start_joints,
                "joint_tolerance_rad": args.start_joint_tolerance_rad,
                "gripper_open_positive_min": args.start_gripper_open_min,
            },
            "capture_matches_training_contract": abs(args.capture_fps - args.training_contract_fps) < 1e-9,
            "teleop_source": capture_start_telemetry.payload.get(
                "teleop_source", "mock" if is_mock else "avp"
            ),
            "robot": {
                "type": "ur10e",
                "state_frame": "ur_base",
                "action_semantics": (
                    "synthetic_mock_pick_target_not_sent_to_hardware"
                    if is_mock
                    else "controller_observed_target_tcp_and_gripper_pre"
                ),
                "gripper_action_semantics": "+1_open_-1_close",
                "gripper_action_source": ("synthetic_mock" if is_mock else "robotiq_urcap_PRE"),
                "gripper_state_source": ("not_sampled_in_mock" if is_mock else "robotiq_urcap_POS"),
                "hardware_commands_sent": not is_mock,
                "telemetry_topic": args.telemetry_topic,
            },
            "cameras": {
                "opst_cam": (camera_description.get("cameras") or {}).get("opst_cam"),
                "wrist_cam": (camera_description.get("cameras") or {}).get("wrist_cam"),
            },
            "camera_service": {
                "schema_version": CAMERA_SERVICE_SCHEMA_VERSION,
                "source": "persistent_local_dual_realsense_service",
                "started_monotonic_ns": camera_description.get("started_monotonic_ns"),
                "preview": camera_description.get("preview"),
            },
            "calibration": {
                "opst_cam": opst_calibration,
                "wrist_cam": wrist_calibration,
                "wrist_note": "A fixed one-pose board estimate is not a hand-eye calibration.",
            },
            "timing_contract": {
                "primary_clock": "opst_cam_device_timestamp_mapped_to_host_monotonic",
                "camera_pairing": "persistent_service_nearest_capture_monotonic_ns_unique_frame",
                "robot_pairing": "latest_complete_robot_sample_at_or_before_camera_capture",
                "action_application_feedback": (
                    "record_controller_observation_independent_of_operator_input"
                ),
                "slow_observation": "adjacent_capture_frame_ids",
                "fast_flow_pair": "opst_cam_exact_t_minus_2_and_t",
                "fast_flow_reference_interval_s": 0.08,
                "fast_flow_temporal_scale": "0.08 / actual_pair_interval_s",
                "max_camera_skew_ms": args.max_camera_skew_ms,
                "camera_pair_timeout_ms": args.camera_pair_timeout_ms,
                "max_telemetry_age_ms": args.max_telemetry_age_ms,
            },
            "git": _git_revision(),
        }
        writer = RawEpisodeWriter(
            args.output_root,
            metadata=metadata,
            expected_fps=args.capture_fps,
            png_compression=args.png_compression,
            episode_name=args.episode_name,
        )
        calibration_directory = writer.in_progress_path / "calibration"
        for camera_name, source in (
            ("opst_cam", opst_calibration_source),
            ("wrist_cam", wrist_calibration_source),
        ):
            if source is None:
                continue
            calibration_directory.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, calibration_directory / f"{camera_name}.json")

        if args.single_key_control:
            print("起点与相机检查完成。准备预录。", flush=True)
            active_key_reader = SingleKeyReader()
            active_key_reader.__enter__()
        else:
            print("Robot/cameras ready. Press Enter to begin pre-roll: ", end="", flush=True)
            _read_recording_line(sys.stdin.fileno(), wait=True)
        active_start = time.monotonic() + args.pre_roll_sec
        active_start_ns = int(active_start * 1e9)
        # The camera service remains live while the prompt is displayed. Start
        # this episode from the next service pair without reopening either D435.
        initial_pair_sequence = camera_client.latest_pair().pair_sequence
        if args.duration <= 0 and not args.single_key_control:
            print("Recording. Press Enter to stop the active episode: ", end="", flush=True)
            stop_input_fd = sys.stdin.fileno()
        else:
            print(
                f"Recording pre-roll={args.pre_roll_sec:.2f}s, active={args.duration:.2f}s, "
                f"post-roll={args.post_roll_sec:.2f}s"
            )

        announced = False
        first_active_frame = None
        frame_index = 0
        last_pair_sequence = initial_pair_sequence
        active_stop = active_start + args.duration if args.duration > 0 else None
        post_stop = None
        last_status = time.monotonic()
        while True:
            now = time.monotonic()
            if active_key_reader is not None:
                key = active_key_reader.read(timeout_sec=0.0)
                if key == " ":
                    stop_requested = True
            if stop_input_fd is not None and not stop_requested:
                stop_requested = _read_recording_line(stop_input_fd, wait=False)
            if active_stop is not None and now >= active_stop:
                stop_requested = True
            if stop_requested and post_stop is None:
                if follow_connection is not None:
                    follow_connection.close()
                    follow_connection = None
                post_stop = now + args.post_roll_sec
                print(f"Active episode stopped; recording {args.post_roll_sec:.2f}s post-roll.")
            if post_stop is not None and now >= post_stop:
                break
            if (
                not announced
                and not stop_requested
                and first_active_frame is not None
                and writer.written_count > first_active_frame
            ):
                # The writer advances this counter after both PNGs and the record are written.
                if gate_name:
                    follow_connection = start_following(gate_name)
                announced = True
                print("episode 开始。操作完成后按空格停止。", flush=True)
            pair = camera_client.wait_next_pair(last_pair_sequence, timeout_sec=3.0)
            if pair.pair_sequence != last_pair_sequence + 1:
                raise RuntimeError(
                    f"camera service frame gap: expected pair {last_pair_sequence + 1}, "
                    f"got {pair.pair_sequence}; increase CAMERA_BUFFER_SEC or reduce writer load"
                )
            last_pair_sequence = pair.pair_sequence
            opst_frame = pair.opst_frame
            wrist_frame = pair.wrist_frame
            camera_skew_ms = pair.camera_skew_ms
            if camera_skew_ms > args.max_camera_skew_ms:
                raise RuntimeError(
                    f"camera pair skew {camera_skew_ms:.3f} ms exceeds {args.max_camera_skew_ms:.3f} ms"
                )
            telemetry = telemetry_buffer.latest_at_or_before(
                opst_frame.capture_monotonic_ns,
                timeout_sec=max(args.max_telemetry_age_ms / 1000.0, 0.04),
            )
            if not is_mock and (
                telemetry.payload.get("capture_init_state") != "ready"
                or not telemetry.payload.get("teleop_armed")
                or telemetry.payload.get("capture_init_seq")
                != capture_start_telemetry.payload.get("capture_init_seq")
                or telemetry.payload.get("teleop_source", "avp") != metadata["teleop_source"]
            ):
                raise RuntimeError("录制期间遥操作输入中断或机械臂被重新初始化")
            if first_active_frame is None and not stop_requested and opst_frame.capture_monotonic_ns >= active_start_ns:
                age_ns = opst_frame.capture_monotonic_ns - telemetry.sample_monotonic_ns
                if gate_name and age_ns > args.max_telemetry_age_ms * 1e6:
                    raise RuntimeError("首个录制帧的遥测已过期。请重新初始化后再录制。")
                first_active_frame = frame_index
            writer.append(
                EpisodeRecord(
                    frame_index=frame_index,
                    opst_frame=opst_frame,
                    wrist_frame=wrist_frame,
                    telemetry=telemetry.payload,
                    telemetry_receive_monotonic_ns=telemetry.receive_monotonic_ns,
                )
            )
            frame_index += 1
            if now - last_status >= 1.0:
                phase = "post-roll" if post_stop is not None else "active" if announced else "pre-roll"
                print(
                    f"phase={phase} frames={frame_index} writer_pending={writer.pending_records} "
                    f"telemetry_parse_errors={telemetry_buffer.parse_errors}",
                    flush=True,
                )
                last_status = now
    except BaseException as exc:
        if follow_connection is not None:
            follow_connection.close()
            follow_connection = None
        if writer is not None:
            interrupted_path = writer.abort(f"{type(exc).__name__}: {exc}")
            print(f"Interrupted; partial episode remains recoverable at {interrupted_path}.")
        raise
    finally:
        if follow_connection is not None:
            follow_connection.close()
        if active_key_reader is not None:
            active_key_reader.close()
        camera_client.close()
        telemetry_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=2.0)

    if writer is None:
        raise RuntimeError("episode writer was not created")
    outcome, failure_reason = (
        (args.outcome, args.failure_reason)
        if args.outcome
        else _prompt_outcome(single_key=args.single_key_control)
    )
    final_path, report = writer.finalize(
        outcome=outcome,
        failure_reason=failure_reason,
        min_frames=args.min_frames,
        max_camera_skew_ms=args.max_camera_skew_ms,
        max_telemetry_age_ms=args.max_telemetry_age_ms,
    )
    print(f"saved={final_path} outcome={outcome} valid={report['valid']}")
    if abs(args.capture_fps - args.training_contract_fps) > 1e-9:
        print(
            "WARNING: capture FPS differs from the configured training timeline. "
            "Raw timestamps are preserved; use the matching export FPS explicitly."
        )
    for error in report["errors"]:
        print(f"ERROR: {error}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
