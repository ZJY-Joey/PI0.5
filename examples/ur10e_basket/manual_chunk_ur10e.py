"""Preview pi0.5 predictions in a live MuJoCo twin and run a continuous or manually approved UR10e rollout."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextlib import contextmanager
from contextlib import nullcontext
from contextlib import suppress
import importlib.util
import json
import math
import os
from pathlib import Path
import select
import socket
import statistics
import struct
import subprocess
import sys
import termios
import threading
import time
import tty

import numpy as np

STAGE1_HORIZON = 50
STAGE1_EXECUTE_STEPS = 20
STAGE1_DEFAULT_MAX_STEPS = 900
STAGE1_V1_RTC_PREFETCH_LEAD = 10
STAGE1_RTC_MIN_LEAD = 1
STAGE1_RTC_DEFAULT_MAX_DELAY = 15
DEMO_STEPS = 4
PERIOD_S = 1 / 30
FINAL_POSITION_TOL_M = 0.001
FINAL_ROTATION_TOL_RAD = 0.01
FINAL_HOLD_S = 0.25
DEFAULT_ROBOT_IP = "192.168.56.2"
TWIN_LAYOUTS = ("none", "training", "apple", "photo")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
GRIPPER_JOINTS = (
    "rf85_left_driver_joint",
    "rf85_left_spring_link_joint",
    "rf85_left_follower",
    "rf85_right_driver_joint",
    "rf85_right_spring_link_joint",
    "rf85_right_follower_joint",
)


def make_window():
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtWidgets import QPlainTextEdit

    class ApprovalWindow(QPlainTextEdit):
        waiting = False
        approved = False
        cancelled = False

        def keyPressEvent(self, event):
            if event.key() == Qt.Key_Escape:
                self.cancelled = True
            elif event.key() == Qt.Key_Space and not event.isAutoRepeat() and self.waiting:
                self.waiting = False
                self.approved = True
            event.accept()

        def closeEvent(self, event):
            self.cancelled = True
            event.accept()

    app = QApplication([])
    window = ApprovalWindow()
    window.setReadOnly(True)
    window.setWindowTitle("UR10e · 实时虚影与真机控制")
    window.resize(840, 390)
    window.show()
    window.setFocus()
    return app, window


def wait_for_space(app, window, preview, deadline, *, on_tick=None):
    window.waiting = False
    window.approved = False
    window.setPlainText(preview)
    app.processEvents()  # Keys queued during inference belong to no pending chunk.
    window.waiting = True
    last_tick = 0.0
    try:
        while not (window.approved or window.cancelled) and time.monotonic() < deadline:
            app.processEvents()
            now = time.monotonic()
            if on_tick is not None and now - last_tick >= PERIOD_S:
                on_tick()
                last_tick = now
            time.sleep(0.01)
        return window.approved and not window.cancelled and time.monotonic() < deadline
    finally:
        window.waiting = False


def first_actions(actions, steps):
    actions = np.asarray(actions, dtype=float)
    if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) < steps:
        raise ValueError(f"Expected at least {steps} seven-dimensional actions, received {actions.shape}")
    actions = actions[:steps].copy()
    if not np.isfinite(actions).all():
        raise ValueError("Action chunk contains nonfinite targets")
    return actions


def read_pose(receiver):
    if not receiver.isConnected() or receiver.getSafetyMode() not in (1, 2):
        raise RuntimeError("UR feedback disconnected or safety mode does not allow a target")
    pose = np.asarray(receiver.getActualTCPPose(), dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise RuntimeError("Invalid measured TCP pose")
    return pose


def read_joints(receiver):
    if not receiver.isConnected() or receiver.getSafetyMode() not in (1, 2):
        raise RuntimeError("UR feedback disconnected or safety mode does not allow a target")
    joints = np.asarray(receiver.getActualQ(), dtype=float)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise RuntimeError("Invalid measured joint positions")
    return joints


class TargetLimitError(ValueError):
    """A policy target failed a configured motion bound."""


def check_workspace(positions, workspace):
    if workspace is not None and (np.any(positions < workspace[:, 0]) or np.any(positions > workspace[:, 1])):
        raise TargetLimitError("当前 TCP 或预测点超出配置的工作区")


def validate_targets(actions, start_pose, workspace, max_step_m, max_step_rad, *, origin="当前TCP", first_step=1):
    from scipy.spatial.transform import Rotation

    positions = np.vstack((start_pose[:3], actions[:, :3]))
    check_workspace(positions, workspace)
    deltas = np.diff(positions, axis=0)
    distances = np.linalg.norm(deltas, axis=1)
    over = np.flatnonzero(distances > max_step_m)
    if over.size:
        i = int(over[0])
        source = origin if i == 0 else f"第{first_step + i - 1}步"
        raise TargetLimitError(
            f"{source} → 第{first_step + i}步平移 {distances[i]*1000:.2f} mm，"
            f"上限 {max_step_m*1000:.2f} mm，ΔXYZ {np.round(deltas[i]*1000, 2)} mm"
        )
    rotations = Rotation.from_rotvec(np.vstack((start_pose[3:], actions[:, 3:6])))
    angles = (rotations[1:] * rotations[:-1].inv()).magnitude()
    over = np.flatnonzero(angles > max_step_rad)
    if over.size:
        i = int(over[0])
        source = origin if i == 0 else f"第{first_step + i - 1}步"
        raise TargetLimitError(
            f"{source} → 第{first_step + i}步旋转 {np.rad2deg(angles[i]):.2f}°，"
            f"上限 {np.rad2deg(max_step_rad):.2f}°"
        )


def wait_for_arm_stop(app, window, receiver, *, on_tick=None):
    window.setPlainText("机械臂减速停稳中…\n停稳后会自动采集新画面并刷新下 4 步虚影。")
    deadline = time.monotonic() + 2
    stopped_samples = 0
    last_robot_timestamp = -np.inf
    while not window.cancelled and time.monotonic() < deadline:
        app.processEvents()
        if not receiver.isConnected():
            raise RuntimeError("UR feedback disconnected after servo stop")
        if on_tick is not None:
            on_tick()
        robot_timestamp = receiver.getTimestamp()
        if not np.isfinite(robot_timestamp) or robot_timestamp <= last_robot_timestamp:
            time.sleep(PERIOD_S)
            continue
        last_robot_timestamp = robot_timestamp
        tcp_speed = np.asarray(receiver.getActualTCPSpeed(), dtype=float)
        joint_speed = np.asarray(receiver.getActualQd(), dtype=float)
        if (
            tcp_speed.shape != (6,)
            or joint_speed.shape != (6,)
            or not np.isfinite(tcp_speed).all()
            or not np.isfinite(joint_speed).all()
        ):
            raise RuntimeError("Invalid UR velocity feedback after servo stop")
        stopped = (
            np.linalg.norm(tcp_speed[:3]) < 0.002
            and np.linalg.norm(tcp_speed[3:]) < 0.02
            and np.max(np.abs(joint_speed)) < 0.02
        )
        stopped_samples = stopped_samples + 1 if stopped else 0
        if stopped_samples == 3:
            return
        time.sleep(PERIOD_S)
    if not window.cancelled:
        raise RuntimeError("UR10e did not settle after servo stop; no further chunks will be sent")


def endpoint_error(target, actual):
    from scipy.spatial.transform import Rotation

    position = np.linalg.norm(target[:3] - actual[:3])
    rotation = (Rotation.from_rotvec(target[3:6]) * Rotation.from_rotvec(actual[3:6]).inv()).magnitude()
    return position, rotation


def hold_approved_endpoint(app, window, receiver, driver, target, workspace, args, next_tick):
    """Refresh only the last accepted target, within a short feedback-checked interval."""
    deadline = time.monotonic() + FINAL_HOLD_S
    last_stamp = receiver.getTimestamp()
    commanded = driver.commanded_tcp_pose()
    pos_diff, rot_diff = endpoint_error(target, commanded)
    if pos_diff > 1e-6 or rot_diff > 1e-6:
        return "驱动限制了末点"
    while time.monotonic() < deadline:
        app.processEvents()
        if window.cancelled:
            return "已取消"
        stamp = receiver.getTimestamp()
        now = time.monotonic()
        if now >= deadline:
            break
        if now < next_tick:
            time.sleep(0.001)
            continue
        if not np.isfinite(stamp) or not np.isfinite(last_stamp) or stamp < last_stamp:
            return "反馈时间异常"
        if stamp == last_stamp:
            if now - next_tick > PERIOD_S:
                return "未收到新反馈"
            time.sleep(0.001)
            continue
        if now - next_tick > PERIOD_S:
            return "控制周期超时"
        last_stamp = stamp
        actual = read_pose(receiver)
        validate_targets(target[None, :], actual, workspace, 2 * args.max_step_m, 2 * args.max_step_rad)
        pos_err, rot_err = endpoint_error(target, actual)
        if pos_err <= FINAL_POSITION_TOL_M and rot_err <= FINAL_ROTATION_TOL_RAD:
            return "到达末点"
        # Zero delta holds the driver's last commanded pose. It never accumulates motion.
        if not driver.send_relative_pose(np.zeros(3), np.array([1., 0., 0., 0.])):
            raise RuntimeError(f"UR rejected endpoint hold: {driver.last_safety_rejection_reason}")
        next_tick = now + PERIOD_S
    return "末点跟踪超时"


def send_waypoint(driver, gripper, action, requested_grip):
    from scipy.spatial.transform import Rotation

    reference = driver.commanded_tcp_pose()
    delta = Rotation.from_rotvec(action[3:6]) * Rotation.from_rotvec(reference[3:]).inv()
    x, y, z, w = delta.as_quat()
    if not driver.send_relative_pose(action[:3] - reference[:3], np.array([w, x, y, z])):
        raise RuntimeError(f"UR rejected waypoint: {driver.last_safety_rejection_reason}")
    closed_fraction = (1 - np.clip(action[6], -1, 1)) / 2
    device_position = round(closed_fraction * 255)
    if abs(device_position - requested_grip) >= 3:
        gripper.move(closed_fraction, speed=0.2, force=0.2)
        requested_grip = device_position
    return requested_grip


def execute_chunk(app, window, actions, receiver, driver, gripper, args, workspace, approval_deadline, *, on_tick=None):
    start = read_pose(receiver)
    validate_targets(actions, start, workspace, args.max_step_m, args.max_step_rad)
    requested_grip = gripper.status()["PRE"]
    next_tick = time.monotonic()
    try:
        for index, action in enumerate(actions):
            while time.monotonic() < next_tick and not window.cancelled:
                app.processEvents()
                time.sleep(0.001)
            app.processEvents()
            if window.cancelled:
                return
            now = time.monotonic()
            if index == 0 and now >= approval_deadline:
                print("Approved chunk expired before the first command", flush=True)
                return
            if now - next_tick > PERIOD_S:
                raise RuntimeError("Control deadline missed; remaining targets discarded")
            actual = read_pose(receiver)
            # Check tracking before sending even if the planned waypoints were individually small.
            validate_targets(action[None, :], actual, workspace, 2 * args.max_step_m, 2 * args.max_step_rad)
            requested_grip = send_waypoint(driver, gripper, action, requested_grip)
            if on_tick is not None:
                on_tick(grip=1 - 2 * requested_grip / 255)
            print(f"Approved waypoint {index + 1}/{len(actions)} sent", flush=True)
            next_tick = now + PERIOD_S
        reason = hold_approved_endpoint(app, window, receiver, driver, actions[-1], workspace, args, next_tick)
    finally:
        driver.stop_servo()
    wait_for_arm_stop(app, window, receiver, on_tick=on_tick)
    if window.cancelled:
        return None
    end = read_pose(receiver)
    target = actions[-1]
    pos_err, rot_err = endpoint_error(target, end)
    reached = pos_err <= FINAL_POSITION_TOL_M and rot_err <= FINAL_ROTATION_TOL_RAD
    measured_mm = (end[:3] - start[:3]) * 1000
    predicted_mm = (target[:3] - start[:3]) * 1000
    summary = (
        f"上一块停稳后{'已到位' if reached else '未到位'}（{reason}）"
        f"  预计 ΔXYZ {predicted_mm.round(2)} mm，实测 {measured_mm.round(2)} mm，"
        f"末点误差 {pos_err * 1000:.2f} mm / {np.rad2deg(rot_err):.2f}°"
    )
    print(f"{summary} | 基座 XYZ (m): 起点 {start[:3]}, 目标 {target[:3]}, 停稳 {end[:3]}", flush=True)
    return summary


def resolve_mujoco_python(explicit=None):
    """Find a Python interpreter with MuJoCo 3.5+ (MjSpec) for the live twin viewer."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if env_py := os.environ.get("MUJOCO_PYTHON"):
        candidates.append(Path(env_py))
    if importlib.util.find_spec("mujoco") is not None:
        try:
            import mujoco

            if hasattr(mujoco, "MjSpec"):
                return Path(sys.executable)
        except Exception:
            pass
    if uv_env := os.environ.get("UV_PROJECT_ENVIRONMENT"):
        candidates.append(Path(uv_env) / "bin/python")
    home = Path.home()
    candidates.extend(
        [
            home / "code/PI0.5/examples/ur10e_slot/.venv/bin/python",
            home / "code/PI0.5/.venv/bin/python",
            home / ".venvs/openpi/bin/python",
        ]
    )
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


class TwinBridge:
    """Spawn and feed the MuJoCo live twin + ghost viewer subprocess."""

    def __init__(self, python_bin, *, layout="none", ghost_alpha=0.38):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
        # Ensure interactive viewer uses desktop OpenGL instead of headless EGL.
        if env.get("MUJOCO_GL") == "egl":
            env.pop("MUJOCO_GL", None)
        cmd = [
            str(python_bin),
            "-u",
            str(Path(__file__).resolve()),
            "twin",
            "--layout",
            layout,
            "--ghost-alpha",
            str(ghost_alpha),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True, bufsize=1, env=env)
        self._closed = False

    def send(self, *, q=None, grip=None, actions=None, seed_q=None, status=None, clear_chunk=False):
        if self._closed or self._proc.poll() is not None or self._proc.stdin is None:
            self._closed = True
            return
        payload = {}
        if q is not None:
            payload["q"] = np.asarray(q, dtype=float).tolist()
        if grip is not None:
            payload["grip"] = float(grip)
        if clear_chunk:
            payload["actions"] = None
        elif actions is not None:
            payload["actions"] = np.asarray(actions, dtype=float).tolist()
        if seed_q is not None:
            payload["seed_q"] = np.asarray(seed_q, dtype=float).tolist()
        if status is not None:
            payload["status"] = status
        try:
            self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()
        except OSError:
            self._closed = True

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None and self._proc.poll() is None:
                self._proc.stdin.write('{"quit":true}\n')
                self._proc.stdin.flush()
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._proc.terminate()


class TwinScene:
    """Real-time MuJoCo UR10e twin with a semi-transparent 4-step predicted ghost."""

    def __init__(self, layout="none", *, ghost_alpha=0.38):
        import mujoco

        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from geometry import START_Q
        from geometry import make_twin_model

        self._mujoco = mujoco
        self.ghost_alpha = float(np.clip(ghost_alpha, 0.05, 0.9))
        self.model = make_twin_model(layout, ghost_alpha=self.ghost_alpha)
        self.data = mujoco.MjData(self.model)
        self.ik = mujoco.MjData(self.model)

        self.arm_jnts = [self.model.joint(f"{name}_joint").id for name in ARM_JOINTS]
        self.arm_qpos = [self.model.joint(f"{name}_joint").qposadr[0] for name in ARM_JOINTS]
        self.arm_dofs = [self.model.joint(f"{name}_joint").dofadr[0] for name in ARM_JOINTS]
        self.arm_act = [self.model.actuator(name).id for name in ARM_JOINTS]
        self.joint_ranges = self.model.jnt_range[self.arm_jnts].copy()
        self.grip_qpos = [self.model.joint(name).qposadr[0] for name in GRIPPER_JOINTS]

        self.ghost_arm_qpos = [self.model.joint(f"ghost_{name}_joint").qposadr[0] for name in ARM_JOINTS]
        self.ghost_grip_qpos = [self.model.joint(f"ghost_{name}").qposadr[0] for name in GRIPPER_JOINTS]

        self.jaw = self.model.actuator("rf85_fingers_actuator").id
        self.tcp = self.model.site("tcp").id
        self.left_tip = self.model.geom("left_tip_grip").id
        self.right_tip = self.model.geom("right_tip_grip").id
        self.ghost_arm_mat = self.model.material("ghost_arm_mat").id
        self.ghost_tip_mat = self.model.material("ghost_tip_mat").id

        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros_like(self.jacp)
        self._grip_grid, self._grip_lut = self._build_gripper_lut(START_Q)

        self._cache_key = None
        self._solved_chunk = None
        self._status = "idle"
        self.live_q = START_Q.copy()
        self.live_grip = 1.0
        self.apply_state(self.live_q, self.live_grip, status="idle")

    def _build_gripper_lut(self, start_q):
        mujoco = self._mujoco
        grid = np.linspace(0.0, 1.0, 33)
        self.ik.qpos[:] = 0.0
        self.ik.qvel[:] = 0.0
        self.ik.qpos[self.arm_qpos] = start_q
        self.ik.ctrl[self.arm_act] = start_q
        table = np.zeros((len(grid), len(self.grip_qpos)), dtype=float)
        for index, frac in enumerate(grid):
            self.ik.ctrl[self.jaw] = frac * 255.0
            mujoco.mj_step(self.model, self.ik, nstep=80)
            table[index] = self.ik.qpos[self.grip_qpos]
        return grid, table

    def gripper_qpos(self, grip_open):
        closed_frac = float(np.clip((1.0 - grip_open) / 2.0, 0.0, 1.0))
        return np.array([np.interp(closed_frac, self._grip_grid, self._grip_lut[:, i]) for i in range(self._grip_lut.shape[1])])

    def _tip_midpoint(self, data):
        return 0.5 * (data.geom_xpos[self.left_tip] + data.geom_xpos[self.right_tip])

    def inverse_kinematics(self, seed_q, action):
        from scipy.spatial.transform import Rotation

        mujoco = self._mujoco
        pos = np.asarray(action[:3], dtype=float)
        orientation = Rotation.from_rotvec(action[3:6]).as_matrix()
        q = np.asarray(seed_q, dtype=float).copy()
        residual = np.zeros(6)
        self.ik.qpos[self.grip_qpos] = self.gripper_qpos(float(action[6]))
        for _ in range(32):
            self.ik.qpos[self.arm_qpos] = q
            mujoco.mj_kinematics(self.model, self.ik)
            mujoco.mj_comPos(self.model, self.ik)
            current = self.ik.site_xmat[self.tcp].reshape(3, 3)
            xyz_error = pos - self.ik.site_xpos[self.tcp]
            rot_error = Rotation.from_matrix(orientation @ current.T).as_rotvec()
            residual = np.r_[xyz_error, rot_error]
            if np.linalg.norm(xyz_error) < 0.0004 and np.linalg.norm(rot_error) < 0.003:
                break
            mujoco.mj_jacSite(self.model, self.ik, self.jacp, self.jacr, self.tcp)
            jac = np.r_[self.jacp[:, self.arm_dofs], self.jacr[:, self.arm_dofs]]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 0.002**2, residual)
            q = np.clip(q + np.clip(delta, -0.12, 0.12), *self.joint_ranges.T)
        self.ik.qpos[self.arm_qpos] = q
        mujoco.mj_kinematics(self.model, self.ik)
        return (
            q,
            float(np.linalg.norm(residual[:3])),
            float(np.linalg.norm(residual[3:])),
            self.ik.site_xpos[self.tcp].copy(),
            self._tip_midpoint(self.ik).copy(),
        )

    def solve_chunk(self, seed_q, actions):
        seed_q = np.asarray(seed_q, dtype=float)
        actions = np.asarray(actions, dtype=float)
        key = (seed_q.tobytes(), actions.tobytes())
        if key == self._cache_key and self._solved_chunk is not None:
            return self._solved_chunk
        q_cur = seed_q.copy()
        q_steps, tcp_steps, tip_steps = [], [], []
        max_pos_err, max_rot_err = 0.0, 0.0
        for step_action in actions:
            q_cur, pos_err, rot_err, tcp_pos, tip_pos = self.inverse_kinematics(q_cur, step_action)
            q_steps.append(q_cur.copy())
            tcp_steps.append(tcp_pos)
            tip_steps.append(tip_pos)
            max_pos_err = max(max_pos_err, pos_err)
            max_rot_err = max(max_rot_err, rot_err)
        solved = {
            "q_steps": np.asarray(q_steps),
            "tcp_steps": np.asarray(tcp_steps),
            "tip_steps": np.asarray(tip_steps),
            "grip_steps": actions[:, 6].copy(),
            "max_pos_err_m": max_pos_err,
            "max_rot_err_rad": max_rot_err,
        }
        self._cache_key = key
        self._solved_chunk = solved
        return solved

    def _set_ghost_style(self, status, *, closing=False, ik_bad=False):
        a = self.ghost_alpha
        tip_a = float(np.clip(a + 0.18, 0.0, 0.88))
        if status == "idle":
            arm_rgba = [0.10, 0.85, 0.98, 0.0]
            tip_rgba = [0.12, 1.00, 0.55, 0.0]
        elif status == "rejected" or ik_bad:
            arm_rgba = [1.00, 0.24, 0.24, a]
            tip_rgba = [1.00, 0.14, 0.14, tip_a]
        elif status == "executing":
            arm_rgba = [0.18, 0.95, 0.42, a]
            tip_rgba = [0.10, 1.00, 0.30, tip_a]
        elif closing:
            arm_rgba = [0.10, 0.85, 0.98, a]
            tip_rgba = [1.00, 0.55, 0.08, tip_a]
        else:
            arm_rgba = [0.10, 0.85, 0.98, a]
            tip_rgba = [0.12, 1.00, 0.55, tip_a]
        self.model.mat_rgba[self.ghost_arm_mat] = arm_rgba
        self.model.mat_rgba[self.ghost_tip_mat] = tip_rgba

    def apply_state(self, q, grip, *, actions=None, seed_q=None, status="idle"):
        self.live_q = np.asarray(q, dtype=float).copy()
        self.live_grip = float(grip)
        self._status = status
        self.data.qpos[self.arm_qpos] = self.live_q
        self.data.qpos[self.grip_qpos] = self.gripper_qpos(self.live_grip)

        if actions is not None and len(actions) > 0 and status != "idle":
            solved = self.solve_chunk(self.live_q if seed_q is None else seed_q, actions)
            self.data.qpos[self.ghost_arm_qpos] = solved["q_steps"][-1]
            self.data.qpos[self.ghost_grip_qpos] = self.gripper_qpos(float(solved["grip_steps"][-1]))
            closing = float(solved["grip_steps"][-1]) < 0.5
            ik_bad = solved["max_pos_err_m"] > 0.005
            self._set_ghost_style(status, closing=closing, ik_bad=ik_bad)
        else:
            self._solved_chunk = None
            self._cache_key = None
            self.data.qpos[self.ghost_arm_qpos] = self.live_q
            self.data.qpos[self.ghost_grip_qpos] = self.gripper_qpos(self.live_grip)
            self._set_ghost_style("idle")
        self._mujoco.mj_kinematics(self.model, self.data)
        self._mujoco.mj_camlight(self.model, self.data)
        return self._solved_chunk

    def populate_user_scene(self, scn, *, clear=True):
        mujoco = self._mujoco
        if clear:
            scn.ngeom = 0
        if self._solved_chunk is None or self._status == "idle":
            return
        points = [self._tip_midpoint(self.data), *self._solved_chunk["tip_steps"]]
        closing = float(self._solved_chunk["grip_steps"][-1]) < 0.5
        ik_bad = self._solved_chunk["max_pos_err_m"] > 0.005
        if self._status == "rejected" or ik_bad:
            line_rgba = np.array([1.0, 0.25, 0.25, 0.85], dtype=np.float32)
            end_rgba = np.array([1.0, 0.15, 0.15, 0.95], dtype=np.float32)
        elif self._status == "executing":
            line_rgba = np.array([0.20, 0.98, 0.45, 0.85], dtype=np.float32)
            end_rgba = np.array([0.10, 1.00, 0.35, 0.95], dtype=np.float32)
        elif closing:
            line_rgba = np.array([1.0, 0.68, 0.15, 0.88], dtype=np.float32)
            end_rgba = np.array([1.0, 0.48, 0.05, 0.95], dtype=np.float32)
        else:
            line_rgba = np.array([0.12, 0.90, 1.00, 0.85], dtype=np.float32)
            end_rgba = np.array([0.12, 1.00, 0.55, 0.95], dtype=np.float32)

        identity = np.eye(3, dtype=np.float64).ravel()
        for start, end in zip(points[:-1], points[1:], strict=True):
            if scn.ngeom >= scn.maxgeom:
                return
            if np.linalg.norm(end - start) < 1e-4:
                continue
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3),
                np.zeros(3),
                identity,
                line_rgba,
            )
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0035, start, end)
            scn.ngeom += 1

        for index, point in enumerate(points):
            if scn.ngeom >= scn.maxgeom:
                return
            if index == 0:
                radius, rgba = 0.0045, np.array([0.96, 0.96, 0.96, 0.90], dtype=np.float32)
            elif index == len(points) - 1:
                radius, rgba = 0.0085, end_rgba
            else:
                radius, rgba = 0.0055, line_rgba
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([radius, 0.0, 0.0]),
                point,
                identity,
                rgba,
            )
            scn.ngeom += 1


def _demo_chunk(twin, step_idx):
    from scipy.spatial.transform import Rotation

    tcp = twin.data.site_xpos[twin.tcp].copy()
    rotvec = Rotation.from_matrix(twin.data.site_xmat[twin.tcp].reshape(3, 3)).as_rotvec()
    phase = step_idx % 2
    delta_xyz = np.array([-0.025, 0.030, -0.045]) if phase == 0 else np.array([0.020, -0.035, -0.020])
    target_grip = -0.8 if phase == 1 else 0.95
    actions = []
    for k in range(1, DEMO_STEPS + 1):
        frac = k / DEMO_STEPS
        pos = tcp + frac * delta_xyz
        grip = twin.live_grip + frac * (target_grip - twin.live_grip)
        actions.append(np.r_[pos, rotvec, grip])
    return np.asarray(actions, dtype=float)


def run_twin(args):
    import mujoco

    twin = TwinScene(args.layout, ghost_alpha=args.ghost_alpha)
    if args.render_out is not None:
        import cv2

        actions = _demo_chunk(twin, 1 if args.demo_closing else 0)
        solved = twin.apply_state(twin.live_q, twin.live_grip, actions=actions, seed_q=twin.live_q, status="preview")
        option = mujoco.MjvOption()
        option.geomgroup[3:5] = 0
        width = twin.model.vis.global_.offwidth or 640
        height = twin.model.vis.global_.offheight or 480
        with mujoco.Renderer(twin.model, height=height, width=width) as renderer:
            renderer.update_scene(twin.data, camera="overview", scene_option=option)
            twin.populate_user_scene(renderer.scene, clear=False)
            rgb = renderer.render()
        args.render_out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.render_out), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {args.render_out}")
        print(
            f"Rendered twin preview to {args.render_out} "
            f"(max_ik_pos={solved['max_pos_err_m']*1000:.2f} mm, max_ik_rot={np.rad2deg(solved['max_rot_err_rad']):.2f} deg)",
            flush=True,
        )
        return

    from mujoco.viewer import launch_passive

    lock = threading.Lock()
    state = {
        "q": twin.live_q.copy(),
        "grip": twin.live_grip,
        "actions": None,
        "seed_q": None,
        "status": "idle",
        "quit": False,
    }

    def reader():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            with lock:
                if msg.get("quit"):
                    state["quit"] = True
                    return
                if "q" in msg and msg["q"] is not None:
                    state["q"] = np.asarray(msg["q"], dtype=float)
                if "grip" in msg and msg["grip"] is not None:
                    state["grip"] = float(msg["grip"])
                if "actions" in msg:
                    state["actions"] = None if msg["actions"] is None else np.asarray(msg["actions"], dtype=float)
                if "seed_q" in msg:
                    state["seed_q"] = None if msg["seed_q"] is None else np.asarray(msg["seed_q"], dtype=float)
                if "status" in msg and msg["status"] is not None:
                    state["status"] = str(msg["status"])
        with lock:
            state["quit"] = True

    if not args.demo:
        threading.Thread(target=reader, daemon=True).start()

    with launch_passive(twin.model, twin.data) as window:
        window.opt.geomgroup[3:5] = 0
        window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        window.cam.fixedcamid = twin.model.camera("overview").id
        demo_step = 0
        last_demo = time.monotonic() - 10.0
        while window.is_running():
            if args.demo:
                now = time.monotonic()
                if now - last_demo >= 2.0:
                    actions = _demo_chunk(twin, demo_step)
                    with window.lock():
                        twin.apply_state(twin.live_q, twin.live_grip, actions=actions, seed_q=twin.live_q, status="preview")
                        twin.populate_user_scene(window.user_scn)
                    demo_step += 1
                    last_demo = now
                window.sync()
                time.sleep(PERIOD_S)
                continue

            with lock:
                if state["quit"]:
                    break
                snapshot = (
                    state["q"].copy(),
                    state["grip"],
                    None if state["actions"] is None else state["actions"].copy(),
                    None if state["seed_q"] is None else state["seed_q"].copy(),
                    state["status"],
                )
            with window.lock():
                twin.apply_state(snapshot[0], snapshot[1], actions=snapshot[2], seed_q=snapshot[3], status=snapshot[4])
                twin.populate_user_scene(window.user_scn)
            window.sync()
            time.sleep(PERIOD_S)


def format_preview_text(args, obs_state, actions, reject_reason=None):
    from scipy.spatial.transform import Rotation

    delta_xyz_mm = (actions[-1, :3] - obs_state[:3]) * 1000.0
    delta_rot_deg = np.rad2deg(
        (Rotation.from_rotvec(actions[-1, 3:6]) * Rotation.from_rotvec(obs_state[3:6]).inv()).magnitude()
    )
    grip_now = float(obs_state[6])
    grip_end = float(actions[-1, 6])
    grip_hint = "预计闭爪" if grip_end < 0.5 else "保持张开"
    mode = (
        "[连续真机模式] 按一次空格启动自动执行 · 在此窗口按 Esc 停止"
        if args.execute and not args.confirm_each_chunk
        else f"[逐块真机模式] 按空格执行下面 {len(actions)} 步 · Esc 退出"
        if args.execute
        else f"[仅预览模式] 不下发真机 · 按空格立即刷新 / 每 {args.approval_timeout:g}s 自动刷新 · Esc 退出"
    )
    lines = [
        mode,
        "MuJoCo 虚影说明: 实体=真机实时关节角 | 青绿虚影=执行完下面 4 步姿态 | 橙色指尖=预计闭爪 | 红色=超限拦截",
        f"当前 TCP: {np.array2string(obs_state[:3], precision=4)} m | 夹爪: {grip_now:+.3f}",
        f"预测第 {len(actions)} 步相对当前 TCP 的位移: ΔXYZ=[{delta_xyz_mm[0]:+.1f}, {delta_xyz_mm[1]:+.1f}, {delta_xyz_mm[2]:+.1f}] mm | "
        f"ΔRot={delta_rot_deg:.2f}° | 夹爪目标={grip_end:+.3f} ({grip_hint})",
    ]
    if reject_reason:
        lines.append(f"[超限拦截 · 按空格不会下发]: {reject_reason}")
    lines.append("")
    lines.append("预测动作块（UR 基座绝对 XYZ，米；rotvec，弧度；夹爪 +1开/-1闭）")
    lines.append(np.array2string(actions, precision=4, suppress_small=True))
    return "\n".join(lines)


def run_continuous(app, window, predict, receiver, driver, gripper, args, workspace, push_live):
    """At most one prediction in flight. Only the GUI/control thread may send robot commands."""
    def cancelled():
        app.processEvents()
        return window.cancelled

    def submit(pool):
        return pool.submit(predict, time.monotonic())

    window.setPlainText("连续执行已启动，正在获取新预测。在此窗口按 Esc 停止。")
    requested_grip = gripper.status()["PRE"]
    previous_stamp = -np.inf
    sent_steps = 0
    plan_number = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            pending = submit(pool)
            plan = None
            index = 0
            startup_retries = 0
            while True:
                if cancelled():
                    break
                if plan is None:
                    if not pending.done():
                        time.sleep(0.002)
                        continue
                    next_tick = time.monotonic()
                now = time.monotonic()
                if now < next_tick:
                    time.sleep(min(0.002, next_tick - now))
                    continue
                if now - next_tick > PERIOD_S:
                    raise RuntimeError("Continuous control missed a servo deadline")
                if plan is not None and index == args.execute_steps:
                    driver.stop_servo()
                    pending = submit(pool)
                    plan = None
                    continue
                if plan is None:
                    capture, prediction = pending.result()
                    age = now - capture
                    if not 0 <= age <= 0.25:
                        detail = (f"observation age {age * 1000:.0f} ms (allowed 0–250 ms), "
                                  f"{sent_steps} waypoints sent")
                        if sent_steps == 0 and np.isfinite(age) and age > 0.25 and startup_retries < 2:
                            startup_retries += 1
                            print(f"Discarding stale startup prediction: {detail}. "
                                  f"Requesting a fresh observation ({startup_retries}/2).", flush=True)
                            pending = submit(pool)
                            continue
                        raise RuntimeError(f"Stale policy observation: {detail}")
                    # This policy was evaluated with prefix execution from each observation.
                    # Validate the handoff from the live TCP before sending the new prefix.
                    index = 0
                    plan = prediction
                    plan_number += 1
                    end = min(index + args.execute_steps, len(plan))
                    block_start = read_pose(receiver)
                    validate_targets(plan[index:end], block_start, workspace,
                                     args.max_step_m, args.max_step_rad)
                    push_live(actions=plan[index:end], seed_q=read_joints(receiver), status="executing")
                    window.setPlainText(f"π0.5 连续执行中 · 在此窗口按 Esc 停止\n"
                                        f"观测距今 {age * 1000:.0f} ms · 本次起始预测步 {index + 1}/{len(plan)}\n"
                                        f"实测 XYZ {block_start[:3].round(4)} m · 预计位移 "
                                        f"{((plan[end - 1, :3] - block_start[:3]) * 1000).round(1)} mm")
                action = plan[index]
                stamp = receiver.getTimestamp()
                if not np.isfinite(stamp) or stamp <= previous_stamp:
                    raise RuntimeError("Stale RTDE feedback during continuous control")
                previous_stamp = stamp
                actual = read_pose(receiver)
                validate_targets(action[None, :], driver.commanded_tcp_pose(), workspace,
                                 args.max_step_m, args.max_step_rad, origin="上一指令", first_step=index + 1)
                validate_targets(action[None, :], actual, workspace, 2 * args.max_step_m, 2 * args.max_step_rad,
                                 first_step=index + 1)
                if cancelled():
                    break
                dispatch = time.monotonic()
                if dispatch - next_tick > PERIOD_S or dispatch - capture >= len(plan) * PERIOD_S:
                    raise RuntimeError("Expired servo deadline or policy horizon")
                requested_grip = send_waypoint(driver, gripper, action, requested_grip)
                sent_steps += 1
                actual_target = driver.commanded_tcp_pose()
                pos_err, rot_err = endpoint_error(action, actual_target)
                if pos_err > 1e-6 or rot_err > 1e-6:
                    raise RuntimeError("Driver limited the policy target")
                push_live(grip=1 - 2 * requested_grip / 255)
                index += 1
                next_tick = dispatch + PERIOD_S
                if args.max_steps > 0 and sent_steps >= args.max_steps:
                    print(
                        f"Reached max rollout steps: {sent_steps}/{args.max_steps} "
                        f"({sent_steps * PERIOD_S:.1f} s); stopping.",
                        flush=True,
                    )
                    break
        except TargetLimitError as err:
            raise TargetLimitError(f"本轮已下发 {sent_steps} 步，第 {plan_number} 组预测被拦截：{err}") from err
        finally:
            # Stop before waiting for an outstanding network request to finish.
            driver.stop_servo()
            push_live(status="idle", clear_chunk=True)
            print("Continuous servo stopped", flush=True)


def iter_active_tcp_offsets(source):
    """Decode flange-to-tool poses in UR Secondary Robot State packets."""
    header = struct.Struct("!IB")
    cartesian = struct.Struct("!12d")
    while True:
        raw_header = source.read(header.size)
        if len(raw_header) != header.size:
            raise RuntimeError("UR Secondary TCP offset stream closed")
        size, kind = header.unpack(raw_header)
        if not header.size <= size <= 65536:
            raise RuntimeError("Invalid UR Secondary packet size")
        body = source.read(size - header.size)
        if len(body) != size - header.size:
            raise RuntimeError("Truncated UR Secondary packet")
        if kind != 16:  # Robot State
            continue
        i = 0
        while i + header.size <= len(body):
            length, kind = header.unpack_from(body, i)
            if not header.size <= length <= len(body) - i:
                raise RuntimeError("Invalid UR Robot State subpackage size")
            if kind == 4 and length >= header.size + cartesian.size:
                offset = np.asarray(cartesian.unpack_from(body, i + header.size)[6:])
                if not np.isfinite(offset).all():
                    raise RuntimeError("UR reported a non-finite active TCP offset")
                yield offset
                break
            i += length


@contextmanager
def monitor_active_tcp_offset(robot_ip):
    """Keep one read-only UR connection open and cache its freshest offset."""
    with socket.create_connection((robot_ip, 30012), timeout=1.0) as connection:
        with connection.makefile("rb") as source:
            offsets = iter_active_tcp_offsets(source)
            latest = (next(offsets), time.monotonic())
            error = None

            def receive():
                nonlocal latest, error
                try:
                    for offset in offsets:
                        latest = offset, time.monotonic()
                except (OSError, RuntimeError) as exc:
                    error = exc

            def get_offset():
                if error is not None:
                    raise RuntimeError("Lost the UR Secondary TCP offset stream") from error
                offset, stamp = latest
                age = time.monotonic() - stamp
                if age > 0.25:
                    raise RuntimeError(f"Active UR TCP offset feedback is stale ({age * 1000:.0f} ms)")
                return offset

            thread = threading.Thread(target=receive, name="ur-tcp-offset")
            thread.start()
            try:
                yield get_offset
            finally:
                with suppress(OSError):
                    connection.shutdown(socket.SHUT_RD)
                thread.join()


def offset_pose(values, flange_to_tool, *, inverse=False):
    """Compose tool or flange poses, preserving any trailing gripper column."""
    from scipy.spatial.transform import Rotation

    result = np.array(values, dtype=float, copy=True)
    rotation = Rotation.from_rotvec(result[..., 3:6])
    offset_rotation = Rotation.from_rotvec(flange_to_tool[3:6])
    if inverse:
        rotation = rotation * offset_rotation.inv()
        result[..., :3] -= rotation.apply(flange_to_tool[:3])
    else:
        result[..., :3] += rotation.apply(flange_to_tool[:3])
        rotation = rotation * offset_rotation
    result[..., 3:6] = rotation.as_rotvec()
    return result


class PolicyBackendClient:
    """Send action prefixes to the running capture backend over ROS 2."""

    def __init__(self, stack, *, rtc=False, trial=None, control_hz=30, cbr_queue=False):
        import rclpy
        from rclpy.signals import SignalHandlerOptions
        from std_msgs.msg import String
        from std_srvs.srv import Trigger

        self.trial = trial
        self.control_hz = control_hz
        self.cbr_queue = cbr_queue
        self.ros = rclpy
        self.message_type = String
        self.request_type = Trigger
        self.session = None
        self.sequence = 0
        self.events = deque()
        self.last_event = time.monotonic()
        self.event_timeout = 1.0
        self.heartbeat_due = 0.0
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        stack.callback(rclpy.try_shutdown)
        self.node = rclpy.create_node(f"openpi_stage1_{os.getpid()}")
        stack.callback(self.node.destroy_node)
        self.publisher = self.node.create_publisher(String, "Policy_Execution/command", 10)
        self.subscription = self.node.create_subscription(String, "Policy_Execution/ack", self._on_ack, 10)
        service = "Policy_Execution/start_recap" if trial else "Policy_Execution/start"
        self.start_client = self.node.create_client(Trigger, service)
        self.state_client = self.node.create_client(Trigger, "Policy_Execution/state")
        ready_by = time.monotonic() + 5
        while not (self.publisher.get_subscription_count() and self.node.count_publishers("Policy_Execution/ack")):
            remaining = ready_by - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Policy backend not found. Start the updated start_ur10e_backend.sh.")
            rclpy.spin_once(self.node, timeout_sec=min(remaining, 0.05))
        response = self._call(self.start_client)
        try:
            handshake = json.loads(response)
        except ValueError:
            handshake = None
        if (not isinstance(handshake, dict) or handshake.get("version") != 2
                or not isinstance(handshake.get("session"), str)):
            raise RuntimeError("Async policy support requires restarting the updated start_ur10e_backend.sh")
        self.session = handshake["session"]
        self.supports_final_block = bool(handshake.get("policy_final_block", False))
        self.supports_adaptive_handoff = bool(handshake.get("rtc_adaptive_handoff", False))
        stack.callback(self.stop)
        if self.cbr_queue and handshake.get("cbr_queue") is not True:
            raise RuntimeError("CBR 30 Hz 需要重启左下后端，使用原版动作队列")
        if self.control_hz == 60 and handshake.get("rtc_servo_60hz") is not True:
            raise RuntimeError("60 Hz RTC requires the updated UR backend. Restart the backend pane.")
        if self.trial and handshake.get("recap") != 1:
            raise RuntimeError("RECAP requires this branch's capture backend")
        if rtc and (handshake.get("rtc_prefix") is not True or handshake.get("rtc_scheduled_handoff") is not True):
            raise RuntimeError("RTC needs the updated UR backend. Restart start_ur10e_backend.sh.")

    def _on_ack(self, msg):
        ack = json.loads(msg.data)
        if ack.get("session") == self.session:
            if ack["kind"] == "discarded" and ack["seq"] == self.sequence:
                self.sequence -= 1
            self.last_event = time.monotonic()
            if self.trial:
                self.trial.ack(ack)
                if ack["kind"] in ("trace","closed","holding"):
                    return
            self.events.append(ack)

    def _call(self, client):
        if not client.wait_for_service(timeout_sec=1):
            raise RuntimeError("Policy backend service unavailable")
        future = client.call_async(self.request_type.Request())
        self.ros.spin_until_future_complete(self.node, future, timeout_sec=1)
        if not future.done():
            raise RuntimeError("Policy backend service timed out")
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(response.message if response else "Policy backend did not respond")
        return response.message

    def _send(self, kind, **fields):
        msg = self.message_type()
        msg.data = json.dumps({"kind": kind, "session": self.session, "seq": self.sequence, **fields})
        self.publisher.publish(msg)

    def send_control(self, kind, **fields):
        if not self.trial or kind not in ("hold", "manual"):
            raise RuntimeError("manual input requires a recording session")
        self._send(kind, **fields)

    def state(self):
        state = json.loads(self._call(self.state_client))
        return np.asarray(state["state"], dtype=float), float(state["capture"])

    def submit(
        self, actions, capture, anchor, steps, lead, workspace, *, handoff_delay=None, final=False,
        adaptive_handoff=False, max_steps=None,
    ):
        if self.sequence == 0:
            self.last_event = time.monotonic()
        self.sequence += 1
        if self.trial:
            self.trial.submitted(self.sequence)
        self.event_timeout = max(1.0, steps * PERIOD_S + 0.5) if final else 1.0
        extra = {"final": True} if final else {}
        self._send(
            "execute",
            control_hz=self.control_hz,
            cbr_queue=self.cbr_queue,
            actions=actions.tolist(),
            capture=capture,
            anchor=anchor,
            steps=steps,
            lead=lead,
            handoff_delay=handoff_delay,
            adaptive_handoff=adaptive_handoff,
            max_steps=max_steps,
            workspace=None if workspace is None else workspace.tolist(),
            **extra,
        )

    def poll(self):
        now = time.monotonic()
        if now - self.last_event > self.event_timeout:
            raise RuntimeError("Policy backend stopped sending progress")
        if now >= self.heartbeat_due:
            self._send("heartbeat")
            self.heartbeat_due = now + 0.05
        self.ros.spin_once(self.node, timeout_sec=0.001 if self.control_hz == 60 else 0.005)
        if self.events:
            return self.events.popleft()
        return None

    def stop(self):
        if self.session is None:
            return
        self._send("stop")
        if self.trial:
            deadline = time.monotonic()+0.5
            while self.trial.closed is None and time.monotonic()<deadline:
                self.ros.spin_once(self.node, timeout_sec=0.01)
        self.session = None
        # The backend also stops if the client disappears or stops sending heartbeats.
        from rclpy.duration import Duration
        self.publisher.wait_for_all_acked(Duration(seconds=0.2))



def list_sibling_checkpoints(checkpoint_path):
    """Return (parent_dir, sorted_names) for sibling dirs containing model.safetensors."""
    current = Path(checkpoint_path).expanduser().resolve()
    parent = current.parent
    if not parent.is_dir():
        return parent, []
    names = [
        entry.name
        for entry in parent.iterdir()
        if entry.is_dir() and (entry / "model.safetensors").is_file()
    ]
    names.sort(key=lambda name: (0, int(name)) if name.isdigit() else (1, name))
    return parent, names


class _TerminalSpaceStopper:
    """Poll rollout controls in cbreak mode without blocking Ctrl+C."""

    def __init__(self):
        self._fd = None
        self._saved = None
        self._stopped = False
        self.takeover = False
        self.confirm = False
        self.flag = False
        self.on_hard_press = None

    def __enter__(self):
        if sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
            self._saved = termios.tcgetattr(self._fd)
            termios.tcflush(self._fd, termios.TCIFLUSH)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *_exc):
        if self._fd is not None and self._saved is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            termios.tcflush(self._fd, termios.TCIFLUSH)
            self._fd = None
            self._saved = None

    def space_pressed(self):
        if self._stopped or self._fd is None:
            return self._stopped
        while True:
            readable, _, _ = select.select([self._fd], [], [], 0.0)
            if not readable:
                return False
            ch = os.read(self._fd, 1)
            if not ch:
                return False
            # Deliver each edge, even when both keys were buffered before the same poll.
            if ch.lower() == b"i" and self.on_hard_press is not None:
                self.on_hard_press()
            key = ch.lower()
            if key in (b"f", b"h"):
                self.flag = True
            if key == b"h":
                self.takeover = True
            if ch in (b"\r", b"\n"):
                self.confirm = True
            if ch == b" ":
                self._stopped = True
                return True


def _mark_first_failure(trial, feed):
    """Preserve a prior F mark when the operator later requests a handoff."""
    if trial.first_failure is not None:
        return
    trial.first_failure = int(feed.latest_pair().pair_sequence)
    trial.event("failure_mark", evidence_frame=trial.first_failure)
    print(f"\n已标记首次问题  相机帧 {trial.first_failure}", flush=True)


def _read_single_key(valid_keys):
    """Read one lowercase key in cbreak mode; Ctrl+C raises KeyboardInterrupt."""
    if not sys.stdin.isatty():
        while True:
            key = input().strip().lower()
            if key in valid_keys:
                return key
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        termios.tcflush(fd, termios.TCIFLUSH)
        tty.setcbreak(fd)
        while True:
            raw = os.read(fd, 1)
            if not raw:
                raise EOFError
            key = raw.decode("utf-8", errors="ignore").lower()
            if key in valid_keys:
                print(key, flush=True)
                return key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        termios.tcflush(fd, termios.TCIFLUSH)


def _prompt_checkpoint_switch(current_checkpoint):
    """Interactively select a sibling checkpoint directory to load."""
    if not current_checkpoint:
        print("当前未检测到 PI05_CHECKPOINT 环境变量，无法自动切换同目录权重。", flush=True)
        return None
    parent, candidates = list_sibling_checkpoints(current_checkpoint)
    current_name = Path(current_checkpoint).name
    cbr = os.environ.get("PI05_CBR_DIR") if os.environ.get("PI05_SLOT_TMUX_SESSION") else None
    if cbr and (Path(cbr) / "best_action_expert.safetensors").is_file():
        candidates.append("cbr/4000")
    if not candidates:
        print(f"目录 {parent} 下未找到包含 model.safetensors 的权重子目录。", flush=True)
        return None
    print(f"\n当前目录：{parent}", flush=True)
    print(f"当前权重：{current_name}", flush=True)
    print(f"可选权重：{', '.join(candidates)}", flush=True)
    while True:
        try:
            choice = input("请输入要切换的权重名（例如 4000、best、sim/6000、v5/配置名/实验名/1000 或完整路径，留空返回）：").strip()
        except (EOFError, KeyboardInterrupt):
            print("", flush=True)
            return None
        if not choice:
            return None
        target = parent / choice
        if os.environ.get("PI05_SLOT_TMUX_SESSION"):
            if choice == "cbr/4000" and cbr and (Path(cbr) / "best_action_expert.safetensors").is_file():
                return Path(cbr)
            if choice.startswith(("sim/", "mix/", "ft-mix", "ft-sim")):
                target = Path(os.environ["PI05_V4_ROOT"]) / choice
            elif choice.startswith("v5/"):
                target = Path(os.environ["PI05_V5_ROOT"]) / choice[3:]
        if (target / "model.safetensors").is_file() and not any(k.endswith(".partial") for k in target.parts):
            return target
        print(f"未找到有效权重：{target}/model.safetensors（可选：{', '.join(candidates)}）", flush=True)


def compute_rtc_lead(latencies, *, min_lead, max_lead, period_s=PERIOD_S):
    """Estimate the next inference latency in control ticks from recent WebSocket round trips."""
    if not latencies:
        return min_lead
    needed = math.ceil(statistics.median(latencies) / period_s)
    return max(min_lead, min(max_lead, needed))


def run_openpi_stage1(
    request_actions, observe, verify_offset, backend, steps, workspace,
    *, rtc_prefix=None, rtc_mode="v2", rtc_max_delay=None, max_steps=None, rtc_no_prefix=False,
    stop_requested=None, takeover=None,
):
    """Overlap inference with the current block. The backend owns the servo clock."""
    timed = getattr(backend, "control_hz", 30) == 60
    adaptive = rtc_prefix is not None and rtc_mode == "v2"
    if adaptive and not backend.supports_adaptive_handoff:
        raise RuntimeError("RTC V2 adaptive handoff requires the updated UR backend.")
    latencies = deque(maxlen=16 if adaptive else 5)
    max_lead = min(steps, 6)
    v1_lead = None
    rtc_min_lead = None
    rtc_max_lead = None
    last_reported_lead = None
    if rtc_prefix is not None:
        if rtc_mode == "v1":
            v1_lead = min(STAGE1_V1_RTC_PREFETCH_LEAD, steps, STAGE1_HORIZON - steps)
            if v1_lead < 1:
                raise ValueError("RTC V1 needs unused steps in the predicted horizon for the handoff")
        elif rtc_mode == "v2":
            rtc_max_lead = min(steps, STAGE1_HORIZON - steps)
            if rtc_max_delay is not None:
                rtc_max_lead = min(rtc_max_lead, int(rtc_max_delay))
            if rtc_max_lead < 1:
                raise ValueError("RTC V2 needs unused steps in the predicted horizon for the handoff")
            rtc_min_lead = min(STAGE1_RTC_MIN_LEAD, rtc_max_lead)
        else:
            raise ValueError(f"Unsupported RTC mode: {rtc_mode!r} (expected 'v1' or 'v2')")
    step_limit = int(max_steps) if (max_steps is not None and max_steps > 0) else None
    supports_final = bool(getattr(backend, "supports_final_block", False))
    submitted_steps = 0
    completed = 0

    def predict(snapshot=None, rtc=None):
        started = time.monotonic() if snapshot is None else snapshot[1]
        observation, capture = observe(started, snapshot=snapshot)
        if adaptive:
            observation.update(rtc if rtc is not None else {"prefix_delay": 0})
        elif rtc is not None:
            observation["rtc"] = rtc
        requested = time.monotonic()
        actions = request_actions(observation)
        latency = time.monotonic() - (requested if adaptive else started)
        return actions, capture, capture if snapshot is None else snapshot[1], latency

    def submit(result, *, handoff_delay=None):
        nonlocal last_reported_lead, submitted_steps
        actions, capture, anchor, latency = result
        verify_offset()
        latencies.append(latency)
        if step_limit is not None and supports_final and not adaptive:
            remaining = step_limit - submitted_steps
            if remaining <= 0:
                return
            block_steps = min(steps, remaining)
            is_final = submitted_steps + block_steps >= step_limit
        else:
            block_steps = steps
            is_final = False
        if is_final:
            lead = 0
        elif getattr(backend, "cbr_queue", False) is True:
            # The CBR queue selects the lead. Echo the actual prefix size on replies.
            lead = handoff_delay or 4
        elif timed:
            # The backend converts its 9/10 control ticks to five model samples.
            lead = 5
        elif adaptive:
            lead = compute_rtc_lead(latencies, min_lead=rtc_min_lead, max_lead=rtc_max_lead)
            if lead != last_reported_lead:
                print(
                    f"RTC V2 auto-lead: {lead} steps ({lead * PERIOD_S * 1000:.0f} ms budget; "
                    f"latest={latency * 1000:.0f} ms, median={statistics.median(latencies) * 1000:.0f} ms)",
                    flush=True,
                )
                last_reported_lead = lead
        elif rtc_prefix is not None and rtc_mode == "v1":
            lead = v1_lead
        else:
            # Keep a servo period of margin while staying within the observation freshness budget.
            lead = min(max_lead, math.ceil(max(latencies) / PERIOD_S) + 1)
        submitted_steps += block_steps
        extra = {"final": True} if is_final else {}
        if adaptive:
            extra.update(adaptive_handoff=True, max_steps=step_limit)
        backend.submit(
            actions, capture, anchor, block_steps, lead, workspace,
            handoff_delay=handoff_delay, **extra,
        )

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        prefetch_timing = None
        try:
            if rtc_prefix is not None and rtc_mode == "v1":
                # Warm the V1 inference-time guided path over the full overlap window before motion.
                initial_actions, _, _, init_latency = predict()
                overlap = max(v1_lead, STAGE1_HORIZON - steps)
                _, _, _, guided_latency = predict(rtc={
                    "previous_actions": rtc_prefix(initial_actions[-overlap:]),
                    "inference_delay": v1_lead,
                })
                print(
                    f"RTC V1 guided warm-up: d=0 {init_latency * 1000:.0f} ms, "
                    f"guided {guided_latency * 1000:.0f} ms; "
                    f"prefetch after {steps - v1_lead} steps, handoff after {steps}",
                    flush=True,
                )

            for attempt in range(3):
                if stop_requested is not None and stop_requested():
                    print("\n已按空格停止推理和下发。", flush=True)
                    return "stopped"
                result = predict()
                if stop_requested is not None and stop_requested():
                    print("\n已按空格停止推理和下发。", flush=True)
                    return "stopped"
                age = time.monotonic() - result[1]
                if 0 <= age <= 0.25:
                    submit(result)
                    break
                if not np.isfinite(age) or age < 0 or attempt == 2:
                    raise RuntimeError(f"Stale startup policy observation: {age * 1000:.0f} ms")
                print(f"Discarding stale startup prediction ({age * 1000:.0f} ms).", flush=True)

            while True:
                if stop_requested is not None and stop_requested():
                    print("\n已按空格停止推理和下发。", flush=True)
                    return "stopped"
                if takeover is not None and takeover():
                    # The backend invalidates both blocks. A late future is never submitted.
                    if pending is not None:
                        pending.cancel()
                    return "manual"
                event = backend.poll()
                if event is not None:
                    kind = event["kind"]
                    if kind == "error":
                        message = event["error"]
                        if message == "Next policy prediction was not ready at the handoff" and prefetch_timing:
                            started, lead = prefetch_timing
                            elapsed = (time.monotonic() - started) * 1000
                            raise RuntimeError(f"{message} ({lead} ticks of lead, {elapsed:.0f} ms elapsed)")
                        raise RuntimeError(message)
                    if kind == "complete":
                        completed += event["steps"]
                        if step_limit is not None and completed >= step_limit:
                            print(
                                f"Reached max rollout steps: {completed}/{step_limit} "
                                f"({completed * PERIOD_S:.1f} s); stopping.",
                                flush=True,
                            )
                            return "completed"
                    if adaptive and kind in ("started", "discarded"):
                        print(
                            "RTC handoff " + json.dumps(
                                {key: value for key, value in event.items() if key != "session"}
                                | {"prefix_enabled": not rtc_no_prefix}
                            ),
                            flush=True,
                        )
                    if kind == "prefetch":
                        if pending is not None:
                            raise RuntimeError("Previous policy inference was still outstanding")
                        snapshot = np.asarray(event["state"], dtype=float), float(event["capture"])
                        rtc = None
                        if adaptive and not rtc_no_prefix:
                            delay = event["inference_delay"]
                            rtc = {
                                "prefix_actions": np.asarray(rtc_prefix(event["previous_actions"][:delay]), dtype=np.float32),
                                "prefix_delay": delay,
                            }
                        elif rtc_prefix is not None and not adaptive:
                            rtc = {
                                "previous_actions": rtc_prefix(event["previous_actions"]),
                                "inference_delay": event["inference_delay"],
                            }
                        prefetch_timing = snapshot[1], event["inference_delay"]
                        pending = pool.submit(predict, snapshot, rtc)
                if pending is not None and pending.done():
                    handoff_delay = prefetch_timing[1] if rtc_prefix is not None else None
                    submit(pending.result(), handoff_delay=handoff_delay)
                    pending = None
        finally:
            backend.stop()
            print(f"Policy client exited ({completed} complete waypoints acknowledged)", flush=True)


def run_robot(args):
    from openpi_client import msgpack_numpy
    from scipy.spatial.transform import Rotation
    from teleoperation.capture.camera_service import CameraServiceClient
    from websockets.sync.client import connect

    workspace = np.asarray(args.workspace).reshape(3, 2) if args.workspace else None
    direct = getattr(args, "direct", False)
    veg_dir = str(Path(__file__).resolve().parents[1] / "ur10e_vegetable")
    if veg_dir not in sys.path:
        sys.path.insert(0, veg_dir)
    from contract import TASK
    from contract import pose_on_home_branch
    from contract import rgb224

    prompt = args.prompt if args.prompt is not None else TASK

    app, window = (None, None) if direct else make_window()
    driver = None
    print("Direct policy execution; Space pauses for reset/switch, Ctrl+C exits" if direct else
          "Space starts continuous motion; Esc stops" if args.execute and not args.confirm_each_chunk
          else "Manual chunk approval" if args.execute else "Preview only; no motion commands", flush=True)
    with ExitStack() as stack:
        twin = None
        if args.mujoco and not direct:
            mujoco_py = resolve_mujoco_python(args.mujoco_python)
            if mujoco_py is None:
                print(
                    "Warning: MuJoCo 3.5+ Python interpreter not found; continuing without 3D ghost viewer. "
                    "Pass --mujoco-python PATH to enable it.",
                    flush=True,
                )
            else:
                twin = TwinBridge(mujoco_py, layout=args.scene_layout, ghost_alpha=args.ghost_alpha)
                stack.callback(twin.close)
                print(f"MuJoCo live twin + ghost viewer started via {mujoco_py}", flush=True)

        ws = stack.enter_context(connect(f"ws://127.0.0.1:{args.port}", max_size=None, open_timeout=5, proxy=None))
        metadata = msgpack_numpy.unpackb(ws.recv(timeout=5)) or {}
        if os.environ.get("PI05_SLOT_TMUX_SESSION"):
            from ur_capture.recap_record import validate_server
            validate_server(metadata)
        control_hz = metadata.get("policy_control_hz", 30)
        if control_hz not in (30, 60):
            raise RuntimeError("Unsupported policy control frequency")
        cbr_queue = metadata.get("rtc_queue") == "AsyncRTCActionQueue"
        if metadata.get("training_config") == "pi05_ur10e_yellow_cbr_full76_4000":
            if control_hz != int(os.environ.get("PI05_CBR_HZ", 30)) or cbr_queue != (control_hz == 30):
                raise RuntimeError("CBR 模型服务和所选模式不一致，请重启模型窗格")
        if cbr_queue:
            if (not direct or not args.rtc or args.rtc_no_prefix or metadata.get("rtc_mode") != "v2"
                    or control_hz != 30 or metadata.get("execution_horizon") != 15
                    or metadata.get("rtc_training_max_delay", 0) < 15):
                raise RuntimeError("CBR requires 30 Hz trained RTC and the original 15-step horizon")
            args.execute_steps = metadata["execution_horizon"]
        if control_hz == 60:
            if (not direct or not args.rtc or args.rtc_no_prefix or metadata.get("rtc_mode") != "v2"
                    or metadata.get("rtc_training_max_delay", 0) < 5
                    or metadata.get("inference_hz") != 7 or metadata.get("first_control_ticks") != 12):
                raise RuntimeError("60 Hz requires direct trained RTC with prefix conditioning")
            args.execute_steps = 6  # Native 30 Hz frames in the first 12-tick window.
        if args.recap and (not metadata.get("model_sha256") or metadata.get("rtc_mode") != "v2"):
            raise RuntimeError("请用 slot 启动器的 --recap 选项重启模型服务")
        if args.recap:
            from ur_capture.recap_labels import RecordingSession

            recording = RecordingSession.start(
                metadata, session_id=os.environ.get("PI05_RECAP_SESSION_ID", ""),
                name=args.session, weight=args.weight_name,
            )
        rtc_mode = None
        rtc_max_delay = None
        max_steps_desc = (
            f"{args.max_steps} ({args.max_steps * PERIOD_S:.1f}s)" if args.max_steps > 0 else "unlimited"
        )
        if args.rtc:
            if metadata.get("rtc") is not True:
                raise RuntimeError("Model server does not advertise RTC. Start serve_policy.py with --rtc.")
            rtc_mode = metadata.get("rtc_mode", "v2")
            if rtc_mode not in ("v1", "v2"):
                raise RuntimeError(f"Unsupported server RTC mode: {rtc_mode!r} (expected 'v1' or 'v2')")
            if args.rtc_no_prefix and rtc_mode != "v2":
                raise ValueError("--rtc-no-prefix requires a V2 RTC server")
            if rtc_mode == "v2":
                rtc_max_delay = int(metadata.get("rtc_training_max_delay", STAGE1_RTC_DEFAULT_MAX_DELAY))
                rtc_max_lead = min(rtc_max_delay, args.execute_steps, STAGE1_HORIZON - args.execute_steps)
                if rtc_max_lead < 1:
                    raise ValueError("RTC V2 needs unused steps in the predicted horizon for the handoff")
                rtc_min_lead = min(STAGE1_RTC_MIN_LEAD, rtc_max_lead)
                schedule = (
                    "control=60 Hz, inference=7 Hz, first=12 ticks, lead=auto[9..10] ticks, "
                    if control_hz == 60 else
                    f"execute_steps={args.execute_steps}, lead=auto[{rtc_min_lead}..{rtc_max_lead}] "
                )
                if cbr_queue:
                    schedule = "CBR AsyncRTCActionQueue, control=30 Hz, execution_horizon=15, lead=adaptive, "
                print(
                    f"Policy RTC V2 (trained, auto-lead), horizon={STAGE1_HORIZON}, {schedule}"
                    f"max_delay={rtc_max_delay}, prefix_enabled={not args.rtc_no_prefix}, "
                    f"denoise_steps={metadata.get('rtc_denoise_steps')}, max_steps={max_steps_desc}",
                    flush=True,
                )
            else:
                v1_lead = min(STAGE1_V1_RTC_PREFETCH_LEAD, args.execute_steps, STAGE1_HORIZON - args.execute_steps)
                if v1_lead < 1:
                    raise ValueError("RTC V1 needs unused steps in the predicted horizon for the handoff")
                print(
                    f"Policy RTC V1 (guided), horizon={STAGE1_HORIZON}, "
                    f"execute_steps={args.execute_steps}, lead={v1_lead}, "
                    f"schedule={metadata.get('rtc_prefix_attention_schedule', 'exp')}, "
                    f"denoise_steps={metadata.get('rtc_denoise_steps')}, max_steps={max_steps_desc}",
                    flush=True,
                )
        else:
            max_steps_desc = (
                f"{args.max_steps} ({args.max_steps * PERIOD_S:.1f}s)" if args.max_steps > 0 else "unlimited"
            )
            print(
                f"Policy horizon={STAGE1_HORIZON}, execute_steps={args.execute_steps}, max_steps={max_steps_desc}",
                flush=True,
            )
        camera = CameraServiceClient(host=args.camera_host, port=args.camera_port, authkey=args.camera_authkey)
        camera.connect()
        stack.callback(camera.close)
        if not direct:
            import rtde_receive
            from teleop_ur10e_rtde.driver import Robotiq2F85SocketGripper
            from teleop_ur10e_rtde.driver import RtdeServoConfig
            from teleop_ur10e_rtde.driver import UR10eRtdeDriver

            receiver = rtde_receive.RTDEReceiveInterface(args.robot_ip)
            stack.callback(receiver.disconnect)
            gripper = Robotiq2F85SocketGripper(args.robot_ip, timeout_sec=0.15)
            gripper.connect()
            stack.callback(gripper.disconnect)
            driver_scope = stack.enter_context(ExitStack())
            if args.execute and receiver.getRobotStatus() & 2:
                raise RuntimeError("A UR program is running. Stop the other control session before starting this script.")

        get_active_tcp = stack.enter_context(monitor_active_tcp_offset(args.robot_ip))
        flange_to_tool = get_active_tcp()
        print(f"Stage 1 flange-to-tool TCP offset (m, rad): {flange_to_tool.round(6)}", flush=True)

        def verify_active_tcp():
            current_offset = get_active_tcp()
            pos_err, rot_err = endpoint_error(flange_to_tool, current_offset)
            if pos_err > 1e-6 or rot_err > 1e-6:
                raise RuntimeError("Active UR TCP offset changed during Stage 1 execution")

        last_grip = [1.0]

        def push_live(*, grip=None, actions=None, seed_q=None, status=None, clear_chunk=False):
            if twin is None:
                return
            if grip is not None:
                last_grip[0] = float(grip)
            try:
                live_q = read_joints(receiver)
            except RuntimeError:
                return
            twin.send(
                q=live_q,
                grip=last_grip[0],
                actions=offset_pose(actions, flange_to_tool, inverse=True) if actions is not None else None,
                seed_q=seed_q,
                status=status,
                clear_chunk=clear_chunk,
            )

        def measured_state():
            pose = read_pose(receiver)
            grip_pos = gripper.actual_position()
            if not 0 <= grip_pos <= 255:
                raise RuntimeError("Invalid Robotiq actual position")
            return np.asarray([*pose, 1 - 2 * grip_pos / 255], dtype=np.float32)

        last_sequence = -1
        trial = None
        feed = None

        def pair_capture_time(pair):
            return min(pair.opst_frame.capture_monotonic_ns, pair.wrist_frame.capture_monotonic_ns) / 1e9

        def camera_observation(not_before=None):
            nonlocal last_sequence
            stream = feed or camera
            pair = stream.latest_pair()
            if pair.pair_sequence <= last_sequence:
                stream.wait_next_pair(last_sequence, timeout_sec=1)
                pair = stream.latest_pair()
            if not_before is not None:
                deadline = time.monotonic() + 1
                while pair_capture_time(pair) < not_before:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError("Missing camera pair captured after the action prefix")
                    pair = stream.wait_next_pair(pair.pair_sequence, timeout_sec=remaining)
            capture = pair_capture_time(pair)
            if pair.pair_sequence <= last_sequence or not 0 <= time.monotonic() - capture <= 0.25:
                raise RuntimeError("Missing or stale camera pair")
            last_sequence = pair.pair_sequence
            if trial:
                trial.pair_id = int(last_sequence)
            external, wrist = (np.ascontiguousarray(frame.bgr[..., ::-1])
                               for frame in (pair.opst_frame, pair.wrist_frame))
            return external, wrist, capture

        def request_actions(observation):
            requested_ns = time.monotonic_ns()
            ws.send(msgpack_numpy.packb(observation))
            reply = ws.recv(timeout=2 if args.execute and not args.confirm_each_chunk else 10)
            if isinstance(reply, str):
                raise RuntimeError(reply)
            actions = msgpack_numpy.unpackb(reply)["actions"]
            if np.shape(actions) != (STAGE1_HORIZON, 7):
                raise ValueError(f"Expected {STAGE1_HORIZON} seven-dimensional Stage 1 actions, got {np.shape(actions)}")
            raw = first_actions(actions, STAGE1_HORIZON)
            if trial:
                trial.prediction(observation, trial.capture, requested_ns, raw, time.monotonic_ns())
            return offset_pose(raw, flange_to_tool)

        def observe_stage1(not_before=None, *, snapshot=None):
            # For prefetch, use the newest pair with the backend's timestamped state.
            external, wrist, capture = camera_observation(not_before if snapshot is None else None)
            if direct:
                measured, state_capture = backend.state() if snapshot is None else snapshot
                if abs(capture - state_capture) > 0.25:
                    raise RuntimeError("Camera pair and robot state are too far apart")
                capture = min(capture, state_capture)
            else:
                measured = measured_state()
            if trial:
                trial.capture = capture
            state = offset_pose(measured, flange_to_tool, inverse=True)
            if snapshot is None:
                verify_active_tcp()
            if time.monotonic() - capture > 0.25:
                raise RuntimeError("Camera pair and robot state are too far apart")
            return {
                "image": external if cbr_queue else rgb224(external),
                "wrist_image": wrist if cbr_queue else rgb224(wrist),
                "state": pose_on_home_branch(state),
                "prompt": prompt,
            }, capture

        def connect_driver():
            if receiver.getRobotStatus() & 2:
                raise RuntimeError("Another UR program is running; control was not acquired")
            status = gripper.status()
            if status["STA"] != 3 or status["FLT"] != 0:
                raise RuntimeError("Robotiq must already be activated and fault-free")
            driver_options = {}
            if workspace is not None:
                driver_options["max_tcp_x_m"] = workspace[0, 1]
            elif not direct:
                driver_options["max_tcp_x_m"] = None
            driver = UR10eRtdeDriver(
                args.robot_ip,
                servo=RtdeServoConfig(speed=0.02, acceleration=0.1, dt=PERIOD_S),
                **driver_options,
            )
            driver.connect()
            driver_scope.callback(driver.disconnect)
            driver.enable()
            return driver

        def predict(not_before):
            observation, capture = observe_stage1(not_before)
            return capture, request_actions(observation)

        if direct:
            init_script = Path(__file__).resolve().parents[1] / "ur10e_capture" / "init.sh"

            def run_homing_and_confirm():
                result = subprocess.run(
                    [str(init_script), "--service-wait-sec", "30"],
                    env={**os.environ, "PYTHON_BIN": sys.executable},
                    check=False,
                )
                if result.returncode != 0:
                    return False
                if args.recap:
                    return True
                try:
                    confirmed = input(
                        "初始化完成。按 Enter 开始本轮推理和下发（推理中按空格停止，按 Ctrl+C 取消）："
                    ) == ""
                except (EOFError, KeyboardInterrupt):
                    confirmed = False
                if not confirmed:
                    print("已取消本轮推理。", flush=True)
                return confirmed

            def to_model_pose(previous_actions):
                flange = offset_pose(previous_actions, flange_to_tool, inverse=True)
                return pose_on_home_branch(flange)

            need_homing = args.init_first
            interactive = sys.stdin.isatty()
            switch_target = None
            quit_session = False
            backend = None

            while True:
                if need_homing and not run_homing_and_confirm():
                    return
                need_homing = False
                if args.recap:
                    from ur_capture.recap_record import CaptureSignals, PairFeed, Trial
                    print(recording.describe(metadata["model_sha256"]), flush=True)
                    case = input("本轮摆位编号（留空取消）：").strip()
                    if not case:
                        return
                    if input("确认摆位后按 Enter 录制并执行，其他输入取消："):
                        return
                    trial = Trial(args.recap, case, args.split, metadata, prompt, flange_to_tool,
                                  to_model_pose, args.execute_steps, args.max_steps, auto_audit=True, recording=recording)
                    feed = PairFeed(camera, trial)
                    print("录制中  H 标记并请求 GELLO 接管 | F 仅标记 | I 开始/结束硬摁区间 | 空格结束并判分", flush=True)
                print(f"当前 prompt：{prompt}\n开始推理和下发：按空格停止，按 Ctrl+C 退出。", flush=True)
                reason = "interrupted"
                error = None
                with CaptureSignals() if trial else nullcontext() as signals:
                    try:
                        if feed:
                            feed.start()
                        with ExitStack() as round_stack, _TerminalSpaceStopper() as stopper:
                            if trial is not None:
                                stopper.on_hard_press = trial.toggle_hard_press
                            backend = PolicyBackendClient(
                                round_stack, rtc=args.rtc, trial=trial, control_hz=control_hz, cbr_queue=cbr_queue
                            )

                            def stopping(trial=trial, feed=feed):
                                if signals:
                                    signals.check()
                                stopped = stopper.space_pressed()
                                if trial:
                                    feed.check()
                                    if trial.fault:
                                        raise RuntimeError(trial.fault)
                                    if stopper.flag:
                                        stopper.flag = False
                                        _mark_first_failure(trial, feed)
                                return stopped

                            def take_control():
                                if not stopper.takeover:
                                    return False
                                from ur_capture.recap_manual import takeover
                                takeover(backend, stopper, stopping, args.gello_port, verify_active_tcp)
                                return True

                            reason = run_openpi_stage1(
                                request_actions,
                                observe_stage1,
                                verify_active_tcp,
                                backend,
                                args.execute_steps,
                                workspace,
                                rtc_prefix=to_model_pose if args.rtc else None,
                                rtc_mode=rtc_mode or "v2",
                                rtc_max_delay=rtc_max_delay,
                                max_steps=args.max_steps,
                                rtc_no_prefix=args.rtc_no_prefix,
                                stop_requested=stopping,
                                takeover=take_control if trial else None,
                            )
                    except (RuntimeError, OSError, ValueError) as exc:
                        error = str(exc)
                        if not interactive:
                            raise
                        print(f"本轮推理已中止：{exc}", flush=True)
                    finally:
                        backend = None
                        if trial:
                            try:
                                feed.close()
                            except Exception as exc:
                                error = str(exc)
                            if signals.received:
                                error = error or signals.received
                                reason = "interrupted"
                            trial.save(reason, error=error or ("interrupted" if reason == "interrupted" else None))
                            feed = None
                    if signals:
                        signals.check()
                if trial:
                    trial.prompt_review()
                    trial = None

                if not interactive:
                    return

                current_ckpt = os.environ.get("PI05_CHECKPOINT", "")
                while True:
                    print("\n----------------------------------------", flush=True)
                    if current_ckpt:
                        ckpt_path = Path(current_ckpt)
                        print(f"当前权重：{ckpt_path.name}（{ckpt_path.parent}）", flush=True)
                    print(
                        "请选择下一步操作：\n"
                        "  r  回位（reset）后按 Enter 继续下发\n"
                        "  s  切换当前目录权重（switch）并重载模型与本窗格\n"
                        "  q  退出（发 UR Dashboard stop 并关闭会话）"
                        + ("，后台验收录制数据，结果见 audit/latest.txt" if args.recap else ""),
                        flush=True,
                    )
                    print("请选择 [r/s/q]：", end="", flush=True)
                    try:
                        choice = _read_single_key(("r", "s", "q"))
                    except (EOFError, KeyboardInterrupt):
                        print("", flush=True)
                        return
                    if choice == "r":
                        need_homing = True
                        break
                    if choice == "s":
                        selected = _prompt_checkpoint_switch(current_ckpt)
                        if selected is not None:
                            switch_target = selected
                            break
                        continue
                    quit_session = True
                    break

                if switch_target is not None or quit_session:
                    break

            if switch_target is not None:
                launcher = os.environ.get("PI05_PANE_LAUNCHER") or str(Path(__file__).resolve().parent / "start_tmux.sh")
                stack.close()
                os.execvp("bash", ["bash", launcher, "--switch-checkpoint", str(switch_target)])
            if quit_session and os.environ.get("PI05_PANE_LAUNCHER"):
                launcher = os.environ["PI05_PANE_LAUNCHER"]
                stack.close()
                os.execvp("bash", ["bash", launcher, "--quit"])
            return

        last_result = None
        while not window.cancelled:
            window.setPlainText(f"正在读取双相机与真机关节角，预览前 {args.execute_steps} 步…\nEsc 退出")
            app.processEvents()
            if window.cancelled:
                break
            observation, capture = observe_stage1()
            predictions = request_actions(observation)
            state = offset_pose(observation["state"], flange_to_tool)
            pose = state[:6]
            grip_open = float(state[6])
            last_grip[0] = grip_open
            joints = read_joints(receiver)
            actions = first_actions(predictions, args.execute_steps)

            reject_reason = None
            try:
                validate_targets(actions, pose, workspace, args.max_step_m, args.max_step_rad)
            except ValueError as error:
                reject_reason = str(error)

            if twin is not None:
                twin.send(
                    q=joints,
                    grip=grip_open,
                    seed_q=joints,
                    actions=offset_pose(actions, flange_to_tool, inverse=True),
                    status="rejected" if reject_reason else "preview",
                )

            preview = format_preview_text(args, state, actions, reject_reason=reject_reason)
            if last_result:
                preview = f"{last_result}\n\n{preview}"
            approval_deadline = capture + args.approval_timeout
            approved = wait_for_space(app, window, preview, approval_deadline, on_tick=push_live)
            if not approved or not args.execute or reject_reason:
                continue

            verify_active_tcp()
            actual = read_pose(receiver)
            rotation_change = (Rotation.from_rotvec(actual[3:]) * Rotation.from_rotvec(pose[3:]).inv()).magnitude()
            if np.linalg.norm(actual[:3] - pose[:3]) > 0.002 or rotation_change > 0.02:
                print("TCP changed since capture; press Space on the next chunk", flush=True)
                continue
            try:
                validate_targets(actions, actual, workspace, args.max_step_m, args.max_step_rad)
            except ValueError as error:
                print(f"Chunk rejected: {error}", flush=True)
                if twin is not None:
                    twin.send(status="rejected")
                continue
            if driver is None:
                driver = connect_driver()
                if args.confirm_each_chunk and time.monotonic() >= approval_deadline:
                    print("Control connected; the approved chunk expired. Confirm a fresh chunk.", flush=True)
                    continue
            if not args.confirm_each_chunk:
                try:
                    run_continuous(app, window, predict, receiver, driver,
                                   gripper, args, workspace, push_live)
                except TargetLimitError as error:
                    # run_continuous already stopped the servo. Disarm before a fresh preview.
                    last_result = f"上次连续执行已暂停：{error}"
                    print(last_result, flush=True)
                    wait_for_arm_stop(app, window, receiver, on_tick=push_live)
                    driver_scope.close()
                    driver = None
                    continue
                return
            if twin is not None:
                twin.send(status="executing")
            last_result = execute_chunk(
                app,
                window,
                actions,
                receiver,
                driver,
                gripper,
                args,
                workspace,
                approval_deadline,
                on_tick=push_live,
            )
            push_live(status="idle", clear_chunk=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    robot = commands.add_parser("robot", help="Live MuJoCo twin + ghost preview and Space-approved UR10e execution")
    robot.add_argument("--recap", type=Path, help="Root for reviewed and pending RECAP episodes")
    robot.add_argument("--session", default="", help="本次 RECAP 测试的场次名称")
    robot.add_argument("--weight-name", default="", help="当前测试权重的显示名称")
    robot.add_argument("--split", choices=("train","val"), default="train")
    robot.add_argument("--gello-port", help="USB GELLO leader device used only after explicit takeover")
    robot.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP)
    robot.add_argument("--camera-host", default="127.0.0.1")
    robot.add_argument("--camera-port", type=int, default=8023)
    robot.add_argument("--camera-authkey", default=os.environ.get("CAMERA_SERVICE_AUTHKEY", "teleoperation-camera-v1"))
    robot.add_argument("--execute", action="store_true", help="Start continuous policy control after one Space; default is preview only")
    robot.add_argument("--direct", action="store_true", help="Execute through the running capture backend without a GUI. Ctrl+C stops.")
    robot.add_argument("--rtc", action="store_true", help="Use V2 (trained) or V1 (guided) RTC advertised by serve_policy.py (direct mode)")
    robot.add_argument("--rtc-no-prefix", action="store_true", help="Use the V2 scheduler with d=0 for the A/B baseline")
    robot.add_argument("--init-first", action="store_true",
                       help="Confirm homing through the backend, then wait for Enter before policy execution")
    robot.add_argument("--openpi-stage1", action="store_true", help=argparse.SUPPRESS)  # Previous commands.
    robot.add_argument("--confirm-each-chunk", action="store_true", help="Use the previous per-chunk approval mode with --execute")
    robot.add_argument("--execute-steps", type=int, default=STAGE1_EXECUTE_STEPS,
                       help="Steps executed from each Stage 1 prediction (default: 20)")
    robot.add_argument("--max-steps", type=int, default=STAGE1_DEFAULT_MAX_STEPS,
                       help=f"Maximum total steps per rollout at 30 Hz (default: {STAGE1_DEFAULT_MAX_STEPS} = {STAGE1_DEFAULT_MAX_STEPS * PERIOD_S:.0f} s; 0 disables)")
    robot.add_argument(
        "--workspace",
        nargs=6,
        type=float,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Optional UR base TCP workspace bounds in meters (not required)",
    )
    robot.add_argument("--max-step-m", type=float, default=0.005)
    robot.add_argument("--max-step-rad", type=float, default=0.05)
    robot.add_argument("--approval-timeout", type=float, default=5)
    robot.add_argument(
        "--mujoco",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Open the live MuJoCo UR10e twin and ghost preview",
    )
    robot.add_argument("--mujoco-python", type=Path, help="Path to MuJoCo 3.5+ Python interpreter for the live twin")
    robot.add_argument("--scene-layout", choices=TWIN_LAYOUTS, default="none")
    robot.add_argument("--ghost-alpha", type=float, default=0.38)

    twin = commands.add_parser("twin", help="Run the MuJoCo live twin + ghost viewer (auto-launched by robot)")
    twin.add_argument("--layout", choices=TWIN_LAYOUTS, default="none")
    twin.add_argument("--ghost-alpha", type=float, default=0.38)
    twin.add_argument("--demo", action="store_true", help="Run an offline animated ghost demo without a real robot")
    twin.add_argument("--demo-closing", action="store_true", help="Render the closing-gripper demo pose with --render-out")
    twin.add_argument("--render-out", type=Path, help="Render one headless preview PNG and exit")

    robot.add_argument("--prompt", default=None, help="Override the task prompt sent to OpenPI")
    robot.add_argument("--port", type=int, default=8765, help="OpenPI serve_policy.py port")

    args = parser.parse_args()
    if args.command == "twin":
        if not 0.05 <= args.ghost_alpha <= 0.9:
            parser.error("--ghost-alpha must be between 0.05 and 0.9")
        run_twin(args)
        return

    if (args.session or args.weight_name) and not args.recap:
        parser.error("--session and --weight-name require --recap")
    if args.recap and not (args.direct and args.rtc and args.init_first and args.max_steps > 0):
        parser.error("--recap requires --direct --rtc --init-first and a finite step limit")
    if args.rtc and not args.direct:
        parser.error("--rtc requires --direct")
    if args.rtc_no_prefix and not args.rtc:
        parser.error("--rtc-no-prefix requires --rtc")
    if args.init_first and not args.direct:
        parser.error("--init-first requires --direct")
    if args.init_first and not sys.stdin.isatty():
        parser.error("--init-first requires an interactive terminal for confirming policy execution")
    if args.direct:
        if args.confirm_each_chunk or args.mujoco:
            parser.error("--direct is terminal-only; omit --mujoco and --confirm-each-chunk")
        args.execute = True
    if args.mujoco is None:
        args.mujoco = not args.direct
    if args.confirm_each_chunk and not args.execute:
        parser.error("--confirm-each-chunk requires --execute")
    if not 1 <= args.execute_steps <= STAGE1_HORIZON:
        parser.error(f"--execute-steps must be between 1 and {STAGE1_HORIZON}")
    if args.prompt is not None:
        args.prompt = args.prompt.strip()
        if not args.prompt:
            parser.error("--prompt must not be empty")
    if args.max_steps < 0:
        parser.error("--max-steps must be >= 0 (0 disables limit)")
    if not 0.05 <= args.ghost_alpha <= 0.9:
        parser.error("--ghost-alpha must be between 0.05 and 0.9")
    limits = (args.max_step_m, args.max_step_rad, args.approval_timeout)
    if any(not np.isfinite(value) or value <= 0 for value in limits):
        parser.error("step limits and timeout must be finite positive numbers")
    if args.workspace:
        workspace = np.asarray(args.workspace).reshape(3, 2)
        if not np.isfinite(workspace).all() or np.any(workspace[:, 0] >= workspace[:, 1]):
            parser.error("workspace bounds must be finite and each minimum must be below its maximum")
    run_robot(args)


if __name__ == "__main__":
    main()
