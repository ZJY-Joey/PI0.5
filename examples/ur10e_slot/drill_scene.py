"""Local MuJoCo workcell. Re-integrate recorded actions and branch into interactive TCP control."""

from itertools import repeat
import math
import os
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "ur10e_yellow_v4"
sys.path[:0] = [str(V4), str(HERE), str(HERE.parent.parent / "src"), str(HERE.parent / "ur10e_capture")]
# The V4 teacher reads its calibration from the working directory.
previous_dir = Path.cwd()
try:
    os.chdir(V4)
    from expert import HOME_ROTATION
    from expert import cfg
    from expert import ik
    from expert import pose
    from expert import rot
    from geometry import BLOCK_HALF
    from render import frames
    from render import setup
    from replay_gello_workcell import ContactChecks

    from openpi.shared.ur10e_pose import pose_on_home_branch
finally:
    os.chdir(previous_dir)

FPS = 30


def state_vec(data):
    xyz, orientation = pose(data)
    grasp = np.interp(
        data.qpos[6],
        [0, 0.012, 0.533, 0.548, 0.8],
        [1, 0.97647, cfg["hold"] + 0.01, cfg["hold"] - 0.01, -1],
    )
    return pose_on_home_branch(np.r_[xyz, Rotation.from_matrix(orientation).as_rotvec(), grasp])


class Workcell:
    def __init__(self, sample, stack):
        self.model, renderer = setup()
        stack.callback(renderer.close)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.data.qpos[:] = sample["q"]
        self.joint_target = self.data.qpos[:6].copy()
        self.data.ctrl[:6] = self.joint_target
        self.data.ctrl[6] = 3.0
        tray = self.model.body("field_tray")
        tray.pos[:] = sample["tray"][:3]
        tray.quat[:] = sample["tray"][3:]
        for k, side in enumerate(("left", "right")):
            pad = self.model.geom(f"field_{side}_tip_grip")
            if "friction" in sample:
                pad.friction[0] = sample["friction"][k]
            pad.solref[0] = 0.004
            pad.solimp[:2] = [0.99, 0.995]
        mujoco.mj_forward(self.model, self.data)
        self.checks = ContactChecks(self.model, self.data, half_size=BLOCK_HALF)
        self.camera_q = np.empty((1, self.model.nq))
        camera_input = {"tray": sample["tray"], "seed": sample["seed"], "q": self.camera_q}
        self.render = frames(self.model, renderer, camera_input, repeat(0))
        self.substeps = 0

    @staticmethod
    def gripper_pre(open_positive):
        return (1.0 - open_positive) * 127.5

    def observe(self):
        self.camera_q[0] = self.data.qpos
        return next(self.render).copy(), next(self.render).copy(), state_vec(self.data)

    def step(self, desired, tick, pre=None):
        applied = desired.copy()
        applied[6] = np.clip(applied[6], -1, 1)
        orientation = Rotation.from_rotvec(applied[3:6]).as_matrix()
        joint_target = ik(self.model, self.ik_data, self.joint_target, applied[:3], orientation)
        if not np.isfinite(joint_target).all():
            raise ValueError("Non-finite IK target")
        step_dt = self.model.opt.timestep
        steps = round((tick + 1) / (FPS * step_dt)) - self.substeps
        self.data.ctrl[6] = self.gripper_pre(applied[6]) if pre is None else pre
        # Same five servo subdivisions and tracking compensation as the V4 teacher.
        for i in range(5):
            n = round(steps * (i + 1) / 5) - round(steps * i / 5)
            self.data.ctrl[:6] = self.joint_target + (joint_target - self.joint_target) * ((i + 0.5) / 5 + 100 / steps)
            mujoco.mj_step(self.model, self.data, nstep=n)
            stats = self.checks.update(self.data, self.data.time, n * step_dt)
        mujoco.mj_forward(self.model, self.data)
        self.substeps += steps
        self.joint_target = joint_target
        return applied, stats

    def offsets(self):
        finger = np.mean([self.data.geom(f"field_{side}_tip_grip").xpos for side in ("left", "right")], 0)
        block = self.checks.block
        theta = math.atan2(block.xmat[3], block.xmat[0]) % np.pi
        _, ori = pose(self.data)
        yaw = (np.degrees(theta - math.atan2(ori[1, 0], ori[0, 0])) + 90) % 180 - 90
        return (block.xpos[:2] - finger[:2]) * 1e3, yaw, theta

    def move(self, stage, xyz, orientation, n, pre=None):
        grip = float(self.data.ctrl[6])
        if pre is None:
            pre = grip
        p0, r0 = pose(self.data)
        diff = Rotation.from_matrix(orientation @ r0.T).as_rotvec()
        count = max(
            n, math.ceil(30 * 1.5 * np.linalg.norm(xyz - p0) / 0.19), math.ceil(30 * np.linalg.norm(diff) * 2.1)
        )
        for j in range(1, count + 1):
            u = j / count
            u = u * u * (3 - 2 * u)
            g = grip + (pre - grip) * (np.clip((j - 3) / 21, 0, 1) if stage == "闭爪" else min(j / 9, 1.0))
            ori = Rotation.from_rotvec(diff * u).as_matrix() @ r0
            yield (
                stage,
                pose_on_home_branch(np.r_[p0 + (xyz - p0) * u, Rotation.from_matrix(ori).as_rotvec(), 1 - 2 * g / 255]),
            )

    def jog(self, name):
        p, r = pose(self.data)
        if name in ("open", "close"):
            yield from self.move(
                "闭爪" if name == "close" else "松爪",
                p,
                r,
                34 if name == "close" else 16,
                242 if name == "close" else 3,
            )
        elif name == "hold":
            yield from self.move("保持", p, r, 30)
        else:
            d = {
                "x+": (0.004, 0, 0, 0),
                "x-": (-0.004, 0, 0, 0),
                "y+": (0, 0.004, 0, 0),
                "y-": (0, -0.004, 0, 0),
                "up": (0, 0, 0.006, 0),
                "down": (0, 0, -0.006, 0),
                "ccw": (0, 0, 0, 5),
                "cw": (0, 0, 0, -5),
            }[name]
            xyz = p + np.asarray(d[:3])
            if np.any(xyz < [-1.08, -0.33, 0.245]) or np.any(xyz > [-0.36, 0.48, 0.545]):
                return
            yield from self.move("手动微调", xyz, rot(np.deg2rad(d[3])) @ r, 4)

    def guide(self):
        """Privileged simulated expert. Recompute waypoints from the *current* block and gripper pose."""
        p0, r0 = pose(self.data)
        if not self.checks.first_lift_s:
            pos = self.checks.block.xpos.copy()
            target_rot = rot(self.offsets()[2] - np.pi / 2) @ HOME_ROTATION
            if p0[2] < 0.337:
                yield from self.move("抬高", p0 + np.array([0, 0, 0.344 - p0[2]]), r0, 10, 3.0)
            aim = np.r_[pos[:2], 0.254]
            yield from self.move("对准黄块", aim + np.array([0, 0, 0.09]), target_rot, 18, 3.0)
            yield from self.move("下探", aim, target_rot, 27, 3.0)
            yield from self.move("闭爪", aim, target_rot, 34, 242.0)
            yield from self.move("提起", aim + np.array([0, 0, 0.123]), target_rot, 32, 242.0)
            if self.checks.first_lift_s is None:
                return
        for stage, z, n in (("搬运", 0.105, 36), ("插入", 0.041, 27)):
            p, r = pose(self.data)
            target = self.checks.tray.xmat.reshape(3, 3) @ rot(np.pi / 2)
            block = self.checks.block
            change = target @ block.xmat.reshape(3, 3).T
            center = self.checks.goal.xpos + np.array([0, 0, z + 0.032 - 0.003])
            yield from self.move(stage, center + change @ (p - block.xpos), change @ r, n, 242.0)
        p, r = pose(self.data)
        yield from self.move("松爪", p, r, 14, 3.0)
        yield from self.move("撤离", p + np.array([0, 0, 0.1]), r, 31, 3.0)
