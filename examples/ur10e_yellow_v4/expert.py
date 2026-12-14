"""Closed-loop MuJoCo teacher. SI units, UR base, 30 Hz observations."""

import json
from pathlib import Path

from geometry import BLOCK_HALF
from geometry import GOAL
from geometry import PITCH
from geometry import WALL
import mujoco
import numpy as np
from replay_gello_workcell import ContactChecks
from replay_gello_workcell import workcell_spec
from sampling import TRAY_MAX
from sampling import block_pose
from sampling import rot
from sampling import sample_grasp
from sampling import visible_pixels
from scipy.spatial.transform import Rotation

from openpi.shared.ur10e_pose import pose_on_home_branch

cfg = json.loads(Path("cal.json").read_text())


def quat(orientation):
    return np.roll(Rotation.from_matrix(orientation).as_quat(), 1)


HOME_ROTATION = np.array([[0.0, 1, 0], [1.0, 0, 0], [0, 0, -1.0]])
off = Rotation.from_rotvec(cfg["dr"]).as_matrix()


def build():
    sp = workcell_spec()
    for n in range(2, 9):
        sp.delete(sp.body("field_block_" + str(n)))
    sp.mesh("field_block_33").scale = [0.0009, 0.0009, 0.001]
    sp.geom("field_target_geom").pos = -BLOCK_HALF
    sp.geom("field_target_grip").size = BLOCK_HALF - [0, 0, 0.0004]
    sp.body("base").pos = np.array([0.25, 0.4, 0]) - cfg["dp"]
    sp.geom("field_tabletop").pos = [-0.48, 0.16, -0.025]
    for n in ["curtain_back", "curtain_side"]:
        sp.geom(n).rgba = [0.025, 0.025, 0.03, 1]
    sp.geom("curtain_back").pos = [0.24, 0.14, 0.52]
    sp.geom("curtain_side").pos = [-0.48, 0.53, 0.52]
    sp.geom("field_tabletop").material = ""
    sp.geom("field_tabletop").rgba = [0.51, 0.5, 0.49, 1]

    def decor(b, name, pos, size, rgb):
        b.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=[*rgb, 1],
            mass=0,
            contype=0,
            conaffinity=0,
        )

    for k in range(-13, 14):
        decor(
            sp.worldbody,
            f"lineX{k}",
            [-0.48 + k * 0.04, 0.105, 0.00055],
            [0.0011, 0.475, 0.00002],
            [0.9, 0.89, 0.92],
        )
        decor(
            sp.worldbody,
            f"lineY{k}",
            [-0.48, 0.105 + k * 0.04, 0.00056],
            [0.7, 0.0011, 0.00002],
            [0.9, 0.89, 0.92],
        )
    decor(sp.worldbody, "tape", [-0.73, 0.146, 0.0002], [0.006, 0.009, 0.0001], [0.03, 0.03, 0.04])
    decor(sp.body("field_robotiq_adapter"), "sensor", cfg["wrist"][:3], [0.045, 0.012, 0.013], [0.46, 0.48, 0.5])
    # Untextured rear metal rail, behind the grid as seen by the D435i.
    decor(sp.worldbody, "back_rail", [-0.035, 0.14, 0.001], [0.078, 0.492, 0.0002], [0.27, 0.30, 0.32])
    for i in range(10):
        decor(
            sp.worldbody,
            f"rail_{i}",
            [-0.108 + 0.016 * i, 0.14, 0.0013],
            [0.0015, 0.492, 0.00005],
            [0.57, 0.59, 0.61],
        )
    tr = cfg["tray"]
    width, length = tr[3:5]
    height = tr[5]
    floor = sp.geom("field_tray_floor")
    floor.size = [width / 2, length / 2, 0.0015]
    for i in range(5):
        w = WALL / 2
        for axis in "xy":
            g = sp.geom("field_tray_" + axis + str(i))
            if axis == "x":
                g.pos = [(i - 2) * PITCH[0], 0, height / 2]
                g.size = [w, length / 2, height / 2]
            else:
                g.pos = [0, (i - 2) * PITCH[1], height / 2]
                g.size = [width / 2, w, height / 2]
    sp.site("field_goal").pos = [*GOAL, 0.003]
    for k, n in enumerate(["field_overview", "field_detail"]):
        sp.delete(sp.camera(n))
        b = sp.worldbody if k == 0 else sp.body("field_robotiq_adapter")
        p, orientation = (
            (cfg["fixed"], np.array(cfg["axes"]))
            if k == 0
            else (cfg["wrist"][:3], off @ Rotation.from_rotvec(cfg["wrist"][3:]).as_matrix())
        )
        intrinsics = np.array(cfg["K" + str(k)])
        b.add_camera(
            name=n,
            pos=p,
            quat=quat(orientation @ np.diag([1, -1, -1])),
            fovy=np.degrees(2 * np.arctan(240 / intrinsics[1, 1])),
        )
    sp.visual.quality.shadowsize = 512
    sp.visual.quality.offsamples = 4
    sp.visual.headlight.diffuse = [0.32, 0.32, 0.32]
    sp.visual.headlight.ambient = [0.32, 0.32, 0.32]
    sp.visual.map.znear = 0.012
    decor(sp.worldbody, "right", [-0.48, -0.36, 0.5], [0.7, 0.01, 0.5], [0.018, 0.018, 0.02])
    m = sp.compile()
    for i in range(m.nbody):
        if m.body(i).name.startswith(("rf85", "field_left", "field_right")):
            m.body_gravcomp[i] = 1
    m.opt.iterations = 30
    return m


def pose(d):
    b = d.site("attachment_site")
    return b.xpos.copy(), b.xmat.reshape(3, 3) @ off


def ik(m, s, q, pos, orientation):
    s.qpos[:6] = q
    jacobian = np.zeros((6, m.nv))
    for _ in range(8):
        mujoco.mj_kinematics(m, s)
        mujoco.mj_comPos(m, s)
        mujoco.mj_camlight(m, s)
        mujoco.mj_fwdPosition(m, s)
        p, start_rotation = pose(s)
        err = np.r_[pos - p, Rotation.from_matrix(orientation @ start_rotation.T).as_rotvec()]
        if np.linalg.norm(err) < 2e-6:
            return s.qpos[:6].copy()
        mujoco.mj_jacSite(m, s, jacobian[:3], jacobian[3:], m.site("attachment_site").id)
        s.qpos[:6] += np.linalg.solve(jacobian[:, :6], err)
    raise ValueError("ik")


def sample(m, seed, mode, *, debug=False, translation=TRAY_MAX, yaw_deg=10, shared=None, pair_id=-1):
    rng = np.random.default_rng(seed)
    uniform = rng.uniform
    tr = cfg["tray"]
    tray = m.body("field_tray")
    if shared is None:
        delta = uniform(-translation, translation)
        yaw = tr[2] + np.deg2rad(uniform(-yaw_deg, yaw_deg))
    else:
        delta = shared["delta"]
        yaw = shared["yaw"]
    tray.pos[:2] = tr[:2] + rot(tr[2])[:2, :2] @ delta
    tray.quat[:] = quat(rot(yaw))
    d = mujoco.MjData(m)
    s = mujoco.MjData(m)
    q = np.array(cfg["home"])
    d.qpos[:6] = q
    d.ctrl[:6] = q
    if shared is None:
        pos, angle = block_pose(rng, tray.pos, yaw)
        at, grasp_rotation, err, axial, tilt = sample_grasp(rng, pos, rot(angle) @ HOME_ROTATION)
        frictions = [uniform(0.75, 1.05), uniform(0.75, 1.05)]
    else:
        pos, angle = shared["pos"].copy(), float(shared["angle"])
        at, grasp_rotation = shared["at"].copy(), shared["grasp_rotation"].copy()
        err, axial, tilt = float(shared["err"]), float(shared["axial"]), float(shared["tilt"])
        frictions = list(shared["frictions"])
    d.qpos[12:15] = pos
    d.qpos[15:19] = quat(rot(angle + np.pi / 2))

    for side, mu in zip(["left", "right"], frictions, strict=True):
        g = m.geom("field_" + side + "_tip_grip")
        g.solref[0] = 0.004
        g.solimp[:2] = [0.99, 0.995]
        g.friction[0] = mu
    mujoco.mj_forward(m, d)
    bbox = visible_pixels(m, d, cfg)
    checks = ContactChecks(m, d, half_size=BLOCK_HALF)
    goal = checks.goal.xpos.copy()
    b = checks.block
    states = []
    acts = []
    qs = []
    phases = []
    truth = []
    last = 0
    gr = 3.0

    def move(phase, end, orientation, seconds, pre=3.0):
        nonlocal gr, last, q
        start, start_rotation = pose(d)
        w = Rotation.from_matrix(orientation @ start_rotation.T).as_rotvec()
        count = max(1, round(seconds * 30))
        for j in range(1, count + 1):
            p, current_rotation = pose(d)
            u = j / count
            u = u * u * (3 - 2 * u)
            xyz = start + (end - start) * u
            rotation = Rotation.from_rotvec(w * u).as_matrix() @ start_rotation
            if phase == "close":
                g = gr + (pre - gr) * np.clip((j - 3) / 21, 0.0, 1.0)
            else:
                g = gr + (pre - gr) * min(j / 9, 1.0)
            states.append(
                [
                    *p,
                    *Rotation.from_matrix(current_rotation).as_rotvec(),
                    np.interp(
                        d.qpos[6],
                        [0, 0.012, 0.533, 0.548, 0.8],
                        [1, 0.97647, cfg["hold"] + 0.01, cfg["hold"] - 0.01, -1],
                    ),
                ]
            )
            acts.append([*xyz, *Rotation.from_matrix(rotation).as_rotvec(), 1 - 2 * g / 255])
            qs.append(d.qpos.copy())
            phases.append(phase)
            truth.append([*b.xpos, *b.xquat, checks.wall_contact_s, checks.jaw_wall_contact_s])
            qt = ik(m, s, q, xyz, rotation)
            steps = round(len(qs) * 1000 / 30) - last
            d.ctrl[6] = g
            for k in range(5):
                n = round(steps * (k + 1) / 5) - round(steps * k / 5)
                d.ctrl[:6] = q + (qt - q) * ((k + 0.5) / 5 + 100 / steps)
                mujoco.mj_step(m, d, nstep=n)
                last += n
                stat = checks.update(d, d.time, n * 0.001)
            q = qt
        gr = pre
        if debug:
            print(
                phase,
                len(qs),
                np.round(pose(d)[0], 4),
                d.qpos[6:12].round(3),
                np.round(b.xpos, 4),
                np.round(b.xquat, 3),
                stat["both_pads_touching"],
                round(checks.wall_contact_s, 3),
                round(checks.jaw_wall_contact_s, 3),
                round(checks.stable_s, 3),
            )
        return stat

    grip = float(shared["grip"]) if shared is not None else uniform(236, 249)
    above = at + np.array([0, 0, 0.09])
    move("reach", above, grasp_rotation, max(1.25, np.linalg.norm(above - pose(d)[0]) * 1.5 / 0.19, abs(angle) * 2.1))
    move("descend", at, grasp_rotation, 0.90)
    move("close", at, grasp_rotation, 1.15, grip)
    lift_dz = float(shared["lift_dz"]) if shared is not None else uniform(0.103, 0.139)
    up = at + np.array([0, 0, lift_dz])
    move("lift", up, grasp_rotation, 1.05, grip)
    if checks.first_lift_s is None and not debug:
        raise ValueError("lift")

    def align(height, lean=0.0):
        # Apply the observed block-to-TCP transform to the desired block pose.
        # Recompute after lifting and after contact, including roll and pitch slip.
        p, orientation = pose(d)
        target = rot(yaw) @ Rotation.from_rotvec([0, lean, 0]).as_matrix() @ rot(np.pi / 2)
        correction = target @ b.xmat.reshape(3, 3).T
        center = goal + np.array([0, 0, height + BLOCK_HALF[2] - 0.003])
        return center + correction @ (p - b.xpos), correction @ orientation

    p, orientation = align(0.105)
    offset = np.zeros(3)
    if mode == "offset":
        offset = rot(uniform(0, 2 * np.pi))[:, 0] * uniform(0.006, 0.015)
    move(
        "transport",
        p + offset,
        orientation,
        max(1.20, np.linalg.norm(up - p - offset) * 1.5 / 0.19, abs(angle - yaw) * 2.1),
        grip,
    )
    if mode == "recover":
        side = rng.choice([-1, 1])
        lean = side * np.deg2rad(uniform(2, 6))
        p, orientation = align(tr[5] - 0.0006, lean)
        move("rim", p + rot(yaw)[:, 0] * side * 0.009, orientation, 0.77, grip)
        p, orientation = pose(d)
        move("retreat", p + np.array([0, 0, 0.027]), orientation, 0.44, grip)
    if mode != "direct":
        p, orientation = align(0.075)
        move("align", p, orientation, 0.50, grip)
    # One continuous descent on a clean approach, with no intermediate stop.
    p, orientation = align(0.041)
    move("insert", p, orientation, 0.90 if mode == "direct" else 0.58, grip)
    p, orientation = pose(d)
    move("release", p, orientation, 0.47)
    move("withdraw", p + np.array([0, 0, 0.1]), orientation, 1.03)
    if not (checks.first_lift_s is not None and checks.stable_s > 0.25):
        raise ValueError("seating")
    if checks.jaw_wall_contact_s > 0 or (mode != "recover" and checks.wall_contact_s > 0.001):
        raise ValueError("wall")
    if mode == "recover" and checks.wall_contact_s <= 0:
        raise ValueError("no correction")
    return {
        "q": np.array(qs),
        "state": pose_on_home_branch(states),
        "actions": pose_on_home_branch(acts),
        "tray": np.r_[tray.pos, tray.quat],
        "phase": phases,
        "truth": truth,
        "profile": "v4",
        "pair_id": int(pair_id),
        "translation_mm": np.array(translation) * 1000,
        "local_shift_mm": delta * 1000,
        "overview_bbox": bbox,
        "block_yaw_deg": np.rad2deg(angle + np.pi / 2),
        "grasp_axial_mm": axial * 1000,
        "grasp_tilt_deg": np.rad2deg(tilt),
        "yaw_deg": yaw_deg,
        "seed": seed,
        "mode": mode,
        "stable": checks.stable_s,
        "wall": checks.wall_contact_s,
        "grasp_offset": err,
    }


if __name__ == "__main__":
    m = build()
    for mode in ("direct", "offset", "recover"):
        try:
            sample(m, 42, mode, debug=True)
        except ValueError as e:
            print(e)
