"""UR10e four-pocket simulation. All commands target simulated actuators."""

import argparse
from pathlib import Path
import time

# Prefer the scene environment when launched with the shared openpi interpreter.
if __name__ == "__main__":
    import os
    import sys

    scene_env = Path(__file__).resolve().parent / ".venv"
    python = scene_env / "bin" / "python"
    if python.is_file() and Path(sys.prefix).resolve() != scene_env:
        os.execv(str(python), [str(python), __file__, *sys.argv[1:]])

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().with_name("scene.xml")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def ik_target(model, scratch, seed, bottom, rotation):
    """Solve fixed-orientation IK for the nominal bottom of the grasped peg."""
    site = model.site("peg_bottom_target").id
    dofs = [model.joint(name + "_joint").dofadr[0] for name in ARM_JOINTS]
    positions = [model.joint(name + "_joint").qposadr[0] for name in ARM_JOINTS]
    scratch.qpos[positions] = seed
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros_like(jac_pos)
    for _ in range(80):
        mujoco.mj_forward(model, scratch)
        current = scratch.site_xmat[site].reshape(3, 3)
        orient_error = 0.5 * np.cross(current.T, rotation.T).sum(axis=0)
        error = np.r_[bottom - scratch.site_xpos[site], orient_error]
        if np.linalg.norm(error) < 1e-7:
            return scratch.qpos[positions].copy()
        mujoco.mj_jacSite(model, scratch, jac_pos, jac_rot, site)
        jac = np.vstack((jac_pos[:, dofs], jac_rot[:, dofs]))
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(6), error)
        scratch.qpos[positions] += np.clip(delta, -0.10, 0.10)
    raise RuntimeError("IK did not reach the requested slot pose")


# (body name, ready keyframe, printed footprint in metres)
PEGS = {
    "22": ("peg22", "ready22", 0.022, 0.018),
    "29.7": ("peg29_7", "ready29_7", 0.0297, 0.0243),
    "33": ("peg", "ready", 0.033, 0.027),
}


def simulate(pocket, hold, show, recover, peg="33"):
    body, key, length, width = PEGS[peg]
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
    mujoco.mj_forward(model, data)
    arm = [model.actuator(name).id for name in ARM_JOINTS]
    ready = data.ctrl[arm].copy()
    goal = data.site("goal_" + pocket).xpos.copy()
    rotation = data.site("peg_bottom_target").xmat.reshape(3, 3).copy()
    scratch = mujoco.MjData(model)
    above = ik_target(model, scratch, ready, goal + [0, 0, 0.069666667], rotation)
    seated = ik_target(model, scratch, above, goal, rotation)
    viewer = None
    if show:
        import mujoco.viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = [0.25, 0, 0.015]
        viewer.cam.distance = 3.55
        viewer.cam.azimuth = 58
        viewer.cam.elevation = -22
    phases = [(ready, 0.4), (above, 1.2), (seated, 2.4), (seated, 0.7)]
    if recover:
        yaw = np.deg2rad(5)
        turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        # Reproduce a grazing contact for each size, with the same nominal overlap.
        projected_width = width * np.cos(yaw) + length * np.sin(yaw)
        offset = (0.032 - projected_width) / 2 + 0.00139
        approach = goal + [0, offset, 0.069666667]
        rim = goal + [0, offset, 0.0388]
        offset_above = ik_target(model, scratch, above, approach, turn @ rotation)
        offset_rim = ik_target(model, scratch, offset_above, rim, turn @ rotation)
        phases = [
            (ready, 0.4),
            (offset_above, 1.2),
            (offset_rim, 1.5),
            (offset_above, 1.0),
            (above, 0.8),
            (seated, 2.4),
            (seated, 0.7),
        ]
    if hold:
        phases = [(ready, 1.0)]
    frame = 0
    start = time.monotonic()
    previous = ready
    rim_contacts = 0
    last_floor_time = -np.inf
    floor_id = model.geom("tray_floor").id
    wall_ids = {
        i for i in range(model.ngeom) if model.geom(i).name.startswith("tray_") and model.geom(i).name != "tray_floor"
    }
    peg_id = model.geom(body + "_geom").id
    try:
        for phase_index, (target, duration) in enumerate(phases):
            if not hold and phase_index == len(phases) - 2:
                # Re-center using the measured peg offset in the settled grip.
                mujoco.mj_forward(model, data)
                grip_offset = data.site(body + "_bottom").xpos - data.site("peg_bottom_target").xpos
                seated = ik_target(model, scratch, above, goal - grip_offset - [0, 0, 0.00065], rotation)
                target = seated
            elif not hold and phase_index == len(phases) - 1:
                target = seated
            count = round(duration / model.opt.timestep)
            for step in range(1, count + 1):
                u = step / count
                data.ctrl[arm] = previous + (target - previous) * u * u * (3 - 2 * u)
                mujoco.mj_step(model, data)
                if recover and phase_index == 2:
                    for contact in data.contact:
                        a, b = contact.geom
                        if (a == peg_id and b in wall_ids) or (b == peg_id and a in wall_ids):
                            rim_contacts += 1
                            break
                if not hold and phase_index == len(phases) - 1:
                    if any({a, b} == {peg_id, floor_id} for a, b in data.contact.geom):
                        last_floor_time = data.time
                if viewer and frame % 16 == 0:
                    if not viewer.is_running():
                        return
                    viewer.sync()
                    time.sleep(max(0, start + data.time - time.monotonic()))
                frame += 1
            previous = target
        mujoco.mj_forward(model, data)
        delta = (data.site(body + "_bottom").xpos - goal) * 1000
        pairs = [{model.geom(c.geom1).name, model.geom(c.geom2).name} for c in data.contact]
        floor_touch = data.time - last_floor_time <= 0.05 and abs(delta[2]) < 0.15
        pinch = all({side + "_pad", body + "_grip"} in pairs for side in ("left", "right"))
        print(
            f"{peg} mm, {pocket}: peg bottom minus pocket floor [mm] = {delta.round(3)}; "
            f"floor contact in final 50 ms={floor_touch}; both pads in contact={pinch}"
        )
        if recover:
            print(f"Perturbed descent had peg-to-wall contact during {rim_contacts} simulation steps.")
            if not rim_contacts:
                raise RuntimeError("Expected contact with the rim during the first descent")
        if not hold and not (floor_touch and pinch and np.linalg.norm(delta) < 1.0):
            raise RuntimeError("Insertion check failed")
        if viewer:
            while viewer.is_running():
                viewer.sync()
                time.sleep(1 / 30)
    finally:
        if viewer:
            viewer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peg", choices=PEGS, default="33", help="long side of active peg (mm)")
    parser.add_argument("--pocket", choices=["sw", "se", "nw", "ne"], default="sw")
    parser.add_argument("--viewer", action="store_true", help="show real-time motion")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--recover", action="store_true", help="script a rim contact, retreat, align, and insert")
    modes.add_argument("--hold", action="store_true", help="hold the initial pregrasped pose")
    args = parser.parse_args()
    simulate(args.pocket, args.hold, args.viewer, args.recover, args.peg)
