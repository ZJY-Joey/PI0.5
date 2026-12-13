"""Replay an RTDE episode against the reconstructed workcell's contact geometry."""

import argparse
from contextlib import ExitStack
from contextlib import contextmanager
from fractions import Fraction
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import av
import cv2
import mujoco
import numpy as np

SCENE = Path(__file__).with_name("gello_workcell.xml")
GRIPPER_MODEL = SCENE.parent / "robotiq_2f85" / "2f85.xml"
GRIPPER_ACTUATOR = "rf85_fingers_actuator"
GRIPPER_MOUNT_OFFSET_M = 0.030
TIP_ADAPTOR_STL = "adaptor-7.15.stl"
TIP_INSERT_STL = "adaptor-7.15-lower-insert-flush-M2.stl"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
TARGET_HALF_SIZE_M = np.array([0.0165, 0.0135, 0.032])
FPS = 30
PANE_WIDTH = 480
PANE_HEIGHT = 360


def load_reference(episode, dt):
    with (episode / "records.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    capture_ns = np.asarray([row["opst_cam"]["capture_monotonic_ns"] for row in rows], dtype=np.int64)
    if capture_ns.size < 2:
        raise ValueError("an episode needs at least two frames")
    telemetry = [row["telemetry"] for row in rows]
    start_ns = capture_ns[0]
    actual_ns = np.asarray([sample["actual_state_read_monotonic_ns"] for sample in telemetry], dtype=np.int64)
    actual_q = np.asarray([sample["extended_state"]["actual_q"] for sample in telemetry], dtype=float)
    if np.any(np.diff(capture_ns) <= 0) or np.any(np.diff(actual_ns) < 0):
        raise ValueError("camera/RTDE timestamps must be ordered")
    if actual_q.shape != (len(rows), 6) or not np.isfinite(actual_q).all():
        raise ValueError("an episode must contain six finite measured UR angles per frame")

    frame_steps = np.round((capture_ns - start_ns) / 1e9 / dt).astype(int)
    if np.any(np.diff(frame_steps) <= 0):
        raise ValueError("capture frames must fall on distinct physics steps")
    sim_time = np.arange(frame_steps[-1] + 1) * dt
    q_time, unique_rows = np.unique((actual_ns - start_ns) / 1e9, return_index=True)
    q = np.column_stack([np.interp(sim_time, q_time, axis[unique_rows]) for axis in actual_q.T])

    jaw_ns = np.asarray(
        [sample["control.observed_action"]["observed_monotonic_ns"] for sample in telemetry], dtype=np.int64
    )
    pre = np.asarray([sample["gripper_status"]["PRE"] for sample in telemetry], dtype=float)
    if np.any(np.diff(jaw_ns) < 0) or not np.isfinite(pre).all() or np.any((pre < 0) | (pre > 255)):
        raise ValueError("gripper feedback must be ordered and PRE must be in [0, 255]")
    # The Menagerie actuator consumes the same 0 to 255 closure range. Its tendon
    # and linkages determine the simulated opening, including contact stalls.
    jaw_row = np.searchsorted((jaw_ns - start_ns) / 1e9, sim_time, side="right") - 1
    jaw_target = pre[np.maximum(0, jaw_row)]
    return rows, frame_steps, q, np.gradient(q, dt, axis=0), jaw_target


def workcell_spec():
    spec = mujoco.MjSpec.from_file(str(SCENE))
    spec.delete(spec.body("tool"))
    flange = spec.site("attachment_site")
    adapter = spec.body("wrist_3_link").add_body(
        name="field_robotiq_adapter", pos=flange.pos, quat=flange.quat, gravcomp=1
    )
    # Account for the printed tip extension while keeping the contact height
    # estimated from the recorded approach.
    adapter.add_geom(
        name="field_robotiq_spacer",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, GRIPPER_MOUNT_OFFSET_M / 2],
        size=[0.036, GRIPPER_MOUNT_OFFSET_M / 2, 0],
        rgba=[0.29, 0.31, 0.34, 1],
        contype=0,
        conaffinity=0,
        mass=0,
    )
    mount = adapter.add_site(
        name="field_robotiq_mount", pos=[0, 0, GRIPPER_MOUNT_OFFSET_M], size=[0.001, 0, 0], rgba=[0, 0, 0, 0]
    )
    gripper = mujoco.MjSpec.from_file(str(GRIPPER_MODEL))
    spec.attach(gripper, prefix="rf85_", site=mount)
    spec.option.cone = gripper.option.cone
    spec.option.impratio = gripper.option.impratio
    add_printed_tips(spec)
    return spec


def add_printed_tips(spec):
    spec.add_mesh(name="field_tip_adaptor", file=f"../gripper_tips/{TIP_ADAPTOR_STL}", scale=[0.001] * 3)
    spec.add_mesh(name="field_tip_insert", file=f"../gripper_tips/{TIP_INSERT_STL}", scale=[0.001] * 3)
    sqrt_half = np.sqrt(0.5)
    for side in ("left", "right"):
        # The Robotiq model mirrors the two finger frames. The adaptor's CAD
        # y=4 mm mounting face meets the 45.24 mm inner face of the tongue.
        pad = spec.body(f"rf85_{side}_pad")
        for pad_number in (1, 2):
            spec.delete(spec.geom(f"rf85_{side}_pad{pad_number}"))
        adaptor = pad.add_body(
            name=f"field_{side}_tip_adaptor",
            pos=[0.04924, 0.0155, 0.178375],
            quat=[0, sqrt_half, -sqrt_half, 0],
        )
        adaptor.add_geom(
            name=f"field_{side}_tip_shell",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="field_tip_adaptor",
            mass=0.014,
            rgba=[0.16, 0.18, 0.20, 1],
        )
        # The M2 holes are 18 mm apart in both STLs. This rotation aligns
        # the insert hole centers with the adaptor's z=9.75 and 27.75 mm.
        insert = adaptor.add_body(
            name=f"field_{side}_tip_insert",
            pos=[0, 0.002, 0.0354692],
            quat=[sqrt_half, -sqrt_half, 0, 0],
        )
        insert.add_geom(
            name=f"field_{side}_tip_grip",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="field_tip_insert",
            mass=0.021,
            contype=2,
            conaffinity=5,
            priority=1,
            condim=4,
            friction=[0.7, 0.004, 0.0001],
            rgba=[0.29, 0.31, 0.32, 1],
        )


class ContactChecks:
    def __init__(self, model, data, *, half_size=TARGET_HALF_SIZE_M):
        self.half_size = np.asarray(half_size)
        self.block = data.body("field_target_block")
        self.tray = data.body("field_tray")
        self.goal = data.site("field_goal")
        self.targets = {model.geom(name).id for name in ("field_target_geom", "field_target_grip")}
        self.pads = {model.geom(f"field_{side}_tip_grip").id for side in ("left", "right")}
        self.tips = self.pads | {model.geom(f"field_{side}_tip_shell").id for side in ("left", "right")}
        self.floor = model.geom("field_tray_floor").id
        self.walls = {i for i in range(model.ngeom) if model.geom(i).name.startswith(("field_tray_x", "field_tray_y"))}
        x0, x1, y3, y4 = [model.geom(f"field_tray_{name}") for name in ("x0", "x1", "y3", "y4")]
        self.cell_low = np.array([x0.pos[0] + x0.size[0], y3.pos[1] + y3.size[1]])
        self.cell_high = np.array([x1.pos[0] - x1.size[0], y4.pos[1] - y4.size[1]])
        self.first_grasp_s = None
        self.first_lift_s = None
        self.wall_contact_s = 0.0
        self.jaw_wall_contact_s = 0.0
        self.grasp_contact_s = 0.0
        self.max_bottom_m = 0.0
        self.stable_s = 0.0

    def update(self, data, time_s, dt):
        target_contacts = set()
        jaw_hits_wall = False
        for contact in data.contact:
            a, b = contact.geom
            if a in self.targets:
                target_contacts.add(b)
            elif b in self.targets:
                target_contacts.add(a)
            if (a in self.tips and b in self.walls) or (b in self.tips and a in self.walls):
                jaw_hits_wall = True

        grasped = self.pads.issubset(target_contacts)
        if grasped and self.first_grasp_s is None:
            self.first_grasp_s = time_s
        self.grasp_contact_s += dt * grasped
        self.wall_contact_s += dt * bool(target_contacts & self.walls)
        self.jaw_wall_contact_s += dt * jaw_hits_wall

        block_rotation = self.block.xmat.reshape(3, 3)
        tray_rotation = self.tray.xmat.reshape(3, 3)
        bottom = float(self.block.xpos[2] - np.abs(block_rotation[2]) @ self.half_size)
        self.max_bottom_m = max(self.max_bottom_m, bottom)
        if grasped and bottom > 0.030 and self.first_lift_s is None:
            self.first_lift_s = time_s

        xy = (tray_rotation.T @ (self.block.xpos - self.tray.xpos))[:2]
        extents = (np.abs(tray_rotation.T @ block_rotation) @ self.half_size)[:2]
        inside = bool(np.all(xy - extents >= self.cell_low) and np.all(xy + extents <= self.cell_high))
        upright = bool(block_rotation[2, 2] >= np.cos(np.deg2rad(8.0)))
        released = not bool(target_contacts & self.tips)
        on_floor = self.floor in target_contacts
        stationary = bool(np.linalg.norm(self.block.cvel[3:]) < 0.01)
        seated = inside and upright and released and on_floor and stationary
        self.stable_s = self.stable_s + dt if seated else 0.0
        alignment = tray_rotation.T @ (self.block.xpos - self.goal.xpos)
        return {
            "both_pads_touching": grasped,
            "bottom_mm": bottom * 1000.0,
            "inside_target_cell": inside,
            "target_floor_contact": on_floor,
            "released": released,
            "upright": upright,
            "seated_now": seated,
            "offset_from_cell_center_mm": (alignment[:2] * 1000.0).tolist(),
        }


def replay(model, episode, record_frame=None):
    dt = model.opt.timestep
    rows, frame_steps, q, qd, jaw_targets = load_reference(episode, dt)
    data = mujoco.MjData(model)
    qpos_ids = [model.joint(f"{name}_joint").qposadr[0] for name in ARM_JOINTS]
    dof_ids = [model.joint(f"{name}_joint").dofadr[0] for name in ARM_JOINTS]
    arm_controls = [model.actuator(name).id for name in ARM_JOINTS]
    jaw_control = model.actuator(GRIPPER_ACTUATOR).id
    data.qpos[qpos_ids] = q[0]
    mujoco.mj_forward(model, data)
    checks = ContactChecks(model, data)
    frame_index = 0
    final = {}
    for step, target in enumerate(q):
        # Prescribe the observed arm path at each physics tick. The gripper,
        # blocks and fixture contacts still evolve under MuJoCo dynamics.
        data.qpos[qpos_ids] = target
        data.qvel[dof_ids] = qd[step]
        data.ctrl[arm_controls] = target
        data.ctrl[jaw_control] = jaw_targets[step]
        mujoco.mj_step1(model, data)
        final = checks.update(data, step * dt, dt)
        if step == frame_steps[frame_index]:
            if record_frame is not None:
                record_frame(frame_index, rows[frame_index], data, checks, final)
            frame_index += 1
        mujoco.mj_step2(model, data)
    if not np.isclose(data.time, len(q) * dt):
        raise RuntimeError("MuJoCo reset its physics clock during the replay")

    return {
        "episode": episode.name,
        "source_frames": len(rows),
        "physics_timestep_s": dt,
        "grasp_and_lift": checks.first_lift_s is not None,
        "first_two_pad_grasp_s": checks.first_grasp_s,
        "two_pad_contact_duration_s": checks.grasp_contact_s,
        "first_lift_above_30_mm_s": checks.first_lift_s,
        "peak_block_bottom_above_table_mm": checks.max_bottom_m * 1000.0,
        "block_tray_wall_contact_s": checks.wall_contact_s,
        "jaw_tray_wall_contact_s": checks.jaw_wall_contact_s,
        "seated_and_released_for_last_0_5_s": checks.stable_s >= 0.5,
        "stable_in_cell_at_end_s": checks.stable_s,
        "final": final,
        "geometry": "Photo/trajectory estimate, 4x4 tray, 33 x 27 x 64 mm target, near-left pocket.",
        "drive": "Measured arm angles and Robotiq PRE applied to the 2F-85 v4 tendon with CAD tip assemblies.",
        "gripper_mount_offset_mm": 1000 * GRIPPER_MOUNT_OFFSET_M,
        "gripper_tip_assets": [TIP_ADAPTOR_STL, TIP_INSERT_STL],
    }


def paint_label(panel, label):
    cv2.rectangle(panel, (0, 0), (450, 24), (24, 22, 20), -1)
    cv2.putText(panel, label, (9, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (241, 240, 236), 1, cv2.LINE_AA)


@contextmanager
def open_video(model, episode, output):
    with ExitStack() as stack:
        renderer = stack.enter_context(mujoco.Renderer(model, height=PANE_HEIGHT, width=PANE_WIDTH))
        video = stack.enter_context(av.open(str(output), mode="w", options={"movflags": "+faststart"}))
        stream = video.add_stream("libx264", rate=FPS, options={"preset": "fast", "crf": "20"})
        stream.width = PANE_WIDTH * 2
        stream.height = PANE_HEIGHT * 2 + 44
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, FPS)

        def encode(index, row, data, checks, state):
            canvas = np.full((stream.height, stream.width, 3), (22, 20, 18), dtype=np.uint8)
            paint = (
                ["SIM  /  OVERVIEW", "SIM  /  4 x 4 TRAY"],
                ["REAL  /  FIXED CAMERA", "REAL  /  WRIST CAMERA"],
            )
            for view, camera in enumerate(("field_overview", "field_detail")):
                renderer.update_scene(data, camera=camera)
                y = 44 + view * PANE_HEIGHT
                left = canvas[y : y + PANE_HEIGHT, :PANE_WIDTH]
                left[:] = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                paint_label(left, paint[0][view])
                feed = ("opst_cam", "wrist_cam")[view]
                image = cv2.imread(str(episode / row[feed]["path"]))
                if image is None:
                    raise RuntimeError(f"cannot read image for {feed}, frame {index}")
                right = canvas[y : y + PANE_HEIGHT, PANE_WIDTH:]
                right[:] = cv2.resize(image, (PANE_WIDTH, PANE_HEIGHT), interpolation=cv2.INTER_AREA)
                paint_label(right, paint[1][view])
            phase = "no sustained grasp"
            if state["seated_now"]:
                phase = "released and seated"
            elif checks.first_lift_s is not None:
                phase = "lift observed"
            elif state["both_pads_touching"]:
                phase = "two-pad contact"
            cv2.putText(
                canvas,
                f"GELLO  /  2F-85 + CAD tips       {index / FPS:05.2f} s  |  {phase}",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.64,
                (239, 240, 245),
                1,
                cv2.LINE_AA,
            )
            frame = av.VideoFrame.from_ndarray(canvas, format="bgr24")
            frame.pts = index
            frame.time_base = Fraction(1, FPS)
            for packet in stream.encode(frame):
                video.mux(packet)

        yield encode
        for packet in stream.encode():
            video.mux(packet)


def write_scene(spec, model, episode, output):
    _, _, q, _, jaw_targets = load_reference(episode, model.opt.timestep)
    qpos = model.qpos0.copy()
    control = np.zeros(model.nu)
    for joint, value in zip(ARM_JOINTS, q[0], strict=True):
        qpos[model.joint(f"{joint}_joint").qposadr[0]] = value
        control[model.actuator(joint).id] = value
    control[model.actuator(GRIPPER_ACTUATOR).id] = jaw_targets[0]
    spec.add_key(name="capture_start", qpos=qpos, ctrl=control)
    xml = ET.fromstring(spec.to_xml())
    arm_assets = SCENE.parent / "assets"
    gripper_assets = GRIPPER_MODEL.parent / "assets"
    xml.find("compiler").set("meshdir", os.path.relpath(arm_assets, output.parent))
    for mesh in xml.findall("asset/mesh"):
        if mesh.get("name", "").startswith("rf85_"):
            mesh.set("file", os.path.relpath(gripper_assets / Path(mesh.attrib["file"]).name, arm_assets))
    ET.indent(xml, space="  ")
    ET.ElementTree(xml).write(output, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    spec = workcell_spec()
    model = spec.compile()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_scene(spec, model, args.episode, args.output_dir / "workcell_scene.xml")
    if args.metrics_only:
        report = replay(model, args.episode)
    else:
        partial = args.output_dir / "replay.partial.mp4"
        with open_video(model, args.episode, partial) as encode:
            report = replay(model, args.episode, encode)
        partial.rename(args.output_dir / "gello_contact_replay.mp4")
    result = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    (args.output_dir / "contact_report.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
