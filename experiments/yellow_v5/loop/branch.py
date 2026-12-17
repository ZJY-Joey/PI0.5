"""Restore policy states in MuJoCo. Save only replay-verified, contact-clean expert continuations."""

from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile

import cases
from expert import HOME_ROTATION
from expert import pose
from expert import rot
import mujoco
import numpy as np
import rollout
from scipy.spatial.transform import Rotation
from shared import ROOT
from shared import digest
from shared import model_hash
from shared import read
from shared import require
from shared import write

from openpi.shared.ur10e_pose import pose_on_home_branch


def candidates(summary, records):
    if summary["success"] or summary["terminal_reason"] == "control_abort":
        return []
    lift = summary["first_lift_s"]
    if lift is not None:
        # A successful lift followed by a transport/insertion failure. Keep the actual grip.
        held = [
            i
            for i in range(20, min(len(records), 640), 10)
            if records[i]["sim_time_s"] >= lift
            and records[i - 1]["both_pads_touching"]
            and records[i - 1]["bottom_mm"] > 36
            and records[i - 1]["upright"]
        ]
        if not held:
            return []
        # Prefer the last free-space alignment near the opening, then the early lift.
        near = [
            i
            for i in held
            if records[i - 1]["bottom_mm"] > 68 and np.linalg.norm(records[i - 1]["offset_from_cell_center_mm"]) < 75
        ]
        return [("carry", i) for i in dict.fromkeys(([near[-1]] if near else []) + held[:2])]
    ready = []
    for i in range(10, min(len(records), 450), 10):
        r = records[i - 1]
        if r["gripper_pre"] > 30 or not r["released"]:
            break
        state = np.array(records[i]["state"])
        mat = Rotation.from_rotvec(state[3:6]).as_matrix()
        pad = state[:3] + 0.215 * mat[:, 2]
        xy = 1000 * np.linalg.norm(pad[:2] - r["block_xyz"][:2])
        quat = r["block_quat"]
        theta = math.atan2(quat[3], quat[0]) * 2
        yaw = abs((np.degrees(math.atan2(mat[1, 0], mat[0, 0]) - theta) + 90) % 180 - 90)
        if pad[2] < 0.09:
            break  # Stop on the first descent, even if a failed policy later rises again.
        if 0.09 <= pad[2] <= 0.155 and (xy >= 10 or yaw >= 15):
            ready.append(i)
    return [("approach", i) for i in ready[-1:-4:-1]]


def restore(env, snapshot, tick, records):
    j = list(snapshot["ticks"]).index(tick)
    mujoco.mj_setState(env.model, env.data, snapshot["state"][j], mujoco.mjtState.mjSTATE_INTEGRATION)
    env.joint_target = snapshot["joint_target"][j].copy()
    env.substeps = int(snapshot["substeps"][j])
    mujoco.mj_forward(env.model, env.data)
    np.testing.assert_array_equal(env.data.qpos, snapshot["qpos"][j])
    np.testing.assert_allclose(env.joint_target, records[tick - 1]["joint_target"], rtol=0, atol=1e-9)
    require(abs(env.data.time - records[tick]["sim_time_s"]) < 1e-8, "snapshot time")
    delta = float(np.max(np.abs(rollout.state_vec(env.data) - records[tick]["state"])))
    require(delta < 1e-5, "snapshot TCP mismatch")
    return delta


def check_result(env, end):
    c = env.checks
    if c.first_lift_s is None or c.stable_s < 0.25 or end > 900:
        raise ValueError("seating")
    if c.jaw_wall_contact_s > 0 or c.wall_contact_s > 0.001:
        raise ValueError("wall")


def block_angles(mat):
    """Signed ZYX pitch and total tilt from world vertical, both in degrees."""
    mat = mat.reshape(3, 3)
    return (
        float(np.degrees(np.arcsin(np.clip(-mat[2, 0], -1, 1)))),
        float(np.degrees(np.arccos(np.clip(mat[2, 2], -1, 1)))),
    )


def teach(env, tick, stage, *, recovery=None, insert_height=0.041, pickup_offset=0.0):
    c = env.checks
    block = c.block
    grip = float(env.data.ctrl[6])
    observations, actions, phases, joints = [], [], [], []

    def move(phase, target, orient, n, command=3.0):
        nonlocal grip
        start, rm = pose(env.data)
        diff = Rotation.from_matrix(orient @ rm.T).as_rotvec()
        count = max(n, math.ceil(45 * np.linalg.norm(target - start) / 0.19), math.ceil(63 * np.linalg.norm(diff)))
        for j in range(1, count + 1):
            u = j / count
            u = u * u * (3 - 2 * u)
            mix = np.clip((j - 3) / 21, 0, 1) if phase == "close" else min(j / 9, 1.0)
            g = grip + (command - grip) * mix
            desired = pose_on_home_branch(
                np.r_[
                    start + (target - start) * u,
                    Rotation.from_matrix(Rotation.from_rotvec(diff * u).as_matrix() @ rm).as_rotvec(),
                    1 - 2 * g / 255,
                ]
            )
            observations.append(rollout.state_vec(env.data))
            joints.append(env.data.qpos.copy())
            actual, contact = env.step(desired, tick + len(actions))
            if recovery and tick + len(actions) >= 900:
                raise ValueError("budget")
            if recovery and phase in ("open_empty", "clear_open") and not contact["released"]:
                raise ValueError("recontact")
            actions.append(actual)
            phases.append(phase)
        grip = command

    def align(z):
        p, o = pose(env.data)
        target = c.tray.xmat.reshape(3, 3) @ rot(np.pi / 2)
        delta = target @ block.xmat.reshape(3, 3).T
        alt = rot(np.pi) @ delta
        if stage == "carry" and Rotation.from_matrix(alt).magnitude() < Rotation.from_matrix(delta).magnitude():
            delta = alt
        center = c.goal.xpos + np.array([0, 0, z + 0.032 - 0.003])
        return center + delta @ (p - block.xpos), delta @ o

    start, rm = pose(env.data)

    def pad():
        return np.mean([env.data.geom(f"field_{side}_tip_grip").xpos for side in ("left", "right")], 0)

    before = float(1000 * np.linalg.norm(pad()[:2] - block.xpos[:2]))
    after = None
    pitch, tilt = block_angles(block.xmat)
    entry_z = float(pad()[2] * 1000)
    if stage == "approach" or recovery == "drop":
        if recovery in ("low", "empty", "drop"):
            if grip > 30:
                move("open_empty", start, rm, 14)
            start, rm = pose(env.data)
            dz = max(0.0, 0.344 - start[2], 0.125 - pad()[2])
            if dz > 0.001:
                move("clear_open", start + np.array([0, 0, dz]), rm, 10)
            start, rm = pose(env.data)
            if block_angles(block.xmat)[1] > 8 or abs(block.xpos[2] - 0.032) > 0.007:
                raise ValueError("unstable_block")
        if grip > 30 or pad()[2] <= 0.085:
            raise ValueError("entry")
        theta = math.atan2(block.xmat[3], block.xmat[0]) % np.pi
        target = rot(theta - np.pi / 2) @ HOME_ROTATION
        aim = np.r_[block.xpos[:2], 0.254]
        if recovery == "drop":
            aim[2] += block.xpos[2] - 0.032 + pickup_offset
        if start[2] < 0.337:
            move("raise_open", start + np.array([0, 0, 0.344 - start[2]]), rm, 10)
        move("correct_xy_yaw", aim + np.array([0, 0, 0.09]), target, 18)
        move("descend", aim, target, 27)
        after = float(1000 * np.linalg.norm(pad()[:2] - block.xpos[:2]))
        move("close", aim, target, 34, 242.0)
        move("lift", aim + np.array([0, 0, 0.123]), target, 32, 242.0)
    else:
        move("lift_carry", start + np.array([0, 0, max(0.0, 0.15 - block.xpos[2])]), rm, 18, grip)
    if c.first_lift_s is None:
        raise ValueError("lift")
    move("transport", *align(0.105), 36, grip)
    if recovery in ("tilt", "insert"):
        move("realign", *align(0.085), 14, grip)
        if block_angles(block.xmat)[1] > 5 or np.linalg.norm((block.xpos - c.goal.xpos)[:2]) > 0.005:
            raise ValueError("alignment")
    aligned_pitch, aligned_tilt = block_angles(block.xmat)
    move("insert", *align(insert_height), 27, grip)
    p, o = pose(env.data)
    move("release", p, o, 14)
    move("withdraw", p + np.array([0, 0, 0.10]), o, 31)
    check_result(env, tick + len(actions))
    stats = {
        "initial_pad_xy_mm": before,
        "preclose_pad_xy_mm": after,
        "stable_s": c.stable_s,
        "jaw_wall_s": c.jaw_wall_contact_s,
        "block_wall_s": c.wall_contact_s,
        "first_lift_s": c.first_lift_s,
    }
    if recovery:
        stats.update(
            recovery=recovery,
            pitch_deg=pitch,
            tilt_deg=tilt,
            entry_pad_z_mm=entry_z,
            aligned_pitch_deg=aligned_pitch,
            aligned_tilt_deg=aligned_tilt,
            insert_height_m=insert_height,
            pickup_offset_m=pickup_offset,
        )
    return np.array(observations), np.array(actions), np.array(phases), np.array(joints), stats


def replay_and_save(path, source, sample, snapshot, rows, tick, stage, name, meta, proposal):
    state, actions, phases, q, stats = proposal
    n = len(actions)
    require(state.shape == (n, 7) == actions.shape and n >= 50, "shape")
    require(np.isfinite(actions).all() and np.isfinite(state).all(), "non-finite expert data")
    # Focus supervised starting positions on the intervention. Targets may extend into later expert actions.
    eligible = (
        {"raise_open", "correct_xy_yaw", "descend"} if stage == "approach" else {"lift_carry", "transport", "insert"}
    )
    if stats.get("recovery") in ("low", "empty", "drop"):
        eligible = {"open_empty", "clear_open", "raise_open", "correct_xy_yaw", "descend"}
    elif stats.get("recovery") in ("tilt", "insert"):
        eligible.add("realign")
    starts = [j for j in range(n - 49) if phases[j] in eligible]
    require(len(starts) > 0, "no complete windows")
    with ExitStack() as stack:
        env = rollout.Workcell(sample, 0, stack)
        error = restore(env, snapshot, tick, rows)
        images = np.lib.format.open_memmap(path / "images.npy", "w+", dtype=np.uint8, shape=(n, 2, 168, 224, 3))
        for j, action in enumerate(actions):
            np.testing.assert_allclose(q[j], env.data.qpos, atol=1e-6, rtol=0)
            a, b, s = env.observe()
            images[j, 0], images[j, 1] = a, b
            np.testing.assert_allclose(s, state[j], atol=1e-5, rtol=0)
            env.step(action, tick + j)
        check_result(env, tick + n)
        images.flush()
        with np.load(source / "trajectory.npz") as z:
            pixel_delta = max(
                float(np.mean(np.abs(images[0, i].astype(float) - z[key][tick])))
                for i, key in enumerate(("image", "wrist_image"))
            )
        require(pixel_delta <= 0.5, "camera at fork disagrees")
        del images
        stats.update(replay_stable_s=env.checks.stable_s, entry_error=error, entry_pixel_mae=pixel_delta)
    np.savez(
        path / "data.npz",
        state=state,
        actions=actions,
        phase=phases,
        q=q,
        labels=np.zeros(n, int),
        weights=np.ones(n, "f"),
    )
    row = dict(
        kind="sim",
        split="train",
        name=name,
        length=n,
        source_policy=meta["model_id"],
        model_sha256=meta["model_sha256"],
        scene_sha256=meta["scene_sha256"],
        case=meta["scene_id"],
        scene_seed=meta["scenario_seed"],
        policy_seed=meta["seed"],
        handoff_frame=tick,
        stage=stage,
        approved=True,
        approval="automatic_physics_and_replay",
        train_allowed=True,
        images_sha256=digest(path / "images.npy"),
        arrays_sha256=digest(path / "data.npz"),
        snapshot_sha256=digest(source / "snapshots.npz"),
        **stats,
    )
    write(path / "branch.json", {"row": row, "starts": starts})
    return row


def branch(item):
    step, idx, epoch = item
    scene, sample, sha, noise = cases.loadcase("D", idx)
    key = scene.stem
    source = ROOT / str(step) / "recap" / "D" / key
    meta, summary, proof = [read(source / f"{s}.json") for s in ("metadata", "summary", "verification")]
    require(
        meta["split"] == "D"
        and meta["scene_id"] == key
        and meta["model_sha256"] == model_hash(step)
        and meta["scene_sha256"] == sha
        and meta["seed"] == noise + epoch * 10_000_000
        and meta["policy_branch"] == "autonomous"
        and meta["friction"] == sample["friction"]
        and meta["global_step"] == step
        and proof["verified"],
        "wrong source branch",
    )
    for f in ["metadata.json", "summary.json", "records.jsonl", "snapshots.npz", "trajectory.npz"]:
        require(digest(source / f) == proof["sha256"][f], "changed " + f)
    output = ROOT / str(step) / "expert" / key
    rows = [json.loads(line) for line in (source / "records.jsonl").read_text().splitlines()]
    options = candidates(summary, rows)
    if output.exists():
        existing = read(output / "branch.json")
        old = existing.get("row", {})
        if old.get("stage") != "approach" or ("approach", old["handoff_frame"]) in options:
            return existing
        output = ROOT / str(step) / "expert_early" / key
        if output.exists():
            return read(output / "branch.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    name = f"corr_{meta['model_id']}_{key}"
    attempts = []
    with np.load(source / "snapshots.npz") as snap:
        for stage, tick in options:
            try:
                with ExitStack() as stack:
                    env = rollout.Workcell(sample, 0, stack)
                    restore(env, snap, tick, rows)
                    proposal = teach(env, tick, stage)
            except (ValueError, np.linalg.LinAlgError) as exc:
                if str(exc) not in ("ik", "lift", "entry", "wall", "seating", "Singular matrix"):
                    raise
                attempts.append([tick, str(exc)])
                continue
            with tempfile.TemporaryDirectory(dir=output.parent) as td:
                path = Path(td) / "accepted"
                path.mkdir()
                row = replay_and_save(path, source, sample, snap, rows, tick, stage, name, meta, proposal)
                path.rename(output)
            print("ACCEPT", step, key, stage, tick, row["initial_pad_xy_mm"], row["preclose_pad_xy_mm"], flush=True)
            return read(output / "branch.json")
    reason = "autonomous_success" if summary["success"] else "rejected" if attempts else "no_eligible_snapshot"
    write(output / "branch.json", {"case": key, "reason": reason, "attempts": attempts})
    print("SKIP", step, key, reason, attempts, flush=True)
    return read(output / "branch.json")


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import sys

    from shared import split_cases

    step = int(sys.argv[1])
    only = set(sys.argv[2:])
    items = [(step, i, epoch) for i, epoch in split_cases(step, "D") if not only or f"D{i:03d}" in only]
    from recovery import process

    with ProcessPoolExecutor(max_workers=4) as executor:
        list(executor.map(process, items))
    print("Processed", len(items), "scenes")
