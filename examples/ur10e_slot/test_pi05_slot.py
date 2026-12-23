"""Run the unmodified pi05_base policy in a four-identical-peg MuJoCo scene."""

import argparse
import copy
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from run_scene import ARM_JOINTS, PEGS, SCENE


def four_peg_scene(size):
    body_name, key_name, _, _ = PEGS[size]
    xml = ET.parse(SCENE)
    world = xml.find("worldbody")
    template = world.find(f"body[@name='{body_name}']")
    keys = xml.find("keyframe")
    key = keys.find(f"key[@name='{key_name}']")
    robot_qpos = key.get("qpos").split()[:8]
    ctrl = key.get("ctrl")
    for body in list(world.findall("body")):
        if body.get("name").startswith("peg"):
            world.remove(body)
    keys.clear()
    # The first peg is pregrasped over SW. The other three stand on the table.
    for i, pos in enumerate([".52825 -.018 .104666667", ".394 -.12 .032", ".460 -.12 .032", ".526 -.12 .032"]):
        body = copy.deepcopy(template)
        for elem in body.iter():
            if "name" in elem.attrib:
                elem.set("name", elem.get("name").replace(body_name, f"workpiece{i}"))
        body.set("pos", pos)
        world.append(body)
        robot_qpos.extend(pos.split() + ["1", "0", "0", "0"])
    ET.SubElement(keys, "key", name="start", qpos=" ".join(robot_qpos), ctrl=ctrl)
    files = [SCENE.with_name(n) for n in ("ur10e.xml", "gripper.xml")]
    files.extend(SCENE.with_name("assets").iterdir())
    assets = {p.name: p.read_bytes() for p in files if p.is_file()}
    return mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"), assets)


def load_base(path):
    import jax
    import jax.numpy as jnp
    from openpi import transforms
    from openpi.models import model, pi0_config
    from openpi.policies import libero_policy, policy
    from openpi.training import checkpoints, config

    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected a GPU, found {jax.devices()}")
    cfg = pi0_config.Pi0Config(pi05=True)
    stats = checkpoints.load_norm_stats(path / "assets", "ur5e")
    net = cfg.load(model.restore_params(path / "params", dtype=jnp.bfloat16))
    adapter = policy.Policy(
        net,
        transforms=[
            libero_policy.LiberoInputs(cfg.model_type),  # Two RGB views and a masked empty view.
            transforms.Normalize(stats, use_quantiles=True),
            *config.ModelTransformFactory()(cfg).inputs,
        ],
        output_transforms=[
            transforms.Unnormalize(stats, use_quantiles=True),
            libero_policy.LiberoOutputs(),  # Keep six joint deltas and absolute gripper closure.
        ],
    )
    return adapter, (cfg.action_horizon, cfg.action_dim)


def trial(model, size, pocket, policy, noise_shape, args):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("start").id)
    mujoco.mj_forward(model, data)
    arm = [model.actuator(n).id for n in ARM_JOINTS]
    qids = [model.joint(n + "_joint").qposadr[0] for n in ARM_JOINTS]
    jaws = [model.actuator(n + "_finger").id for n in ("left", "right")]
    slides = [model.joint(n + "_slide").qposadr[0] for n in ("left", "right")]
    joint_ranges = model.actuator_ctrlrange[arm]
    low, high = model.actuator_ctrlrange[jaws[0]]
    # Use the equivalent shoulder-pan angle near the UR5e pretraining range.
    branch = np.zeros(6)
    branch[0] = 2 * np.pi
    goal = data.site("goal_" + pocket).xpos.copy()
    peg_geom = model.geom("workpiece0_geom").id
    floor_geom = model.geom("tray_floor").id
    pad_ids = {model.geom(side + "_pad").id for side in ("left", "right")}
    grip_geom = model.geom("workpiece0_grip").id
    desc = "directly underneath it" if pocket == "sw" else "diagonally opposite the one underneath it"
    prompt = (
        f"Place the rectangular block you are holding upright into the compartment {desc} in the four-compartment tray."
    )
    tag = f"{size}mm_{pocket}"
    rng = np.random.default_rng(args.seed)
    video_path = args.out / (tag + ".mp4")
    frames = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (448, 224))
    if not frames.isOpened():
        raise RuntimeError(f"Could not create {video_path}")
    commands, traces, chunks, timings = [], [], [], []
    final_window = []
    length, width = PEGS[size][2:]
    start = data.site("workpiece0_bottom").xpos.copy()

    def geometry():
        bottom = data.site("workpiece0_bottom").xpos.copy()
        rot = data.body("workpiece0").xmat.reshape(3, 3)
        half_extent = abs(rot[:2, :2]) @ np.array([length, width]) / 2
        inside = np.all(abs(bottom[:2] - goal[:2]) + half_extent <= np.array([0.0395, 0.032]) / 2 + 0.0003)
        contacts = [set(c.geom.tolist()) for c in data.contact]
        floor = {peg_geom, floor_geom} in contacts
        free = not any({p, grip_geom} in contacts or {p, peg_geom} in contacts for p in pad_ids)
        seated = bool(inside and floor and abs(bottom[2] - goal[2]) < 0.002 and rot[2, 2] > 0.996)
        return bottom, seated, free

    with mujoco.Renderer(model, height=224, width=224) as renderer:

        def views():
            imgs = []
            for name in ("external", "wrist"):
                renderer.update_scene(data, camera=name)
                imgs.append(renderer.render().copy())
            return imgs

        try:
            for step in range(args.steps):
                external, wrist = views()
                frames.write(cv2.cvtColor(np.hstack((external, wrist)), cv2.COLOR_RGB2BGR))
                if step % 4 == 0:
                    q0 = data.qpos[qids].copy()
                    closure = np.clip((high - data.qpos[slides].mean()) / (high - low), 0, 1)
                    obs = {
                        "observation/image": external,
                        "observation/wrist_image": wrist,
                        "observation/state": np.asarray([*(q0 + branch), closure], np.float32),
                        "prompt": prompt,
                    }
                    t = time.monotonic()
                    actions = np.asarray(
                        policy.infer(obs, noise=rng.standard_normal(noise_shape).astype(np.float32))["actions"]
                    )
                    timings.append(time.monotonic() - t)
                    if actions.shape != (noise_shape[0], 7) or not np.isfinite(actions).all():
                        raise ValueError(f"Invalid policy output: {actions.shape}")
                    chunks.append(actions.copy())
                action = actions[step % 4]
                # Each row is relative to the observation at the start of this chunk.
                target = np.clip(q0 + action[:6], joint_ranges[:, 0], joint_ranges[:, 1])
                # Limit commanded slew to 1 rad/s per joint at 20 Hz.
                data.ctrl[arm] += np.clip(target - data.ctrl[arm], -0.05, 0.05)
                data.ctrl[jaws] = high - np.clip(action[6], 0, 1) * (high - low)
                commands.append(data.ctrl.copy())
                mujoco.mj_step(model, data, nstep=round(0.05 / model.opt.timestep))
                mujoco.mj_forward(model, data)
                bottom, seated, free = geometry()
                traces.append([data.time, *bottom, *data.qpos[qids], seated, free])
                final_window.append((seated, free))
            frames.write(cv2.cvtColor(np.hstack(views()), cv2.COLOR_RGB2BGR))
        finally:
            frames.release()
    np.savez_compressed(
        args.out / (tag + ".npz"),
        actions=chunks,
        applied_ctrl=commands,
        trace=traces,
        inference_seconds=timings,
        goal=goal,
        start=start,
    )
    tail = np.asarray(final_window[-5:])
    result = dict(
        size_mm=size,
        pocket=pocket,
        seed=args.seed,
        pegs=4,
        prompt=prompt,
        simulation_seconds=float(data.time),
        chunks=len(chunks),
        seated_final_250ms=bool(tail[:, 0].all()),
        released_and_seated_final_250ms=bool(tail.all()),
        ever_seated=bool(np.any(np.asarray(final_window)[:, 0])),
        final_bottom_minus_goal_mm=((bottom - goal) * 1000).round(2).tolist(),
        peg_displacement_mm=((bottom - start) * 1000).round(2).tolist(),
    )
    (args.out / (tag + ".json")).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", choices=list(PEGS), default=list(PEGS))
    parser.add_argument("--pockets", nargs="+", choices=["sw", "ne"], default=["sw", "ne"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 5:
        parser.error("--steps must be at least 5")
    args.out.mkdir(parents=True, exist_ok=False)
    model_policy, shape = load_base(args.checkpoint.expanduser())
    for size in args.sizes:
        sim = four_peg_scene(size)
        for pocket in args.pockets:
            trial(sim, size, pocket, model_policy, shape, args)
