"""Run the calibrated yellow-block V4 workcell and record policy transitions."""

import argparse
from contextlib import ExitStack
from itertools import repeat
import json
import logging
from pathlib import Path
import time

import av
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from expert import cfg, ik, pose
from geometry import BLOCK_HALF
from openpi.shared.ur10e_pose import pose_on_home_branch
from render import frames, setup
from replay_gello_workcell import ContactChecks

FPS = 30
PROMPT = "Insert the yellow block into the first slot of the tray."


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def log_row(file, value):
    file.write(json.dumps(value, allow_nan=False) + "\n")
    file.flush()


def state_vec(data):
    xyz, orientation = pose(data)
    grasp = np.interp(
        data.qpos[6], [0, 0.012, 0.533, 0.548, 0.8],
        [1, 0.97647, cfg["hold"] + 0.01, cfg["hold"] - 0.01, -1],
    )
    return pose_on_home_branch(np.r_[xyz, Rotation.from_matrix(orientation).as_rotvec(), grasp])


class Workcell:
    def __init__(self, sample, start_frame, stack):
        self.model, renderer = setup()
        stack.callback(renderer.close)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.data.qpos[:] = sample["q"][start_frame]
        self.joint_target = self.data.qpos[:6].copy()
        self.data.ctrl[:6] = self.joint_target
        self.data.ctrl[6] = 3.0 if start_frame == 0 else self.gripper_pre(sample["actions"][start_frame, 6])
        tray = self.model.body("field_tray")
        tray.pos[:] = sample["tray"][:3]
        tray.quat[:] = sample["tray"][3:]
        for side in ("left", "right"):
            pad = self.model.geom(f"field_{side}_tip_grip")
            if "friction" in sample:
                pad.friction[0] = sample["friction"][side]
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

    def step(self, desired, tick):
        applied = desired.copy()
        applied[6] = np.clip(applied[6], -1, 1)
        orientation = Rotation.from_rotvec(applied[3:6]).as_matrix()
        joint_target = ik(self.model, self.ik_data, self.joint_target, applied[:3], orientation)
        if not np.isfinite(joint_target).all():
            raise ValueError("Non-finite IK target")
        step_dt = self.model.opt.timestep
        steps = round((tick + 1) / (FPS * step_dt)) - self.substeps
        self.data.ctrl[6] = self.gripper_pre(applied[6])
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


from functools import lru_cache

@lru_cache(maxsize=1)
def load_policy(config_name, checkpoint, device, denoise_steps, threads):
    import torch
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    config = get_config(config_name)
    return create_trained_policy(config, checkpoint, pytorch_device=device, default_prompt=PROMPT,
                                 rtc_mode="v2", rtc_denoise_steps=denoise_steps)


class PolicyChunks:
    def __init__(self, args, log):
        from openpi.training.config import get_config

        config = get_config(args.config)
        self.horizon = config.model.action_horizon
        if not 0 <= args.rtc_delay <= config.model.rtc_training_max_delay:
            raise ValueError("RTC delay outside the model's trained range")
        if not args.rtc_delay < args.execute_steps <= self.horizon - args.rtc_delay:
            raise ValueError("Expected rtc-delay < execute-steps <= horizon - rtc-delay")
        self.policy = load_policy(args.config, args.checkpoint, args.device, args.denoise_steps, args.threads)
        self.log = log
        self.args = args
        self.noise = np.random.default_rng(args.seed)
        self.noise_shape = (self.horizon, config.model.action_dim)
        self.active = None
        self.pending = None
        self.next_id = 0

    def request(self, images, state, tick, prefix=None):
        base, wrist = images
        payload = {"image": base, "wrist_image": wrist, "state": state, "prompt": PROMPT,
                   "prefix_delay": 0 if prefix is None else len(prefix)}
        if prefix is not None:
            payload["prefix_actions"] = prefix
        started = time.monotonic()
        result = self.policy.infer(payload, noise=self.noise.standard_normal(self.noise_shape, dtype=np.float32))
        elapsed_ms = (time.monotonic() - started) * 1000
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.shape != (self.horizon, 7) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite 50-step, seven-dimensional policy chunk")
        block = {"chunk_id": self.next_id, "request_frame": tick,
                 "prefix_delay": payload["prefix_delay"], "wall_infer_ms": elapsed_ms,
                 "actions": actions}
        self.next_id += 1
        log_row(self.log, {**block, "actions": actions.tolist(),
                           "prefix_actions": [] if prefix is None else prefix.tolist(), "event": "prediction"})
        print(f"chunk={block['chunk_id']} frame={tick} prefix={block['prefix_delay']} infer_ms={elapsed_ms:.0f}", flush=True)
        return block

    def action(self, images, state, tick, max_steps):
        if self.active is None or tick == self.next_handoff:
            if self.active is None or self.args.rtc_delay == 0:
                self.pending = self.request(images, state, tick)
            self.active, self.pending = self.pending, None
            offset = tick - self.active["request_frame"]
            if offset != self.active["prefix_delay"]:
                raise RuntimeError("Simulated handoff disagrees with the committed prefix")
            log_row(self.log, {"event": "handoff", "frame": tick, "chunk_id": self.active["chunk_id"],
                               "d_est": offset, "d_actual": offset})
            self.next_handoff = tick + self.args.execute_steps
        index = tick - self.active["request_frame"]
        delay = self.args.rtc_delay
        if delay and self.next_handoff < max_steps and tick == self.next_handoff - delay:
            prefix = self.active["actions"][index:index + delay].copy()
            self.pending = self.request(images, state, tick, prefix=prefix)
        return self.active["actions"][index], self.active["chunk_id"], index


def run(args, sample):
    start_frame = 0
    if args.start == "pregrasped":
        start_frame = int(np.flatnonzero(sample["phase"] == "align")[0])
    max_steps = args.max_steps
    if args.source == "expert":
        max_steps = min(max_steps, len(sample["actions"]) - start_frame)
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {"data_origin": "mujoco", "action_source": args.source, "fps": FPS, "prompt": PROMPT,
                "sample": str(args.sample.resolve()), "scenario_seed": int(sample["seed"]), "start": args.start,
                "start_frame": start_frame, "checkpoint": str(args.checkpoint) if args.source == "policy" else None,
                "config": args.config, "rtc_clock": "simulated_fixed_delay", "rtc_delay": args.rtc_delay,
                "execute_steps": args.execute_steps, "denoise_steps": args.denoise_steps, "seed": args.seed,
                "device": args.device, "state_action_units": "metres, rotation-vector radians, gripper open-positive"}
    metadata["friction"] = sample.get("friction")
    write_json(args.out / "metadata.json", metadata)
    images, wrists, states, requested, applied = [], [], [], [], []
    start_time = time.monotonic()
    with ExitStack() as stack:
        record = stack.enter_context((args.out / "records.jsonl").open("w"))
        events = stack.enter_context((args.out / "chunks.jsonl").open("w"))
        sim = Workcell(sample, start_frame, stack)
        policy = PolicyChunks(args, events) if args.source == "policy" else None
        stop, error, final_metrics = "timeout", None, {}
        for tick in range(max_steps):
            base, wrist, state = sim.observe()
            sim_time = sim.data.time
            if policy is None:
                desired, chunk_id, index = sample["actions"][start_frame + tick], None, None
            else:
                desired, chunk_id, index = policy.action((base, wrist), state, tick, max_steps)
            try:
                actual, final_metrics = sim.step(desired, tick)
            except (ValueError, np.linalg.LinAlgError) as exc:
                stop, error = "control_abort", str(exc)
                log_row(events, {"event": "rejected_action", "frame": tick, "chunk_id": chunk_id,
                                 "action": desired.tolist(), "reason": error})
                break
            images.append(base)
            wrists.append(wrist)
            states.append(state)
            requested.append(desired)
            applied.append(actual)
            log_row(record, {"frame": tick, "next_frame": tick + 1, "sim_time_s": sim_time,
                             "next_sim_time_s": sim.data.time, "state": state.tolist(),
                             "next_state": state_vec(sim.data).tolist(), "action_source": args.source,
                             "chunk_id": chunk_id, "action_index": index, "requested_action": desired.tolist(),
                             "applied_action": actual.tolist(), "joint_target": sim.joint_target.tolist(),
                             "last_servo_joint_command": sim.data.ctrl[:6].tolist(),
                             "block_xyz": sim.checks.block.xpos.tolist(), "block_quat": sim.checks.block.xquat.tolist(),
                             "gripper_pre": float(sim.data.ctrl[6]), **final_metrics})
            if sim.checks.stable_s >= 0.25 and (sim.checks.first_lift_s is not None or start_frame):
                stop = "success"
                break
        base, wrist, state = sim.observe()
        images.append(base)
        wrists.append(wrist)
        states.append(state)
        checks = sim.checks
        success = stop == "success"
        summary = {"success": success, "reward": int(success), "terminated": stop in ("success", "control_abort"),
                   "truncated": stop == "timeout", "terminal_reason": stop, "error": error,
                   "executed_steps": len(applied), "observation_frames": len(states), "sim_seconds": sim.data.time,
                   "first_grasp_s": checks.first_grasp_s, "first_lift_s": checks.first_lift_s,
                   "block_wall_contact_s": checks.wall_contact_s, "jaw_wall_contact_s": checks.jaw_wall_contact_s,
                   "stable_in_target_s": checks.stable_s, "last_contact_metrics": final_metrics}
        np.savez_compressed(args.out / "trajectory.npz", image=images, wrist_image=wrists, state=states,
                            actions=np.asarray(applied, dtype=np.float32).reshape(-1, 7),
                            requested_actions=np.asarray(requested, dtype=np.float32).reshape(-1, 7))
        with av.open(str(args.out / "preview.mp4"), "w") as video:
            stream = video.add_stream("libx264", rate=FPS)
            stream.width, stream.height, stream.pix_fmt = 448, 168, "yuv420p"
            stream.options = {"preset": "veryfast", "threads": "2"}
            for base, wrist in zip(images, wrists, strict=True):
                frame = av.VideoFrame.from_ndarray(np.concatenate((base, wrist), axis=1), format="rgb24")
                video.mux(stream.encode(frame))
            video.mux(stream.encode())
    summary["wall_seconds"] = time.monotonic() - start_time
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True, help="Existing V4 calibrated scenario .npz")
    parser.add_argument("--out", type=Path, required=True, help="New episode directory")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", default="pi05_ur10e_yellow_v4_sim")
    parser.add_argument("--source", choices=("policy", "expert"), default="policy")
    parser.add_argument("--start", choices=("home", "pregrasped"), default="home")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--execute-steps", type=int, default=20)
    parser.add_argument("--rtc-delay", type=int, default=5, help="Committed ticks on the simulation clock")
    parser.add_argument("--denoise-steps", type=int, default=10)
    args = parser.parse_args()
    if args.source == "policy" and (args.checkpoint is None or not (args.checkpoint / "model.safetensors").is_file()):
        parser.error("V4 requires a checkpoint directory with model.safetensors")
    if args.max_steps < 1 or args.denoise_steps < 1 or args.threads < 1:
        parser.error("steps and threads must be positive")
    logging.basicConfig(level=logging.INFO)
    with np.load(args.sample) as data:
        sample = dict(data)
    run(args, sample)


if __name__ == "__main__":
    main()
