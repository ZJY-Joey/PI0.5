"""Preview, replay or evaluate the UR10e vegetable-to-basket task in MuJoCo."""

import argparse
from contextlib import contextmanager
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import secrets
import sys
import time

import cv2
from geometry import BASKET_INNER
from geometry import LAYOUTS
from geometry import PAD_GEOMS
from geometry import START_Q
from geometry import TABLE_Z
from geometry import TARGET_GEOMS
from geometry import make_model
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

_VEGETABLE_DIR = str(Path(__file__).resolve().parents[1] / "ur10e_vegetable")
if _VEGETABLE_DIR not in sys.path:
    sys.path.insert(0, _VEGETABLE_DIR)
from contract import TASK as PROMPT
from contract import pose_on_home_branch

FPS = 30
DEFAULT_ACTION_HORIZON = 10
DEFAULT_EXECUTE_STEPS = 4
WIDTH, HEIGHT = 640, 480
CAMERAS = ("opst_cam", "wrist_cam")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
STABLE_FRAMES = 15
STAGE1_CONFIG = "pi05_ur10e_vegetable_stage1_action_expert"
STAGE1_STATS = Path("assets/vegetable_stage1_50/train/norm_stats.json")


class BasketScene:
    def __init__(self, layout, start_q=START_Q, gripper_open=1.0, *, stage=None, scene_seed=None):
        self.model = make_model(layout, stage=stage, scene_seed=scene_seed)
        self.placement = {}
        if stage is not None:
            names = ("basket", "bok_choy", "apple") if stage == 3 else ("basket", "bok_choy")
            self.placement = {
                "stage": stage,
                "scene_seed": scene_seed,
                "spawn_poses": {
                    name: {
                        "xyz_m": self.model.body(name).pos.tolist(),
                        "quaternion_wxyz": self.model.body(name).quat.tolist(),
                    }
                    for name in names
                },
            }
        self.data = mujoco.MjData(self.model)
        self.ik = mujoco.MjData(self.model)
        self.arm = [self.model.actuator(name).id for name in ARM_JOINTS]
        self.qpos = [self.model.joint(name + "_joint").qposadr[0] for name in ARM_JOINTS]
        self.dofs = [self.model.joint(name + "_joint").dofadr[0] for name in ARM_JOINTS]
        self.jaw = self.model.actuator("rf85_fingers_actuator").id
        self.joint_ranges = self.model.actuator_ctrlrange[self.arm]
        self.tcp = self.model.site("tcp").id
        self.target = self.model.body("bok_choy").id
        self.target_dof = self.model.joint("bok_choy_free").dofadr[0]
        self.basket = self.model.body("basket").id
        self.basket_floor = self.model.geom("basket_floor").id
        self.target_geoms = {self.model.geom(name).id for name in TARGET_GEOMS}
        self.stem = self.model.geom("stem_collision").id
        self.pads = {self.model.geom(name).id for name in PAD_GEOMS}
        self.tool_geoms = {
            i
            for i in range(self.model.ngeom)
            if self.model.body(self.model.geom_bodyid[i]).name.startswith(
                ("tool_mount", "rf85_", "left_tip", "right_tip")
            )
        }
        self.data.qpos[self.qpos] = start_q
        self.data.ctrl[self.arm] = start_q
        self.data.ctrl[self.jaw] = (1 - gripper_open) * 127.5
        mujoco.mj_step(self.model, self.data, nstep=250)
        mujoco.mj_forward(self.model, self.data)
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros_like(self.jacp)

    def state(self):
        pos = self.data.site_xpos[self.tcp]
        rotation = Rotation.from_matrix(self.data.site_xmat[self.tcp].reshape(3, 3)).as_rotvec()
        # Estimate Robotiq POS from the measured tendon length using its actuator scale.
        grip = 1 - 2 * np.clip(self.data.actuator_length[self.jaw] / 0.8, 0, 1)
        return pose_on_home_branch(np.array([*pos, *rotation, grip], dtype=np.float32))

    def inverse_kinematics(self, action):
        pos = action[:3]
        orientation = Rotation.from_rotvec(action[3:6]).as_matrix()
        self.ik.qpos[:] = self.data.qpos
        q = self.data.qpos[self.qpos].copy()
        residual = np.zeros(6)
        for _ in range(32):
            self.ik.qpos[self.qpos] = q
            mujoco.mj_kinematics(self.model, self.ik)
            mujoco.mj_comPos(self.model, self.ik)
            current = self.ik.site_xmat[self.tcp].reshape(3, 3)
            xyz_error = pos - self.ik.site_xpos[self.tcp]
            rot_error = Rotation.from_matrix(orientation @ current.T).as_rotvec()
            residual = np.r_[xyz_error, rot_error]
            if np.linalg.norm(xyz_error) < 0.0004 and np.linalg.norm(rot_error) < 0.003:
                break
            mujoco.mj_jacSite(self.model, self.ik, self.jacp, self.jacr, self.tcp)
            jac = np.r_[self.jacp[:, self.dofs], self.jacr[:, self.dofs]]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 0.002**2, residual)
            q = np.clip(q + np.clip(delta, -0.12, 0.12), *self.joint_ranges.T)
        return q, [np.linalg.norm(residual[:3]), np.linalg.norm(residual[3:])]

    def advance(self, action, frame):
        q, error = self.inverse_kinematics(action)
        self.data.ctrl[self.arm] += np.clip(q - self.data.ctrl[self.arm], -1.5 / FPS, 1.5 / FPS)
        self.data.ctrl[self.jaw] = (1 - np.clip(action[6], -1, 1)) * 127.5
        dt = self.model.opt.timestep
        ticks = round((frame + 1) / (dt * FPS)) - round(frame / (dt * FPS))
        mujoco.mj_step(self.model, self.data, nstep=ticks)
        mujoco.mj_forward(self.model, self.data)
        return error

    def metrics(self):
        contacts = set()
        for contact in self.data.contact:
            a, b = contact.geom
            if a in self.target_geoms:
                contacts.add(b)
            if b in self.target_geoms:
                contacts.add(a)
        basket_rotation = self.data.xmat[self.basket].reshape(3, 3)
        basket_position = self.data.xpos[self.basket]
        inside = True
        bottom = np.inf
        for geom in self.target_geoms:
            center = self.data.geom_xpos[geom]
            rotation = self.data.geom_xmat[geom].reshape(3, 3)
            radii = self.model.geom_size[geom]
            local_center = basket_rotation.T @ (center - basket_position)
            basket_radii = (basket_rotation.T @ rotation) * radii
            world_height = rotation[2] * radii
            if geom == self.stem:
                extent = np.abs(basket_radii).sum(axis=1)
                half_height = np.abs(world_height).sum()
            else:
                extent = np.linalg.norm(basket_radii, axis=1)
                half_height = np.linalg.norm(world_height)
            inside &= bool(np.all(np.abs(local_center[:2]) + extent[:2] <= BASKET_INNER))
            bottom = min(bottom, center[2] - half_height)

        both_pads = self.pads <= contacts
        released = not bool(self.tool_geoms & contacts)
        on_floor = self.basket_floor in contacts
        speed = np.linalg.norm(self.data.qvel[self.target_dof : self.target_dof + 3])
        spin = np.linalg.norm(self.data.qvel[self.target_dof + 3 : self.target_dof + 6])
        return {
            "inside": inside,
            "released": released,
            "on_basket_floor": on_floor,
            "both_pads": both_pads,
            "bottom_m": float(bottom),
            "speed_m_s": float(speed),
            "spin_rad_s": float(spin),
            "stable": bool(inside and released and on_floor and speed < 0.03 and spin < 0.5),
        }


def render_views(renderer, scene, cameras=CAMERAS):
    option = mujoco.MjvOption()
    option.geomgroup[3:5] = 0
    views = []
    for camera in cameras:
        renderer.update_scene(scene.data, camera=camera, scene_option=option)
        views.append(renderer.render().copy())
    return views


def preview(scene, output, viewer):
    if output:
        with mujoco.Renderer(scene.model, height=HEIGHT, width=WIDTH) as renderer:
            images = render_views(renderer, scene, (*CAMERAS, "overview"))
        output.mkdir(parents=True, exist_ok=True)
        for name, rgb in zip((*CAMERAS, "overview"), images, strict=True):
            path = output / f"{name}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Could not write {path}")
        if scene.placement:
            (output / "scene.json").write_text(json.dumps(scene.placement, indent=2) + "\n")
    if viewer:
        from mujoco.viewer import launch_passive

        with launch_passive(scene.model, scene.data) as window:
            window.opt.geomgroup[3:5] = 0
            window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            window.cam.fixedcamid = scene.model.camera("overview").id
            while window.is_running():
                window.sync()
                time.sleep(1 / FPS)


def checkpoint_norm_stats_path(checkpoint: Path) -> Path:
    stage1 = checkpoint / STAGE1_STATS
    return stage1 if stage1.is_file() else checkpoint / "norm_stats.json"


def _stage1_observation(data: dict) -> dict:
    from openpi.shared.ur10e_pose import pose_on_home_branch  # noqa: PLC0415 - preview does not require OpenPI

    return {
        "image": data["observation/image"],
        "wrist_image": data["observation/wrist_image"],
        "state": pose_on_home_branch(data["observation/state"]),
    }


def load_policy(checkpoint, horizon, device, tokenized_state, *, norm_stats_dir=None):
    from openpi import transforms
    from openpi.models import pi0_config
    from openpi.policies import libero_policy
    from openpi.policies.policy_config import create_trained_policy
    from openpi.shared import normalize
    from openpi.training import config

    weights = checkpoint / "model.safetensors"
    if weights.is_file():
        import torch

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Specify --device cpu to run on CPU.")
    elif norm_stats_dir is None or not (checkpoint / "params").is_dir():
        raise FileNotFoundError(weights)

    stats_path = checkpoint_norm_stats_path(checkpoint)
    if norm_stats_dir is None and stats_path == checkpoint / STAGE1_STATS:
        train = config.get_config(STAGE1_CONFIG)
        model = replace(train.model, pytorch_compile_mode=None)
        if horizon != model.action_horizon or tokenized_state != model.discrete_state_input:
            raise ValueError("Stage 1 evaluation requires the training configuration's horizon and state tokenization")
        policy = create_trained_policy(
            replace(train, model=model),
            checkpoint,
            repack_transforms=transforms.Group(inputs=[_stage1_observation]),
            pytorch_device=device,
        )
        return policy, (model.action_horizon, model.action_dim)

    model = pi0_config.Pi0Config(
        pi05=True, action_horizon=horizon, pytorch_compile_mode=None, discrete_state_input=tokenized_state
    )
    stats = normalize.load(norm_stats_dir or checkpoint)
    if any(stats[key].mean.shape != (7,) or stats[key].q01 is None for key in ("state", "actions")):
        raise ValueError("Expected checkpoint-specific quantile statistics for seven state/action values")
    train = config.TrainConfig(
        name="ur10e_basket_eval",
        model=model,
        data=config.SimpleDataConfig(data_transforms=lambda _: transforms.Group()),
    )
    repack = transforms.Group(
        inputs=[libero_policy.LiberoInputs(model.model_type)], outputs=[libero_policy.LiberoOutputs()]
    )
    policy = create_trained_policy(train, checkpoint, repack_transforms=repack, norm_stats=stats, pytorch_device=device)
    return policy, (model.action_horizon, model.action_dim)


def recorded_actions(episode):
    with (episode / "records.jsonl").open() as source:
        telemetry = [json.loads(line)["telemetry"] for line in source]
    if not telemetry:
        raise ValueError(f"Empty recording: {episode}")
    actions = np.array([item["control.observed_action"]["action"] for item in telemetry], dtype=np.float32)
    start = np.array(telemetry[0]["extended_state"]["actual_q"])
    return actions, start


@contextmanager
def video_writer(path):
    from fractions import Fraction

    import av

    with av.open(str(path), mode="w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=FPS, options={"crf": "20", "preset": "fast"})
        stream.width = WIDTH * 2
        stream.height = HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, FPS)

        def write(views):
            image = av.VideoFrame.from_ndarray(np.hstack(views), format="rgb24")
            for packet in stream.encode(image):
                container.mux(packet)

        yield write
        for packet in stream.encode():
            container.mux(packet)


def run(scene, args, policy=None, noise_shape=None, replay=None, *, save_video=True, quiet=False):
    trial = rollout(scene, args, noise_shape, replay, save_video=save_video, quiet=quiet)
    actions = None
    try:
        while True:
            obs, noise = trial.send(actions)
            actions = policy.infer(obs, noise=noise)["actions"]
    except StopIteration as finished:
        return finished.value
    finally:
        trial.close()


def rollout(scene, args, noise_shape=None, replay=None, *, save_video=True, quiet=False):
    rng = np.random.default_rng(args.seed)
    steps = min(args.steps, len(replay)) if replay is not None else args.steps
    states, commands, chunks, chunk_frames = [], [], [], []
    controls, errors, metrics = [], [], []
    video = video_writer(args.out / "rollout.mp4") if save_video else nullcontext()
    with (
        mujoco.Renderer(scene.model, height=HEIGHT, width=WIDTH) as renderer,
        video as write,
    ):
        for step in range(steps):
            if save_video or (replay is None and step % args.chunk == 0):
                views = render_views(renderer, scene)
                if write is not None:
                    write(views)
            state = scene.state()
            states.append(state)
            if replay is not None:
                action = replay[step]
            else:
                chunk_index = step % args.chunk
                if chunk_index == 0:
                    obs = {
                        "observation/image": views[0],
                        "observation/wrist_image": views[1],
                        "observation/state": state,
                        "prompt": PROMPT,
                    }
                    noise = rng.standard_normal(noise_shape).astype(np.float32)
                    actions = np.asarray((yield obs, noise))
                    if actions.shape != (noise_shape[0], 7) or not np.isfinite(actions).all():
                        raise ValueError(f"Invalid action chunk at frame {step}: {actions.shape}")
                    chunks.append(actions)
                    chunk_frames.append(step)
                action = actions[chunk_index]
            if action.shape != (7,) or not np.isfinite(action).all():
                raise ValueError(f"Invalid action at frame {step}: {action}")
            commands.append(action)
            errors.append(scene.advance(action, step))
            controls.append(scene.data.ctrl.copy())
            metrics.append(scene.metrics())
        if write is not None:
            write(render_views(renderer, scene))
    stable = np.array([item["stable"] for item in metrics])
    both = np.array([item["both_pads"] for item in metrics])
    bottom = np.array([item["bottom_m"] for item in metrics])
    lifted = both & (bottom > TABLE_Z + 0.01)
    stable_frames = 0
    for seated in reversed(stable):
        if not seated:
            break
        stable_frames += 1
    np.savez_compressed(
        args.out / "trace.npz",
        states=states,
        actions=commands,
        applied_ctrl=controls,
        chunk_actions=chunks,
        chunk_start_frames=chunk_frames,
        ik_error_m_rad=errors,
        target_bottom_m=bottom,
        two_pad_contact=both,
        stable_in_basket=stable,
    )
    result = {
        **scene.placement,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "replay": str(args.replay) if args.replay else None,
        "layout": args.layout,
        "prompt": PROMPT,
        "fps": FPS,
        "frames": steps,
        "seed": args.seed,
        "action_horizon": args.horizon if replay is None else None,
        "replan_every_frames": args.chunk if replay is None else None,
        "tokenized_state": args.tokenized_state if replay is None else None,
        "lifted_while_grasped": bool(np.any(lifted[:-2] & lifted[1:-1] & lifted[2:])),
        "ever_stable_in_basket": bool(stable.any()),
        "placed_successfully": bool(stable_frames >= STABLE_FRAMES),
        "final_stable_frames": stable_frames,
        "max_ik_error_m_rad": np.max(errors, axis=0).tolist(),
        "final": metrics[-1],
    }
    report = json.dumps(result, ensure_ascii=False, indent=2)
    (args.out / "result.json").write_text(report + "\n")
    if not quiet:
        print(report, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", type=Path, help="Stage 1 checkpoint step directory or legacy weight export")
    mode.add_argument("--replay", type=Path, help="raw episode directory for an absolute TCP action replay")
    mode.add_argument("--viewer", action="store_true", help="display the initial scene interactively")
    parser.add_argument("--out", type=Path, help="output directory")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--layout", choices=LAYOUTS, help="use a fixed layout (default: photo)")
    placement.add_argument("--stage", type=int, choices=(1, 2, 3), help="randomize props at launch")
    parser.add_argument("--scene-seed", type=int, help="reuse a random placement seed from an earlier run")
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--horizon", type=int, default=DEFAULT_ACTION_HORIZON)
    parser.add_argument("--chunk", type=int, default=DEFAULT_EXECUTE_STEPS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tokenized-state", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.chunk <= args.horizon:
        parser.error("require --steps >= 1 and 1 <= --chunk <= --horizon")
    if not (args.out or args.viewer):
        parser.error("provide --out or --viewer")
    if args.stage is None and args.scene_seed is not None:
        parser.error("--scene-seed requires --stage")
    if args.scene_seed is not None and args.scene_seed < 0:
        parser.error("--scene-seed must be non-negative")
    if args.stage is not None and args.replay:
        parser.error("--replay requires a fixed layout")
    if args.stage is not None:
        args.layout = "apple" if args.stage == 3 else "training"
        if args.scene_seed is None:
            args.scene_seed = secrets.randbits(64)
        print(f"Stage {args.stage}, scene seed {args.scene_seed}", flush=True)
    args.layout = args.layout or "photo"
    if not args.checkpoint and not args.replay:
        preview(BasketScene(args.layout, stage=args.stage, scene_seed=args.scene_seed), args.out, args.viewer)
        return
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    replay, q0 = recorded_actions(args.replay) if args.replay else (None, START_Q)
    scene = BasketScene(args.layout, q0, stage=args.stage, scene_seed=args.scene_seed)
    if args.checkpoint:
        print(f"Loading checkpoint {args.checkpoint}", flush=True)
    policy, noise_shape = (
        load_policy(args.checkpoint, args.horizon, args.device, args.tokenized_state)
        if args.checkpoint
        else (None, None)
    )
    args.out.mkdir(parents=True, exist_ok=False)
    run(scene, args, policy, noise_shape, replay)


if __name__ == "__main__":
    main()
