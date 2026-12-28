"""Stage 2 WebSocket policy server or explicit robot-side rollout client."""

# ruff: noqa: PLC0415 -- robot client and Torch server use different environments.
import argparse
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
import sys


def factory(spec):
    module, name = spec.split(":")
    return getattr(import_module(module), name)


def rollout():
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    from openpi.rlt.stage2.env_interface import BackendChunkEnv
    from openpi.rlt.stage2.env_interface import KeyboardRewardProvider
    from openpi.rlt.stage2.env_interface import collect_episode

    p = argparse.ArgumentParser(description="Collect acknowledged chunks; requires the existing camera/ROS backend.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--robot-ip", default="192.168.56.2")
    p.add_argument("--camera-host", default="127.0.0.1")
    p.add_argument("--camera-port", type=int, default=8023)
    p.add_argument("--workspace", nargs=6, type=float)
    p.add_argument("--critical-only", action="store_true")
    p.add_argument("--env-factory", help="module:factory(stack,args) -> ChunkEnv")
    p.add_argument("--intervention", help="module:factory() -> InterventionSource")
    p.add_argument("--execute", action="store_true", required=True)
    args = p.parse_args(sys.argv[2:])
    client = WebsocketClientPolicy(args.host, args.port)
    keys = KeyboardRewardProvider()
    source = factory(args.intervention)() if args.intervention else keys.jog
    with ExitStack() as stack:
        build = factory(args.env_factory) if args.env_factory else BackendChunkEnv
        env = build(stack, args)
        while input("Enter 开始本轮 / q 退出 > ").strip() != "q":
            with keys.listen():
                print(collect_episode(client, env, keys, source, critical_only=args.critical_only), flush=True)


def serve():
    from train_rlt_stage2_learner import add_training_args
    from train_rlt_stage2_learner import settings
    from train_rlt_stage2_learner import start

    from openpi.rlt.stage2.buffer import TransitionJournal
    from openpi.rlt.stage2.policy_wrapper import RLTStage2Policy
    from openpi.rlt.stage2.vla_runtime import FrozenVLAStage2Runtime
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    p = argparse.ArgumentParser(description=__doc__)
    add_training_args(p)
    p.add_argument("--vla-dir", type=Path, required=True)
    p.add_argument("--actor-weights", type=Path)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--mode", choices=("episode_barrier", "serve", "vla_only"), default="episode_barrier")
    p.add_argument("--async-learner", action="store_true")
    args = p.parse_args()
    train = args.mode == "episode_barrier" and not args.actor_weights
    if (args.rtc and train) or (args.resume and (not train or args.async_learner)):
        p.error("RTC is inference only. Resume on the active learner process.")
    c, identity = settings(args)
    runtime = FrozenVLAStage2Runtime(args.rlt_dir, args.vla_dir, c, args.device)
    if runtime.identity != identity:
        raise ValueError("Stage 1 contract changed")
    learner = start(args, c, identity) if train and not args.async_learner else None
    journal = TransitionJournal(args.run_dir, identity) if train else None
    path = args.actor_weights or args.run_dir / "actor_latest.pt"
    policy = RLTStage2Policy(
        runtime,
        c,
        actor_path=path if args.mode != "vla_only" else None,
        learner=learner,
        journal=journal,
        auto=True,
        exploration=train and c.exploration_std > 0,
    )
    if args.actor_weights:
        if not policy.reload(trusted_checkpoint=True):
            raise FileNotFoundError(path)
        policy.actor_path = None
    else:
        policy.reload()
    print("frozen, initial actor checked", c.safety, policy.mode, policy.metadata, flush=True)
    try:
        WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()
    finally:
        if learner is not None:
            learner.checkpoint()


if __name__ == "__main__":
    if sys.argv[1:2] == ["rollout"]:
        rollout()
    else:
        serve()
