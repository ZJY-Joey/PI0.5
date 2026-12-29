"""Stage 2 WebSocket policy server or explicit robot-side rollout client."""

# ruff: noqa: PLC0415 -- robot client and Torch server use different environments.
import argparse
from contextlib import ExitStack
from importlib import import_module
import logging
from pathlib import Path
import sys
import time


def factory(spec):
    module, name = spec.split(":")
    return getattr(import_module(module), name)


def rollout():
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    from openpi.rlt.stage2.env_interface import BackendChunkEnv
    from openpi.rlt.stage2.env_interface import KeyboardRewardProvider
    from openpi.rlt.stage2.env_interface import collect_episode
    from openpi.rlt.stage2.env_interface import rollout_steps
    from openpi.rlt.stage2.rtc_rollout import ObservationTimeout
    from openpi.rlt.stage2.safety import SafetyAbortError

    p = argparse.ArgumentParser(description="Collect acknowledged chunks; requires the existing camera/ROS backend.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--robot-ip", default="192.168.56.2")
    p.add_argument("--camera-host", default="127.0.0.1")
    p.add_argument("--camera-port", type=int, default=8023)
    p.add_argument("--workspace", nargs=6, type=float)
    p.add_argument("--critical-only", action="store_true")
    p.add_argument("--train-rtc", action="store_true")
    p.add_argument("--env-factory", help="module:factory(stack,args) -> ChunkEnv")
    p.add_argument("--intervention", help="module:factory() -> InterventionSource")
    p.add_argument("--execute", action="store_true", required=True)
    args = p.parse_args(sys.argv[2:])
    client = WebsocketClientPolicy(args.host, args.port)
    meta = client.get_server_metadata()
    count = rollout_steps(meta, train_rtc=args.train_rtc)
    if args.train_rtc:
        print(f"RTC V2 在线训练 | H=50 C={count} | 30 Hz | 提前 {meta['rlt_rtc_lead']} 步推理")
    elif not args.env_factory:
        print(f"ROS rlt_chunk_v1 | H=50 C={count} | 块内 30 Hz / 块间停稳 | 每轮先完成后端初始化")
    keys = KeyboardRewardProvider()
    source = factory(args.intervention)() if args.intervention else keys.jog
    with ExitStack() as stack:
        build = factory(args.env_factory) if args.env_factory else BackendChunkEnv
        env = build(stack, args)
        while input("确认已复位后按 Enter 开始本轮 / q 退出 > ").strip() != "q":
            try:
                with keys.listen():
                    outcome = collect_episode(
                        client, env, keys, source, critical_only=args.critical_only, train_rtc=args.train_rtc
                    )
                    print(outcome, flush=True)
            except (ObservationTimeout, SafetyAbortError) as exc:
                if not args.train_rtc:
                    raise
                print(f"RTC 安全中止 · {exc} · 本轮未入库。请检查现场后重新确认回位。", flush=True)


def serve():
    started = time.monotonic()
    if "--help" not in sys.argv and "-h" not in sys.argv:
        print("正在初始化 PyTorch 和 RLT 推理环境…", flush=True)
    from rlt_stage2_learner import add_training_args
    from rlt_stage2_learner import settings
    from rlt_stage2_learner import start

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
    p.add_argument("--train-rtc", action="store_true")
    p.add_argument("--viz-port", type=int)
    p.add_argument("--viz-host", default="127.0.0.1")
    p.add_argument("--viz-log", type=Path)
    args = p.parse_args()
    train = args.mode == "episode_barrier" and not args.actor_weights
    if args.train_rtc and (not train or args.async_learner or args.rtc):
        p.error("--train-rtc requires episode_barrier without --async-learner, --actor-weights or --rtc")
    if (args.rtc and train) or (args.resume and (not train or args.async_learner)):
        p.error("Use --train-rtc for online RTC. Resume on the active learner process.")
    args.rtc = args.rtc or args.train_rtc
    c, identity = settings(args)
    print(f"正在校验并加载 Stage 1 编码器和 VLA 权重到 {args.device}…", flush=True)
    runtime = FrozenVLAStage2Runtime(args.rlt_dir, args.vla_dir, c, args.device)
    if runtime.identity != identity:
        raise ValueError("Stage 1 contract changed")
    print(f"权重加载完成 · 已用 {time.monotonic() - started:.1f} 秒 · 正在初始化策略和看板…", flush=True)
    monitor = None
    if args.viz_port is not None or args.viz_log:
        try:
            from openpi.rlt.stage2.viz_server import Monitor
            from openpi.rlt.stage2.viz_server import VizServer
            from openpi.rlt.stage2.viz_server import rollback_args

            server = VizServer(
                args.viz_host,
                args.viz_port if args.viz_port is not None else 8090,
                args.viz_log or args.run_dir / "viz_telemetry.jsonl",
            )
            monitor = Monitor(server, runtime, c, args.run_dir, rollback_args(args), weights=args.actor_weights)
            server.start()
            print(f"Dashboard http://{server.host}:{server.port}/  {server.log}", flush=True)
        except Exception:
            monitor = None
            logging.exception("Dashboard unavailable, continuing without telemetry")
    learner = start(args, c, identity, monitor=monitor) if train and not args.async_learner else None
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
        monitor=monitor,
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
        if monitor:
            monitor.server.close()
        if learner is not None:
            learner.checkpoint()


if __name__ == "__main__":
    if sys.argv[1:2] == ["rollout"]:
        rollout()
    else:
        serve()
