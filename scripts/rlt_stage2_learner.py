"""Train on new Stage 2 journal episodes. One learner per run directory."""

import argparse
from dataclasses import replace
from pathlib import Path
import time

from openpi.rlt.config import sha
from openpi.rlt.stage2.config import Stage2Config
from openpi.rlt.stage2.config import atomic_file
from openpi.rlt.stage2.config import check_disk
from openpi.rlt.stage2.learner import TD3BCLearner


def add_training_args(p):
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--rlt-dir", type=Path, required=True)
    p.add_argument("--demo-buffer", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--chunk-length", type=int, default=10)
    p.add_argument("--residual-limit", type=float, default=0.05)
    p.add_argument("--actor-mode", default="zero_init_residual")
    p.add_argument("--input-fusion", default="branch_proj")
    p.add_argument("--sampling-strategy", default="rlpd_50_50")
    p.add_argument("--bc-weight", type=float, default=1.0)
    p.add_argument("--min-warmup-episodes", type=int, default=10)
    p.add_argument("--exploration-std", type=float, default=0.0)
    p.add_argument("--workspace", nargs=6, type=float)
    p.add_argument("--rtc", action="store_true")
    p.add_argument("--abort", action="store_true")


def settings(args):
    check_disk(args.run_dir, external=True)
    identity = sha(args.rlt_dir / "contract.json")
    opts = {k: v for k, v in vars(args).items() if hasattr(Stage2Config, k)}
    c = Stage2Config(**opts)
    if args.demo_buffer and c.min_warmup_episodes < 5:
        raise ValueError("minimum 5 calibration episodes")
    box = tuple(zip(args.workspace[::2], args.workspace[1::2], strict=True)) if args.workspace else None
    c = replace(c, safety=replace(c.safety, workspace=box, violation="abort" if args.abort else "fallback_to_vla"))
    manifest = args.run_dir / "manifest.json"
    key = args.run_dir / "contract.sha256"
    if key.exists() and key.read_text() != identity:
        raise ValueError("run directory uses a different Stage 1 export")
    if manifest.exists() and Stage2Config.load(manifest) != c:
        raise ValueError("run configuration changed")
    if not key.exists():
        with atomic_file(key) as f:
            f.write(identity.encode())
    if not manifest.exists():
        c.save(manifest)
    return c, identity


def start(args, c, identity, *, monitor=None):
    if not args.resume and (args.run_dir / "checkpoints/latest.pt").exists():
        raise FileExistsError("use --resume or a fresh run directory")
    learner = TD3BCLearner(c, device=args.device, run_dir=args.run_dir, identity=identity, demo_buffer=args.demo_buffer)
    learner.monitor = monitor
    learner.viz_export = monitor is not None or getattr(args, "viz_export", False)
    if learner.viz_export and not args.resume:
        learner.archive_version()
    if args.resume:
        learner.resume(args.resume)
    try:
        learner.sync()
    except KeyboardInterrupt:
        learner.checkpoint()
        raise
    return learner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_training_args(p)
    p.add_argument(
        "--viz-export", action="store_true", help="Archive version metrics for the asynchronous actor dashboard"
    )
    args = p.parse_args()
    learner = start(args, *settings(args))
    try:
        while True:
            if learner.sync():
                print(
                    f"episodes={learner.episodes} step={learner.global_step} online={learner.buffer.total_online}",
                    flush=True,
                )
            if learner.journal.checkpoint_request.exists():
                learner.checkpoint()
                learner.journal.checkpoint_request.unlink(missing_ok=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        learner.checkpoint()


if __name__ == "__main__":
    main()
