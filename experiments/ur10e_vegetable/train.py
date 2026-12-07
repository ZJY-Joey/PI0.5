"""Train one UR10e vegetable policy or validate one optimizer update."""

import argparse
from contextlib import ExitStack
from datetime import UTC
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from safetensors.torch import load_model
from safetensors.torch import save_model
from samples import VegetableSamples
from samples import use_dataset_augmentation
import torch
from torch.utils.tensorboard import SummaryWriter

import checkpoint
from configs import BATCH
from configs import CONFIGS
from configs import STEPS
from configs import learning_rate
from data import make_loader
from data import model_inputs
from reporting import validation_preview
from strategies import configure
from strategies import merge_adapters

FIRST_CHECKPOINT = 100
CHECKPOINT_INTERVAL = 1000
PREVIEW_INTERVAL = 1000


def train(args, resources):
    root = Path(os.environ["PI05_STORAGE"])
    data = args.dataset or root / "data/pi_recording/lerobot/vegetable_v21_h10"
    weights = root / "cache/openpi/openpi-assets/checkpoints/pi05_base_torch/model.safetensors"
    if not (data / "COMPLETE").is_file():
        raise FileNotFoundError(f"Incomplete dataset: {data}")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    exp = CONFIGS[args.experiment]
    steps, batch = (1, 1) if args.smoke else (STEPS, BATCH)
    microbatch = args.microbatch or (1 if args.smoke else 2)
    if microbatch < 1 or batch % microbatch:
        raise ValueError(f"Microbatch must divide effective batch size {batch}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    config = Pi0Config(pi05=True, action_horizon=10, pytorch_compile_mode=None)
    tokenizer = PaligemmaTokenizer(config.max_token_len)
    # The converter serializes every tensor as BF16. Load strictly in that dtype.
    model = PI0Pytorch(config).bfloat16()
    load_model(model, str(weights), strict=True)
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    configure(model, args.experiment, exp)
    # Keep trainable weights and Adam moments in FP32, including the small warmup updates.
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    model.to(device)
    model.train()
    model.gradient_checkpointing_enable()
    use_dataset_augmentation(model)
    params = [param for param in model.parameters() if param.requires_grad]
    trainable = sum(param.numel() for param in params)
    print(
        f"{args.experiment=} base={weights} trainable={trainable:,} "
        f"total={sum(p.numel() for p in model.parameters()):,} data={data} device={device}",
        flush=True,
    )
    optim = torch.optim.AdamW(params, lr=exp.peak_lr, weight_decay=0.01, foreach=False)
    start = 0
    writer = None
    if not args.smoke:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output = root / "outputs/ur10e_vegetable" / args.experiment / run_id
        if args.resume:
            output = args.resume.resolve()
            if output.parent != (root / "outputs/ur10e_vegetable" / args.experiment).resolve():
                raise ValueError(f"Resume directory is outside the experiment: {output}")
        else:
            output.mkdir(parents=True, exist_ok=False)
        tb_dir = Path(os.environ["PI05_CODE"]) / "tensorboard/ur10e_vegetable" / args.experiment / output.name
        tb_dir.mkdir(parents=True, exist_ok=True)
        lock = resources.enter_context((tb_dir / "train.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata = {
            "experiment": args.experiment,
            "seed": args.seed,
            "base": str(weights),
            "dataset": str(data),
            "manifest_sha256": hashlib.sha256((data / "episode_manifest.json").read_bytes()).hexdigest(),
            "norm_sha256": hashlib.sha256((data / "norm_stats.json").read_bytes()).hexdigest(),
            "trainable": trainable,
            "steps": steps,
            "batch": batch,
            "microbatch": microbatch,
            "peak_lr": exp.peak_lr,
            "rank": exp.rank,
            "alpha": exp.alpha,
            "horizon": 10,
            "execute": 4,
        }
        if args.resume:
            previous = json.loads((output / "run.json").read_text())
            if previous != metadata:
                raise ValueError("Training settings or dataset differ from run.json")
            start = checkpoint.restore(output, model, optim, device)
        else:
            (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        writer = SummaryWriter(str(tb_dir), purge_step=start + 1 if args.resume else None)
        resources.callback(writer.close)
        val = VegetableSamples(data, "val")
        print(f"output={output}", flush=True)

    loader = make_loader(data, steps * batch, microbatch, args.seed, smoke=args.smoke, skip=start * batch)
    batches = iter(loader)
    since = time.monotonic()
    interval_loss = torch.zeros((), device=device)
    interval_steps = 0
    witness = model.action_out_proj.weight
    if args.experiment == "lora_qv":
        witness = model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.up.weight
    for step in range(start + 1, steps + 1):
        before = witness.detach().clone() if args.smoke else None
        lr = learning_rate(step, exp.peak_lr)
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        for _ in range(batch // microbatch):
            samples = next(batches)
            if writer and step == 1 and _ == 0:
                for key in ("image", "wrist_image"):
                    writer.add_image(f"inputs/{key}", samples[key][0], step, dataformats="HWC")
                writer.add_text("inputs/action_shape", str(tuple(samples["actions"].shape[1:])), step)
            obs, actions = model_inputs(samples, tokenizer, config, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss = model(obs, actions)[..., :7].mean() * (microbatch / batch)
            loss.backward()
            total_loss += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optim.step()
        interval_loss += total_loss
        interval_steps += 1
        if step in (1, 10) or step % 100 == 0:
            if writer:
                writer.add_scalar("train/loss", (interval_loss / interval_steps).item(), step)
                writer.add_scalar("train/grad_norm", norm.item(), step)
                writer.add_scalar("train/lr", lr, step)
                writer.add_scalar("perf/seconds_per_update", (time.monotonic() - since) / interval_steps, step)
                if device.type == "cuda":
                    writer.add_scalar("perf/peak_gib", torch.cuda.max_memory_allocated(device) / 2**30, step)
                writer.flush()
            interval_loss.zero_()
            interval_steps = 0
            since = time.monotonic()
            print(f"step={step} loss={total_loss.item():.6f} grad_norm={norm.item():.6f} lr={lr:.3g}", flush=True)
        if writer and (step == FIRST_CHECKPOINT or step % CHECKPOINT_INTERVAL == 0):
            checkpoint.save(output, step, model, optim, device)
            print(f"checkpoint_step={step}", flush=True)
        if writer and step % PREVIEW_INTERVAL == 0:
            optim.zero_grad(set_to_none=True)
            try:
                validation_preview(writer, model, val, tokenizer, config, device, step)
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"validation_preview_failed step={step} error={exc}", flush=True)
                writer.add_text("validation/error", str(exc), step)
            writer.flush()
        if before is not None:
            delta = (witness.detach() - before).abs().max().item()
            if not np.isfinite(delta) or delta == 0:
                raise RuntimeError(f"No finite parameter update: {delta=}")
            print(f"verified_update={delta:.8g}", flush=True)
    if not args.smoke:
        model.cpu()
        merge_adapters(model)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
        save_model(model, str(output / "model.safetensors"))
        shutil.copyfile(data / "norm_stats.json", output / "norm_stats.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=CONFIGS)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="One real example, one update, no checkpoint.")
    parser.add_argument(
        "--resume", type=Path, help="Continue from the latest completed checkpoint in an OSS run directory."
    )
    args = parser.parse_args()
    if args.resume and args.smoke:
        parser.error("--smoke and --resume are mutually exclusive")
    with ExitStack() as resources:
        train(args, resources)
