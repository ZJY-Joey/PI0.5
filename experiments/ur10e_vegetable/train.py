"""Train one UR10e vegetable policy or validate one optimizer update."""

import argparse
from datetime import UTC
from datetime import datetime
import json
import os
from pathlib import Path
import shutil

import numpy as np
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from safetensors.torch import load_model
from safetensors.torch import save_model
from samples import use_dataset_augmentation
import torch

from configs import BATCH
from configs import CONFIGS
from configs import STEPS
from configs import learning_rate
from data import make_loader
from data import model_inputs
from strategies import configure
from strategies import merge_adapters


def train(args):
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
    loader = make_loader(data, steps * batch, microbatch, args.seed, smoke=args.smoke)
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
    batches = iter(loader)
    if not args.smoke:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output = root / "outputs/ur10e_vegetable" / args.experiment / run_id
        output.mkdir(parents=True, exist_ok=False)
        metadata = {
            "experiment": args.experiment,
            "seed": args.seed,
            "base": str(weights),
            "dataset": str(data),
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
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"output={output}", flush=True)

    witness = model.action_out_proj.weight
    if args.experiment == "lora_qv":
        witness = model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.up.weight
    for step in range(1, steps + 1):
        before = witness.detach().clone() if args.smoke else None
        lr = learning_rate(step, exp.peak_lr)
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        for _ in range(batch // microbatch):
            obs, actions = model_inputs(next(batches), tokenizer, config, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss = model(obs, actions)[..., :7].mean() * (microbatch / batch)
            loss.backward()
            total_loss += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optim.step()
        if step == 1 or step % 100 == 0:
            print(f"step={step} loss={total_loss.item():.6f} grad_norm={norm.item():.6f} lr={lr:.3g}", flush=True)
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
    train(parser.parse_args())
