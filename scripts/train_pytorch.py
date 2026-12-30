"""
PyTorch training entrypoint for PI0/PI05 with multi-GPU and multi-node (DDP) support.
This script mirrors the behavior of the JAX trainer (`scripts/train.py`) but runs
entirely in PyTorch using the `PI0Pytorch` model and your existing config/data
pipeline from `src/openpi/training/config.py` and `src/openpi/training/data_loader.py`.

Usage
Single GPU:
  python scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>
  Example:
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test --resume  # Resume from latest checkpoint
Multi-GPU (single node):
  torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>
  Example:
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume
Multi-Node Training:
	torchrun \
    --nnodes=<num_nodes> --nproc_per_node=<gpus_per_node> --node_rank=<rank_of_node> \
    --master_addr=<master_ip> --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>

"""

import dataclasses
import datetime
import gc
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import time

import jax
import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
import wandb

import openpi.models.pi0_config
import openpi.models_pytorch.pi0_pytorch
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data
from openpi.training.recap import policy as recap
from openpi.training.recap import real as real_recap
from openpi.training.recap import sha256
import openpi.training.ur10e_rtc_validation as _rtc_validation
import openpi.training.yellow_v3 as yellow


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    """Initialize wandb logging."""
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        # Rank zero evaluates two domains and writes multi-GB checkpoints to OSS.
        dist.init_process_group(backend=backend, init_method="env://", timeout=datetime.timedelta(minutes=45))

        # Set up debugging environment variables for DDP issues
        if os.environ.get("TORCH_DISTRIBUTED_DEBUG") is None:
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, local_rank: int):
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + local_rank)


def build_datasets(config: _config.TrainConfig):
    # Use the unified data loader with PyTorch framework
    data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=True, training=True)
    return data_loader, data_loader.data_config()


def get_model_state_dict(model):
    """Get state dict from model, handling DDP wrapper."""
    return (
        model.module.state_dict()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.state_dict()
    )


def get_model_parameters(model):
    """Get parameters from model, handling DDP wrapper."""
    return (
        model.module.parameters()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.parameters()
    )


def has_vlm_lora(path):
    """LoRALinear checkpoints use sibling base/down/up projections."""
    with safetensors.safe_open(path, framework="pt") as checkpoint:
        keys = set(checkpoint.keys())
    return any(
        "lora_" in key
        or (key.endswith(".down.weight") and key.removesuffix(".down.weight") + ".up.weight" in keys)
        for key in keys
    )


def load_pretrained_weights(model, path):
    """Strictly load converted weights before restoring the training precision of each tensor."""
    floating_dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    with safetensors.safe_open(path, framework="pt") as checkpoint:
        keys = checkpoint.keys()
        checkpoint_dtypes = {key: floating_dtypes.get(checkpoint.get_slice(key).get_dtype()) for key in keys}

    changed = []
    try:
        for key, tensor in model.state_dict(keep_vars=True).items():
            dtype = checkpoint_dtypes.get(key)
            if dtype is not None and tensor.is_floating_point() and tensor.dtype != dtype:
                changed.append((tensor, tensor.dtype))
                tensor.data = tensor.data.to(dtype=dtype)
        safetensors.torch.load_model(model, path, strict=True)
    finally:
        for tensor, dtype in changed:
            tensor.data = tensor.data.to(dtype=dtype)


def save_checkpoint(
    model, optimizer, global_step, config, is_main, data_config, *, validation_metrics=None, sources=None
):
    """Save a checkpoint with model state, optimizer state, and metadata."""
    if not is_main:
        return

    scheduled = (
        global_step in config.pytorch_save_steps
        if config.pytorch_save_steps is not None
        else global_step > 0 and global_step % config.save_interval == 0
    )
    if validation_metrics is not None or scheduled or global_step == config.num_train_steps:
        # Create temporary directory for atomic checkpoint saving
        name = "best" if validation_metrics is not None else str(global_step)
        final_ckpt_dir = config.checkpoint_dir / name
        tmp_ckpt_dir = config.checkpoint_dir / f"tmp_{name}"

        # Remove any existing temp directory and create new one
        if tmp_ckpt_dir.exists():
            shutil.rmtree(tmp_ckpt_dir)
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save model state using safetensors (handle shared tensors)
        model_to_save = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        safetensors.torch.save_model(model_to_save, tmp_ckpt_dir / "model.safetensors")

        if validation_metrics is None:
            torch.save(optimizer.state_dict(), tmp_ckpt_dir / "optimizer.pt")
        else:
            (tmp_ckpt_dir / "validation.json").write_text(json.dumps(validation_metrics, indent=2) + "\n")

        # Save training metadata (avoid saving full config to prevent JAX/Flax compatibility issues)
        metadata = {
            "global_step": global_step,
            "config": dataclasses.asdict(config),
            "timestamp": time.time(),
        }
        torch.save(metadata, tmp_ckpt_dir / "metadata.pt")
        if config.name.startswith("pi05_ur10e_yellow_v5_"):
            shutil.copyfile(config.checkpoint_dir / "sources.json", tmp_ckpt_dir / "sources.json")

        # save norm stats
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(tmp_ckpt_dir / "assets" / data_config.asset_id, norm_stats)

        if sources is not None:
            # Preserve the byte-level normalization identity recorded on the collection workstation.
            stats_file = tmp_ckpt_dir / "assets" / data_config.asset_id / "norm_stats.json"
            shutil.copyfile(
                os.path.join(config.pytorch_weight_path, "assets", sources["parent_asset"], "norm_stats.json"),
                stats_file,
            )
            if sha256(stats_file) != sources["norm_sha256"]:
                raise ValueError("parent normalization changed")
            (tmp_ckpt_dir / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")

        # Atomically move temp directory to final location
        if final_ckpt_dir.exists():
            shutil.rmtree(final_ckpt_dir)
        tmp_ckpt_dir.rename(final_ckpt_dir)

        logging.info(f"Saved checkpoint at step {global_step} -> {final_ckpt_dir}")

        # Log checkpoint to wandb
        if config.wandb_enabled:
            wandb.log({"checkpoint_step": global_step}, step=global_step)


def load_checkpoint(model, optimizer, checkpoint_dir, device):
    """Load the latest checkpoint and return the global step."""
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]

    if not checkpoint_steps:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    latest_step = max(checkpoint_steps)
    ckpt_dir = checkpoint_dir / f"{latest_step}"

    # Clear memory before loading checkpoints
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "before_loading_checkpoint")

    try:
        # Load model state with error handling
        logging.info("Loading model state...")
        safetensors_path = ckpt_dir / "model.safetensors"

        if safetensors_path.exists():
            model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
            safetensors.torch.load_model(model_to_load, safetensors_path, device=str(device))
            logging.info("Loaded model state from safetensors format")
        else:
            raise FileNotFoundError(f"No model checkpoint found at {ckpt_dir}")

        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_model")

        # Load optimizer state with error handling
        logging.info("Loading optimizer state...")
        optimizer_path = ckpt_dir / "optimizer.pt"

        if optimizer_path.exists():
            optimizer_state_dict = torch.load(optimizer_path, map_location=device, weights_only=False)
            logging.info("Loaded optimizer state from pt format")
        else:
            raise FileNotFoundError(f"No optimizer checkpoint found at {ckpt_dir}")

        optimizer.load_state_dict(optimizer_state_dict)
        del optimizer_state_dict
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_optimizer")

        # Load metadata
        logging.info("Loading metadata...")
        metadata = torch.load(ckpt_dir / "metadata.pt", map_location=device, weights_only=False)
        global_step = metadata.get("global_step", latest_step)
        del metadata
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_metadata")

        logging.info(f"Successfully loaded all checkpoint components from step {latest_step}")
        return global_step

    except RuntimeError as e:
        if "out of memory" in str(e):
            # Clear memory and provide detailed error message
            torch.cuda.empty_cache()
            gc.collect()
            logging.error(f"Out of memory error while loading checkpoint: {e!s}")
            log_memory_usage(device, latest_step, "after_oom_error")
            raise RuntimeError(
                "Out of memory while loading checkpoint. Try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            ) from e
        raise


def get_latest_checkpoint_step(checkpoint_dir):
    """Get the latest checkpoint step number from a checkpoint directory."""
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]
    return max(checkpoint_steps) if checkpoint_steps else None


def log_memory_usage(device, step, phase="unknown"):
    """Log detailed memory usage information."""
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    memory_free = memory_free / 1e9

    # Get more detailed memory info
    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    # Get DDP info if available
    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )


def train_loop(config: _config.TrainConfig):
    is_real_recap = config.name == real_recap.CONFIG
    if is_real_recap and config.overwrite:
        raise ValueError("Use a new real RECAP experiment name or --resume")
    is_v5 = config.name.startswith("pi05_ur10e_yellow_v5_")
    if is_v5:
        if config.overwrite:
            raise ValueError("V5 requires a separate output or --resume")
        if not config.pytorch_weight_path:
            raise ValueError("Pass --pytorch-weight-path with a V5 DAgger checkpoint")
        # Reject incompatible parents before initializing DDP or creating an experiment directory.
        recap.dagger_sources(Path(config.pytorch_weight_path))
        if not has_vlm_lora(os.path.join(config.pytorch_weight_path, "model.safetensors")):
            raise ValueError("V5 DAgger parent is missing LoRA weights")
    elif config.pytorch_train_action_expert_only and not config.pytorch_weight_path:
        raise ValueError("Action-expert fine-tuning requires --pytorch-weight-path pointing to the π0.5 base weights")

    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)
    set_seed(config.seed, local_rank)

    # Initialize checkpoint directory and wandb
    resuming = False
    if config.resume:
        # Find checkpoint directory based on experiment name
        exp_checkpoint_dir = config.checkpoint_dir
        if exp_checkpoint_dir.exists():
            # Use validation to find the latest working checkpoint
            latest_step = get_latest_checkpoint_step(exp_checkpoint_dir)
            if latest_step is not None:
                resuming = True
                logging.info(
                    f"Resuming from experiment checkpoint directory: {exp_checkpoint_dir} at step {latest_step}"
                )
            else:
                raise FileNotFoundError(f"No valid checkpoints found in {exp_checkpoint_dir} for resume")
        else:
            raise FileNotFoundError(f"Experiment checkpoint directory {exp_checkpoint_dir} does not exist for resume")
    elif is_main and config.overwrite and config.checkpoint_dir.exists():
        shutil.rmtree(config.checkpoint_dir)
        logging.info(f"Overwriting checkpoint directory: {config.checkpoint_dir}")

    # Create checkpoint directory with experiment name (rank 0 only to avoid DDP race)
    if not resuming:
        if is_main:
            exp_checkpoint_dir = config.checkpoint_dir
            exp_checkpoint_dir.mkdir(parents=True, exist_ok=not (is_v5 or is_real_recap))
            logging.info(f"Created experiment checkpoint directory: {exp_checkpoint_dir}")
        if use_ddp:
            dist.barrier()
    else:
        logging.info(f"Using existing experiment checkpoint directory: {config.checkpoint_dir}")

    # Initialize wandb (only on main process)
    if is_main:
        init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    # Build data loader using the unified data loader
    # Calculate effective batch size per GPU for DDP
    # For N GPUs, each GPU should get batch_size/N samples, so total across all GPUs is batch_size
    world_size = torch.distributed.get_world_size() if use_ddp else 1
    effective_batch_size = config.batch_size // world_size
    logging.info(
        f"Using batch size per GPU: {effective_batch_size} (total batch size across {world_size} GPUs: {config.batch_size})"
    )

    # Pass the original batch size to data loader - it will handle DDP splitting internally
    yellow_run = is_v5 or config.name.startswith(("pi05_ur10e_yellow_v3_", "pi05_ur10e_yellow_v4_"))
    is_v4 = config.name.startswith("pi05_ur10e_yellow_v4_")
    val_sim_dataset = val_sim_episodes = None
    sources = None
    eval_interval = config.ur10e_rtc_validation_interval
    if is_real_recap:
        from openpi.training.recap.real import policy as real_policy  # noqa: PLC0415

        loader, data_config, sources, val_dataset = real_policy.make_loader(
            config, rank=dist.get_rank() if use_ddp else 0, world=world_size, step=latest_step if resuming else 0
        )
        if resuming:
            previous = json.loads((config.checkpoint_dir / str(latest_step) / "sources.json").read_text())
            if previous != sources:
                raise ValueError("RECAP data, labels, parent or sampler changed since checkpoint")
        if not len(val_dataset):
            logging.warning("No autonomous success in val. Skipping policy imitation metric and best selection.")
            eval_interval = None
        val_episodes = []  # Seeded RTC loss only. Real rollouts have no simulation stages.
    elif yellow_run:
        rank = dist.get_rank() if use_ddp else 0
        if is_v5:
            mixed = True
            loader, data_config, provenance = recap.make_loader(
                config, rank, world_size, step=latest_step if resuming else 0
            )
            provenance_path = config.checkpoint_dir / "sources.json"
            text = json.dumps(provenance, indent=2, sort_keys=True)
            if resuming and provenance_path.read_text() != text:
                raise ValueError("V5 parent, data or recipe changed since the last run")
            if is_main and not resuming:
                provenance_path.write_text(text)
            fractions = recap.recipe(config)[1]
        else:
            loader, data_config = yellow.make_loader(config, rank=rank, world_size=world_size)
            mixed, real_count, real_weight = yellow.mix_spec(config)
            local_real_count = yellow.local_real_count(config.batch_size, real_count, rank, world_size)
            logging.info(
                "Yellow rank=%d local_sim=%d local_real=%d asset=%s",
                rank, effective_batch_size - local_real_count, local_real_count, data_config.asset_id,
            )
            if is_main:
                logging.info(
                    "Yellow %s checkpoint steps: %s (world_size=%d, mixed=%s, global_real=%d, local_real=%d, real_weight=%.2f)",
                    "V4" if is_v4 else "V3",
                    config.pytorch_save_steps,
                    world_size,
                    mixed,
                    real_count,
                    local_real_count,
                    real_weight,
                )
    else:
        loader, data_config = build_datasets(config)
    if is_main and eval_interval is not None:
        if yellow_run:
            val_dataset, val_episodes = yellow.split_data(data_config, "val", "real" if mixed else "sim")
            if (is_v4 or is_v5) and mixed:
                val_sim_dataset, val_sim_episodes = yellow.split_data(data_config, "val", "sim")
        elif not is_real_recap:
            val_dataset, val_episodes = _rtc_validation.load_split(config, data_config)
        best_file = config.checkpoint_dir / "best" / "validation.json"
        best_val_rtc = json.loads(best_file.read_text())["val_loss_rtc"] if resuming and best_file.is_file() else np.inf

    # Log sample images to wandb on first batch
    if is_main and config.wandb_enabled and not resuming and not (is_v5 or is_real_recap):
        # Create a separate data loader for sample batch to avoid consuming the main loader
        sample_data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=False)
        sample_batch = next(iter(sample_data_loader))
        # Convert observation and actions to torch tensors
        observation, actions = sample_batch
        sample_batch = observation.to_dict()
        sample_batch["actions"] = actions

        # Create sample images for wandb
        images_to_log = []
        # Get batch size from the first image tensor
        batch_size = next(iter(sample_batch["image"].values())).shape[0]
        for i in range(min(5, batch_size)):
            # Concatenate all camera views horizontally for this batch item
            # Convert from NCHW to NHWC format for wandb
            img_concatenated = torch.cat([img[i].permute(1, 2, 0) for img in sample_batch["image"].values()], axis=1)
            img_concatenated = img_concatenated.cpu().numpy()
            images_to_log.append(wandb.Image(img_concatenated))

        wandb.log({"camera_views": images_to_log}, step=0)

        # Clear sample batch from memory aggressively
        del sample_batch, observation, actions, images_to_log, img_concatenated
        del sample_data_loader  # Also delete the sample data loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info("Cleared sample batch and data loader from memory")

    # Build model
    if not isinstance(config.model, openpi.models.pi0_config.Pi0Config):
        # Convert dataclass to Pi0Config if needed
        model_cfg = openpi.models.pi0_config.Pi0Config(
            dtype=config.pytorch_training_precision,
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(config.model, "pi05", False),
        )
    else:
        model_cfg = config.model
        # Update dtype to match pytorch_training_precision
        object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)

    model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    if config.pytorch_train_action_expert_only:
        model.train_action_expert_only()

    if hasattr(model, "gradient_checkpointing_enable"):
        enable_gradient_checkpointing = True
        model.gradient_checkpointing_enable()
        logging.info("Enabled gradient checkpointing for memory optimization")
    else:
        enable_gradient_checkpointing = False
        logging.info("Gradient checkpointing is not supported for this model")

    # Log initial memory usage after model creation
    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_model_creation")

    # Enable memory optimizations for large-scale training
    if world_size >= 8:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Set memory allocation configuration
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
        logging.info("Enabled memory optimizations for 8+ GPU training")

    vlm_lora = config.pytorch_vlm_lora
    lora_checkpoint = False
    if config.pytorch_weight_path is not None:
        model_path = os.path.join(config.pytorch_weight_path, "model.safetensors")
        lora_checkpoint = has_vlm_lora(model_path)
        if config.name.startswith("pi05_ur10e_yellow_v4_ft") and not lora_checkpoint:
            raise ValueError(f"V4 relay requires a trained LoRA + Action Expert checkpoint: {model_path}")

    if lora_checkpoint:
        if vlm_lora is None:
            raise RuntimeError(f"LoRA checkpoint {config.pytorch_weight_path} requires pytorch_vlm_lora config")
        lora_parameters = model.paligemma_with_expert.add_vlm_lora(vlm_lora.rank, vlm_lora.alpha, vlm_lora.dropout)
        if not lora_parameters:
            raise RuntimeError("No VLM LoRA target layers were found")
        load_pretrained_weights(model, model_path)
        if is_main:
            logging.info(
                "Warm-started VLM LoRA + Action Expert from %s (%d layers, %s trainable params, peak_lr=%.2e)",
                config.pytorch_weight_path,
                len(lora_parameters) // 2,
                f"{sum(p.numel() for p in lora_parameters):,}",
                vlm_lora.peak_lr,
            )
    else:
        # Load the dense checkpoint before replacing its VLM linear layers with adapters.
        if config.pytorch_weight_path is not None:
            load_pretrained_weights(model, model_path)
            logging.info(f"Loaded PyTorch weights from {config.pytorch_weight_path}")

        if vlm_lora is not None:
            lora_parameters = model.paligemma_with_expert.add_vlm_lora(vlm_lora.rank, vlm_lora.alpha, vlm_lora.dropout)
            if not lora_parameters:
                raise RuntimeError("No VLM LoRA target layers were found")
            if is_main:
                logging.info(
                    "VLM LoRA: %d layers, %s trainable parameters, peak_lr=%.2e",
                    len(lora_parameters) // 2,
                    f"{sum(p.numel() for p in lora_parameters):,}",
                    vlm_lora.peak_lr,
                )

    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,  # Enable for memory efficiency
            static_graph=world_size >= 8,  # Enable for 8+ GPUs
        )

    # Optimizer + learning rate schedule from config
    warmup_steps = config.lr_schedule.warmup_steps
    peak_lr = config.lr_schedule.peak_lr
    decay_steps = config.lr_schedule.decay_steps
    end_lr = config.lr_schedule.decay_lr

    # Create optimizer with config parameters
    parameters = model.parameters()
    if config.pytorch_train_action_expert_only:
        parameters = (parameter for parameter in parameters if parameter.requires_grad)
    if vlm_lora is not None:
        lora_ids = {id(parameter) for parameter in lora_parameters}
        parameters = [
            {"params": [parameter for parameter in parameters if id(parameter) not in lora_ids]},
            {"params": lora_parameters, "lr_scale": vlm_lora.peak_lr / peak_lr},
        ]
    optim = torch.optim.AdamW(
        parameters,
        lr=peak_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )

    # Load checkpoint if resuming
    global_step = 0
    if resuming:
        global_step = load_checkpoint(model, optim, config.checkpoint_dir, device)
        logging.info(f"Resumed training from step {global_step}")

    def lr_schedule(step: int):
        if step < warmup_steps:
            # Match JAX behavior: start from peak_lr / (warmup_steps + 1)
            init_lr = peak_lr / (warmup_steps + 1)
            return init_lr + (peak_lr - init_lr) * step / warmup_steps
        # cosine decay
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end_lr + (peak_lr - end_lr) * cos

    model.train()
    start_time = time.time()
    infos = []  # Collect stats over log interval
    if is_main:
        logging.info(
            f"Running on: {platform.node()} | world_size={torch.distributed.get_world_size() if use_ddp else 1}"
        )
        logging.info(
            f"Training config: batch_size={config.batch_size}, effective_batch_size={effective_batch_size}, num_train_steps={config.num_train_steps}"
        )
        logging.info(f"Memory optimizations: gradient_checkpointing={enable_gradient_checkpointing}")
        logging.info(
            f"LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, decay_steps={decay_steps}, end_lr={end_lr:.2e}"
        )
        logging.info(
            f"Optimizer: {type(config.optimizer).__name__}, weight_decay={config.optimizer.weight_decay}, clip_norm={config.optimizer.clip_gradient_norm}"
        )
        logging.info("EMA is not supported for PyTorch training")
        logging.info(f"Training precision: {model_cfg.dtype}")

    # Training loop - iterate until we reach num_train_steps
    pbar = (
        tqdm.tqdm(total=config.num_train_steps, initial=global_step, desc="Training", disable=not is_main)
        if is_main
        else None
    )

    while global_step < config.num_train_steps:
        # Set epoch for distributed training
        if use_ddp and hasattr(loader, "set_epoch"):
            loader.set_epoch(global_step // len(loader))

        for observation, actions, *extra in loader:
            # Check if we've reached the target number of steps
            if global_step >= config.num_train_steps:
                break

            # The unified data loader returns (observation, actions) tuple
            observation = jax.tree.map(lambda x: x.to(device), observation)  # noqa: PLW2901
            actions = actions.to(torch.float32)  # noqa: PLW2901
            actions = actions.to(device)  # noqa: PLW2901

            # Update LR
            lr = lr_schedule(global_step)
            for pg in optim.param_groups:
                pg["lr"] = lr * pg.get("lr_scale", 1.0)

            # Forward pass
            if is_v5:
                losses, source_means, mass = recap.weighted_rtc(
                    model, observation, actions, extra[0].to(device), extra[1].to(device), fractions
                )
                if is_main and global_step % config.log_interval == 0:
                    logging.info(
                        "V5 step %d %s loss=%s effective_weight=%s",
                        global_step, recap.SOURCES, source_means.tolist(), mass.tolist(),
                    )
            elif yellow_run:
                losses = yellow.weighted_rtc(
                    model,
                    observation,
                    actions,
                    extra[0].to(device),
                    mixed,
                    real_count=local_real_count,
                    real_weight=real_weight,
                )
            else:
                losses = model(observation, actions)
            # Ensure losses is a tensor and handle different return types
            if isinstance(losses, list | tuple):
                losses = torch.stack(losses)
            elif not isinstance(losses, torch.Tensor):
                losses = torch.tensor(losses, device=device, dtype=torch.float32)

            loss = losses.mean()
            if is_real_recap and not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite RECAP loss at step {global_step}")

            # Backward pass
            loss.backward()

            # Log memory usage after backward pass
            if global_step < 5 and is_main and torch.cuda.is_available():
                log_memory_usage(device, global_step, "after_backward")

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config.optimizer.clip_gradient_norm,
                error_if_nonfinite=is_v4 or is_v5 or is_real_recap,
            )
            if (is_v4 or is_v5) and global_step == 0 and vlm_lora is not None:
                for label, group in zip(("Action Expert", "VLM LoRA"), optim.param_groups, strict=True):
                    grads = [p.grad.detach().norm().float() for p in group["params"] if p.grad is not None]
                    norm = torch.stack(grads).norm().item() if grads else 0.0
                    if not 0 < norm < float("inf"):
                        raise RuntimeError(f"Invalid initial gradient for {label}: {norm}")
                    logging.info("Yellow rank=%d %s gradient norm after clipping=%.6g", rank, label, norm)

            # Optimizer step
            optim.step()
            optim.zero_grad(set_to_none=True)

            # Clear gradients more aggressively
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.detach_()
                    param.grad = None

            # Collect stats
            if is_main:
                infos.append(
                    {
                        "loss": loss.item(),
                        "learning_rate": optim.param_groups[0]["lr"],
                        "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,
                    }
                )

            if is_main and (global_step % config.log_interval == 0):
                elapsed = time.time() - start_time

                # Average stats over log interval
                avg_loss = sum(info["loss"] for info in infos) / len(infos)
                avg_lr = sum(info["learning_rate"] for info in infos) / len(infos)

                avg_grad_norm = None
                if any("grad_norm" in info for info in infos):
                    vals = [
                        info["grad_norm"] for info in infos if "grad_norm" in info and info["grad_norm"] is not None
                    ]
                    if len(vals) > 0:
                        avg_grad_norm = sum(vals) / len(vals)
                logging.info(
                    f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"
                    if avg_grad_norm is not None
                    else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"
                )

                # Log to wandb
                if config.wandb_enabled and len(infos) > 0:
                    log_payload = {
                        "loss": avg_loss,
                        "learning_rate": avg_lr,
                        "step": global_step,
                        "time_per_step": elapsed / config.log_interval,
                    }
                    if avg_grad_norm is not None:
                        log_payload["grad_norm"] = avg_grad_norm
                    wandb.log(log_payload, step=global_step)

                start_time = time.time()
                infos = []  # Reset stats collection

            global_step += 1
            if eval_interval is not None and (global_step % eval_interval == 0 or global_step == config.num_train_steps):
                if is_main:
                    eval_model = model.module if use_ddp else model
                    metrics = _rtc_validation.evaluate(eval_model, val_dataset, val_episodes, data_config.norm_stats, device)
                    if val_sim_dataset is not None:
                        sim_metrics = _rtc_validation.evaluate(
                            eval_model, val_sim_dataset, val_sim_episodes, data_config.norm_stats, device
                        )
                        metrics.update({f"sim_{k}": v for k, v in sim_metrics.items()})
                    metrics["step"] = global_step
                    with (config.checkpoint_dir / "validation.jsonl").open("a") as log:
                        log.write(json.dumps(metrics) + "\n")
                    logging.info("Step %d validation: %s", global_step, metrics)
                    if config.wandb_enabled:
                        wandb.log(metrics, step=global_step)
                    if config.pytorch_save_best_on_validation and metrics["val_loss_rtc"] < best_val_rtc:
                        save_checkpoint(
                            model,
                            optim,
                            global_step,
                            config,
                            is_main,
                            data_config,
                            validation_metrics=metrics,
                            sources=sources,
                        )
                        best_val_rtc = metrics["val_loss_rtc"]
                if use_ddp:
                    dist.barrier()
            # Save checkpoint using the new mechanism
            save_checkpoint(model, optim, global_step, config, is_main, data_config, sources=sources)
            if use_ddp and (is_v4 or is_v5) and global_step in config.pytorch_save_steps:
                dist.barrier()

            # Update progress bar
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {"loss": f"{loss.item():.4f}", "lr": f"{optim.param_groups[0]['lr']:.2e}", "step": global_step}
                )

    if yellow_run and is_main:
        # Fixed end point, after checkpoint selection. No feedback to training or best.
        eval_model = model.module if use_ddp else model
        results = {}
        for domain in ("sim", "real"):
            test_ds, episodes = yellow.split_data(data_config, "test", domain)
            out = _rtc_validation.evaluate(eval_model, test_ds, episodes, data_config.norm_stats, device)
            results[domain] = {k.replace("val_", "test_"): v for k, v in out.items()}
        (config.checkpoint_dir / f"test_{config.num_train_steps}.json").write_text(json.dumps(results, indent=2))
        logging.info("Yellow held-out test at %d: %s", config.num_train_steps, results)
    if yellow_run and use_ddp:
        dist.barrier()

    # Close progress bar
    if pbar is not None:
        pbar.close()

    # Finish wandb run
    if is_main and config.wandb_enabled:
        wandb.finish()

    cleanup_ddp()


def main():
    init_logging()
    config = _config.cli()
    train_loop(config)


if __name__ == "__main__":
    main()
