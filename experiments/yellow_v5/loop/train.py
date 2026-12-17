"""Continue the Mix 4k model and both AdamW groups. One training invocation per pool version."""

import dataclasses
import logging
import os
import sys

from cadence import PAUSED
from cadence import STARTS
from cadence import after
from cadence import before
from cadence import through
import correction_windows
import numpy as np
from openpi.training.recap import policy
from quota import registered
from quota import require_quota
from recovery_pool import ScenePool
from recovery_pool import collect_extras
from shared import BASE
from shared import CFG
from shared import CKPTS
from shared import EXP
from shared import M4
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import digest
from shared import model_hash
from shared import read
from shared import require
import torch

from openpi.models.model import Observation
from openpi.training import config
from openpi.training import data_loader
from openpi.training import yellow_v3
from scripts import train_pytorch


class Order(torch.utils.data.Sampler):
    """Continue the V4 29+3 permutation. Replace the last six sim slots with aggregated expert windows."""

    def __init__(self, data, seed, rank, world, step):
        self.data, self.seed, self.rank, self.world, self.step = data, seed, rank, world, step

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        n, ns = len(self.data.old), self.data.old.nsim
        permutation = rng.permutation(ns)
        require(
            ns >= 8000 * 29 and 0 <= self.rank < self.world and 32 % self.world == 0,
            "unexpected original dataset size or world size",
        )
        rng.integers(ns, n, size=(self.step, 3))
        corrections = correction_windows.batches(self.data.extra[1], self.seed, self.step)
        for step, windows in enumerate(corrections, start=self.step):
            steps = permutation[29 * step : 29 * step + 23]
            batch = [(0, -1, int(t), 0) for t in steps]
            batch.extend((1, *window) for window in windows)
            batch.extend((2, -1, int(t), 0) for t in rng.integers(ns, n, size=3))
            yield from batch[self.rank :: self.world]
        # The trainer requests a final prefetched batch before its end condition.
        while True:
            yield from batch[self.rank :: self.world]


def merged_pool(step, chain, *, root=ROOT):
    require([x["step"] for x in chain] == through(step), "non-consecutive pool revisions")
    merged = ScenePool()
    for x in chain:
        s = x["step"]
        path = root / str(s) / "pool"
        require(
            x["manifest"] == digest(path / "manifest.json")
            and x["starts"] == digest(path / "starts.csv")
            and x["model_sha256"] == model_hash(s)
            and x == read(path / "info.json"),
            "changed source data",
        )
        rows = read(path / "manifest.json")
        require(len(rows) == x["accepted"], "wrong rollout count")
        if root == ROOT:
            require(require_quota(s, rows) == read(root / str(s) / "quota.json"), "unverified or changed quota")
        require(bool(rows), "empty training pool")
        for r in rows:
            require(
                r["source_policy"] == f"mix4k_{s}" and r["approval"] == "automatic_physics_and_replay",
                "unapproved policy",
            )
            policy.verify_rollout(path / "cache", r)
        pool = policy.corrections(path, model_hash(s), registered=registered(s))
        require(pool.count == x["windows"], "window count changed")
        extras = []
        if s >= PAUSED:
            extras, stats = collect_extras(root / str(s), s, rows, model_hash(s), registered(s))
            merged.revisions.append(stats)
        merged.append(pool, rows, root / str(s), extras, step=s)
    require(merged.count > 0, "empty correction pool")
    return merged


def cfg_for(step):
    src = config.get_config(BASE)
    cfg = config.get_config(CFG)
    require(policy.recipe(cfg) == ((23, 6, 3, 0), (0.70, 0.20, 0.10, 0.0)), "wrong V5 loss recipe")
    schedule = src.lr_schedule
    lora = src.pytorch_vlm_lora
    if step >= correction_windows.SPLIT_FROM:
        # The remaining cosine tail is entirely below the floor. Express max(cosine, floor)
        # with equal endpoints, so that the trainer and checkpoint metadata agree.
        floor = correction_windows.LR_FLOOR
        progress = (step - schedule.warmup_steps) / (schedule.decay_steps - schedule.warmup_steps)
        tail = schedule.decay_lr + (schedule.peak_lr - schedule.decay_lr) * (1 + np.cos(np.pi * progress)) / 2
        require(0 < progress <= 1 and schedule.decay_lr <= tail <= floor, "nonconstant LR tail")
        require(lora.peak_lr == schedule.peak_lr, "unexpected LoRA LR scale")
        schedule = dataclasses.replace(schedule, peak_lr=floor, decay_lr=floor)
        lora = dataclasses.replace(lora, peak_lr=floor)
    return dataclasses.replace(
        cfg,
        pytorch_weight_path=str(checkpoint(step)),
        exp_name=EXP,
        checkpoint_base_dir=str(RUN / "checkpoints"),
        lr_schedule=schedule,
        pytorch_vlm_lora=lora,
        optimizer=src.optimizer,
        num_train_steps=after(step),
        max_train_steps=8000,
        log_interval=20,
        pytorch_save_best_on_validation=False,
        pytorch_save_steps=(after(step),),
        ur10e_rtc_validation_interval=500,
        wandb_enabled=False,
        overwrite=False,
        resume=False,
    )


class Round:
    def __init__(self, step, *, pool_root=ROOT):
        self.step = step
        self.pool_root = pool_root
        self.chain = read(pool_root / str(step) / "chain.json")
        self.parent = checkpoint(step)
        self.norm = read(RUN / "m4.json")["sha256"]["assets/yellow_v4_mix/train/norm_stats.json"]
        self.proof = read(ROOT / str(step) / "checkpoint.json")["sha256"]
        self.manifest = digest(yellow_v3.paths()[0] / "manifest.json")
        if step > 4000:
            prior = read(self.parent / "sources.json")
            if step > PAUSED:
                require(prior.get("window_sampler") == correction_windows.specification(), "sampler history changed")
            if step > correction_windows.SPLIT_FROM:
                require(
                    prior.get("revision_plan") == correction_windows.revision_plan(before(step), self.chain[:-1]),
                    "previous correction split changed",
                )
            require(
                prior["corrections"] == self.chain[:-1]
                and prior["norm_sha256"] == self.norm
                and prior["v4_manifest_sha256"] == self.manifest
                and prior["config"] == CFG
                and prior["end_step"] == step,
                "history or V4 data changed",
            )

    def make_loader(self, cfg, rank, world_size, step=0):
        norm, path = policy.parent_stats(M4)
        require(
            self.norm == digest(path) and cfg.batch_size == 32 and cfg.model.action_horizon == 50, "incompatible parent"
        )
        dc = dataclasses.replace(cfg.data.create(cfg.assets_dirs, cfg.model), norm_stats=norm)
        pool = merged_pool(self.step, self.chain, root=self.pool_root)
        if self.step > 4000:
            require(
                read(self.parent / "sources.json").get("recovery_pools", []) == pool.revisions[:-1],
                "historical recovery data changed",
            )
            logging.info(
                "Verified D scenes=%d expert continuations=%d recovery_pools=%s",
                len(pool.families),
                len(pool.episodes),
                pool.revisions,
            )
        raw = policy.Windows(yellow_v3.Episodes("train", ["sim", "real"]), {1: pool})
        order = Order(raw, cfg.seed, rank, world_size, self.step)
        loader = data_loader.TorchDataLoader(
            policy.Weighted(raw, dc),
            local_batch_size=32 // world_size,
            sharding=None,
            sampler=order,
            num_workers=cfg.num_workers,
            seed=cfg.seed + rank + self.step,
            framework="pytorch",
        )
        counts, fractions = policy.recipe(cfg)
        provenance = {
            "config": cfg.name,
            "experiment": EXP,
            "start_step": self.step,
            "end_step": cfg.num_train_steps,
            "norm_sha256": self.norm,
            "parent_sha256": self.proof["model.safetensors"],
            "optimizer_sha256": self.proof["optimizer.pt"],
            "v4_manifest_sha256": self.manifest,
            "seed": cfg.seed,
            "world_size": world_size,
            "counts": counts,
            "fractions": fractions,
            "corrections": self.chain,
            "recovery_pools": pool.revisions,
            "sampling": "uniform scene, uniform approved branch, phase-weighted starts without replacement",
            "window_sampler": correction_windows.specification(),
            "recipe": "DAgger expert-only, V4 permutation continued with six substitutions",
            "lr": dataclasses.asdict(cfg.lr_schedule),
            "norm_parent": "yellow_v4_mix/4000",
        }
        if self.step >= correction_windows.SPLIT_FROM:
            plan = correction_windows.revision_plan(self.step, self.chain)
            require(
                pool.scene_counts[before(self.step)] == plan["historical_scenes"]
                and len(pool.families) == plan["historical_scenes"] + plan["latest_scenes"]
                and counts[1] == correction_windows.DRAWS == 2 * correction_windows.LATEST_DRAWS
                and cfg.lr_schedule.peak_lr == cfg.lr_schedule.decay_lr == plan["lr_floor"],
                "inconsistent split or learning rate",
            )
            provenance["revision_plan"] = plan
            provenance["sampling"] = (
                "3 historical + 3 latest, uniform scene then branch per cohort, weighted starts without replacement"
            )
            logging.info("CORRECTION_SPLIT rank=%d step=%d plan=%s", rank, self.step, plan)
        logging.info(
            "V5 DAgger step=%d episodes=%d windows=%d global batch=%s losses=%s",
            self.step,
            len(pool.episodes),
            pool.count,
            counts,
            fractions,
        )

        def generator():
            for b in loader:
                yield Observation.from_dict(b), b["actions"].float(), b["step_weight"], b["source"], b["indicator"]

        return generator(), dc, provenance

    def restore_optimizer(self, optimizer, rank, device):
        meta = torch.load(self.parent / "metadata.pt", map_location="cpu", weights_only=False)
        # Validate the parent using the settings that produced it. The first split segment
        # loads the original 6500-step AdamW state before applying the new learning rate.
        parent_cfg = cfg_for(before(self.step) if self.step > 4000 else self.step)
        require(
            meta["global_step"] == self.step and meta["config"]["name"] == (BASE if self.step == 4000 else CFG),
            "wrong source",
        )
        parent_config = dataclasses.asdict(parent_cfg)
        for key in ("lr_schedule", "pytorch_vlm_lora", "optimizer", "batch_size", "seed"):
            require(meta["config"][key] == parent_config[key], "changed training parameter " + key)
        state = torch.load(self.parent / "optimizer.pt", map_location="cpu", weights_only=False, mmap=True)
        groups = state["param_groups"]
        require([len(g["params"]) for g in groups] == [208, 470], "AdamW groups differ")
        missing = [i for g in groups for i in g["params"] if i not in state["state"]]
        require(missing == list(range(452, 460)), "unexpected unused AdamW parameters")
        for source, group in zip(groups, optimizer.param_groups, strict=True):
            for i, p in zip(source["params"], group["params"], strict=True):
                prior = state["state"].get(i)
                if prior is not None:
                    require(
                        int(prior["step"]) == self.step
                        and prior["exp_avg"].shape == prior["exp_avg_sq"].shape == p.shape,
                        "AdamW moment shape/step changed",
                    )
        optimizer.load_state_dict(state)
        require(len(optimizer.state) > 0, "missing AdamW state")
        if self.step >= correction_windows.SPLIT_FROM:
            require(all(g.get("lr_scale", 1.0) == 1.0 for g in optimizer.param_groups), "invalid LR multiplier")
        # V4 did not save the worker RNGs. Use disjoint per-step streams across all rounds.
        train_pytorch.set_seed(parent_cfg.seed + 100 * self.step, rank)
        logging.info(
            "CONTINUED rank=%d step=%d AdamW states=%d lr_previous=%.9g",
            rank,
            self.step,
            len(optimizer.state),
            groups[0]["lr"],
        )
        return self.step


def main(step):
    train_pytorch.init_logging()
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "4,5,6,7"
        and int(os.environ["WORLD_SIZE"]) == 4
        and torch.cuda.device_count() == 4,
        "expected MYK PPU 4-7 only",
    )
    require(step in STARTS and not checkpoint(after(step)).exists(), "would overwrite a checkpoint")
    cfg = cfg_for(step)
    require(cfg.checkpoint_dir == CKPTS, "output path mismatch")
    train_pytorch.train_loop(cfg, continuation=Round(step))


if __name__ == "__main__":
    main(int(sys.argv[1]))
