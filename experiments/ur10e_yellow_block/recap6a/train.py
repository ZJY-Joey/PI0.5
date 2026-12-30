"""RECAP-6A. Same positive-only RTC/CFG policy as Clean, with interval-masked imitation loss."""
# ruff: noqa: SLF001 - preserve the pinned OpenPI training API used by the Clean checkpoint.

import contextlib
import dataclasses
import datetime
import hashlib
import math
import os
from pathlib import Path
import shutil
import sys
import time

from engine import CONFIG
from engine import MODEL
from engine import NORM
from engine import Data
from engine import R
from engine import dump
from engine import log
from engine import rank
from engine import read
from engine import sha
from engine import world
from masked_loss import masked_objective
from masked_loss import micro_order
import numpy as np
from prepare import BATCH
from prepare import DROP_SEED
from prepare import FRAMES
from prepare import LABELS
from prepare import MANIFEST
from prepare import NORM_FILE
from prepare import PARENT
from prepare import ROOT
from prepare import STEPS
from prepare import TOK
from prepare import VALUE
from prepare import create_plan
from prepare import needed
import safetensors.torch as st
import torch
import torch.distributed as dist
from torch.utils.data import default_collate

from openpi.models.model import Observation
from openpi.models_pytorch.lora import LoRALinear
from openpi.policies import recap5 as cfg5
from openpi.policies.policy_config import create_trained_policy
from openpi.training.config import get_config

OUT = ROOT / "policy"
MICRO = 2


def init(probe):
    if not __debug__ or world != 4 or not 0 <= rank < world or Path.cwd() != ROOT:
        raise RuntimeError("invalid layout")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    assert (
        str(torch.cuda.get_device_properties(rank).uuid).removeprefix("GPU-")
        == os.environ["GPU_UUIDS"].split(",")[rank][4:]
    )
    dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(minutes=10))
    torch.manual_seed(42)
    np.random.seed(42)
    assert sha(R / "bundle/manifest.json") == MANIFEST
    assert CONFIG == cfg5.CONFIG
    assert NORM_FILE == cfg5.NORM
    assert sha(PARENT / NORM_FILE) == NORM
    assert sha(Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision/paligemma_tokenizer.model") == TOK
    if not rank:
        assert sha(PARENT / "model.safetensors") == MODEL
    data = Data(images=False)
    p = create_plan(data)
    if not probe:
        with np.load(ROOT / "plan.npz") as frozen:
            assert all(np.array_equal(frozen[k], v) for k, v in p.items())
    for j, r in enumerate(data.rows):
        if not needed(r) or (probe and r["kind"] != "sft"):
            data.im.append(None)
            continue
        path = FRAMES / (r["id"] + ".npy")
        if j % world == rank:
            assert sha(path) == r["images_sha256"]
        im = np.load(path, mmap_mode="r")
        assert im.shape == (r["frames"], 2, 168, 224, 3)
        assert im.dtype == np.uint8
        data.im.append(im)
    dist.barrier()
    config = get_config(CONFIG)
    assert config.model.action_horizon == 50
    assert config.model.action_loss_dim == 7
    assert config.model.rtc_training_max_delay == 15
    assert not config.data.advantage_conditioned
    assert config.data.default_prompt == cfg5.PROMPT
    policy = create_trained_policy(config, str(PARENT), pytorch_device=str(device), rtc_mode="v2", rtc_denoise_steps=10)
    net = policy._model
    net.train_action_expert_only()
    action = [p for p in net.parameters() if p.requires_grad]
    lora = [p for m in net.modules() if isinstance(m, LoRALinear) for p in (m.up.weight, m.down.weight)]
    assert len(lora) == 470
    assert action
    assert not (set(action) & set(lora))
    for param in lora:
        param.requires_grad_()
    net.gradient_checkpointing_enable()
    return config, policy, data, p, action, lora


def obs(data, i):
    image, wrist = data.pixels([i])[0]
    return {"state": data.state[i], "image": image, "wrist_image": wrist, "prompt": cfg5.PROMPT}


def batch(policy, data, indices, conditions):
    assert data.train[indices].all()
    assert data.gate[indices].all()
    samples = []
    for i, pos in zip(indices, conditions, strict=True):
        inp = obs(data, i)
        if pos:
            inp["prompt"] = cfg5.POSITIVE
        inp["actions"] = data.actions[i : i + 50]
        sample = policy._input_transform(inp)
        # Pillow may expose read-only arrays. Keep PyTorch's collation buffers writable.
        sample["image"] = {key: value.copy() for key, value in sample["image"].items()}
        samples.append(sample)
    raw = default_collate(samples)

    def move(x):
        return {k: move(v) for k, v in x.items()} if isinstance(x, dict) else x.cuda()

    x = move(raw)
    return Observation.from_dict(x), x["actions"].float()


def rate(step):
    # Match the exact RECAP-4 schedule through 500, then hold its minimum.
    u = min(step, 500)
    return 1e-5 * min(u / 50, 1) * (0.1 + 0.9 * math.cos(math.pi / 2 * max(u - 50, 0) / 450) ** 2)


def update(ddp, policy, data, ix, cond, opt, action, lora, step, keep_batch):
    ddp.train()
    opt.zero_grad(set_to_none=True)
    lr = rate(step)
    for g, f in zip(opt.param_groups, (1.0, 0.5), strict=True):
        g["lr"] = lr * f
    assert len(ix) == len(cond) == BATCH
    assert keep_batch.shape == (BATCH,)
    assert keep_batch.dtype == np.bool_
    active = int(keep_batch.sum())
    assert not (cond & ~keep_batch).any()
    keep = torch.as_tensor(keep_batch, device="cuda")
    diag = torch.zeros(4, device="cuda")
    order = micro_order(world)[rank]
    for j, group in enumerate(order):
        k = group * MICRO
        last = j + 1 == len(order)
        with contextlib.nullcontext() if last else ddp.no_sync():
            labels = cond[k : k + MICRO]
            ob, act = batch(policy, data, ix[k : k + MICRO], labels)
            per = ddp(ob, act).float()
            assert per.shape == (MICRO,)
            allowed = keep[k : k + MICRO]
            selected, loss = masked_objective(per, allowed, active, world)
            loss.backward()
            pos = torch.as_tensor(labels, device="cuda")
            diag += torch.stack(
                (selected.detach().sum(), (selected.detach() * pos).sum(), pos.float().sum(), allowed.float().sum())
            )
    dist.all_reduce(diag)
    if step == 1:
        g = [float(torch.nn.utils.clip_grad_norm_(ps, float("inf"), error_if_nonfinite=True)) for ps in (action, lora)]
        assert min(g) > 0
        if not rank:
            log(gradient_norms=g)
    grad = torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    a, b, c, actual = diag.tolist()
    assert actual == active
    return {
        "loss": a / active,
        "masked": BATCH - active,
        "effective": active,
        "positive_count": int(c),
        "conditioned_loss": b / max(1, c),
        "unconditional_loss": (a - b) / max(1, active - c),
        "grad": float(grad),
        "lr": lr,
    }


@torch.no_grad()
def smoke(policy, data, i):
    policy._model.eval()
    x = obs(data, i)
    plain = policy._input_transform(dict(x))
    pos = policy._input_transform(dict(x, prompt=cfg5.POSITIVE))
    assert not np.array_equal(plain["tokenized_prompt"], pos["tokenized_prompt"])
    assert np.array_equal(plain["state"], pos["state"])
    noise = np.random.default_rng(245).normal(size=(50, 32)).astype("float32")
    outputs = {}
    for scale in (0.0, 1.0, cfg5.DEFAULT_SCALE):
        y = cfg5.guided_policy(policy, scale).infer(
            dict(x, prefix_actions=data.actions[i : i + 5], prefix_delay=5), noise=noise
        )["actions"]
        assert y.shape == (50, 7)
        assert np.isfinite(y).all()
        assert np.max(np.abs(y[:5] - data.actions[i : i + 5])) < 1e-4
        outputs[scale] = y
    control = policy.infer(dict(x, prefix_actions=data.actions[i : i + 5], prefix_delay=5), noise=noise)["actions"]
    assert np.allclose(control, outputs[0.0], rtol=1e-5, atol=1e-6)
    diff = float(np.max(np.abs(outputs[cfg5.DEFAULT_SCALE][5:] - outputs[1.0][5:])))
    assert diff > 1e-7
    if not rank:
        log(
            smoke_cfg_delta=diff,
            plain_len=int(plain["tokenized_prompt_mask"].sum()),
            positive_len=int(pos["tokenized_prompt_mask"].sum()),
        )


def make_ddp(policy, action, lora):
    model = torch.nn.parallel.DistributedDataParallel(
        policy._model, device_ids=[rank], gradient_as_bucket_view=True, find_unused_parameters=True
    )
    opt = torch.optim.AdamW([{"params": action}, {"params": lora}], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    return model, opt


def probe_run():
    _, policy, data, plan, action, lora = init(probe=True)
    ix = plan["indices"][:2, ::2].reshape(2, 4, 2).transpose(1, 0, 2).reshape(-1)
    assert data.demo[ix].all()
    smoke(policy, data, ix[rank * 4])
    ddp, opt = make_ddp(policy, action, lora)
    for i in range(1, 3):
        test_keep = np.ones(BATCH, dtype=bool)
        if i == 2:
            test_keep[[1, 3, 7]] = False
        row = update(ddp, policy, data, ix, np.array([True, False] * 8), opt, action, lora, i, test_keep)
        assert row["effective"] == int(test_keep.sum())
        assert row["positive_count"] == 8
        assert math.isfinite(row["loss"])
        log(probe_rank=rank, step=i, metrics=row, peak=int(torch.cuda.max_memory_allocated()))
    dist.barrier()
    dist.destroy_process_group()


@torch.no_grad()
def evaluate(policy, data, plan, scale):
    policy._model.eval()
    target = cfg5.guided_policy(policy, scale)
    report = {}
    for d in [0, 5]:
        rng = np.random.default_rng(245)
        rows = torch.zeros((108, 11), device="cuda", dtype=torch.float64)
        for j, i in enumerate(plan["starts"]):
            noise = rng.normal(size=(50, 32)).astype("float32")
            if j % world != rank:
                continue
            gt = data.actions[i : i + 50]
            x = obs(data, i)
            if d:
                x.update(prefix_actions=gt[:d], prefix_delay=d)
            pred = target.infer(x, noise=noise)
            y = pred["actions"]
            assert y.shape == (50, 7)
            assert np.isfinite(y).all()
            delta = y[d : d + 15] - gt[d : d + 15]
            pre = float(np.abs(y[:d] - gt[:d]).max()) if d else 0
            assert pre < 1e-4
            rows[j] = torch.tensor(
                [*np.mean(delta**2, axis=0), pre, pred["policy_timing"]["infer_ms"], 1.0, float(data.primary[i])],
                device="cuda",
            )
        dist.all_reduce(rows)
        a = rows.cpu().numpy()
        assert (a[:, 9] == 1).all()
        assert a[:, 10].sum() == 84

        def scores(b):
            return {
                "windows": len(b),
                "xyz_rmse_mm": float(1000 * np.sqrt(b[:, :3].mean())),
                "gripper_rmse": float(np.sqrt(b[:, 6].mean())),
            }

        report[str(d)] = dict(
            **scores(a),
            prefix_max_abs=float(a[:, 7].max()),
            shape=[50, 7],
            starts=plan["starts"].tolist(),
            by_split={"session": scores(a[a[:, 10] > 0]), "legacy": scores(a[a[:, 10] == 0])},
        )
    return report


def recipe(data, plan):
    return {
        "name": "recap6a",
        "press_review": read(ROOT / "summary.json"),
        "algorithm": cfg5.MARKER,
        "config": CONFIG,
        "base_prompt": cfg5.PROMPT,
        "positive_prompt": cfg5.POSITIVE,
        "cfg_scale": cfg5.DEFAULT_SCALE,
        "unconditional_prob": 0.1,
        "positive_only_conditional": True,
        "dropout_seed": DROP_SEED,
        "objective": "Global mean of per-window RTC v2 flow losses on retained windows. Drop all 50-step windows intersecting reviewed hard-press spans. Keep Clean prompts, starts and dropout.",
        "parent": {"path": str(PARENT), "step": 6000, "episodes": 220, "sha256": MODEL, "norm_sha256": NORM},
        "advantages": read(R / "value1/labels.json"),
        "value_step": read(R / "value1/best.json")["step"],
        "value_sha256": VALUE,
        "labels_sha256": LABELS,
        "manifest": MANIFEST,
        "steps": 2000,
        "save": list(STEPS),
        "batch": BATCH,
        "micro": MICRO,
        "world": world,
        "micro_order": [list(m) for m in micro_order(world)],
        "cuda_training_seeds": [42, 43, 44, 45],
        "seed": 42,
        "training": "LoRA rank 16 alpha 32 + action expert, AdamW betas .9 .95 weight decay .01 clip 1",
        "lr": "Match RECAP-4: 50 warmup to 1e-5, cosine to 1e-6 at 500, hold 1e-6 through 2000. LoRA half.",
        "train_episodes": len(np.unique(data.ep[plan["indices"]])),
        "demo_episodes": 220,
        "rollout_episodes": 30,
        "holdout_draws": 0,
        "corrections": 0,
        "tokenizer": TOK,
        "norm_path": NORM_FILE,
        "plan_sha256": sha(ROOT / "plan.npz"),
        "starts_sha256": hashlib.sha256(plan["indices"]).hexdigest(),
        "validation": "9 held-out successful episodes x 12 fixed windows, seed 245, RTC v2 d=0/5, 10 denoising steps, next 15 actions",
    }


def save(step, config, policy, data, plan, opt, history, started):
    dest = OUT / str(step)
    folder = OUT / f".saving-{step}"
    path = folder / "model.safetensors"
    spec = recipe(data, plan)
    if not rank:
        assert not dest.exists()
        folder.mkdir()
        (folder / NORM_FILE).parent.mkdir(parents=True)
        shutil.copyfile(PARENT / NORM_FILE, folder / NORM_FILE)
        dump(folder / "config.json", spec)
        torch.save({"step": step, "optimizer": opt.state_dict(), "history": history}, folder / "optimizer.pt")
        # Keep metadata plain so the unified entry can inspect it with weights_only=True.
        meta = {
            "name": CONFIG,
            "model": {
                k: getattr(config.model, k)
                for k in (
                    "pi05",
                    "action_dim",
                    "action_horizon",
                    "action_loss_dim",
                    "rtc_training_max_delay",
                    "discrete_state_input",
                    "max_token_len",
                )
            },
            "data": {"repo_id": config.data.repo_id, "github_preprocessing": True, "default_prompt": cfg5.PROMPT},
            "pytorch_vlm_lora": dataclasses.asdict(config.pytorch_vlm_lora),
        }
        torch.save(
            {"global_step": step, "config": meta, "recipe": spec, "timestamp": time.time()}, folder / "metadata.pt"
        )
        st.save_model(policy._model, str(path), metadata={"openpi_policy": cfg5.MARKER})
        assert cfg5.resolve_scale(folder, CONFIG, "v2") == cfg5.DEFAULT_SCALE
        st.load_model(policy._model, str(path), strict=True, device="cpu")
        log(strict_reload=step, elapsed=time.monotonic() - started)
        digest = sha(path)
        assert digest != MODEL
    torch.save(torch.cuda.get_rng_state(), (OUT / f"rng-{step}-{rank}.pt"))
    dist.barrier()
    metrics = evaluate(policy, data, plan, cfg5.DEFAULT_SCALE)
    control = evaluate(policy, data, plan, 1.0)
    if not rank:
        part = {k: v[:step] for k, v in plan.items() if k != "starts"}
        npos = int(part["positive"].sum())
        ndrop = int(part["dropped"].sum())
        actual = int(sum(h["positive_count"] for h in history))
        assert actual == npos - ndrop == int(part["conditional"].sum())
        masked = int((~part["loss_keep"]).sum())
        assert masked == sum(h["masked"] for h in history) == spec["press_review"]["checkpoints"][str(step)]["masked"]
        assert sum(h["effective"] for h in history) == step * BATCH - masked
        assert all(np.isfinite(h["loss"]) for h in history)
        assert sha(folder / NORM_FILE) == NORM
        small = {n: sha(folder / n) for n in (NORM_FILE, "config.json", "metadata.pt")}
        mean = float(np.mean([h["loss"] for h in history[-50:]]))
        rec = {
            "step": step,
            "config": CONFIG,
            "algorithm": cfg5.MARKER,
            "parent": spec["parent"],
            "sha256": digest,
            "size": path.stat().st_size,
            "files": small,
            "norm_sha256": NORM,
            "norm_path": NORM_FILE,
            "strict_reload": True,
            "plan_sha256": spec["plan_sha256"],
            "label_sha": LABELS,
            "value_sha256": VALUE,
            "draws": step * BATCH,
            "unique": len(np.unique(part["indices"])),
            "demo": 8 * step,
            "rollout": 8 * step,
            "eligible_positive": npos,
            "dropped": ndrop,
            "positive_prompt": actual,
            "plain_prompt": step * BATCH - actual,
            "masked": masked,
            "effective": step * BATCH - masked,
            "effective_plain": step * BATCH - actual - masked,
            "effective_rollout": 8 * step - masked,
            "press_review_sha256": spec["press_review"]["annotation_sha256"],
            "last50_loss": mean,
            "validation": metrics,
            "validation_scale_1": control,
            "cfg_scale": cfg5.DEFAULT_SCALE,
            "seconds": time.monotonic() - started,
        }
        dump(folder / "receipt.json", rec)
        dump(OUT / "history.json", history)
        checksums = {**small, "receipt.json": sha(folder / "receipt.json"), "model.safetensors": digest}
        (folder / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in checksums.items()))
        (folder / "optimizer.sha256").write_text(sha(folder / "optimizer.pt") + "  optimizer.pt\n")
        folder.rename(dest)
        log(
            accepted=step,
            sha256=digest,
            loss50=mean,
            seconds=rec["seconds"],
            cfg_d5=[metrics["5"]["xyz_rmse_mm"], metrics["5"]["gripper_rmse"]],
            conditioned=actual,
        )
    dist.barrier()


def train(*, resume=False):
    cfg, policy, data, plan, action, lora = init(probe=False)
    spec = recipe(data, plan)
    if not rank:
        if resume:
            assert read(OUT / "recipe.json") == spec
        else:
            OUT.mkdir()
            dump(OUT / "recipe.json", spec)
            shutil.copyfile(ROOT / "plan.npz", OUT / "sampling.npz")
        log(recipe=spec)
    dist.barrier()
    ddp, opt = make_ddp(policy, action, lora)
    history = []
    torch.manual_seed(42 + rank)
    if resume:
        n = max(i for i in STEPS if (OUT / str(i) / "receipt.json").exists())
        folder = OUT / str(n)
        rec = read(folder / "receipt.json")
        assert rec["plan_sha256"] == spec["plan_sha256"]
        assert rec["step"] == n
        assert sha(folder / "model.safetensors") == rec["sha256"]
        assert sha(folder / "optimizer.pt") == (folder / "optimizer.sha256").read_text().split()[0]
        st.load_model(policy._model, str(folder / "model.safetensors"), strict=True, device="cpu")
        state = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True)
        history = state["history"]
        assert len(history) == n < STEPS[-1]
        opt.load_state_dict(state["optimizer"])
        torch.cuda.set_rng_state(torch.load(OUT / f"rng-{n}-{rank}.pt", weights_only=True))
        del state
    dist.barrier()
    t0 = time.monotonic()
    for i in range(len(history) + 1, STEPS[-1] + 1):
        ix = plan["indices"][i - 1]
        cond = plan["conditional"][i - 1]
        row = update(ddp, policy, data, ix, cond, opt, action, lora, i, plan["loss_keep"][i - 1])
        assert row["positive_count"] == int(plan["conditional"][i - 1].sum())
        history.append(row)
        if rank == 0 and (i <= 3 or i % 10 == 0):
            log(
                step=i,
                masked_so_far=sum(h["masked"] for h in history),
                loss=float(np.mean([h["loss"] for h in history[-10:]])),
                lr=row["lr"],
                grad=row["grad"],
                elapsed=time.monotonic() - t0,
                peak_GB=torch.cuda.max_memory_allocated() / 1e9,
            )
        if i in STEPS:
            opt.zero_grad(set_to_none=True)
            save(i, cfg, policy, data, plan, opt, history, t0)
    dist.destroy_process_group()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "probe":
        probe_run()
    elif mode in ("train", "resume"):
        train(resume=mode == "resume")
    else:
        raise ValueError(mode)
