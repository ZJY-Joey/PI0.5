"""Uninterrupted closed-loop policy branch. Capture pre-action MuJoCo states for D only."""

import contextlib
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import cases
import mujoco
import numpy as np
import rollout
from shared import BASE
from shared import CFG
from shared import ROOT
from shared import checkpoint
from shared import digest
from shared import model_hash
from shared import read
from shared import require
from shared import split_cases
from shared import write
import torch
import verify


class Capture(rollout.Workcell):
    def step(self, desired, tick):
        if tick % 10 == 0:
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mujoco.mj_stateSize(self.model, spec))
            mujoco.mj_getState(self.model, self.data, state, spec)
            self.buffer.append((tick, state, self.joint_target.copy(), self.substeps, self.data.qpos.copy()))
        return super().step(desired, tick)


def collect(step, rank, groups):
    config = BASE if step == 4000 else CFG
    ckpt, sha = checkpoint(step), model_hash(step)
    require(os.environ["CUDA_VISIBLE_DEVICES"] == str(4 + rank) and torch.cuda.device_count() == 1, "device")
    require(mujoco.__version__ == "3.5.0" and __debug__, "MuJoCo version or disabled assertions")
    torch.manual_seed(2026121522)
    policy = rollout.load_policy(config, ckpt, "cuda", 10, 3)
    require(
        not policy._model.training and sum(k.endswith(".up.weight") for k in policy._model.state_dict()) == 235,  # noqa: SLF001
        "policy",
    )
    todo = [(g, i, epoch) for g in groups for i, epoch in split_cases(step, g)[rank::4]]
    todo = todo[int(os.getenv("WORKER", "0")) :: int(os.getenv("WORKERS", "1"))]
    for group, idx, epoch in todo:
        scene, sample, scene_hash, noise = cases.loadcase(group, idx)
        noise += 10_000_000 * epoch
        folder = ROOT / str(step) / "recap" / group
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / scene.stem
        ident = {
            "model_id": f"mix4k_{step}",
            "model_sha256": sha,
            "scene_sha256": scene_hash,
            "scene_id": scene.stem,
            "split": group,
            "seed": noise,
            "config": config,
            "global_step": step,
            "policy_branch": "autonomous",
            "dagger_train_allowed": False,
            "mujoco_version": mujoco.__version__,
            "device_name": torch.cuda.get_device_name(0),
        }
        if target.exists():
            meta = read(target / "metadata.json")
            require(
                all(meta[k] == v for k, v in ident.items()) and read(target / "verification.json")["verified"],
                "stale rollout",
            )
            continue
        print("BEGIN", step, rank, scene.stem, noise, flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            out = folder / temp / "trial"
            args = SimpleNamespace(
                start="home",
                source="policy",
                sample=scene,
                config=config,
                checkpoint=ckpt,
                max_steps=900,
                out=out,
                device="cuda",
                threads=3,
                execute_steps=20,
                rtc_delay=5,
                denoise_steps=10,
                seed=noise,
            )
            with contextlib.ExitStack() as stack:
                if group == "D":
                    Capture.buffer = []
                    stack.enter_context(patch.object(rollout, "Workcell", Capture))
                rollout.run(args, sample)
            write(out / "metadata.json", {**read(out / "metadata.json"), **ident})
            if group == "D":
                ticks, state, targets, substeps, qpos = zip(*Capture.buffer, strict=True)
                np.savez_compressed(
                    out / "snapshots.npz",
                    ticks=ticks,
                    state=state,
                    joint_target=targets,
                    substeps=substeps,
                    qpos=qpos,
                    seed=sample["seed"],
                    tray=sample["tray"],
                )
            proof = verify.verify(out)
            proof["sha256"] = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
            write(out / "verification.json", proof)
            out.rename(target)
            print("VERIFIED", step, scene.stem, proof["terminal_reason"], read(target / "summary.json")["wall_seconds"])
    print("FINISHED", step, rank, groups)


if __name__ == "__main__":
    collect(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
