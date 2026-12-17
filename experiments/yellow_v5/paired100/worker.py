"""Run only autonomous closed-loop trials. A failed policy trial is a result, never a retry."""

import fcntl
import hashlib
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cases
import mujoco
import numpy as np
import rollout
from shared import digest
from shared import read
from shared import require
from shared import write
import torch
import verify

HERE = Path(__file__).resolve().parent
cases.HERE = HERE


def summarize(out, case, model, src, hh, noise, fps):
    s = read(out / "summary.json")
    terminal = s["terminal_reason"]
    require(
        terminal in ("success", "timeout", "control_abort") and (terminal == "success") == s["success"],
        "terminal reason",
    )
    require(terminal != "timeout" or s["executed_steps"] == 900, "unexpected timeout")
    if s["success"]:
        require(s["first_lift_s"] is not None and s["stable_in_target_s"] >= 0.25, "incomplete success")
    with np.load(out / "trajectory.npz", allow_pickle=False) as arrays:
        obs = hashlib.sha256()
        for name in ("image", "wrist_image", "state"):
            obs.update(arrays[name][0].tobytes())
    lift = s["first_lift_s"]
    distances = []
    if lift is not None:
        with (out / "records.jsonl").open() as f:
            import json

            for r in map(json.loads, f):
                if r["next_sim_time_s"] >= lift:
                    distances.append(math.hypot(*r["offset_from_cell_center_mm"]))
    closest = min(distances, default=None)
    if s["success"]:
        stage = "success"
    elif terminal == "control_abort":
        stage = "control_abort"
    elif s["first_grasp_s"] is None:
        stage = "no_grasp"
    elif lift is None:
        stage = "no_lift"
    elif closest is None or closest > 20:
        stage = "not_near"
    else:
        stage = "not_seated"
    return dict(
        case=case,
        model=model,
        checkpoint=src["id"],
        policy_hash=src["sha256"],
        seed=noise,
        scene_hash=hh,
        first_observation=obs.hexdigest(),
        terminal=terminal,
        stage=stage,
        grasp=s["first_grasp_s"] is not None,
        lift=lift is not None,
        success=s["success"],
        grasp_s=s["first_grasp_s"],
        lift_s=lift,
        steps=s["executed_steps"],
        duration_s=s["executed_steps"] / fps,
        error=s["error"],
        closest_mm=closest,
        block_wall_s=s["block_wall_contact_s"],
        jaw_wall_s=s["jaw_wall_contact_s"],
        stable_s=s["stable_in_target_s"],
    )


def run_one(plan, model, case, folder, device):
    src = plan["models"][model]
    scene, sample, hh, noise = cases.loadcase("H", int(case[1:]))
    require(scene.stem == case and scene.parent == HERE / "starts", "wrong test start")
    ident = dict(
        model_id=src["id"],
        model_sha256=src["sha256"],
        scene_sha256=hh,
        scene_id=case,
        global_step=src["step"],
        split="test",
        policy_branch="autonomous",
        dagger_train_allowed=False,
        recap_train_allowed=False,
        mujoco_version=mujoco.__version__,
        physical_card=device,
    )
    target = folder / case
    print("BEGIN", model, case, noise, flush=True)
    with TemporaryDirectory(dir=folder) as temp:
        out = Path(temp) / "trial"
        args = SimpleNamespace(
            start=plan["start"],
            source="policy",
            sample=scene,
            config=src["config"],
            checkpoint=Path(src["path"]),
            max_steps=plan["max_steps"],
            out=out,
            device="cuda",
            threads=3,
            execute_steps=plan["execute_steps"],
            rtc_delay=plan["rtc_delay"],
            denoise_steps=plan["denoise_steps"],
            seed=noise,
        )
        rollout.run(args, sample)
        meta = read(out / "metadata.json")
        require(
            meta["fps"] == plan["fps"] and meta["seed"] == noise and meta["scenario_seed"] == int(sample["seed"]),
            "start mismatch",
        )
        write(out / "metadata.json", {**meta, **ident})
        proof = verify.verify(out)
        result = summarize(out, case, model, src, hh, noise, plan["fps"])
        require(
            proof["verified"] and proof["steps"] == result["steps"] and proof["source"] == "policy", "rollout integrity"
        )
        write(out / "result.json", result)
        proof["sha256"] = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
        write(out / "verification.json", proof)
        out.rename(target)
    print("VERIFIED", model, case, result["terminal"], result["stage"], flush=True)


def main(model, device):
    from openpi.training.config import get_config

    require(mujoco.__version__ == "3.5.0" and __debug__, "environment")
    require(
        device in (4, 5, 6, 7) and os.environ["CUDA_VISIBLE_DEVICES"] == str(device) and torch.cuda.device_count() == 1,
        "device",
    )
    plan = read(HERE / "plan.json")
    require(digest(HERE / "starts/splits.csv") == plan["registry_sha256"], "changed registry")
    src = plan["models"][model]
    require(bool(get_config(src["config"]).data.advantage_conditioned) == (model != "dagger"), "policy prompt")
    torch.manual_seed(2026121522)
    folder = HERE / "trials" / model
    folder.mkdir(parents=True, exist_ok=True)
    lockdir = HERE / "locks" / model
    lockdir.mkdir(parents=True, exist_ok=True)
    if all((folder / key / "verification.json").exists() for key in plan["ids"]):
        return
    policy = rollout.load_policy(src["config"], Path(src["path"]), "cuda", 10, 3)
    require(
        not policy._model.training and sum(k.endswith(".up.weight") for k in policy._model.state_dict()) == 235, "model"
    )
    for case in plan["ids"]:
        if (folder / case / "verification.json").exists():
            continue
        with (lockdir / case).open("a") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not (folder / case / "verification.json").exists():
                run_one(plan, model, case, folder, device)
    print("FINISHED", model, device, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
