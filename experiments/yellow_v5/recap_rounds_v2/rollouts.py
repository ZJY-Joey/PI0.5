"""Autonomous MuJoCo data for RECAP, with an isolated scene registry and no expert rescue."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from openpi.training.recap import new_directory
from shared import N_V
from shared import RUN
from shared import digest
from shared import read
from shared import require
from shared import write

BASE = Path(__file__).resolve().parent
POLICY = "pi05_ur10e_yellow_v5_recap"
CARDS = (4, 5, 6, 7)


def setup_starts(first, last):
    import scenes  # noqa: PLC0415

    folder = BASE / "starts"
    if not folder.exists():
        with new_directory(folder) as temp:
            for path in (RUN / "starts").glob("*.npz"):
                shutil.copyfile(path, temp / path.name)
            shutil.copyfile(RUN / "starts/splits.csv", temp / "splits.csv")
    scenes.folder = folder
    scenes.registry = folder / "splits.csv"
    scenes.ensure(first, last)


def protected_json(path, document):
    if path.is_file():
        require(read(path) == document, f"frozen input changed at {path}")
    else:
        write(path, document)


def record(folder, source, group, number, device="cuda"):
    import cases  # noqa: PLC0415
    import rollout  # noqa: PLC0415
    import verify  # noqa: PLC0415

    require(group in ("D", "V"), "only training and validation cases allowed")
    case = f"{group}{number:03d}"
    cases.HERE = BASE
    scene, sample, scene_hash, noise = cases.loadcase(group, number)
    target = folder / case
    ident = {
        "model_id": source["id"],
        "model_sha256": source["sha256"],
        "scene_sha256": scene_hash,
        "scene_id": case,
        "split": group,
        "global_step": source["step"],
        "policy_branch": "autonomous",
        "dagger_train_allowed": False,
    }
    if target.exists():
        prior = read(target / "metadata.json")
        require(all(prior.get(k) == v for k, v in ident.items()), "stale rollout")
        return inspect(target, source, group)
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp) / "trial"
        args = SimpleNamespace(
            start="home",
            source="policy",
            sample=scene,
            config=source["config"],
            checkpoint=Path(source["path"]),
            out=out,
            device=device,
            max_steps=900,
            execute_steps=20,
            rtc_delay=5,
            denoise_steps=10,
            seed=noise,
            threads=3,
        )
        rollout.run(args, sample)
        write(out / "metadata.json", {**read(out / "metadata.json"), **ident})
        proof = verify.verify(out)
        proof["sha256"] = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
        write(out / "verification.json", proof)
        out.rename(target)
    return inspect(target, source, group)


def inspect(folder, source, group):
    proof = read(folder / "verification.json")
    for f in ("metadata.json", "summary.json", "trajectory.npz"):
        require(digest(folder / f) == proof["sha256"][f], f"changed {folder}/{f}")
    m = read(folder / "metadata.json")
    s = read(folder / "summary.json")
    n = s["executed_steps"]
    reason = s["terminal_reason"]
    require(
        proof["verified"]
        and proof["source"] == m["action_source"] == "policy"
        and m["policy_branch"] == "autonomous"
        and m["config"] == source["config"]
        and m["model_id"] == source["id"]
        and m["model_sha256"] == source["sha256"]
        and m["checkpoint"] == source["path"]
        and m["scene_id"] == folder.name
        and m["split"] == group
        and group in ("D", "V")
        and m["scene_sha256"] == digest(BASE / "starts" / f"{folder.name}.npz")
        and proof["steps"] == n
        and 0 < n <= 900
        and reason == proof["terminal_reason"]
        and reason in ("success", "timeout", "control_abort")
        and (reason == "success") == s["success"]
        and (reason != "timeout" or n == 900),
        f"invalid policy recording {folder}",
    )
    return {
        "case": folder.name,
        "path": str(folder.relative_to(RUN)),
        "split": {"D": "train", "V": "val"}[group],
        "length": n,
        "success": s["success"],
        "grasped": s["first_grasp_s"] is not None,
        "lifted": s["first_lift_s"] is not None,
        "terminal": reason,
        "model_id": source["id"],
        "model_sha256": source["sha256"],
        "seed": m["seed"],
        "scene_seed": m["scenario_seed"],
        "scene_sha256": m["scene_sha256"],
        "trajectory_sha256": proof["sha256"]["trajectory.npz"],
        "usable_for_value": reason != "control_abort" and n >= 50,
    }


def worker(plan_path, slot):
    import mujoco  # noqa: PLC0415
    import torch  # noqa: PLC0415

    plan = read(plan_path)
    require(__debug__ and mujoco.__version__ == "3.5.0", "simulation environment mismatch")
    require(torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == str(CARDS[slot % 4]), "wrong PPU")
    torch.manual_seed(2026121522)
    for number in range(plan["first"] + slot, plan["last"] + 1, plan["workers"]):
        row = record(plan_path.parent / plan["group"], plan["source"], plan["group"], number)
        print("verified", row["case"], row["terminal"], flush=True)


def launch_worker(plan_path, slot):
    device = CARDS[slot % 4]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), LP_NUM_THREADS="4")
    time.sleep(8 * (slot // 4))
    with (plan_path.parent / f"worker-{slot}.log").open("a") as stream:
        for attempt in range(3):
            result = subprocess.run(
                [sys.executable, "-B", "-u", __file__, str(plan_path), str(slot)],
                env=env,
                cwd=RUN / "sim",
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if result.returncode == 0:
                return
            print(f"worker {slot} exit {result.returncode}, attempt {attempt + 1}", file=stream, flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"collection worker failed, see {stream.name}")


def gather(name, source, group, first, count):
    require(group in ("D", "V") and (group != "V" or (first, count) == (1, N_V)), "wrong split")
    folder = BASE / "collection" / name
    folder.mkdir(parents=True, exist_ok=True)
    protected_json(folder / "source.json", {"source": source, "group": group, "first": first, "count": count})
    accepted = []
    rows = []
    while len(accepted) < count:
        start = first + len(rows)
        end = start + count - len(accepted) - 1
        require(end < first + count + 1000, "too many unusable simulations")
        if group == "D":
            setup_starts(start, end)
        slots = min(end - start + 1, 20 if group == "D" else 8)
        plan = folder / f"plan-{start}.json"
        protected_json(plan, {"source": source, "group": group, "first": start, "last": end, "workers": slots})
        paths = [folder / group / f"{group}{i:03d}" for i in range(start, end + 1)]
        if not all((p / "verification.json").is_file() for p in paths):
            print("launch", name, start, end, "workers", slots, flush=True)
            with ThreadPoolExecutor(max_workers=slots) as pool:
                list(pool.map(lambda i, plan=plan: launch_worker(plan, i), range(slots)))
        for path in paths:
            item = inspect(path, source, group)
            rows.append(item)
            if group == "V" or item["usable_for_value"]:
                accepted.append(item)
    require(len(accepted) == count and len({r["scene_sha256"] for r in rows}) == len(rows), "bad scene quota")
    protected_json(folder / "episodes.json", rows)
    return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("slot", type=int)
    args = parser.parse_args()
    worker(args.plan, args.slot)
