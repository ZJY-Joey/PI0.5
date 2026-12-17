"""Freeze the selected models and a new stratified 100-scene test, before any policy run."""

from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import scenes
from shared import RUN
from shared import digest
from shared import read
from shared import require
from shared import write

HERE = Path(__file__).resolve().parent
RECAP = RUN / "recap_rounds_v2"
FIRST = 90001
N = 100
ORDER = 20261217


def table(p):
    with p.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def models():
    result = read(RECAP / "results.json")
    require(read(RECAP / "status.json")["phase"] == read(RUN / "status.json")["phase"] == "completed", "jobs")
    choices = {}
    for key, step in (("dagger", 6000), ("round1", 500), ("round2", 500)):
        r = result[key]
        require(r["validation"] == result["dagger"]["validation"], "selection cases")

        def score(n):
            m = r["metrics"][n]
            return m["success"], m["lifted"], m["grasped"], -m["aborts"], -int(n)

        src = r["source"]
        require(int(max(r["metrics"], key=score)) == step == r["selected"] == src["step"], "selection")
        path = Path(src["path"])
        require(path.is_relative_to(RUN) and path.name == str(step), "foreign model")
        source = read(path / "sources.json")
        require(source["config"] == src["config"], "wrong config")
        norm = digest(path / "assets/yellow_v5/train/norm_stats.json")
        require(norm == source["norm_sha256"], "norm")
        if key != "dagger":
            require(
                source["parent_sha256"] == choices["dagger"]["sha256"] and source["parent_step"] == 6000,
                "wrong RECAP parent",
            )
            require(norm == choices["dagger"]["norm_sha256"], "normalization drift")
        choices[key] = dict(**src, norm_sha256=norm, selection=r["metrics"][str(step)])
    with ThreadPoolExecutor(3) as pool:
        for src, actual in zip(
            choices.values(),
            pool.map(digest, [Path(s["path"]) / "model.safetensors" for s in choices.values()]),
            strict=True,
        ):
            require(actual == src["sha256"], "bad model hash")
    return choices


def build_set():
    base = table(RECAP / "starts/splits.csv") + table(RUN / "starts/splits.csv")
    old_seeds = {int(r["scene_seed"]) for r in base}
    old_noise = {int(r["policy_seed"]) for r in base}
    old_hashes = {r["sha256"] for r in base}
    old_poses = {tuple(float(r[k]) for k in ("block_x_mm", "block_y_mm", "block_yaw_deg")) for r in base}
    directory = HERE / "starts"
    if not directory.exists():
        with TemporaryDirectory(dir=HERE) as temp:
            scenes.folder = Path(temp) / "starts"
            scenes.folder.mkdir()
            scenes.registry = scenes.folder / "splits.csv"
            with scenes.registry.open("w", encoding="utf-8-sig", newline="") as fp:
                csv.writer(fp).writerow(base[0].keys())
            scenes.ensure(FIRST, FIRST + N - 1)
            rows = table(scenes.registry)
            for row in rows:
                old = row["case_id"]
                row["case_id"] = "H" + old[1:]
                row["use"] = "独立配对测试"
                (scenes.folder / f"{old}.npz").rename(scenes.folder / (row["case_id"] + ".npz"))
            with scenes.registry.open("w", encoding="utf-8-sig", newline="") as fp:
                w = csv.DictWriter(fp, fieldnames=list(base[0]))
                w.writeheader()
                w.writerows(rows)
            scenes.folder.rename(directory)
    rows = table(directory / "splits.csv")
    scenes.folder = directory
    scenes.validate(rows)
    require(len(rows) == N and [r["case_id"] for r in rows] == [f"H{i}" for i in range(FIRST, FIRST + N)], "test IDs")
    for row in rows:
        require(int(row["scene_seed"]) not in old_seeds and int(row["policy_seed"]) not in old_noise, "seed reuse")
        require(
            row["sha256"] not in old_hashes
            and tuple(float(row[k]) for k in ("block_x_mm", "block_y_mm", "block_yaw_deg")) not in old_poses,
            "pose reuse",
        )
    counts = {k: sum(r["sampling_branch"] == k for r in rows) for k in ("near", "wide")}
    require(counts == {"near": 50, "wide": 50}, "wrong strata")
    ids = [r["case_id"] for r in rows]
    random.Random(ORDER).shuffle(ids)
    return dict(
        ids=ids,
        order_seed=ORDER,
        strata=counts,
        excluded_registry_seeds=len(old_seeds),
        registry_sha256=digest(directory / "splits.csv"),
    )


if __name__ == "__main__":
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "" and not (HERE / "plan.json").exists(), "stage")
    test = build_set()
    print("Held out", test["strata"], test["registry_sha256"], flush=True)
    test["models"] = models()
    test.update(
        max_steps=900,
        fps=30,
        execute_steps=20,
        rtc_delay=5,
        denoise_steps=10,
        start="home",
        include_control_aborts=True,
        expert_intervention=False,
    )
    write(HERE / "plan.json", test)
    print("Frozen", test["models"], flush=True)
