"""Extend the V4 scene registry with new D-only physical starts, never using V/H scenes."""

from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from expert import build
from expert import sample
from generate import check_trajectory
import numpy as np
from sampling import pose_limits
from shared import RUN
from shared import digest
from shared import require

model = lru_cache(maxsize=1)(build)
folder = RUN / "starts"
registry = folder / "splits.csv"


def generate(item):
    i, out = item
    m = model()
    # The V4 setup reserves 1,000 seed values per placement, even/odd wide/near.
    seed0 = 310000000 + i * 1000
    for seed in range(seed0, seed0 + 1000):
        rng = np.random.default_rng(seed)
        rng.uniform(-0.07, 0.07, 2)
        rng.uniform(-10, 10)
        if (rng.random() < 0.5) != (i % 2 == 1):
            continue
        try:
            lim, yaw = pose_limits(1050)
            x = sample(m, seed, "direct", translation=lim, yaw_deg=yaw)
            check_trajectory(x)
        except ValueError:
            continue
        mu = [float(m.geom(f"field_{side}_tip_grip").friction[0]) for side in ("left", "right")]
        case = f"D{i:03d}"
        dest = out / f"{case}.npz"
        np.savez_compressed(dest, q=x["q"][:1], seed=seed, tray=x["tray"], friction=mu)
        return [
            case,
            "回流训练",
            seed,
            seed + 700000000,
            "near" if i % 2 else "wide",
            *np.round(x["q"][0, 12:14] * 1000, 3),
            round(float(x["block_yaw_deg"]), 3),
            *np.round(x["local_shift_mm"], 3),
            *mu,
            digest(dest),
        ]
    raise ValueError(f"No physically feasible start in D{i}")


def validate(rows):
    require(len({r["case_id"] for r in rows}) == len(rows), "case id collision")
    require(len({r["sha256"] for r in rows}) == len(rows), "duplicate scene")
    require(
        len({tuple(float(r[k]) for k in ("block_x_mm", "block_y_mm", "block_yaw_deg")) for r in rows}) == len(rows),
        "duplicate block pose",
    )
    seeds = {int(r["scene_seed"]) for r in rows}
    require(len(seeds) == len(rows) and len({int(r["policy_seed"]) for r in rows}) == len(rows), "duplicate seed")
    with (Path(os.environ["YELLOW_ROOT"]) / "quality.csv").open() as f:
        old = {int(r["seed"]) for r in csv.DictReader(f)}
    with (RUN / "screen.csv").open() as f:
        old.update(int(r["scene_seed"]) for r in csv.DictReader(f))
    require(not seeds & old, "overlap with V4 archive")
    for row in rows:
        require(digest(folder / (row["case_id"] + ".npz")) == row["sha256"], "scene file changed")


def ensure(first, last):
    with registry.open(encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        keys = reader.fieldnames
        rows = list(reader)
    validate(rows)
    existing = {r["case_id"] for r in rows}
    needed = [i for i in range(first, last + 1) if f"D{i:03d}" not in existing]
    require(1 <= first <= last <= 99999, "D id outside its seed namespace")
    if not needed:
        return
    with TemporaryDirectory(dir=folder) as name:
        tmp = Path(name)
        with ProcessPoolExecutor(max_workers=min(10, len(needed))) as workers:
            new = list(workers.map(generate, [(i, tmp) for i in needed]))
        for row in new:
            origin = tmp / f"{row[0]}.npz"
            origin.replace(folder / origin.name)
            rows.append(dict(zip(keys, row, strict=True)))
        validate(rows)
        with (tmp / registry.name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        (tmp / registry.name).replace(registry)
    print(
        "Added", len(needed), "new feasible D scenes, registry size", len(rows), "sha256", digest(registry), flush=True
    )


if __name__ == "__main__":
    ensure(int(sys.argv[1]), int(sys.argv[2]))
