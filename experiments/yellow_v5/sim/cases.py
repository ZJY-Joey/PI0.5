"""Load a registered V5 scene and check its physical and policy seeds."""

import csv
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def loadcase(group, num):
    assert group in ("D", "V", "H")
    key = f"{group}{num:03d}"
    row = next(
        r for r in csv.DictReader((HERE / "starts/splits.csv").open(encoding="utf-8-sig")) if r["case_id"] == key
    )
    route = HERE / "starts" / f"{key}.npz"
    friction = {side: float(row["friction_" + side]) for side in ["left", "right"]}
    digest = row["sha256"]
    assert hashlib.sha256(route.read_bytes()).hexdigest() == digest
    with np.load(route) as z:
        assert int(z["seed"]) == int(row["scene_seed"])
        sample = dict(q=z["q"][:1], tray=z["tray"], seed=z["seed"], friction=friction)
    return route, sample, digest, int(row["policy_seed"])
