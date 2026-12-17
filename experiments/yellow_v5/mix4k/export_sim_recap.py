"""Convert the unassisted simulation archive for the offline value loader, never touch H."""

import argparse
import hashlib
from pathlib import Path

from cadence import STEPS
import numpy as np
from openpi.training.recap import new_directory
from openpi.training.recap.prepare import check_split
from shared import ROOT
from shared import RUN
from shared import digest
from shared import read
from shared import require
from shared import write


def convert(row, cache):
    source = RUN / row["path"]
    m = read(source / "metadata.json")
    require(
        m["policy_branch"] == "autonomous"
        and m["split"] in ("D", "V")
        and m["fps"] == 30
        and m["scene_id"] == row["case"]
        and row["split"] == {"D": "train", "V": "val"}[m["split"]]
        and m["model_sha256"] == row["model_sha256"]
        and row["usable_for_value"],
        "not a training/validation autonomy",
    )
    require(digest(source / "trajectory.npz") == row["trajectory_sha256"], "changed trajectory")
    name = f"sim_{row['model_id']}_{row['case']}"
    n = row["length"]
    image = cache / f"{name}.npy"
    data = cache / f"{name}.npz"
    with np.load(source / "trajectory.npz", allow_pickle=False) as z:
        # The last observation has no action. Retain it in the archive only.
        a = z["actions"]
        states = z["state"][:-1]
        require(a.shape == states.shape == (n, 7) and a.dtype == states.dtype == np.float32, "bad state/action pair")
        rgb = np.lib.format.open_memmap(image, mode="w+", dtype=np.uint8, shape=(n, 2, 168, 224, 3))
        for i, key in enumerate(("image", "wrist_image")):
            rgb[:, i] = z[key][:-1]
        rgb.flush()
        del rgb
        np.savez(data, state=states, actions=a, human=np.zeros(n, dtype=bool))
    return {
        **row,
        "name": name,
        "kind": "rollout",
        "domain": "mujoco",
        "assisted": False,
        "interventions": 0,
        "terminal_reason": row["terminal"],
        "corrections_approved": False,
        "applied_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        "arrays_sha256": digest(data),
        "images_sha256": digest(image),
    }


def export(rows, target):
    with new_directory(target) as stage:
        cache = stage / "cache"
        cache.mkdir()
        manifest = [convert(r, cache) for r in rows if r["usable_for_value"]]
        require(len({r["name"] for r in manifest}) == len(manifest), "duplicate rollouts")
        check_split(manifest)
        write(stage / "manifest.json", manifest)
        print("Prepared", len(manifest), "autonomous rollouts from", len(rows), "complete records")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("steps", type=int, nargs="+", choices=STEPS)
    args = parser.parse_args()
    episodes = []
    for step in sorted(set(args.steps)):
        for group in ("D", "V"):
            episodes.extend(read(ROOT / str(step) / "recap" / f"{group}.json")["episodes"])
    export(episodes, args.target)
