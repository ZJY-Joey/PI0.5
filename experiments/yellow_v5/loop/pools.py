"""Build one immutable training pool per source policy, plus a disjoint autonomous index."""

from collections import Counter
import csv
import os
from pathlib import Path
import tempfile

from cadence import through
import cases
import numpy as np
from quota import require_quota
from quota import selected_branch
from shared import M4
from shared import ROOT
from shared import RUN
from shared import digest
from shared import model_hash
from shared import read
from shared import require
from shared import split_cases
from shared import write


def inspect_source(step, group, i, epoch):
    scene, sample, sha, seed = cases.loadcase(group, i)
    folder = ROOT / str(step) / "recap" / group / scene.stem
    meta, stats, proof = [read(folder / f"{key}.json") for key in ("metadata", "summary", "verification")]
    require(
        meta["model_sha256"] == model_hash(step)
        and meta["scene_sha256"] == sha
        and meta["scene_id"] == scene.stem
        and meta["split"] == group
        and meta["global_step"] == step
        and meta["seed"] == seed + 10_000_000 * epoch
        and meta["policy_branch"] == "autonomous"
        and meta["dagger_train_allowed"] is False
        and proof["verified"]
        and stats["executed_steps"] == proof["steps"]
        and meta["scenario_seed"] == int(sample["seed"])
        and meta["friction"] == sample["friction"],
        "rollout identity",
    )
    for f in ("metadata.json", "summary.json", "trajectory.npz", "chunks.jsonl", "records.jsonl"):
        require(digest(folder / f) == proof["sha256"][f], "rollout hash mismatch: " + f)
    return {
        "case": scene.stem,
        "path": str(folder.relative_to(RUN)),
        "split": {"D": "train", "V": "val", "H": "test"}[group],
        "length": proof["steps"],
        "success": stats["success"],
        "lifted": stats["first_lift_s"] is not None,
        "grasped": stats["first_grasp_s"] is not None,
        "terminal": stats["terminal_reason"],
        "model_id": meta["model_id"],
        "model_sha256": meta["model_sha256"],
        "seed": meta["seed"],
        "scene_sha256": sha,
        "scene_seed": meta["scenario_seed"],
        "trajectory_sha256": proof["sha256"]["trajectory.npz"],
        "usable_for_value": stats["terminal_reason"] != "control_abort" and proof["steps"] >= 50,
    }


def index(step, group):
    folder = ROOT / str(step)
    rows = [inspect_source(step, group, i, e) for i, e in split_cases(step, group)]
    require(len({r["scene_sha256"] for r in rows}) == len(rows), "duplicate starts")
    counts = {
        "n": len(rows),
        "lifted": sum(r["lifted"] for r in rows),
        "success": sum(r["success"] for r in rows),
        "grasped": sum(r["grasped"] for r in rows),
        "abort": sum(r["terminal"] == "control_abort" for r in rows),
    }
    write(folder / "recap" / f"{group}.json", {"step": step, "group": group, "counts": counts, "episodes": rows})
    print("AUTONOMOUS", step, group, counts)
    return rows


def build_pool(step, rows, out):
    require(rows and all(r["split"] == "train" for r in rows), "only D data")
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        path = Path(td) / "pool"
        cache = path / "cache"
        cache.mkdir(parents=True)
        manifest, starts, coverage = [], [], Counter()
        norm = read(M4 / "assets/yellow_v4_mix/train/norm_stats.json")["norm_stats"]
        for src in rows:
            key = src["case"]
            d = selected_branch(ROOT / str(step), key)
            branch = read(d / "branch.json")
            if "row" not in branch:
                coverage[branch["reason"]] += 1
                continue
            r = branch["row"]
            require(
                not src["success"]
                and src["terminal"] == "timeout"
                and r["case"] == key
                and key.startswith("D")
                and r["model_sha256"] == src["model_sha256"]
                and r["scene_sha256"] == src["scene_sha256"]
                and r["policy_seed"] == src["seed"]
                and r["approved"]
                and r["train_allowed"]
                and r["stable_s"] >= 0.25
                and r["replay_stable_s"] >= 0.25
                and r["block_wall_s"] <= 0.001
                and r["jaw_wall_s"] == 0
                and r["entry_error"] < 1e-5
                and r["entry_pixel_mae"] <= 0.5,
                f"invalid branch {key}",
            )
            require(r["snapshot_sha256"] == digest(RUN / src["path"] / "snapshots.npz"), "wrong snapshot")
            for extension, name, field in [
                ("npy", "images.npy", "images_sha256"),
                ("npz", "data.npz", "arrays_sha256"),
            ]:
                require(digest(d / name) == r[field], f"bad expert checksum {key}")
                os.link(d / name, cache / (r["name"] + "." + extension))
            with np.load(d / "data.npz") as z:
                for field in ("state", "actions"):
                    a = z[field]
                    q = norm[field]
                    outside = (a < q["q01"]) | (a > q["q99"])
                    coverage[field + "_outside_xy"] += int(outside[:, :2].any(axis=1).sum())
                    coverage[field + "_outside_grip"] += int(outside[:, 6].sum())
                require(
                    bool(branch["starts"])
                    and len(set(branch["starts"])) == len(branch["starts"])
                    and z["phase"].shape == (r["length"],)
                    and all(j + 50 <= r["length"] and j >= 0 for j in branch["starts"]),
                    "incomplete expert-only targets",
                )
            coverage["frames"] += r["length"]
            coverage[r["stage"]] += 1
            manifest.append(r)
            starts.extend((r["name"], j) for j in branch["starts"])
        write(path / "manifest.json", manifest)
        with (path / "starts.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "local_start"])
            w.writerows(starts)
        info = {
            "step": step,
            "model_sha256": model_hash(step),
            "manifest": digest(path / "manifest.json"),
            "starts": digest(path / "starts.csv"),
            "accepted": len(manifest),
            "windows": len(starts),
            "coverage": dict(coverage),
        }
        write(path / "info.json", info)
        if out.exists():
            require(read(out / "info.json") == info, "pool has changed")
        else:
            path.rename(out)
        print("EXPERT", info)
        return info


def aggregate(step):
    rows = index(step, "D")
    val = index(step, "V")
    require(not {r["scene_sha256"] for r in rows} & {r["scene_sha256"] for r in val}, "D and V overlap")
    require(not {r["scene_seed"] for r in rows} & {r["scene_seed"] for r in val}, "D and V identical seeds")
    root = ROOT / str(step)
    current = build_pool(step, rows, root / "pool")
    quota = require_quota(step, read(root / "pool" / "manifest.json"))
    require(quota["accepted"] == current["accepted"], "incorrect training count")
    write(root / "quota.json", quota)
    chain = [read(ROOT / str(s) / "pool" / "info.json") for s in through(step)]
    require(sum(s["windows"] for s in chain) > 0, "empty expert pool")
    write(root / "chain.json", chain)
    return current


if __name__ == "__main__":
    import sys

    aggregate(int(sys.argv[1]))
