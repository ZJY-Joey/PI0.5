"""Read a completed collection on MYK. Check the exact loader and autonomous split without updating any weights."""

from collections import Counter
import sys

from cadence import STEPS
from cadence import after
from cadence import before
import numpy as np
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import model_hash
from shared import read
from shared import require
from shared import write
from train import Round
from train import cfg_for
from train import merged_pool


def verify(step):
    root = ROOT / str(step)
    require(step in STEPS[1:] and (root / "DV.done").exists(), "collection is not finished")
    q = read(root / "quota.json")
    stage = Round(step)
    next_step = after(step) if step < STEPS[-1] else None
    pool = merged_pool(step, stage.chain)
    require(len(pool.families) == q["total"], "incorrect family count")
    ids = [ep for group in pool.families for ep in group]
    require(sorted(ids) == list(range(len(pool.episodes))), "misassigned branch")
    require(
        read(checkpoint(step) / "sources.json").get("recovery_pools", []) == pool.revisions[:-1],
        "branch history mismatch",
    )
    for ep in ids:
        t = pool.choices[ep][0][0]
        sample = pool.sample(ep, t)
        require(
            sample["actions"].shape == (50, 7)
            and sample["image"].shape == (224, 224, 3)
            and sample["wrist_image"].shape == (224, 224, 3)
            and np.isfinite(sample["actions"]).all(),
            "missing data",
        )
    d, v = [read(root / f"recap/{g}.json")["episodes"] for g in ("D", "V")]
    prev = {r["case"]: r for r in read(ROOT / str(before(step)) / "recap/V.json")["episodes"]}
    require(len(d) == q["attempted"] and len(v) == len(prev) == 16, "incorrect split sizes")
    require(not {x["scene_sha256"] for x in d}.intersection(x["scene_sha256"] for x in v), "split overlap")
    keys = ("scene_sha256", "scene_seed", "seed")
    require(all(all(r[k] == prev[r["case"]][k] for k in keys) for r in v), "validation split drift")
    primary = {r["case"]: r for r in read(root / "pool/manifest.json")}
    active = []
    for r in d + v:
        m = read(RUN / r["path"] / "metadata.json")
        require(
            m["model_sha256"] == model_hash(step)
            and m["policy_branch"] == "autonomous"
            and m["dagger_train_allowed"] is False
            and not ((r["success"] or r["split"] == "val") and r["case"] in primary),
            "autonomous trajectory contamination",
        )
        if r["case"] in primary:
            require(
                r["terminal"] == "timeout" and primary[r["case"]]["scene_sha256"] == r["scene_sha256"],
                "unapproved correction",
            )
            active.append(r["case"])
    require(len(set(active)) == len(active) == q["accepted"], "unique cases")
    revision = pool.revisions[-1]
    require(revision["scenes"] == len(primary) and revision["step"] == step, "wrong branch count")
    if next_step is not None:
        cfg = cfg_for(step)
        require(cfg.num_train_steps == next_step and cfg.pytorch_save_steps == (next_step,), "wrong next save")
    result = {
        "collection_step": step,
        "next_step": next_step,
        "prior_trained_scenes": q["previous"],
        "new_scenes": q["accepted"],
        "new_expert_branches": q["accepted"] + revision["extra"],
        "new_expert_windows": stage.chain[-1]["windows"] + revision["extra_windows"],
        "new_recoveries": revision,
        "all_scenes": len(pool.families),
        "all_expert_branches": len(pool.episodes),
        "all_expert_windows": pool.count,
        "branches_per_scene": dict(Counter(map(len, pool.families))),
        "autonomous_D": len(d),
        "autonomous_V": len(v),
        "value_usable_D": sum(r["usable_for_value"] for r in d),
        "source_sha256": model_hash(step),
        "optimizer_updates": 0,
    }
    write(RUN / "reports" / f"verified-inputs-{step}.json", result)
    print(result)


if __name__ == "__main__":
    verify(int(sys.argv[1]))
