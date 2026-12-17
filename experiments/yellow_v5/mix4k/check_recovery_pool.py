"""Validate the real V5 loader, with no optimizer and no writes to an original training pool."""

from collections import Counter
import csv
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from openpi.training.recap import policy
from quota import registered
from quota import selected_branch
from recovery_pool import ScenePool
from recovery_pool import collect_extras
from shared import ROOT
from shared import model_hash
from shared import read
from shared import require
from shared import write


def check(folder):
    src = ROOT / "4000"
    require(not folder.resolve().is_relative_to(ROOT.resolve()), "isolated fixture only")
    reg = registered(4000)
    selected = {d.name: reg[d.name] for d in (folder / "recoveries").glob("D*") if (d / "index.json").is_file()}
    rows = []
    starts = []
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp)
        (p / "cache").mkdir()
        for key in sorted(selected):
            case = folder / "expert_early" / key
            if not case.exists():
                case = selected_branch(src, key)
            record = read(case / "branch.json")
            if "row" not in record:
                continue
            r = record["row"]
            rows.append(r)
            starts.extend([r["name"], j] for j in record["starts"])
            for name, ext in [("images.npy", "npy"), ("data.npz", "npz")]:
                os.link(case / name, p / "cache" / (r["name"] + "." + ext))
        write(p / "manifest.json", rows)
        with (p / "starts.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "local_start"])
            w.writerows(starts)
        main = policy.corrections(p, model_hash(4000), registered=selected)
        extras, stats = collect_extras(folder, 4000, rows, model_hash(4000), selected)
        full = ScenePool()
        full.append(main, rows, folder, extras, step=4000)
        require(
            len(full.families) == len(rows) and len(full.episodes) == len(rows) + len(extras), "branch multiplicity"
        )
        require(stats["promoted"] > 0 and len(extras) > 0, "no promoted or extra example")
        require(full.count == len(starts) + stats["extra_windows"], "windows")
        rng = np.random.default_rng(42)
        draws = Counter(full.draw(rng)[0] for _ in range(6000))
        require(len(draws) == len(full.episodes), "unsampled branch")
        by_case = []
        for i, family in enumerate(full.families):
            mass = sum(draws[j] for j in family)
            require(abs(mass / 6000 - 1 / len(rows)) < 0.03, "unbalanced scenes")
            by_case.append([rows[i]["case"], len(family), mass])
            for j in family:
                sample = full.sample(j, 0)
                require(sample["actions"].shape == (50, 7) and sample["image"].shape == (224, 224, 3), "training shape")
                np.testing.assert_allclose(sample["actions"], full.episodes[j][1][:50])
                require(np.count_nonzero(sample["image"]) > 0, "empty image")
        print("PASS", stats, by_case)
        write(
            folder / "loader.json",
            {"stats": stats, "scene_draws": by_case, "windows": full.count, "episodes": len(full.episodes)},
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
