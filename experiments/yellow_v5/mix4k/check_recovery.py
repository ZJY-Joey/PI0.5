"""MYK offline regression, using 4k D snapshots in a fresh directory outside every training round."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from quota import selected_branch
from recovery import add_recoveries
from shared import ROOT
from shared import read
from shared import require
from shared import write


def verify(idx):
    step = 4000
    key = f"D{idx:03d}"
    src = ROOT / "4000"
    base = read(selected_branch(src, key) / "branch.json")
    dest = Path(sys.argv[1])
    require(not dest.resolve().is_relative_to(ROOT.resolve()), "probe must be isolated")
    result = add_recoveries((step, idx, 0), base, destination=dest)
    final = dest / "recoveries" / key
    outcome = []
    for kind in result["accepted"]:
        b = read(final / kind / "branch.json")
        r = b["row"]
        require(
            r["stable_s"] >= 0.25
            and r["replay_stable_s"] >= 0.25
            and r["entry_error"] < 1e-5
            and r["entry_pixel_mae"] <= 0.5
            and r["jaw_wall_s"] == 0
            and r["block_wall_s"] <= 0.001,
            "invalid quality",
        )
        require(r["handoff_frame"] != result["primary_frame"] and b["starts"][0] == 0, "missing intervention start")
        with np.load(final / kind / "data.npz") as z:
            first = z["phase"][0]
            if kind == "empty":
                require(first == "open_empty" and "clear_open" in z["phase"], "missing re-open")
            if kind == "low":
                require(first == "clear_open", "missing vertical withdrawal")
        outcome.append(
            {
                k: r[k]
                for k in (
                    "case",
                    "recovery",
                    "handoff_frame",
                    "pitch_deg",
                    "tilt_deg",
                    "aligned_pitch_deg",
                    "aligned_tilt_deg",
                    "entry_pixel_mae",
                    "replay_stable_s",
                    "block_wall_s",
                    "jaw_wall_s",
                    "length",
                )
            }
        )
    return outcome


if __name__ == "__main__":
    ids = [1, 9, 44, 53, 56, 131, 46]
    with ProcessPoolExecutor(max_workers=5) as ex:
        checks = list(ex.map(verify, ids))
    flat = [r for case in checks for r in case]
    write(Path(sys.argv[1]) / "results.json", flat)
    require(not checks[0], "successful rollout got an intervention")
    require({r["handoff_frame"] for r in checks[1]} == {100, 150}, "D009 late fork regression")
    print(Counter(r["recovery"] for r in flat))
    print(
        [
            (r["case"], r["recovery"], r["handoff_frame"], round(r["pitch_deg"], 2), round(r["aligned_pitch_deg"], 2))
            for r in flat
        ]
    )
    require({r["recovery"] for r in flat} == {"low", "empty", "tilt", "insert", "drop"}, "recovery type not tested")
