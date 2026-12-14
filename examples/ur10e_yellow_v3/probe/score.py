"""Extract matched visual differences at fixed future action indices, in physical units."""

import argparse
import csv
from pathlib import Path

import numpy as np


def analyze(path):
    name = path.stem
    with np.load(path) as d:
        pred, labels, states, actions = (d[k] for k in ["pred", "labels", "states", "actions"])
    assert np.isfinite(pred).all()
    assert np.all(np.any(pred != 0, axis=(1, 2)))

    def index(ep, phase, val):
        return np.where(
            (labels[:, 0] == str(ep)) & (labels[:, 1] == phase) & np.isclose(labels[:, 2].astype(float), val)
        )[0].item()

    for step in [15, 20, 30, 40, 50]:
        for ep in range(1000, 1004):
            start = index(ep, "start", -200)
            fixed = states[start, 1]
            reach = pred[start, step - 1, 1]
            row = {"model": name, "step": step, "episode": ep, "right_dy_mm": 1000 * (reach - fixed)}
            for phase, bounds, axis in [
                ("start", [(150, 270)], 1),
                ("tray_x", [(-10, 10), (-35.6, 35.6)], 0),
                ("tray_y", [(-10, 10), (-43.1, 43.1)], 1),
            ]:
                for lo, hi in bounds:
                    i, j = index(ep, phase, lo), index(ep, phase, hi)
                    np.testing.assert_array_equal(states[i], states[j])
                    np.testing.assert_array_equal(actions[i, :5], actions[j, :5])
                    diff = 1000 * (pred[j, step - 1, axis] - pred[i, step - 1, axis])
                    row[f"{phase}_{hi - lo:g}mm"] = diff
            yield row
        for phase in ["real_grasp", "real_slot"]:
            for i in np.where(labels[:, 1] == phase)[0]:
                err = (pred[i, step - 1, :3] - actions[i, step - 1, :3]) * 1000
                yield {
                    "model": name,
                    "step": step,
                    "episode": labels[i, 0],
                    "phase": phase,
                    "record_index": labels[i, 2],
                    "xy_mm": np.linalg.norm(err[:2]),
                    "z_bias_mm": err[2],
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("predictions", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [row for path in args.predictions for row in analyze(path)]
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
