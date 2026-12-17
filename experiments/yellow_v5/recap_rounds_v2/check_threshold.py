"""Compare 30% and 40% on the same D-calibrated frozen predictions, leaving V for diagnostics."""

import json
import os
from pathlib import Path

import numpy as np


def compare(run, folder, step):
    source = run / folder / "labels" / str(step)
    report = json.loads((source / "report.json").read_text())
    rows = json.loads((source / "manifest.json").read_text())
    out = {"model": report["value_model"], "step": step, "n_episodes": len(rows), "sha256": report["value_sha256"]}
    data = []
    with np.load(source / "predictions.npz") as pred:
        for r in rows:
            n = r["length"]
            # Express both revisions in the same [-1,0] units. This rescaling preserves ranking.
            v = pred[r["name"]].astype(float) * (report.get("reward_scale", 900) / 1800.0)
            a = np.r_[v[50:] - 50 / 1800.0 - v[:-50], -(49 + 900 * int(not r["success"])) / 1800.0 - v[-50]]
            s = json.loads((run / r["path"] / "summary.json").read_text())
            t = np.arange(n - 49)
            lift = s["first_lift_s"]
            has_lift = (t / 30 < lift) & (lift <= (t + 50) / 30) if lift is not None else np.zeros(len(a), bool)
            data.append((r, a, has_lift))
    ref = np.concatenate([a for r, a, _ in data if r["step"] == step and r["split"] == "train"])
    hi, lo = np.quantile(ref, [0.7, 0.6])
    out.update(tau30=hi, tau40=lo)
    for sp in ("train", "val"):
        active = [x for x in data if x[0]["split"] == sp]

        def merge(fn, active=active):
            return np.concatenate([fn(r, a, lift_mask) for r, a, lift_mask in active])

        adv = merge(lambda r, a, lift_mask: a)
        indices = {
            "all": np.ones(len(adv), bool),
            "on_success": merge(lambda r, a, lift_mask: np.full(len(a), r["success"])),
            "first_lift": merge(lambda r, a, lift_mask: lift_mask),
            "never_lifted": merge(lambda r, a, lift_mask: np.full(len(a), not r["lifted"])),
            "last_timeout": merge(lambda r, a, lift_mask: (np.arange(len(a)) == len(a) - 1) & (not r["success"])),
            "last_success": merge(lambda r, a, lift_mask: (np.arange(len(a)) == len(a) - 1) & r["success"]),
        }
        out[sp] = {
            k: {"total": int(sum(x)), "at30": int(np.sum(adv[x] > hi)), "at40": int(np.sum(adv[x] > lo))}
            for k, x in indices.items()
        }
        out[sp]["episodes"] = [len(active), int(sum(x[0]["success"] for x in active))]
        out[sp]["episodes_with_positive_lift"] = [
            int(sum(bool(np.any(a[lift_mask] > th)) for r, a, lift_mask in active)) for th in (hi, lo)
        ]
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(compare(Path(os.environ["RUN"]), sys.argv[1], int(sys.argv[2])), indent=2))
