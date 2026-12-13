"""Summarize training records only. No GPU, model, validation or test observations."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

cache = Path(os.environ["YELLOW_CACHE"])
root = Path(os.environ["YELLOW_ROOT"])
manifest = json.loads((root / "manifest.json").read_text())


def quantiles(a):
    return np.round(np.quantile(a, [0.01, 0.5, 0.99], axis=0), 6).tolist()


domains = {}
for kind in ["sim", "real"]:
    records, counts = [], []
    for row in manifest:
        if row["split"] != "train" or row["kind"] != kind:
            continue
        with np.load(cache / (row["name"] + ".npz")) as d:
            s, a = d["state"], d["actions"]
            assert len(s) == row["length"]
            records.append(np.hstack((s, a)))
            counts.append(len(s))
    arr = np.vstack(records)
    state, actions = np.hsplit(arr, 2)
    tilt = np.rad2deg(np.arccos(np.clip(-Rotation.from_rotvec(state[:, 3:6]).as_matrix()[:, 2, 2], -1, 1)))
    domains[kind] = {
        "episodes": len(records),
        "frames": len(arr),
        "seconds_per_episode": quantiles(np.array(counts) / 30),
        "state": quantiles(state),
        "actions": quantiles(actions),
        "tcp_tilt_deg": quantiles(tilt),
        "command_minus_state_position_mm": quantiles(np.linalg.norm(actions[:, :3] - state[:, :3], axis=1) * 1000),
    }
report = {
    "quantiles": [0.01, 0.5, 0.99],
    "columns": ["x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad", "grip"],
    "domains": domains,
}
(root / "domain_check.json").write_text(json.dumps(report, indent=2, allow_nan=False))
for name, row in domains.items():
    print(name, {k: v for k, v in row.items() if k not in ["state", "actions"]})
