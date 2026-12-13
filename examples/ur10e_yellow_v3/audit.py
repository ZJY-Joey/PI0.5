from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from geometry import GOAL
import numpy as np
from scipy.spatial.transform import Rotation

cfg = json.loads(Path("cal.json").read_text())
rows = []
for i in range(1100):
    path = Path("sim") / f"{i:04}.npz"
    mp = Path("movie") / f"{i:04}.mp4"
    with np.load(path) as x:
        s = x["state"]
        a = x["actions"]
        truth = x["truth"]
        q = x["q"]
        tray = x["tray"]
        phase = x["phase"]
        assert len(s) == len(truth) == len(a) == len(q)
        assert np.isfinite(q).all()
        xyz = truth[:, :3]
        delta = (xyz - tray[:3]) @ Rotation.from_quat(np.roll(tray[3:], -1)).as_matrix()
        target = GOAL
        err = np.linalg.norm(delta[:, :2] - target, axis=1) * 1000
        rel = np.flatnonzero(phase == "release")[0]
        turn = Rotation.from_rotvec(s[:, 3:6])
        row = {
            "i": i,
            "split": "train" if i < 1000 else "val" if i < 1050 else "test",
            "seed": int(x["seed"]),
            "mode": str(x["mode"]),
            "translation_limit": int(x["translation_mm"]),
            "yaw_limit": int(x["yaw_deg"]),
            "dx_mm": round((tray[0] - cfg["tray"][0]) * 1000, 4),
            "dy_mm": round((tray[1] - cfg["tray"][1]) * 1000, 4),
            "yaw_deg": round(np.rad2deg(Rotation.from_quat(np.roll(tray[3:], -1)).as_rotvec()[2] - cfg["tray"][2]), 4),
            "frames": len(s),
            "grasp_mm": round(1000 * float(x["grasp_offset"]), 3),
            "wall_ms": round(float(x["wall"]) * 1000),
            "stable_ms": round(float(x["stable"]) * 1000),
            "pre_release_mm": round(err[rel], 3),
            "final_mm": round(err[-1], 3),
            "lift_mm": round(1000 * xyz[:, 2].max() - 32, 2),
            "max_speed": round(float(np.max(np.linalg.norm(np.diff(s[:, :3], axis=0), axis=1))) * 30, 4),
            "max_omega": round(np.max((turn[:-1].inv() * turn[1:]).magnitude()) * 30, 4),
            "jaw_wall_ms": round(1000 * truth[-1, -1]),
            "npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "movie_sha256": hashlib.sha256(mp.read_bytes()).hexdigest(),
        }
        rows.append(row)
with open("quality.tmp", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
Path("quality.tmp").replace("quality.csv")
print(Counter((r["split"], r["mode"]) for r in rows))
for s in ["train", "val", "test"]:
    print(s, sum(r["frames"] for r in rows if r["split"] == s))
for k in [
    "wall_ms",
    "stable_ms",
    "pre_release_mm",
    "final_mm",
    "lift_mm",
    "max_speed",
    "max_omega",
    "jaw_wall_ms",
]:
    print(k, np.percentile([r[k] for r in rows], [0, 50, 95, 100]))
print("unique seeds", len({r["seed"] for r in rows}))
