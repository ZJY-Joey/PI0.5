from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import av
from geometry import GOAL
import numpy as np
from sampling import mode_for
from sampling import pose_limits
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
        assert str(x["profile"]) == "wide-v1"
        assert str(x["mode"]) == mode_for(i)
        limit, _ = pose_limits(i)
        np.testing.assert_allclose(x["translation_mm"], limit * 1000)
        tray_rotation = Rotation.from_euler("z", cfg["tray"][2]).as_matrix()
        local_mm = (tray[:2] - cfg["tray"][:2]) @ tray_rotation[:2, :2] * 1000
        np.testing.assert_allclose(local_mm, x["local_shift_mm"], atol=1e-6)
        assert np.all(np.abs(local_mm) <= limit * 1000 + 1e-6)
        lift = np.flatnonzero(phase == "lift")[-1]
        block_r = Rotation.from_quat(np.roll(truth[:, 3:7], -1, axis=1)).as_matrix()
        tilt = np.degrees(np.arccos(np.clip(block_r[:, 2, 2], -1, 1)))
        held = turn[lift].inv().apply(xyz[lift] - s[lift, :3])
        corners = x["overview_bbox"]
        # Decode the real training stream, not a separately rendered thumbnail.
        with av.open(str(mp)) as video:
            assert video.streams.video[0].frames == len(s)
            rgb = next(video.decode(video=0)).to_ndarray(format="rgb24")[:, :224]
        yellow = (rgb[:, :, 0] > 105) & (rgb[:, :, 1] > 42) & (rgb[:, :, 2] < 60) & (rgb[:, :, 0] > 1.25 * rgb[:, :, 1])
        left, top = np.maximum(0, np.floor(corners[:2] - 1)).astype(int)
        right, bottom = np.ceil(corners[2:] + 1).astype(int)
        pixels = int(yellow[top:bottom, left:right].sum())
        assert pixels >= 16, (i, "not visible", pixels)
        assert np.count_nonzero(np.diff((phase == "release").astype(int)) == 1) == 1
        assert np.count_nonzero(np.diff((phase == "retreat").astype(int)) == 1) == int(mode_for(i) == "recover")
        if mode_for(i) == "direct":
            assert not np.isin(phase, ["align", "rim", "retreat"]).any()
            assert np.all(np.diff(a[phase == "insert", 2]) < 0)
        row = {
            "i": i,
            "split": "train" if i < 1000 else "val" if i < 1050 else "test",
            "seed": int(x["seed"]),
            "mode": str(x["mode"]),
            "limit_x_mm": round(limit[0] * 1000, 4),
            "limit_y_mm": round(limit[1] * 1000, 4),
            "tray_local_x_mm": round(local_mm[0], 4),
            "tray_local_y_mm": round(local_mm[1], 4),
            "block_x_mm": round(xyz[0, 0] * 1000, 3),
            "block_y_mm": round(xyz[0, 1] * 1000, 3),
            "block_yaw_deg": round(float(x["block_yaw_deg"]), 3),
            "overview_pixels": pixels,
            "grasp_axial_mm": round(float(x["grasp_axial_mm"]), 3),
            "grasp_tilt_deg": round(float(x["grasp_tilt_deg"]), 3),
            "held_lateral_mm": round(held[1] * 1000, 3),
            "lift_tilt_deg": round(tilt[lift], 3),
            "retreat_tilt_deg": round(tilt[phase == "retreat"].max(initial=0), 3),
            "release_tilt_deg": round(tilt[rel], 3),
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
