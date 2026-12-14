from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import av
from geometry import GOAL
from geometry import OPENING
from geometry import TRAY_SIZE
import numpy as np
from sampling import mode_for
from sampling import pose_limits
from scipy.spatial.transform import Rotation

cfg = json.loads(Path("cal.json").read_text())
CAM_POS = np.array(cfg["fixed"])
CAM_AXES = np.array(cfg["axes"])
CAM_K0 = np.array(cfg["K0"])
TRAY_H = float(cfg["tray"][5])
TRAY_LOCAL_CORNERS = np.array(
    [
        [sx * TRAY_SIZE[0] / 2, sy * TRAY_SIZE[1] / 2, sz]
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (0.0, TRAY_H)
    ]
)
GOAL_LOCAL_CORNERS = np.array(
    [
        [GOAL[0] + sx * OPENING[0] / 2, GOAL[1] + sy * OPENING[1] / 2, TRAY_H]
        for sx in (-1, 1)
        for sy in (-1, 1)
    ]
)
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
        tray_r = Rotation.from_quat(np.roll(tray[3:], -1)).as_matrix()
        delta = (xyz - tray[:3]) @ tray_r
        target = GOAL
        err = np.linalg.norm(delta[:, :2] - target, axis=1) * 1000
        # 1) Block initial pose must stay well clear of the moved tray (no overlap/collision).
        init_clearance_m = float(np.max(np.abs(delta[0, :2]) - TRAY_SIZE / 2))
        assert init_clearance_m > 0.080, (i, "block too close to moved tray", init_clearance_m)
        # 2) Moved tray outer box and first slot (GOAL) must remain fully visible in fixed camera.
        tray_pts = tray[:3] + np.vstack([TRAY_LOCAL_CORNERS, GOAL_LOCAL_CORNERS]) @ tray_r.T
        opt = (tray_pts - CAM_POS) @ CAM_AXES
        assert np.all(opt[:, 2] > 0), (i, "tray behind fixed camera")
        uv = opt[:, :2] / opt[:, 2:] * CAM_K0[1, 1] + CAM_K0[:2, 2]
        tray_margin_px = float(min(uv[:, 0].min(), 640 - uv[:, 0].max(), uv[:, 1].min(), 480 - uv[:, 1].max()))
        assert tray_margin_px >= 10.0, (i, "tray/goal near or outside overview", tray_margin_px)
        # 3) Gripper low dwell and -0.9 closing amplitude aligned with real demonstrations.
        close_frames = int(np.sum(phase == "close"))
        close_min_g = float(a[phase == "close", 6].min())
        assert close_frames >= 32, (i, "short close dwell", close_frames)
        assert -0.97 <= close_min_g <= -0.84, (i, "unexpected close grip", close_min_g)
        rel = np.flatnonzero(phase == "release")[0]
        turn = Rotation.from_rotvec(s[:, 3:6])
        assert str(x["profile"]) == "v4"
        pair_id = int(x["pair_id"])
        assert pair_id == (i // 2 if i < 400 else -1)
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
            "pair_id": pair_id,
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
            "close_frames": close_frames,
            "close_min_g": round(close_min_g, 4),
            "init_tray_clearance_mm": round(init_clearance_m * 1000, 2),
            "tray_margin_px": round(tray_margin_px, 1),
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
# Verify all 200 counterfactual pairs share identical pre-transport robot state & distinct tray poses.
for p in range(200):
    with np.load(Path("sim") / f"{2 * p:04}.npz") as xa, np.load(Path("sim") / f"{2 * p + 1:04}.npz") as xb:
        la = int(np.flatnonzero(xa["phase"] == "lift")[-1]) + 1
        lb = int(np.flatnonzero(xb["phase"] == "lift")[-1]) + 1
        assert la == lb, (p, la, lb)
        np.testing.assert_allclose(xa["state"][:la], xb["state"][:lb], atol=1e-4)
        np.testing.assert_allclose(xa["actions"][:la], xb["actions"][:lb], atol=1e-4)
        dxy = float(np.linalg.norm((xa["tray"][:2] - xb["tray"][:2]) * 1000))
        ya = np.rad2deg(Rotation.from_quat(np.roll(xa["tray"][3:], -1)).as_rotvec()[2])
        yb = np.rad2deg(Rotation.from_quat(np.roll(xb["tray"][3:], -1)).as_rotvec()[2])
        assert dxy >= 49.9 or abs(ya - yb) >= 5.99, (p, dxy, ya, yb)
print("Verified 200 counterfactual pairs (identical pre-transport state, distinct tray poses)")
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
