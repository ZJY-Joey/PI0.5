from collections import Counter
import csv
import json
from pathlib import Path

base = Path.cwd()
rows = list(csv.DictReader((base / "quality.csv").open()))
assert len(rows) == len({r["seed"] for r in rows}) == 1100
assert Counter(r["split"] for r in rows) == {"train": 1000, "val": 50, "test": 50}
for r in rows:
    for axis in "xy":
        assert abs(float(r[f"tray_local_{axis}_mm"])) <= float(r[f"limit_{axis}_mm"])
    assert int(r["overview_pixels"]) >= 16
    assert abs(float(r["grasp_mm"])) <= 8
    assert abs(float(r["grasp_axial_mm"])) <= 3
    assert 0 <= float(r["grasp_tilt_deg"]) <= 5
    assert float(r["release_tilt_deg"]) < 1
    if r["mode"] == "recover":
        assert float(r["retreat_tilt_deg"]) > 1
    assert 0 <= float(r["block_yaw_deg"]) <= 180
    assert abs(float(r["yaw_deg"])) <= float(r["yaw_limit"])
    assert int(r["stable_ms"]) >= 250
    assert int(r["jaw_wall_ms"]) == 0
    assert (int(r["wall_ms"]) > 0) == (r["mode"] == "recover")
    assert int(r["close_frames"]) >= 32
    assert -0.97 <= float(r["close_min_g"]) <= -0.84
    assert float(r["init_tray_clearance_mm"]) > 80
    assert float(r["tray_margin_px"]) >= 10
    assert float(r["lift_mm"]) > 75
    assert float(r["final_mm"]) < 3
assert Counter(float(r["limit_x_mm"]) for r in rows[:1000]) == {17.5: 200, 35.0: 200, 70.0: 600}
assert Counter(r["mode"] for r in rows[:1000]) == {"direct": 850, "offset": 100, "recover": 50}
assert sum(int(r["pair_id"]) >= 0 for r in rows[:1000]) == 400
assert len({int(r["pair_id"]) for r in rows[:400]}) == 200
train = rows[:1000]
assert {min(int(float(r["block_yaw_deg"]) // 15), 11) for r in train} == set(range(12))
for key, bound in [("held_lateral_mm", 6), ("tray_local_x_mm", 65), ("tray_local_y_mm", 65), ("yaw_deg", 9)]:
    values = [float(r[key]) for r in train]
    assert min(values) < -bound
    assert max(values) > bound
assert max(float(r["lift_tilt_deg"]) for r in train) > 3
c = Counter()
masked = 0
for i in range(52):
    meta = json.loads((base / f"labels/real_train_{i:04}.json").read_text())
    prev = 0
    for s in meta["segments"]:
        assert prev == s["start"]
        assert s["stop"] > prev
        c[s["tag"]] += s["stop"] - prev
        prev = s["stop"]
    masked += len(meta["zero_weight"])
assert len(c) == 5
assert sum(c.values()) == 26320
assert masked == 660
print("1100 valid simulation rows, 52 real train rows", c, "masked", masked)
f = base / "manifest.json"
if f.exists():
    manifest = json.loads(f.read_text())
    sim = [r for r in manifest if r["kind"] == "sim"]
    for r, t in zip(rows, sim, strict=True):
        for k in ["split", "mode", "seed", "npz_sha256", "movie_sha256"]:
            assert str(t[k]) == r[k], (k, r["i"])
        assert int(r["frames"]) == t["length"]
    print("Matched all remote hashes and lengths.")
