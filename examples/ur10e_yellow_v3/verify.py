from collections import Counter
import csv
import json
from pathlib import Path

base = Path.cwd()
rows = list(csv.DictReader((base / "quality.csv").open()))
assert len(rows) == len({r["seed"] for r in rows}) == 1100
assert Counter(r["split"] for r in rows) == {"train": 1000, "val": 50, "test": 50}
for r in rows:
    assert max(abs(float(r["dx_mm"])), abs(float(r["dy_mm"]))) <= float(r["translation_limit"])
    assert abs(float(r["yaw_deg"])) <= float(r["yaw_limit"])
    assert int(r["stable_ms"]) >= 250
    assert int(r["jaw_wall_ms"]) == 0
    assert (int(r["wall_ms"]) > 0) == (r["mode"] == "recover")
    assert float(r["lift_mm"]) > 75
    assert float(r["final_mm"]) < 3
assert Counter(int(r["translation_limit"]) for r in rows[:1000]) == {3: 200, 5: 300, 10: 400, 15: 100}
assert Counter(r["mode"] for r in rows[:1000]) == {"direct": 600, "offset": 300, "recover": 100}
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
