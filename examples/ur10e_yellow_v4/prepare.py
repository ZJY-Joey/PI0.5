"""Create a local SSD cache from paired camera streams and original UR10e recordings."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import time

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)
base = Path(os.environ["YELLOW_ROOT"])
root = Path(os.environ["PI05_CODE"])
dataset = root / "datasets/ur10e_yellow_block_slot_20261210_rtc_52_12_12"
raw = root / "data/ur10e_yellow_block_slot_20261210/training_raw"
cache = Path(os.environ["YELLOW_CACHE"])
classes = ["normal", "aligned", "idle", "search", "recover"]
# V4 real-data phase weights: prioritize clean near-field grasp & closure timing,
# while down-weighting fixed-tray slot frames so they do not override V4 ±70mm sim tray tracking.
multipliers = np.array([1.0, 0.35, 0.05, 0.10, 0.40])


def classify(s, a, folder):
    records = [json.loads(line)["telemetry"] for line in (folder / "records.jsonl").open()]
    assert len(records) == len(s)
    # Independent heuristics for motion, contact proxy and delayed supervision.
    g = s[:, 6]
    grip = np.flatnonzero(g < 0.2)
    c, r = grip[0], grip[-1] + 1
    assert r - c > 60
    assert r < len(s)
    xyz = s[:, :3].astype(float) * 1000
    n = len(s)
    i = np.arange(n)
    peak = c + np.argmax(xyz[c:r, 2])
    near = (
        (i >= peak)
        & (i < r)
        & (np.linalg.norm(xyz[:, :2] - xyz[r, :2], axis=1) < 36)
        & (abs(xyz[:, 2] - xyz[r, 2]) < 55)
    )
    force = np.array([v["extended_state"]["actual_tcp_force"][:3] for v in records])
    force = np.linalg.norm(force - np.median(force[max(c, peak - 10) : peak + 10], axis=0), axis=1)
    left = np.maximum(i - 5, 0)
    right = np.minimum(i + 5, n - 1)
    travel = np.cumsum(np.r_[0, np.linalg.norm(np.diff(xyz, axis=0), axis=1)])
    xylen = np.cumsum(np.r_[0, np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)])
    curved = xylen[right] - xylen[left] - np.linalg.norm(xyz[right, :2] - xyz[left, :2], axis=1)
    rot = Rotation.from_rotvec(s[:, 3:6])
    rot_change = (rot[left].inv() * rot[right]).magnitude()
    steady = (abs(g[right] - g[left]) < 0.06) & (abs(a[right, 6] - a[left, 6]) < 0.07)
    idle = (travel[right] - travel[left] < 1.6) & (rot_change < 0.012) & steady & (force < 4)
    search = near & steady & ((curved > 0.8) | ((xyz[right, 2] - xyz[left, 2]) > 0.8))
    # Retreat after a probable contact, followed by descent before release.
    contact = near & (force > 3)
    recent = np.convolve(contact.astype(int), np.ones(16), mode="full")[:n] > 0
    recover = near & recent & ((xyz[right, 2] - xyz[left, 2] > 0.7) | (curved > 1.6)) & (xyz[:, 2] > xyz[r, 2] + 1)
    recover = (np.convolve(recover.astype(int), np.ones(12), mode="full")[:n] > 0) & near
    labels = np.zeros(n, dtype=int)
    labels[near & (xyz[right, 2] < xyz[left, 2] - 0.6) & (curved < 1.6)] = 1
    labels[search] = 3
    labels[recover] = 4
    labels[idle] = 2
    labels[(abs(i - c) < 9) | (abs(i - r) < 9)] = 0
    labels[(i >= r - 8) & (i <= r + 5)] = 1
    # Suppress only suspect action targets, never splice the 50-frame time series.
    mask = np.zeros(n, bool)
    for j, t in enumerate(records):
        o = t["control.observed_action"]
        b = t.get("control.applied_action")
        if not b or b["action_id"] != o["action_id"]:
            continue
        age = (t["actual_state_read_monotonic_ns"] - o["observed_monotonic_ns"]) * 1e-6
        if (
            age > 200
            and np.linalg.norm(xyz[j] - a[j, :3] * 1000) > 3
            and np.linalg.norm(t["extended_state"]["actual_tcp_speed"][:3]) < 0.002
            and np.linalg.norm(xyz[j] - np.array(b["requested_action"][:3]) * 1000) < 1
        ):
            mask[j] = True
    # Down-weight ineffective gripper open/close jitter outside the real grasp and release windows.
    away = ~(((i >= c - 20) & (i <= c + 30)) | ((i >= r - 15) & (i <= r + 20)))
    ag = a[:, 6]
    ag_travel = np.cumsum(np.r_[0, np.abs(np.diff(ag))])
    osc = (ag_travel[right] - ag_travel[left]) - np.abs(ag[right] - ag[left])
    bad_grip = (away & ((ag_travel[right] - ag_travel[left]) > 0.15)) | (osc > 0.12)
    weights = multipliers[labels] * ~mask
    # Cap any normal frames near the fixed real tray to 0.35 so fixed-tray memorization stays suppressed.
    weights[near & (labels == 0)] = np.minimum(weights[near & (labels == 0)], 0.35)
    # Boost real approach + grasp closure + initial lift (high-value Sim-to-Real transfer).
    grasp_win = (i >= max(0, c - 45)) & (i <= min(n - 1, c + 15)) & (labels == 0) & (~mask)
    weights[grasp_win] = 1.75
    weights[bad_grip] = np.minimum(weights[bad_grip], 0.05)
    return labels, weights, mask


def write_one(arg):
    kind, split, i, idx, source = arg
    name = f"{kind}_{split}_{i:04}"
    tar = cache / name
    if tar.with_suffix(".json").exists():
        return json.loads(tar.with_suffix(".json").read_text())
    if kind == "sim":
        fp = base / f"sim/{idx:04}.npz"
        mp = base / f"movie/{idx:04}.mp4"
        deadline = time.time() + 3600
        while not (fp.exists() and mp.exists()):
            if time.time() > deadline:
                raise TimeoutError(mp)
            time.sleep(2)
        with np.load(fp) as x:
            s, a = x["state"], x["actions"]
            n = len(s)
            assert str(x["profile"]) == "v4"
            phase = x["phase"]
            truth = x["truth"]
            mode = str(x["mode"])
            wall = float(x["wall"])
            assert x["stable"] > 0.25
            assert wall > 0 if mode == "recover" else wall <= 0.001
            assert truth[-1, 2] < 0.038
            assert truth[:, 2].max() > 0.105
            labels = np.zeros(n, int)
            w = np.ones(n)
            # Deliberate off-target approaches are perturbations, not desired actions.
            if mode == "recover":
                w[phase == "rim"] = 0
            if mode == "offset":
                # The injected deviation is present from the first transport frame.
                w[phase == "transport"] = 0
            meta = {
                "source": fp.name,
                "seed": int(x["seed"]),
                "mode": mode,
                "wall": wall,
                "stable": float(x["stable"]),
                "offset": float(x["grasp_offset"]),
                "movie_sha256": sha256(mp.read_bytes()).hexdigest(),
                "npz_sha256": sha256(fp.read_bytes()).hexdigest(),
            }
        images = np.empty((n, 2, 168, 224, 3), np.uint8)
        with av.open(str(mp)) as video:
            video.streams.video[0].thread_count = 1
            count = 0
            for j, frame in enumerate(video.decode(video=0)):
                z = frame.to_ndarray(format="rgb24")
                assert z.shape == (168, 448, 3)
                assert abs(float(frame.time) - j / 30) < 0.001
                images[j, 0] = z[:, :224]
                images[j, 1] = z[:, 224:]
                count += 1
            assert count == n
    else:
        fp = dataset / split / f"data/chunk-000/episode_{idx:06}.parquet"
        t = pq.read_table(fp)
        s, a = (np.array(t[k].to_pylist(), np.float32) for k in ("state", "actions"))
        n = len(s)
        images = np.empty((n, 2, 168, 224, 3), np.uint8)
        for j, key in enumerate(("image", "wrist_image")):
            for k, cell in enumerate(t[key]):
                im = cv2.imdecode(np.frombuffer(cell.as_py()["bytes"], np.uint8), 1)
                images[k, j] = im[28:196, :, ::-1]
        labels = np.zeros(n, int)
        w = np.ones(n)
        mask = np.zeros(n, bool)
        meta = {"source": source}
        if split == "train":
            labels, w, mask = classify(s, a, raw / source)
            breaks = np.r_[0, np.flatnonzero(np.diff(labels) != 0) + 1, n]
            meta.update(counts=np.bincount(labels, minlength=5).tolist(), masked=int(mask.sum()))
            segs = [
                {
                    "start": int(left),
                    "stop": int(right),
                    "tag": classes[labels[left]],
                    "weight": float(multipliers[labels[left]]),
                }
                for left, right in itertools.pairwise(breaks)
            ]
            (base / f"labels/{name}.json").write_text(
                json.dumps({"source": source, "segments": segs, "zero_weight": np.flatnonzero(mask).tolist()})
            )
    assert s.shape == a.shape == (n, 7)
    assert np.isfinite(s).all()
    assert np.isfinite(a).all()
    assert n > 60
    assert (images[::10].std(axis=(2, 3, 4)) > 4).all()
    np.save(tar.with_suffix(".npy"), images)
    np.savez(tar.with_suffix(".npz"), state=s, actions=a, weights=w.astype("f"), labels=labels)
    meta.update(kind=kind, split=split, name=name, length=n)
    tar.with_suffix(".json").write_text(json.dumps(meta))
    return meta


def main():
    cache.mkdir(exist_ok=True, parents=True)
    (base / "labels").mkdir(exist_ok=True)
    tasks = []
    for split in ["train", "val", "test"]:
        for i, x in enumerate(json.loads((dataset / split / "meta/full_windows.json").read_text())):
            tasks.append(("real", split, i, i, x["raw_episode"]))
    for idx in range(1100):
        split = "train" if idx < 1000 else "val" if idx < 1050 else "test"
        tasks.append(("sim", split, idx, idx, None))
    with ProcessPoolExecutor(8) as pool:
        manifest = []
        for row in pool.map(write_one, tasks):
            manifest.append(row)
            if len(manifest) % 25 == 0:
                print(len(manifest), row["name"], flush=True)
    assert len({r["seed"] for r in manifest if r["kind"] == "sim"}) == 1100
    assert len({r["source"] for r in manifest if r["kind"] == "real"}) == 76
    real = [r for r in manifest if "counts" in r]
    counts = np.sum([r["counts"] for r in real], axis=0)
    print("classes", classes, counts, "masked", sum(r["masked"] for r in real))
    assert (counts > 0).all()
    print(Counter((r["kind"], r["split"]) for r in manifest))
    (base / "manifest.tmp").write_text(json.dumps(manifest, indent=1))
    (base / "manifest.tmp").replace(base / "manifest.json")


if __name__ == "__main__":
    main()
