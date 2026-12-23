"""Audit the UR10e vegetable recordings before selecting any training frames."""

from pathlib import Path
import argparse
import collections
import hashlib
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def signals(r):
    t = r["telemetry"]
    s = [*t["actual_tcp_pose_rotvec"], t["gripper_actual_open_positive"]]
    a = t["control.observed_action"]["action"]
    return s, a


def stationary_edge(s, a, backwards=False):
    s, a = (s[::-1], a[::-1]) if backwards else (s, a)
    stable = np.ones(len(s), bool)
    for x in (s, a):
        rots = Rotation.from_rotvec(x[:, 3:6])
        stable &= np.linalg.norm(x[:, :3] - x[0, :3], axis=1) < 0.002
        stable &= (rots[0].inv() * rots).magnitude() < np.deg2rad(2)
        stable &= abs(x[:, 6] - x[0, 6]) < 0.04
    return int(np.flatnonzero(~stable)[0]) if not stable.all() else len(s)


def masks(img):
    small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    veg = (h >= 28) & (h <= 95) & (s >= 67) & (v > 23)
    white = (s < 37) & (v > 166)
    fruit = ((h < 22) | (h >= 165)) & (s > 99) & (v > 95)
    result = []
    for binary, minimum in [(veg, 65), (white, 630), (fruit, 65)]:
        binary[:55] = False
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype("uint8"))
        mask = np.zeros_like(binary)
        if n > 1:
            k = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
            if stats[k, cv2.CC_STAT_AREA] >= minimum:
                mask = labels == k
        result.append(mask)
    return result


def episode(d, out):
    m = json.loads((d / "metadata.json").read_text())
    row = dict(
        episode=d.name,
        session=m["session"],
        outcome=m.get("outcome"),
        status=next(k for k in ("READY", "REJECTED", "INTERRUPTED") if (d / k).exists()),
        object=m["object"],
        source_prompt=m["prompt"],
        task=m["task"],
        issues=[],
    )
    if row["status"] != "READY":
        return row
    checks = json.loads((d / "validation.json").read_text())
    if not checks["valid"] or checks["errors"] or row["outcome"] != "success":
        row["issues"].append("validation/outcome")
    if (row["task"], row["object"], row["source_prompt"]) != (
        "place_in_basket",
        "vegetable",
        "Place the vege in the basket.",
    ):
        row["issues"].append("task/target")
    times = []
    states = []
    actions = []
    image_ids = {c: [] for c in ("opst_cam", "wrist_cam")}
    with (d / "records.jsonl").open() as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            assert r["frame_index"] == i
            times.append(r["capture_timestamp_s"])
            s, a = signals(r)
            states.append(s)
            actions.append(a)
            for c in image_ids:
                camera = r[c]
                assert camera["path"] == f"frames/{c}/{i:06d}.png"
                image_ids[c].append(camera["capture_frame_id"])
    s, a = np.array(states), np.array(actions)
    n = len(s)
    if n != checks["num_frames"] or n != m["num_frames"] or m["capture_fps"] != 30:
        row["issues"].append("frame count/rate")
    if any(len(set(v)) != n or min(np.diff(v)) <= 0 for v in image_ids.values()):
        row["issues"].append("repeated/reversed camera ID")
    if any(len(list((d / "frames" / cam).glob("*.png"))) != n for cam in image_ids):
        row["issues"].append("missing image")
    if (
        not np.isfinite(s).all()
        or not np.isfinite(a).all()
        or np.any(abs(s[:, 6]) > 1.001)
        or np.any(abs(a[:, 6]) > 1.001)
    ):
        row["issues"].append("nonfinite/range")
    closed = np.flatnonzero(a[:, 6] < 0)
    opened = np.flatnonzero(a[:, 6] > 0.5)
    release = opened[opened > closed[-1]] if len(closed) else []
    if not len(release):
        row["issues"].append("no close/release")
    lead = stationary_edge(s, a)
    tail = stationary_edge(s, a, True)
    start = lead - 20 if lead >= 60 else 0
    # Retain one second of final hold and all of release/retraction; only trim a long settled open tail.
    stop = n - (tail - 30) if (tail >= 75 and len(release) and n - tail > release[0] and s[-1, 6] > 0.75) else n
    if stop - start < 10:
        row["issues"].append("too short")
    max_dt = float(max(np.diff(times)))
    bad_gaps = np.flatnonzero(np.diff(times) > 0.050).tolist()
    if min(np.diff(times)) <= 0:
        row["issues"].append("non-monotonic time")
    event = int(release[0]) if len(release) else n // 2
    row.update(
        n=n,
        start=start,
        stop=stop,
        lead=lead,
        tail=tail,
        release=event,
        max_dt=max_dt,
        gaps=bad_gaps,
        trajectory_sha256=hashlib.sha256(np.round(np.column_stack((s, a)), 5).tobytes()).hexdigest(),
    )
    frames = [cv2.imread(str(d / f"frames/opst_cam/{i:06d}.png")) for i in (0, max(0, event - 6), n - 1)]
    mask = masks(frames[0])
    np.savez_compressed(out / (d.name + ".npz"), masks=np.packbits(mask, axis=-1))
    strip = np.hstack([cv2.resize(f, (144, 108)) for f in frames])
    cv2.imwrite(str(out / (d.name + ".jpg")), strip)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [episode(d, args.out) for d in sorted(args.raw.glob("episode_*")) if d.is_dir()]
    (args.out / "audit.json").write_text(json.dumps(rows, indent=1))
    print(collections.Counter(x["status"] for x in rows), collections.Counter(i for r in rows for i in r["issues"]))
