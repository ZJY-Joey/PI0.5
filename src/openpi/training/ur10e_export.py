"""Write LeRobot v2.1 splits for the two UR10e tasks, one lossless Parquet per episode."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

from lerobot.common.datasets.utils import DEFAULT_FEATURES
from lerobot.common.datasets.utils import create_empty_dataset_info
from lerobot.common.datasets.utils import get_hf_features_from_features
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from openpi.shared import normalize
from openpi.shared.ur10e_cameras import CAMERAS
from openpi.shared.ur10e_cameras import FPS
from openpi.shared.ur10e_cameras import rgb224
from openpi.shared.ur10e_pose import pose_on_home_branch


def put_json(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def jsonlines(p, rows):
    p.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def stats(a):
    return {
        k: np.atleast_1d(v).tolist()
        for k, v in {
            "mean": a.mean(axis=0),
            "std": a.std(axis=0),
            "min": a.min(axis=0),
            "max": a.max(axis=0),
            "count": len(a),
        }.items()
    }


def normstats(a):
    # The legacy exporter writes plain JSON for the complete 10-step training windows.
    result = normalize.exact_statistics(a)
    return {key: getattr(result, key).tolist() for key in ("mean", "std", "q01", "q99")}


def check_rotations(raw, unwrapped):
    before = Rotation.from_rotvec(raw[:, 3:6])
    after = Rotation.from_rotvec(unwrapped[:, 3:6].astype(float))
    assert np.max((before.inv() * after).magnitude()) < 1e-5
    return [float(np.linalg.norm(np.diff(x[:, 3:6], axis=0), axis=1).max()) for x in (raw, unwrapped)]


def encode_pair(args):
    directory, row = args
    images = {}
    for field, cam in CAMERAS.items():
        src = row[cam]
        content = (directory / src["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != src["sha256"]:
            raise ValueError(f"Frame digest mismatch: {directory.name} {src['path']}")
        with Image.open(io.BytesIO(content)) as img:
            assert img.size == (640, 480)
            im = rgb224(img)
        encoded = io.BytesIO()
        Image.fromarray(im).save(encoded, format="PNG", compress_level=1)
        images[field] = (im, {"bytes": encoded.getvalue(), "path": None})
    return images


def _write_episode(fname, schema, pool, directory, rows, cols):
    """Encode both camera streams in bounded batches and return episode statistics."""
    n = len(rows)
    estats = {k: stats(v) for k, v in cols.items()}
    pixels = {k: [] for k in CAMERAS}
    with pq.ParquetWriter(fname, schema, compression="zstd") as writer:
        for begin in range(0, n, 32):
            end = min(n, begin + 32)
            batch = {k: v[begin:end].tolist() for k, v in cols.items()}
            batch.update({k: [] for k in CAMERAS})
            for frame, pair in enumerate(pool.map(encode_pair, [(directory, r) for r in rows[begin:end]]), begin):
                for k, (im, blob) in pair.items():
                    batch[k].append(blob)
                    if frame % 10 == 0:
                        pixels[k].append(im[::8, ::8])
            writer.write_table(pa.Table.from_pydict(batch, schema=schema))
    assert pq.ParquetFile(fname).metadata.num_rows == n
    for k, pix in pixels.items():
        imstats = stats(np.concatenate(pix).reshape(-1, 3).astype(float) / 255)
        imstats.update({key: np.array(imstats[key]).reshape(3, 1, 1).tolist() for key in ("min", "max", "mean", "std")})
        imstats["count"] = [len(pix)]
        estats[k] = imstats
    return estats


def _read_episode(directory, entry, capture_task, capture_object, horizon):
    metadata = json.loads((directory / "metadata.json").read_text())
    assert (directory / "READY").exists()
    assert metadata["task"] == capture_task
    assert metadata["object"] == capture_object
    assert metadata["outcome"] == "success"
    rows = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
    assert len(rows) == entry["n"]
    rows = rows[entry["start"] : entry["stop"]]
    assert len(rows) >= horizon
    assert not entry["gaps"]
    return rows


def export_splits(
    raw: Path,
    out: Path,
    manifest: Path,
    *,
    capture_task: str,
    capture_object: str,
    task_prompt: str,
    grouped: bool,
    splits: tuple[str, ...] = ("train", "val", "test"),
    write_norm_stats: bool = False,
):
    """Apply the caller's manifest. Grouped demonstrations must keep each scene in one split."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "COMPLETE").exists():
        raise FileExistsError(out / "COMPLETE")
    spec = json.loads(manifest.read_text())
    horizon = spec["horizon"]
    assert (spec["fps"], spec["task"]) == (FPS, task_prompt)
    assert horizon > 0
    accepted = [r for r in spec["episodes"] if "split" in r]
    assert len({r["episode"] for r in accepted}) == len(accepted)
    if grouped:
        groups = {r["scene_group"]: r["split"] for r in accepted}
        assert all(groups[r["scene_group"]] == r["split"] for r in accepted)
    dimensions = ["x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad", "gripper_open_positive"]
    vec = {"dtype": "float32", "shape": (7,), "names": dimensions}
    image = {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]}
    features = {**DEFAULT_FEATURES, "state": vec, "actions": vec, **dict.fromkeys(CAMERAS, image)}
    schema = get_hf_features_from_features(features).arrow_schema
    states = []
    actions = []
    summary = {}
    max_jumps = [0.0, 0.0]
    for split in splits:
        subset = [row for row in accepted if row["split"] == split]
        meta = out / split / "meta"
        data = out / split / "data/chunk-000"
        meta.mkdir(parents=True, exist_ok=True)
        data.mkdir(parents=True, exist_ok=True)
        index = 0
        episodes = []
        ep_stats = []
        starts = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            for idx, entry in enumerate(subset):
                d = raw / entry["episode"]
                rows = _read_episode(d, entry, capture_task, capture_object, horizon)
                n = len(rows)
                telemetry = [r["telemetry"] for r in rows]
                s = np.array([[*t["actual_tcp_pose_rotvec"], t["gripper_actual_open_positive"]] for t in telemetry])
                a = np.array([t["control.observed_action"]["action"] for t in telemetry])
                raw_s, raw_a = s, a
                s, a = pose_on_home_branch(s), pose_on_home_branch(a)
                max_jumps = np.maximum(
                    max_jumps, np.maximum(check_rotations(raw_s, s), check_rotations(raw_a, a))
                ).tolist()
                count = n - horizon + 1
                cols = {
                    "state": s,
                    "actions": a,
                    "index": np.arange(index, index + n),
                    "timestamp": np.arange(n, dtype=np.float32) / FPS,
                    "frame_index": np.arange(n),
                    "episode_index": np.full(n, idx),
                    "task_index": np.zeros(n, np.int64),
                }
                fname = data / f"episode_{idx:06d}.parquet"
                estats = _write_episode(fname, schema, pool, d, rows, cols)
                ep_stats.append({"episode_index": idx, "stats": estats})
                episodes.append({"episode_index": idx, "tasks": [task_prompt], "length": n})
                group = {"scene_group": entry["scene_group"], "stage": entry["stage"]} if grouped else {}
                starts.append(
                    {
                        "episode_index": idx,
                        "raw_episode": d.name,
                        **group,
                        "global_start": index,
                        "valid_starts": count,
                        "raw_first": entry["start"],
                        "raw_stop": entry["stop"],
                    }
                )
                if split == "train" and write_norm_stats:
                    states.append(s[:count])
                    # Match the actions visible across all complete training windows.
                    actions.append(np.stack([a[k : k + count] for k in range(horizon)], axis=1).reshape(-1, 7))
                index += n
                print(split, idx + 1, len(subset), d.name, flush=True)
        info = create_empty_dataset_info("v2.1", FPS, "ur10e", features, use_videos=False)
        info.update(
            total_episodes=len(subset),
            total_frames=index,
            total_tasks=1,
            total_chunks=1,
            splits={split: f"0:{len(subset)}"},
        )
        put_json(meta / "info.json", info)
        jsonlines(meta / "episodes.jsonl", episodes)
        jsonlines(meta / "episodes_stats.jsonl", ep_stats)
        jsonlines(meta / "tasks.jsonl", [{"task_index": 0, "task": task_prompt}])
        put_json(meta / "full_windows.json", starts)
        summary[split] = {"episodes": len(subset), "frames": index, "starts": sum(r["valid_starts"] for r in starts)}
    if write_norm_stats:
        put_json(
            out / "norm_stats.json",
            {"norm_stats": {"state": normstats(np.concatenate(states)), "actions": normstats(np.concatenate(actions))}},
        )
    put_json(
        out / "summary.json",
        {
            "splits": summary,
            "max_rotvec_step_before_after_rad": max_jumps,
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        },
    )
    (out / "episode_manifest.json").write_bytes(manifest.read_bytes())
    (out / "COMPLETE").write_text("verified export\n")
    print(summary, max_jumps)
