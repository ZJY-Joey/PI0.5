"""Verify the published split boundaries, action alignment and training-only normalizer from disk."""

import argparse
from collections import Counter
import json
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from contract import HORIZON, FPS, TASK, normalize
from samples import VegetableSamples


def verify(root):
    manifest = json.loads((root / "episode_manifest.json").read_text())
    stats = json.loads((root / "norm_stats.json").read_text())["norm_stats"]
    train_values = {"state": [], "actions": []}
    seen_groups, seen_episodes = {}, set()
    summary = {}
    for split in ("val", "test", "train"):
        dataset = VegetableSamples(root, split)
        start_index = 0
        by_stage = Counter()
        for row in dataset.episodes:
            eid = row["raw_episode"]
            assert eid not in seen_episodes
            seen_episodes.add(eid)
            assert seen_groups.setdefault(row["scene_group"], split) == split
            entry = next(r for r in manifest["episodes"] if r["episode"] == eid)
            assert (entry["split"], entry["start"], entry["stop"]) == (split, row["raw_first"], row["raw_stop"])
            by_stage[row["stage"]] += 1
            path = root / split / f"data/chunk-000/episode_{row['episode_index']:06d}.parquet"
            table = pq.ParquetFile(path).read(columns=["actions", "state", "timestamp", "frame_index"])
            a, s = (np.array(table[k].to_pylist(), np.float32) for k in ("actions", "state"))
            n = len(a)
            np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(n))
            np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(n) / FPS, atol=1.0e-6)
            count = n - HORIZON + 1
            assert count == row["valid_starts"] and n == entry["stop"] - entry["start"]
            for t in {0, min(31, count - 1), count - 1}:
                sample = dataset[start_index + t]
                np.testing.assert_allclose(sample["state"], normalize(s[t], stats["state"]))
                np.testing.assert_allclose(sample["actions"], normalize(a[t : t + HORIZON], stats["actions"]))
                assert sample["prompt"] == TASK
                for key in ("image", "wrist_image"):
                    image = sample[key]
                    assert image.shape == (224, 224, 3) and image.dtype == np.uint8
                    assert not image[:28].any() and not image[196:].any()
            if split == "train":
                train_values["state"].append(s[:count])
                windows = np.lib.stride_tricks.sliding_window_view(a, HORIZON, axis=0)
                train_values["actions"].append(windows.transpose(0, 2, 1).reshape(-1, 7))
            start_index += count
        expected_stages = {r["stage"] for r in manifest["episodes"] if "split" in r}
        assert set(by_stage) == expected_stages
        assert start_index == len(dataset)
        summary[split] = dict(stages=sorted(by_stage.items()), starts=start_index)
    for key, values in train_values.items():
        data = np.concatenate(values).astype(float)
        q01, q99 = np.quantile(data, [0.01, 0.99], axis=0)
        for name, val in zip(("mean", "std", "q01", "q99"), (data.mean(0), data.std(0), q01, q99)):
            np.testing.assert_allclose(stats[key][name], val, atol=1.0e-8)
    assert seen_episodes == {r["episode"] for r in manifest["episodes"] if "split" in r}
    report = {
        "episodes": len(seen_episodes),
        "scene_groups": len(seen_groups),
        "splits": summary,
        "fps": FPS,
        "action_horizon": HORIZON,
        "norm_stats_sha256": hashlib.sha256((root / "norm_stats.json").read_bytes()).hexdigest(),
    }
    receipt = root / "validation.json"
    content = json.dumps(report, indent=2) + "\n"
    if not receipt.exists():
        receipt.write_text(content)
    elif receipt.read_text() != content:
        raise ValueError("Existing validation receipt differs from current dataset")
    print("VERIFIED", len(seen_episodes), len(seen_groups), summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
