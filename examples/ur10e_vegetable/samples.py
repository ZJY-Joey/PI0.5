"""Full ten-step examples from the vegetable LeRobot v2.1 export."""

from bisect import bisect_right
from functools import lru_cache
from io import BytesIO
from itertools import accumulate
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from contract import CAMERAS, HORIZON, TASK, normalize, weak_pair


class VegetableSamples:
    """Map-style dataset. Output images are HWC uint8 and numeric features are normalized."""

    def __init__(self, root, split):
        if split not in ("train", "val", "test"):
            raise ValueError(split)
        self.root = Path(root)
        self.split = split
        self.episodes = json.loads((self.root / split / "meta/full_windows.json").read_text())
        self.ends = list(accumulate(row["valid_starts"] for row in self.episodes))
        self.norm = json.loads((self.root / "norm_stats.json").read_text())["norm_stats"]

    def __len__(self):
        return self.ends[-1]

    @lru_cache(maxsize=8)
    def _episode(self, idx):
        path = self.root / self.split / f"data/chunk-000/episode_{idx:06d}.parquet"
        parquet = pq.ParquetFile(path)
        ends = list(accumulate(parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)))
        actions = np.asarray(parquet.read(columns=["actions"])["actions"].to_pylist(), dtype=np.float32)
        return parquet, ends, actions

    @lru_cache(maxsize=4)
    def _frames(self, idx, group):
        parquet, _, _ = self._episode(idx)
        return parquet.read_row_group(group, columns=["state", *CAMERAS])

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        idx = bisect_right(self.ends, index)
        t = index - (self.ends[idx - 1] if idx else 0)
        _, ends, actions = self._episode(idx)
        group = bisect_right(ends, t)
        pos = t - (ends[group - 1] if group else 0)
        row = self._frames(idx, group).slice(pos, 1).to_pylist()[0]
        images = []
        for name in CAMERAS:
            with Image.open(BytesIO(row[name]["bytes"])) as image:
                images.append(np.array(image.convert("RGB")))
        if self.split == "train":
            images = weak_pair(images, *np.random.uniform(0.95, 1.05, size=2))
        chunk = actions[t : t + HORIZON]
        assert chunk.shape == (HORIZON, 7)
        return {
            **dict(zip(CAMERAS, images)),
            "prompt": TASK,
            "state": normalize(row["state"], self.norm["state"]),
            "actions": normalize(chunk, self.norm["actions"]),
        }


def use_dataset_augmentation(model):
    """PyTorch OpenPI only. Keep model.train() and use the dataset's photometric augmentation."""
    preprocess = model._preprocess_observation

    def preprocess_images(observation, *, train=True):
        return preprocess(observation, train=False)

    model._preprocess_observation = preprocess_images
    return model
