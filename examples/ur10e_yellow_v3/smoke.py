"""No GPU. Test the real data path against a small read-only slice and a deterministic loss."""

import dataclasses
import json
import os
import pathlib
import tempfile

import numpy as np
import torch

from openpi.shared import normalize
from openpi.training import yellow_v3 as v
from openpi.training.config import get_config


def smoke():
    _root, cache = v.paths()
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        rows = [
            json.loads((cache / f"{kind}_train_{i:04}.json").read_text()) for kind in ("sim", "real") for i in range(12)
        ]
        pathlib.Path(tmp, "manifest.json").write_text(json.dumps(rows))
        os.environ["YELLOW_ROOT"] = tmp
        cfg = dataclasses.replace(get_config("pi05_ur10e_yellow_v3_mix"), assets_base_dir=tmp, num_workers=0)
        data = np.vstack([np.load(cache / (r["name"] + ".npz"))["state"] for r in rows])
        n = normalize.NormStats(mean=data.mean(0), std=data.std(0), q01=data.min(0), q99=data.max(0))
        normalize.save(cfg.assets_dirs / cfg.data.repo_id, {"actions": n, "state": n})
        loader, _dc = v.make_loader(cfg)
        obs, a, w = next(loader)
        print(obs.state.shape, a.shape, w.shape, w.unique())

        class Toy:
            def sample_rtc_delay(self, n, device):
                return torch.full((n,), 5)

            def __call__(self, *args, **kwargs):
                x = torch.ones((32, 50, 7))
                x[:, :5] = 999
                x[24:] = 3
                x[24:, :5] = 999
                x[w == 0] = 999
                return x

        loss = v.weighted_rtc(Toy(), obs, a, w, mixed=True)
        print("expected 1.5, observed", loss)
        assert abs(float(loss) - 1.5) < 1e-5
        assert cfg.num_train_steps == 11000


if __name__ == "__main__":
    smoke()
