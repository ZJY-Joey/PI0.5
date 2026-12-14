import dataclasses
from pathlib import Path
import runpy
import time

import numpy as np
import torch

from openpi.shared import normalize
from openpi.training import config as conf
from openpi.training import yellow_v3 as v


def check():
    root, cache = v.paths()
    while not all((root / name).is_file() for name in ("quality.csv", "manifest.json")):
        time.sleep(3)
    runpy.run_path(str(Path(__file__).with_name("verify.py")))
    records = v.metadata()
    baseline = conf.get_config("pi05_ur10e_yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base")
    for kind in ["sim", "mix"]:
        cfg = conf.get_config("pi05_ur10e_yellow_v3_" + kind)
        assert cfg.num_train_steps == cfg.max_train_steps == 11_000
        assert cfg.lr_schedule == dataclasses.replace(baseline.lr_schedule, decay_steps=cfg.num_train_steps)
        assert cfg == dataclasses.replace(
            baseline,
            name=cfg.name,
            data=cfg.data,
            lr_schedule=cfg.lr_schedule,
            num_train_steps=cfg.num_train_steps,
            max_train_steps=cfg.max_train_steps,
            pytorch_save_steps=cfg.pytorch_save_steps,
        )
        assert dataclasses.replace(cfg.data, repo_id=baseline.data.repo_id) == baseline.data
        assert cfg.pytorch_save_steps == (5000, 7000, 9000, 11000)
        d = []
        for r in records:
            if r["split"] != "train" or (r["kind"] == "real" and kind == "sim"):
                continue
            with np.load(cache / (r["name"] + ".npz")) as a:
                if r["kind"] == "sim" and kind == "sim":
                    with np.load(root / "sim" / r["source"]) as trajectory:
                        phase = trajectory["phase"]
                    masked = (phase == "rim") | ((r["mode"] == "offset") & (phase == "transport"))
                    np.testing.assert_array_equal(a["weights"], (~masked).astype("f"))
                d.append(np.hstack([a["state"], a["actions"]]))
        assert len(d) == (1052 if kind == "mix" else 1000)
        raw = np.vstack(d).astype(float)
        norms = {}
        for k, x in zip(["state", "actions"], np.hsplit(raw, 2), strict=True):
            lo, hi = np.quantile(x, [0.01, 0.99], axis=0)
            assert ((hi - lo) > 1e-5).all()
            norms[k] = normalize.NormStats(mean=x.mean(axis=0), std=x.std(axis=0), q01=lo, q99=hi)
        normalize.save(cfg.assets_dirs / cfg.data.repo_id, norms)
        loader, dc = v.make_loader(dataclasses.replace(cfg, num_workers=0))
        obs, act, w = next(loader)
        assert act.shape[:2] == (32, 50)
        assert w.shape == (32, 50)
        assert torch.isfinite(act).all()
        assert w.min() >= 0
        assert w.max() <= 2
        print(
            kind,
            "frames",
            len(raw),
            "batch",
            act.shape,
            obs.state.shape,
            w.mean().item(),
            cfg.lr_schedule,
            flush=True,
        )
        for split in ["val", "test"]:
            for domain in ["sim", "real"]:
                ds, eps = v.split_data(dc, split, domain)
                assert len(eps) == (50 if domain == "sim" else 12)
                assert len(ds) == sum(e["length"] - 49 for e in eps)
                assert len(ds[0]["actions"]) == len(ds[len(ds) - 1]["actions"]) == 50
        del loader
    print("V3 data and config checks passed")


if __name__ == "__main__":
    check()
