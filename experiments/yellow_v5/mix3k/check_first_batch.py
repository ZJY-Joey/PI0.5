"""Check a small sample of completed episodes against the real data pipeline, without training."""

import collections
import dataclasses
from itertools import islice
import os
from pathlib import Path
import tempfile
import time

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
import numpy as np
from pools import build_pool
from pools import inspect_source
from quota import registered
from quota import selected_branch
from recovery_pool import ScenePool
from recovery_pool import collect_extras
from shared import M3
from shared import ROOT
from shared import RUN
from shared import model_hash
from shared import read
from shared import write
from train import Order
from train import cfg_for
from train import policy
from train import yellow_v3

step = 3000
folder = ROOT / str(step)
assert RUN == Path(os.environ["YELLOW_V5_RUN"])
dt = time.monotonic()
while True:
    ids = [p.parent.name for p in sorted((folder / "recoveries").glob("D*/index.json"))]
    done = [k for k in ids if "row" in read(selected_branch(folder, k) / "branch.json")]
    if len(done) >= 3:
        break
    if time.monotonic() - dt > 360:
        raise TimeoutError("Awaiting three completed expert examples")
    time.sleep(5)
keys = done[:3]
source = [inspect_source(step, "D", int(k[1:]), 0) for k in keys]
assert all(x["split"] == "train" and not x["success"] and x["terminal"] == "timeout" for x in source)
assert all(x["model_id"] == "mix3k_3000" for x in source)
reg = registered(step)
reg = {k: reg[k] for k in keys}
with tempfile.TemporaryDirectory(dir=RUN / "reports") as tmp:
    path = Path(tmp) / "pool"
    info = build_pool(step, source, path)
    rows = read(path / "manifest.json")
    assert len(rows) == 3
    p = policy.corrections(path, model_hash(step), registered=reg)
    extras, proof = collect_extras(folder, step, rows, model_hash(step), reg)
    pool = ScenePool()
    pool.append(p, rows, folder, extras, step=step)
    cfg = cfg_for(step)
    data = dataclasses.replace(cfg.data.create(cfg.assets_dirs, cfg.model), norm_stats=policy.parent_stats(M3)[0])
    raw = policy.Windows(yellow_v3.Episodes("train", ["sim", "real"]), {1: pool})
    dataset = policy.Weighted(raw, data)
    counts = collections.Counter()
    for rank in range(4):
        keys8 = list(islice(iter(Order(raw, cfg.seed, rank, 4, step)), 8))
        for key in keys8:
            item = dataset[key]
            a = np.asarray(item["actions"])
            assert a.shape == (50, 32) and np.isfinite(a).all() and np.all(item["step_weight"] >= 0)
            assert not item["indicator"]
            counts[int(item["source"])] += 1
    assert counts == {0: 23, 1: 6, 2: 3}
    result = dict(
        sample_ids=keys,
        model_sha256=model_hash(step),
        primary=len(rows),
        extra=len(extras),
        n_windows=pool.count,
        global_counts=dict(counts),
        optimizer_updates=0,
        all_actions_finite=True,
    )
    write(RUN / "reports/sample-verification.json", result)
    print("SAMPLE PASSED", result)
