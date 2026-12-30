"""Recreate the exact Clean schedule and attach the separate, audited RECAP-6A loss mask."""

import os
from pathlib import Path

from engine import R
from engine import draws
from engine import own
from engine import read
from engine import sha
from engine import td
from masked_loss import attach_review
import numpy as np

ROOT = Path(os.environ["ROOT"]).resolve()
if R.parent == ROOT:
    raise RuntimeError("RECAP-6A requires a new output directory separate from Clean")
FRAMES = R.parent / "frames"
DEMOS = Path(os.environ["DEMOS"])
PARENT = Path(os.environ["PARENT"])
VALUE = read(R / "value1/best.json")["sha256"]
LABELS = read(R / "value1/labels.json")["sha256"]
MANIFEST = "ba7dadd3db62938bfc75d7b9309f313f6deae55e194142fa47d7b9158f19142b"
TOK = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
NORM_FILE = "assets/ur10e_yellow_block_slot_20261210_rtc_full76/train/norm_stats.json"
STEPS = (500, 1000, 2000)
BATCH = 16
DROP_SEED = 20261228


def val_row(r):
    return r["split"] == "val" and r["success"] and r["validation"] in ("legacy", "session")


def needed(r):
    return r["policy"] or val_row(r)


def create_plan(data):
    assert read(R / "value1/best.json")["sha256"] == VALUE
    info = read(R / "value1/labels.json")
    assert info["value_sha256"] == VALUE
    assert info["step"] == read(R / "value1/best.json")["step"]
    assert info["manifest"] == MANIFEST
    assert info["sha256"] == LABELS == sha(R / "value1/labels.npz")
    assert info["lookahead"] == 10
    with np.load(R / "value1/labels.npz") as z:
        ids = z["ids"]
        adv = td(data, ids, z["values"])
        assert np.allclose(adv, z["adv"], atol=1e-6, rtol=0)
        assert abs(float(np.percentile(adv[data.threshold[ids]], 70)) - info["threshold"]) < 1e-7
        high = (
            (adv >= info["threshold"]) & data.threshold[ids] & np.array([r["success"] for r in data.rows])[data.ep[ids]]
        )
        assert np.array_equal(high, z["positive"])
        assert high.sum() == info["positive"] > 0
    positive = data.demo.copy()
    positive[ids] = high
    windows = draws(data.gate, data.demo, STEPS[-1], BATCH)
    assert windows.shape == (2000, 16)
    assert np.unique(windows).size == 32000
    assert np.all(data.gate[windows])
    assert np.all(data.train[windows])
    assert np.all(data.ep[windows + 49] == data.ep[windows])
    assert np.all(data.demo[windows].sum(1) == 8)
    assert not data.human[windows[~data.demo[windows]]].any()
    with np.load(R / "policy220/sampling.npz") as z:
        assert np.array_equal(windows[:500], z["indices"].reshape(500, 16))
        assert np.all(positive[windows[:500]][data.demo[windows[:500]]])
    demos = [r for r in data.rows if r["kind"] == "sft"]
    assert len(demos) == 220
    assert {r["id"] for r in demos} == set(read(DEMOS / "inputs.json")["episodes"])
    assert all(r["policy"] and r["day"] in ("1222", "1223") for r in demos)
    peers = [r for r in data.rows if r["kind"] == "rollout" and r["policy"]]
    assert len(peers) == 30
    assert sum(r["success"] for r in peers) == 5
    assert all(own(r) and r["interventions"] == 0 and r["day"] == "1224" for r in peers)
    assert set(np.unique(data.ep[windows])) == {i for i, r in enumerate(data.rows) if r["policy"]}
    starts = np.array(
        [
            int(i)
            for j, r in enumerate(data.rows)
            if val_row(r)
            for i in data.begin[j] + np.linspace(0, r["frames"] - 50, 12, dtype=int)
        ]
    )
    assert len(starts) == 108
    assert not data.train[starts].any()
    assert np.array_equal(starts, read(R / "policy220/recipe.json")["validation_parent"]["0"]["starts"])
    # Positive-only conditional routing. Negative rollouts and randomly dropped positives keep the plain task.
    pos = positive[windows]
    drop = pos & (np.random.default_rng(DROP_SEED).random(pos.shape) < 0.1)
    cond = pos & ~drop
    assert not (cond & ~pos).any()
    assert 0.09 < drop.sum() / pos.sum() < 0.11
    clean = {"indices": windows, "positive": pos, "dropped": drop, "conditional": cond, "starts": starts}
    return attach_review(ROOT, clean)
