"""Build verified RGB caches and freeze the RECAP-5 training schedule on 105."""

from concurrent.futures import ProcessPoolExecutor
import io
import os
from pathlib import Path
import sys

from engine import MODEL
from engine import NORM
from engine import Data
from engine import R
from engine import draws
from engine import own
from engine import read
from engine import sha
from engine import td
import numpy as np
from PIL import Image
from pixels import array_hash
from pixels import decode
import pyarrow.parquet as pq

ROOT = R.parent
FRAMES = ROOT / "frames"
DEMOS = Path(os.environ["DEMOS"])
PARENT = Path(os.environ["PARENT"])
VALUE = "7de64e943c2899521f720385ff2b276f29cb60841c656b2691fce5be15108ff8"
LABELS = "269d1f16ee978d164c08c90c9847cd4a5cd7fe84714f87351a137b6c56edffe4"
MANIFEST = "88f389a2e9680dbe0de9e1983485e4fb68bd16bfcf6b82c7d34c4467eed10c9b"
TOK = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
NORM_FILE = "assets/ur10e_yellow_block_slot_20261210_rtc_full76/train/norm_stats.json"
STEPS = (500, 1000, 2000)
BATCH = 16
DROP_SEED = 20261228


def val_row(r):
    return r["split"] == "val" and r["success"] and r["validation"] in ("legacy", "session")


def needed(r):
    return r["policy"] or val_row(r)


def get_demo(row):
    ids = read(DEMOS / "inputs.json")["episodes"]
    day = row["day"]
    assert day in ("1222", "1223")
    i = [x for x in ids if x.startswith("episode_2026" + day + "_")].index(row["id"])
    path = (
        DEMOS
        / "datasets/ur10e_yellow_block_slot_20261210"
        / ("teleop" + day)
        / f"data/chunk-000/episode_{i:06}.parquet"
    )
    table = pq.read_table(path, columns=["image", "wrist_image"], use_threads=False)
    a = np.empty((row["frames"], 2, 168, 224, 3), dtype=np.uint8)
    for j, col in enumerate(table.columns):
        for k, im in enumerate(col.to_pylist()):
            with Image.open(io.BytesIO(im["bytes"])) as image:
                assert image.size == (224, 224)
                a[k, j] = np.asarray(image)[28:196]
    return a


def extract(row):
    dest = FRAMES / (row["id"] + ".npy")
    if not dest.exists():
        if row["kind"] == "sft":
            rgb = get_demo(row)
        else:
            alignment = R / "bundle/align" / (row["id"] + ".npz")
            assert sha(alignment) == row["alignment_sha256"]
            with np.load(alignment) as z:
                indices = z["video_index"]
            paths = [R / "media" / row["id"] / Path(x).name for x in row["media"]]
            rgb, _ = decode(row, paths, indices)
        assert array_hash(rgb) == row["images_sha256"], row["id"]
        tmp = dest.with_suffix(".writing.npy")
        np.save(tmp, rgb)
        tmp.replace(dest)
    assert sha(dest) == row["images_sha256"], row["id"]
    return row["id"]


def create_plan(data):
    assert read(R / "value1/best.json")["sha256"] == VALUE
    info = read(R / "value1/labels.json")
    assert info["value_sha256"] == VALUE
    assert info["step"] == 250
    assert info["manifest"] == MANIFEST
    assert info["sha256"] == LABELS == sha(R / "value1/labels.npz")
    assert info["lookahead"] == 10
    with np.load(R / "value1/labels.npz") as z:
        ids = z["ids"]
        adv = td(data, ids, z["values"])
        assert np.allclose(adv, z["adv"], atol=1e-6, rtol=0)
        assert abs(float(np.percentile(adv[data.threshold[ids]], 70)) - info["threshold"]) < 1e-7
        high = (adv >= info["threshold"]) & data.threshold[ids]
        assert np.array_equal(high, z["positive"])
        assert high.sum() == 4957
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
        assert np.array_equal(positive[windows[:500]], z["weights"].reshape(500, 16) >= 1)
    demos = [r for r in data.rows if r["kind"] == "sft"]
    assert len(demos) == 220
    assert {r["id"] for r in demos} == set(read(DEMOS / "inputs.json")["episodes"])
    assert all(r["policy"] and r["day"] in ("1222", "1223") for r in demos)
    peers = [r for r in data.rows if r["kind"] == "rollout" and r["policy"]]
    assert len(peers) == 30
    assert sum(r["success"] for r in peers) == 15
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
    return {"indices": windows, "positive": pos, "dropped": drop, "conditional": cond, "starts": starts}


def main():
    if not __debug__:
        raise RuntimeError("require checks")
    assert sha(R / "bundle/manifest.json") == MANIFEST
    assert sha(PARENT / NORM_FILE) == NORM
    assert sha(Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision/paligemma_tokenizer.model") == TOK
    data = Data(images=False)
    plan = create_plan(data)
    FRAMES.mkdir(exist_ok=True)
    if sys.argv[1] == "demos":
        assert sha(PARENT / "model.safetensors") == MODEL
        group = [r for r in data.rows if r["kind"] == "sft"]
    else:
        assert sys.argv[1] == "rollouts"
        group = [r for r in data.rows if r["kind"] == "rollout" and needed(r)]
        assert len(group) == 39
    print("ready", len(group), "positive", plan["positive"].sum(), "dropped", plan["dropped"].sum(), flush=True)
    with ProcessPoolExecutor(max_workers=7) as pool:
        for i, key in enumerate(pool.map(extract, group), 1):
            print(i, key, flush=True)
    if sys.argv[1] == "rollouts":
        assert len(list(FRAMES.glob("*.npy"))) == 259
        assert (ROOT / "demos.rc").read_text().strip() == "0"
        np.savez(ROOT / "plan.npz", **plan)
        print("plan", sha(ROOT / "plan.npz"))
        (ROOT / "plan.sha256").write_text(sha(ROOT / "plan.npz") + "  plan.npz\n")


if __name__ == "__main__":
    main()
