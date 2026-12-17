"""Verify published labels against source indices and exercise late arrival on a private scratch copy."""

import csv
import hashlib
import io
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
import watch

run = Path(os.environ["RUN"])
out = run / "recap_value_v2"


def check_archive():
    counted = 0
    with ZipFile(out / "public/targets.zip") as zipfile:
        rows = list(csv.DictReader(io.StringIO(zipfile.read("episodes.csv").decode("utf-8-sig"))))
        keys = {(int(r["step"]), r["case"]) for r in rows}
        assert len(keys) == len(rows)
        for index in sorted((run / "rounds").glob("*/recap/[DV].json")):
            record = watch.read(index)
            for r in record["episodes"]:
                if r["usable_for_value"]:
                    assert (record["step"], r["case"]) in keys
        for r in rows:
            source = run / r["path"]
            actual = watch.read(source / "summary.json")
            assert r["split"] == {"D": "train", "V": "val"}[r["case"][0]]
            assert r["success"] == str(actual["success"])
            size = actual["executed_steps"]
            a = zipfile.read(r["labels"])
            assert hashlib.sha256(a).hexdigest() == r["labels_sha256"]
            t, rewards, y, b, done = np.loadtxt(io.BytesIO(a), delimiter=",", skiprows=1, unpack=True)
            assert np.array_equal(t, np.arange(size)) and set(done[:-1]) == {0} and done[-1] == 1
            expected = -(size - 1 - t + 900 * int(not actual["success"])) / 1800.0
            assert np.array_equal(expected.astype("f"), y.astype("f"))
            assert np.allclose(np.cumsum(rewards[::-1])[::-1], expected, atol=1e-10, rtol=0)
            expected_bins = ((torch.tensor(expected, dtype=torch.float32) + 1) * 200).round().long().numpy()
            assert np.array_equal(b, expected_bins)
            counted += size
    print("Verified", len(keys), "episodes,", counted, "frames. All targets, bins, rewards and terminal flags match.")


def check_arrival(scratch):
    parent = run / "rounds/4000"
    dest = scratch / "rounds/4000"
    dest.mkdir(parents=True)
    (scratch / "starts").mkdir()
    shutil.copyfile(run / "starts/splits.csv", scratch / "starts/splits.csv")
    shutil.copyfile(parent / "checkpoint.json", dest / "checkpoint.json")
    new = dest / "recap/D/D009"
    new.mkdir(parents=True)
    (dest / "recap/D/tmp-private/trial").mkdir(parents=True)
    (dest / "recap/H/H001").mkdir(parents=True)
    (dest / "expert/D009").mkdir(parents=True)
    cache = {}
    dst = scratch / "labels_out"

    def scan():
        return watch.scan(scratch, dst, cache)

    for f in ("summary.json", "metadata.json", "trajectory.npz"):
        shutil.copyfile(parent / "recap/D/D009" / f, new / f)
    assert scan() == ([], [], ["4000/D009"], {})
    shutil.copyfile(parent / "recap/D/D009/verification.json", new / "verification.json")
    a = scan()
    assert len(a[0]) == 1 and not a[2] and not a[3] and not a[0][0]["success"]
    p = dst / "labels" / a[0][0]["labels"]
    stamp = watch.signature(p)
    (dest / "recap/V").mkdir()
    shutil.copytree(parent / "recap/V/V001", dest / "recap/V/V001", ignore=shutil.ignore_patterns("*.mp4", "*.jsonl"))
    b = scan()
    assert len(b[0]) == 2 and b[0][1]["split"] == "val" and not b[3]
    assert watch.signature(p) == stamp and b == scan()
    (new / "summary.json").write_text("{}")
    broken = scan()
    assert len(broken[0]) == 1 and "4000/D009" in broken[3]
    shutil.copyfile(parent / "recap/D/D009/summary.json", new / "summary.json")
    assert scan() == b and watch.signature(p) == stamp
    print("Incremental D and V, incomplete data, ignored H and expert, idempotence, tampering and recovery OK.")


if __name__ == "__main__":
    check_archive()
    with TemporaryDirectory(prefix="independent-test-", dir=out) as td:
        check_arrival(Path(td))
