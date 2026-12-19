"""CPU-only acceptance checks. Use small held-out copies, never production outputs."""

from collections import Counter
import itertools
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from chain import finished
from openpi.training.recap import policy
from openpi.training.recap import preflight
from openpi.training.recap import replay
from openpi.training.recap import value
import pytest
from replay_data import assemble
from replay_data import audit_labels
from replay_data import historical
from replay_data import make_cache
from replay_data import select
from replay_data import tag
from rollouts import BASE
from shared import checkpoint
from shared import model_hash
from shared import read
from shared import require
import torch
from train_round import configuration


def paired_subset(step, group):
    rows = historical(step, group)
    return [next(r for r in rows if r["success"] == flag and r["usable_for_value"]) for flag in (True, False)]


def four_ranks(pool):
    """Run the actual distributed sampler, including an interrupted rank restart."""

    class Demos:
        nsim = 20

        def __len__(self):
            return 40

    raw = SimpleNamespace(extra={3: pool}, old=Demos())
    counts = policy.RECIPES["recap"][0]
    sources = {index: group for group, idx in pool.groups.items() for index in idx}
    sampled = Counter()
    for rank in range(4):
        initial = policy.Order(raw, counts, 42, rank, 4)
        first = list(itertools.islice(initial, 8000))
        resume = policy.Order(raw, counts, 42, rank, 4, step=500)
        require(first[4000:] == list(itertools.islice(resume, 4000)), "resume changed sampling")
        sampled.update(sources[ep] for src, ep, _, _ in first if src == 3)
    return sampled


class TestRounds(unittest.TestCase):
    def test_complete(self):
        assert not finished({"step": 8000, "phase": "training"})
        assert not finished({"step": 7500, "phase": "completed", "collection_done": True})
        assert finished({"step": 8000, "phase": "completed", "collection_done": True})

    def test_selection(self):
        rows = historical(5000, "V")
        copy = [dict(r, success=False) for r in rows]
        assert select({500: copy, 1000: rows}, rows)["selected"] == 1000
        assert select({500: rows, 1000: rows}, rows)["selected"] == 500
        copy[0]["seed"] += 1
        with pytest.raises(ValueError, match="different V seeds"):
            select({500: copy, 1000: rows}, rows)

    def test_full_counts(self):
        # Exercise quota arithmetic without generating any extra robot trials.
        steps = (4000, 4610, 5000, 5500)
        selected = model_hash(5000)
        sample = historical(5000, "D")[0]
        history = sum(r["usable_for_value"] for s in steps if s != 5000 for r in historical(s, "D"))
        existing = sum(r["usable_for_value"] for r in historical(5000, "D"))

        def trial(i, owner):
            return {
                **sample,
                "case": f"D{i}",
                "path": f"mock/{i}",
                "scene_seed": i,
                "scene_sha256": str(i),
                "model_sha256": owner,
            }

        extra = [trial(i, selected) for i in range(50001, 50501)]
        current = [trial(i, "r1") for i in range(70001, 70301)]
        validation = [{**r, "model_sha256": "r1"} for r in historical(5000, "V")]
        first = assemble(selected, extra, steps=steps)
        second = assemble(selected, extra, current, validation, steps)
        assert sum(r["advantage_reference"] for r in first) == 500
        assert sum(r["advantage_reference"] for r in second) == 300
        assert replay.Mix.from_rows(first).episodes == {"history": history, "best": existing + 500}
        assert replay.Mix.from_rows(second).episodes == {"history": history, "best": existing + 500, "recap": 300}
        assert sum(r["model_sha256"] == model_hash(4000) and r["split"] == "train" for r in first) == 140
        with pytest.raises(ValueError, match="bad training quota"):
            assemble(selected, extra[:-1], steps=steps)
        with pytest.raises(ValueError, match="bad training quota"):
            assemble(selected, extra, current[:-1], validation, steps)
        with pytest.raises(ValueError, match="unapproved"):
            tag([*first, {**sample, "case": "H001", "split": "test"}], selected, None)

    def test_rounds(self):
        assert not torch.cuda.is_available()
        assert Path(policy.__file__).is_relative_to(BASE / "code")
        latest = model_hash(5000)
        rows = paired_subset(4000, "D") + paired_subset(5000, "D") + paired_subset(5000, "V")
        # A distinct frozen V5 rollout source simulates the not-yet-trained RECAP policy only in this test.
        with tempfile.TemporaryDirectory(dir=BASE, prefix="tmp-check-") as directory:
            previous = None
            for stage in (1, 2):
                folder = Path(directory) / f"stage{stage}"
                folder.mkdir()
                if stage == 2:
                    rows += paired_subset(5500, "D")
                tagged = tag(rows, latest, model_hash(5500) if stage == 2 else None)
                for row in tagged:
                    row["advantage_reference"] = row.get("replay_group") == ("best" if stage == 1 else "recap")
                root = make_cache(folder, tagged, previous)
                labels = folder / "labels"
                value.train(root, labels, epochs=1, batch=128, limit=900)
                result = audit_labels(root, labels, epochs=1)
                assert abs(result["reference_positive_rate"] - 0.4) < 0.005
                assert result["timeout_windows_dropped"] == stage + 1
                pool = policy.rollouts(root, labels)
                assert pool.count == result["windows"]
                train = sorted(
                    (r for r in read(root / "manifest.json") if r["split"] == "train"), key=lambda r: r["name"]
                )
                for row, options in zip(train, pool.choices, strict=True):
                    last = row["length"] - 50
                    starts = {x[0] for x in options}
                    assert (last in starts) == row["success"]
                    assert last - 1 in starts
                expected = (
                    {"history": 7800, "best": 5200} if stage == 1 else {"recap": 3900, "best": 4550, "history": 4550}
                )
                sampled = four_ranks(pool)
                assert sampled == expected
                mix = replay.Mix.from_rows(read(root / "manifest.json"))
                assert mix.best_hash == latest
                print("verified stage", stage, result, "1000 updates on 4 simulated ranks", sampled)
                if stage == 2:
                    with pytest.raises(ValueError, match="stale"):
                        policy.rollouts(root, previous.parent / "labels")
                    cfg = configuration(folder, str(checkpoint(5000)))
                    with patch.dict(os.environ, RECAP_REAL=str(root), RECAP_LABELS=str(labels)):
                        preflight.check_batch(cfg)
                previous = root

    def test_frame_quota(self):
        for stage in (1, 2):
            tags = ["best", "history"] + (["recap"] if stage == 2 else [])
            rows = [{"split": "train", "kind": "rollout", "model_sha256": t, "replay_group": t} for t in tags]
            items = [(i, j) for i in range(len(rows)) for j in range((i + 2) * 5)]
            mix = replay.Mix.from_rows(rows)
            indices = replay.FrameSampler(rows, items, mix, 42)
            counts = Counter(rows[items[i][0]]["replay_group"] for _ in range(8) for i in indices)
            expected = {"best": 80, "history": 120} if stage == 1 else {"best": 126, "history": 126, "recap": 108}
            assert counts == expected
            assert sum(counts.values()) == 8 * len(items)
            percentages = (40, 60, 0) if stage == 1 else (35, 35, 30)
            for steps in (500, 1000):
                assert mix.cumulative(13 * steps) == {
                    group: 13 * steps * pct // 100
                    for group, pct in zip(("best", "history", "recap"), percentages, strict=True)
                }
            rows.append({**rows[0], "replay_group": "history"})
            with pytest.raises(ValueError, match="inconsistent"):
                replay.Mix.from_rows(rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
