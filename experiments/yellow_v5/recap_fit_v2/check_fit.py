"""Exercise cold start, warm start, label integrity and train/val isolation on tiny CPU fixtures."""

import json
from pathlib import Path
import tempfile

from follow import validate
import numpy as np
from openpi.training.recap import sha256
from openpi.training.recap import value as round_value
from shared import write


def fixture(root, extra):
    rng = np.random.default_rng(12)
    rows = []
    cache = root / "cache"
    cache.mkdir(parents=True)
    for i in range(4 + extra):
        name = f"fixture_{i}"
        n = 56 + i
        state = rng.normal(size=(n, 7)).astype("f")
        image = cache / (name + ".npy")
        data = cache / (name + ".npz")
        np.save(image, rng.integers(256, size=(n, 2, 168, 224, 3), dtype=np.uint8))
        np.savez(data, state=state, actions=state, human=np.zeros(n, bool))
        rows.append(
            {
                "name": name,
                "case": str(i),
                "kind": "rollout",
                "split": "val" if i in (2, 3) else "train",
                "success": i % 2 == 0,
                "terminal_reason": "success" if i % 2 == 0 else "timeout",
                "assisted": False,
                "applied_sha256": sha256(data),
                "images_sha256": sha256(image),
                "arrays_sha256": sha256(data),
                "length": n,
            }
        )
    write(root / "manifest.json", rows)
    return rows


def check(tmp):
    previous = None
    for i in (0, 1):
        root = tmp / f"real{i}"
        rows = fixture(root, i)
        dst = tmp / f"labels{i}"
        round_value.train(root, dst, epochs=1, batch=32, limit=900, initial=previous)
        report = validate(root, dst, previous)
        assert report["timeout_windows_dropped"] == 1
        assert report["label_rule"] == round_value.LABEL_RULE
        assert len(report["validation"]) == i + 1
        with np.load(dst / "predictions.npz") as values:
            expected = []
            for row in rows:
                if row["split"] == "val":
                    continue
                name = row["name"]
                v = values[name]
                for start in range(len(v) - 49 - int(row["terminal_reason"] == "timeout")):
                    end = start + 50
                    after = v[end] - 50 / 1800 if end < len(v) else -0.5 * float(not row["success"]) - 49 / 1800
                    expected.append(float(after - v[start]))
        lines = [json.loads(x) for x in (dst / "windows.jsonl").read_text().splitlines()]
        np.testing.assert_allclose(expected, [x["advantage"] for x in lines], atol=2e-7)
        np.testing.assert_allclose(report["threshold"], np.quantile(expected, 0.6), atol=2e-7)
        previous = dst
    with (previous / "value.pt").open("ab") as file:
        file.write(b"bad checksum")
    try:
        round_value.train(root, tmp / "bad", initial=previous, epochs=1, limit=900)
    except ValueError as exc:
        if "incompatible initial" not in str(exc):
            raise
    else:
        raise AssertionError("corrupt value model accepted")
    print("PASS: first fit, cumulative update, held-out split, 50-command advantages and hash rejection")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory))
