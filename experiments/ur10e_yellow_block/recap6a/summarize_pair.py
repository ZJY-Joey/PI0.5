"""One paired comparison per trial. Only exact control-frame annotations, no predicted contact anchor."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


def paired_ci(changes):
    x = np.asarray(changes, dtype=np.float64)
    assert x.shape == (10,)
    rng = np.random.default_rng(612)
    samples = x[rng.integers(0, 10, size=(20000, 10))].mean(1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(x.mean()), "lower": float(lo), "upper": float(hi), "less": int((x < 0).sum())}


def read(path):
    return json.loads(path.read_bytes())


def summarize(src, out):
    intervals = {
        r["code"]: r for r in map(json.loads, (out / "intervals.jsonl").read_text().splitlines()) if r["policy"]
    }
    assert len(intervals) == 10
    summary = {}
    table = []
    model_hashes = {
        "Clean": read(src / "clean-2000/receipt.json")["sha256"],
        "6A": read(src.parent / "audit/policy/2000/receipt.json")["sha256"],
    }
    for scale in ("1.5", "1.0"):
        predictions = {}
        checks = {}
        for model in ("Clean", "6A"):
            dataset = read(src / f"{model}-{scale}.json")
            assert dataset["model"] == model_hashes[model]
            assert dataset["scale"] == float(scale)
            assert len(dataset["rows"]) == 90
            checks[model] = [dataset["validation_xyz"], dataset["validation_gripper"]]
            predictions[model] = dataset["rows"]
        a, b = predictions["Clean"], predictions["6A"]
        keys = ("code", "episode", "start", "frame", "offset", "seed", "rep", "inputs_sha256")
        assert all(x[k] == y[k] for x, y in zip(a, b, strict=True) for k in keys)
        assert len({r["inputs_sha256"] for r in a}) == 90
        per = []
        for code, ep in sorted(intervals.items()):
            indexes = [i for i, x in enumerate(a) if x["episode"] == ep["id"]]
            assert len(indexes) == 9
            assert {(a[i]["offset"], a[i]["rep"]) for i in indexes} == {(o, r) for o in (-8, -3, 0) for r in range(3)}
            assert all(a[i]["frame"] == ep["intervals"][0][0] + a[i]["offset"] for i in indexes)
            left, right = [np.array([batch[i]["actions"] for i in indexes]) for batch in (a, b)]
            assert left.shape == right.shape == (9, 15, 7)
            assert np.isfinite([left, right]).all()
            mean_delta = float(np.linalg.norm(left[:, :, :3] - right[:, :, :3], axis=-1).mean() * 1000)
            row = {
                "code": code,
                "id": ep["id"],
                "frame": ep["intervals"][0][0],
                "mean_paired_position_gap_mm": mean_delta,
            }
            for metric in ("down", "dz", "xy"):
                for label, items in predictions.items():
                    row[f"{label}_{metric}"] = float(np.mean([items[i][metric] for i in indexes]))
                row[f"delta_{metric}"] = row["6A_" + metric] - row["Clean_" + metric]
            per.append(row)
            table.append([scale, *row.values()])
        summary[scale] = {
            "hashes": model_hashes,
            "validation": checks,
            "episodes": per,
            "paired": {key: paired_ci([r[key] for r in per]) for key in ("delta_down", "delta_xy", "delta_dz")},
            "mean": {k: float(np.mean([r[k] for r in per])) for k in per[0] if k not in ("frame", "id", "code")},
        }
        print(scale, summary[scale]["mean"], summary[scale]["paired"])
    with (out / "硬摁起点配对回放.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["CFG", "终审编号", "回合 ID", "硬摁起点帧", "配对动作位置平均距离 mm"]
            + [
                label + " " + title + " mm"
                for title in ("15 步最大下移", "第 15 步 Z 位移", "第 15 步水平位移")
                for label in ("Clean", "6A", "6A 减 Clean")
            ]
        )
        w.writerows(table)
    (out / "paired.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
