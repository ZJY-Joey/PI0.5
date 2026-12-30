"""Standalone CPU tests for the human annotation package, including negative cases."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from press_mask import build
from press_mask import digest
from press_mask import reviewed_intervals
from press_mask import window_overlaps


def check(audit, out):
    raw = (out / "抓黄块_硬摁区间复核.csv").read_bytes()
    stats = json.loads((out / "summary.json").read_bytes())
    plan, press, excluded, episodes, summary = build(audit, raw)
    assert all(stats[k] == v for k, v in json.loads(json.dumps(summary)).items())
    assert stats["plan_sha256"] == digest((out / "plan.npz").read_bytes())
    with np.load(out / "plan.npz") as check_plan:
        assert all(np.array_equal(check_plan[k], v) for k, v in plan.items())
    with np.load(out / "frame_masks.npz") as frames:
        assert np.array_equal(press, frames["press"])
        assert np.array_equal(excluded, frames["excluded_policy_start"])
    for n in [1, 49, 50, 51, 110, 574]:
        for spans in [[(0, 0)], [(n - 1, n - 1)], [(0, n - 1)], [(n // 2, n // 2)]]:
            mask = window_overlaps(n, spans)
            direct = [any(start <= hi and start + 49 >= lo for lo, hi in spans) for start in range(n - 49)]
            assert np.array_equal(mask, direct)
    assert np.flatnonzero(window_overlaps(200, [(53, 54), (56, 60)])).tolist() == list(range(4, 61))
    full_rows = [json.loads(s) for s in (audit / "input/bundle/selection.jsonl").read_text().splitlines()]
    trials = {r["id"]: r for r in full_rows}
    users = json.loads((audit / "user_judgments_20261229.json").read_text())["judgments"]
    table = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    for field, value in [
        (0, "P99"),
        (1, "unknown"),
        (2, "仅价值训练池"),
        (3, "442"),
        (4, "200"),
        (5, "-1"),
        (5, "421"),
        (6, "443"),
        (7, "待复核"),
    ]:
        alt = [r[:] for r in table]
        alt[1][field] = value
        buf = io.StringIO()
        csv.writer(buf).writerows(alt)
        try:
            reviewed_intervals(buf.getvalue().encode(), trials, users)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad annotation passed: {field}={value}")
    for variant in [table[:-1], [*table, table[1]]]:
        buf = io.StringIO()
        csv.writer(buf).writerows(variant)
        try:
            reviewed_intervals(buf.getvalue().encode(), trials, users)
        except ValueError:
            pass
        else:
            raise AssertionError("missing or duplicate trial passed")
    ix = plan["indices"]
    keep = plan["loss_keep"]
    # Independent inclusive intersection test using only operator CSV, lengths and ordering.
    offsets = np.cumsum([0] + [r["frames"] for r in full_rows])
    ij = {r["id"]: i for i, r in enumerate(full_rows)}
    expected = np.ones_like(keep)
    for record in table[1:]:
        origin = offsets[ij[record[1]]]
        lo, hi = int(record[5]), int(record[6])
        expected &= ~((ix + 49 >= origin + lo) & (ix <= origin + hi) & (ix >= origin) & (ix < origin + int(record[3])))
    assert np.array_equal(expected, keep)
    assert (press[ix[~keep]] == 0).sum() == 464
    assert len(episodes) == 25
    assert (press == 1).sum() == 1657
    with np.load(audit / "value/labels.npz") as v:
        ids, values, adv, positive = (v[k] for k in ["ids", "values", "adv", "positive"])
        assert np.all(np.diff(ids) > 0)
        q = json.loads((audit / "value/labels.json").read_bytes())["threshold"]
        drop = ix[~keep]
        positions = np.searchsorted(ids, drop)
        assert np.array_equal(ids[positions], drop)
        assert not positive[positions].any()
        print(
            "masked",
            len(drop),
            "starts before interval",
            int((press[drop] == 0).sum()),
            "above Clean threshold",
            int((adv[positions] >= q).sum()),
            "positive",
            int(positive[positions].sum()),
        )
        for e in episodes:
            if e["policy"]:
                y = values[np.searchsorted(ids, e["offset"] + np.array(e["intervals"][0]))]
                print(
                    e["code"],
                    e["intervals"][0],
                    e["masked"],
                    round(float(y[0]), 6),
                    round(float(y[1]), 6),
                    round(float(y[1] - y[0]), 6),
                )
    print("PASS: 32,000 windows, 25 episodes, 11 invalid-input cases, both endpoints and overlapping windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.audit, args.out)
