"""Read-only audit of published MYK v1 or v2 value results."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(base, step, *, folder=None):
    run = base.parent
    if folder is None:
        folder = base / "labels" / str(step)
    report = read(folder / "report.json")
    ready = read(folder / "ready.json")
    require(sha(folder / "report.json") == ready["report_sha256"], "report changed")
    for key, file in (
        ("predictions", "predictions.npz"),
        ("manifest", "manifest.json"),
        ("windows", "windows.jsonl"),
        ("value", "value.pt"),
    ):
        require(sha(folder / file) == report[key + "_sha256"], f"bad {file}")
    rows = read(folder / "manifest.json")
    limit, h, tau = report["limit"], report["horizon"], report["threshold"]
    require(limit == 900 and h == 50 and report["manual_windows"] == 0, "expected autonomous yellow task")
    scale = report.get("reward_scale", limit)
    rule = report.get("label_rule")
    dropping = rule == "drop_autonomous_timeout_end_v1"
    require(dropping or rule in (None, "autonomous_timeout_end_negative_v1"), "unknown label rule")
    targets = "recap_value_v2" if report.get("bins") == 201 else "recap_value_v1"
    threshold_scores = []
    checked = 0
    examples = {}
    groups = {}
    max_err = 0.0
    max_target_err = 0.0
    with (
        np.load(folder / "predictions.npz", allow_pickle=False) as predictions,
        (folder / "windows.jsonl").open() as labels,
    ):
        for row in rows:
            name = row["name"]
            n = row["length"]
            success = row["success"]
            sp = row["split"]
            case = row["case"]
            source = run / row["path"]
            result = read(source / "summary.json")
            proof = read(source / "verification.json")
            require(
                proof["verified"]
                and proof["source"] == "policy"
                and proof["sha256"]["summary.json"] == sha(source / "summary.json")
                and proof["sha256"]["trajectory.npz"] == row["trajectory_sha256"]
                and result["success"] is success
                and result["executed_steps"] == n
                and result["observation_frames"] == n + 1
                and not row["assisted"]
                and result["terminal_reason"] == ("success" if success else "timeout")
                and (success or n == limit),
                name,
            )
            target_csv = run / targets / "labels" / sp / str(row["step"]) / f"{case}.csv"
            require(sha(target_csv) == row["labels_sha256"], name)
            csv_data = np.array(list(csv.reader(io.StringIO(target_csv.read_text())))[1:], dtype=np.float64)
            require(
                len(csv_data) == n
                and np.array_equal(csv_data[:, 0], np.arange(n))
                and np.array_equal(csv_data[:, 4], np.arange(n) == n - 1),
                name,
            )
            reward = csv_data[:, 1]
            require(np.all(reward[:-1] == -1 / scale) and reward[-1] == (0 if success else -limit / scale), name)
            # Sum the actual archived rewards, without calling the target or advantage implementation.
            returns = np.cumsum(reward[::-1])[::-1]
            err = float(np.max(np.abs(returns - csv_data[:, 2])))
            max_target_err = max(max_target_err, err)
            require(err < 1e-6, name)
            v = predictions[name].astype(np.float64)
            require(len(v) == n and np.isfinite(v).all(), name)
            # At episode end, the value of the absorbing state is zero.
            estimate = np.convolve(reward, np.ones(h), mode="valid") + np.r_[v[h:], 0] - v[: n - h + 1]
            veto = rule == "autonomous_timeout_end_negative_v1" and result["terminal_reason"] == "timeout"
            excluded = dropping and result["terminal_reason"] == "timeout"
            eligible = estimate[:-1] if excluded else estimate
            if sp == "train":
                lines = [json.loads(next(labels)) for _ in range(len(eligible))]
                require(
                    all(
                        w["name"] == name
                        and w["start"] == i
                        and w["human"] is False
                        and w["positive"] is (w["advantage"] > tau and not (veto and i == n - h))
                        for i, w in enumerate(lines)
                    ),
                    name,
                )
                stored = np.array([w["advantage"] for w in lines])
                max_err = max(max_err, float(np.max(np.abs(stored - eligible), initial=0)))
                require(max_err < 1e-6, name)
                checked += len(stored)
                if row.get("advantage_reference", True):
                    threshold_scores.extend(stored)
            else:
                stored = eligible
            marked = stored > tau
            if veto:
                marked[-1] = False
            # Known time budget only. This never uses the future outcome or actual end time.
            floor = -(2 * limit - 1 - np.arange(n)) / scale
            group = groups.setdefault(sp + ("_success" if success else "_timeout"), [])
            group.append(
                {
                    "v": v[-h],
                    "a": None if excluded else stored[-1],
                    "prev": stored[-1 if excluded else -2] if n > h else None,
                    "dropped": int(excluded),
                    "terminal_return": returns[-h],
                    "worst_possible": floor[-h],
                    "positive": int(marked.sum()),
                    "last_marked": None if excluded else bool(marked[-1]),
                    "windows": len(stored),
                    "ends_below_floor": int(v[-h] < floor[-h] - 1e-6),
                    "earlier_below_floor": int((v[:-h] < floor[:-h] - 0.01).sum()),
                    "at_100_left": float(v[-100]) if n >= 100 else None,
                }
            )
            if (row["step"], case) in {(5000, "D301"), (4000, "D001")}:
                examples[name] = {
                    "reward_last": reward[-1],
                    "V_penultimate_start": v[-h - 1] if n > h else None,
                    "V_last_frame": v[-1],
                    **group[-1],
                }
        require(not labels.readline(), "trailing windows")
    require(
        checked == report["autonomous_windows"]
        and len(threshold_scores) == report.get("reference_windows", checked)
        and abs(float(np.quantile(threshold_scores, report["quantile"])) - tau) < 1e-12,
        "threshold mismatch",
    )
    train = [x for k, group in groups.items() if k.startswith("train_") for x in group]
    require(sum(x["positive"] for x in train) == report["autonomous_positive"], "wrong positive count")
    if dropping:
        require(len(groups.get("train_timeout", [])) == report["timeout_windows_dropped"], "wrong excluded count")
        require(
            checked + report["timeout_windows_dropped"]
            == sum(r["length"] - h + 1 for r in rows if r["split"] == "train"),
            "invalid window coverage",
        )
    elif rule:
        timeouts = groups.get("train_timeout", [])
        require(len(timeouts) == report["timeout_windows"], "wrong timeout count")
        require(sum(x["a"] > tau for x in timeouts) == report["timeout_overrides"], "wrong override count")
    out = {
        "label_rule": rule,
        "step": step,
        "report_sha256": ready["report_sha256"],
        "train_windows_checked": checked,
        "reference_windows": len(threshold_scores),
        "advantage_max_absolute_error": max_err,
        "return_max_absolute_error": max_target_err,
        "threshold": tau,
        "examples": examples,
        "splits": {},
    }
    for key, group in groups.items():
        n = len(group)
        out["splits"][key] = {
            "episodes": n,
            "mean_V_at_terminal_window_start": float(np.mean([x["v"] for x in group])),
            "mean_return": float(np.mean([x["terminal_return"] for x in group])),
            "dropped": sum(x["dropped"] for x in group),
            "last_positive": sum(x["last_marked"] is True for x in group),
            "last_negative": sum(x["last_marked"] is False for x in group),
            "last_above_threshold": sum(x["a"] is not None and x["a"] > tau for x in group),
            "previous_positive": sum(x["prev"] is not None and x["prev"] > tau for x in group),
            "last_positive_after_feasible_floor_fixed_threshold": None
            if dropping
            else sum(x["terminal_return"] - max(x["v"], x["worst_possible"]) > tau for x in group),
            **{k: sum(x[k] for x in group) for k in ("windows", "positive", "ends_below_floor", "earlier_below_floor")},
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int)
    parser.add_argument("--base", type=Path, default=Path.cwd())
    parser.add_argument("--folder", type=Path, help="Check a staged label revision against the original rollouts")
    args = parser.parse_args()
    print(json.dumps(audit(args.base, args.step, folder=args.folder), indent=2, default=int, allow_nan=False))
