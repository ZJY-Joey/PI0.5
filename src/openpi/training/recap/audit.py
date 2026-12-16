"""Offline check of reviewed RECAP recordings. No training, hardware, or writes in the input tree."""

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import unicodedata

import numpy as np

from openpi.training.recap import HORIZON
from openpi.training.recap import prepare
from openpi.training.recap import read_json
from openpi.training.recap import require

# These must be comparable between policies. Each policy uses its own normalization.
PROTOCOL = (
    "task_prompt",
    "hz",
    "timeout_s",
    "rtc_version",
    "horizon",
    "execute_steps",
    "denoise_steps",
    "start_type",
    "flange_to_tool",
    "camera_calibration",
    "controller_version",
)


def inspect_trial(folder, scratch, max_lag_ms):
    meta = read_json(folder / "meta.json")
    outcome = read_json(folder / "outcome.json")
    # Use the training reader itself, including full video decoding up to the final referenced frame.
    row = prepare.convert(folder, scratch, max_lag_ms)
    timeout = meta.get("timeout_s")
    require(
        timeout is None or (type(timeout) in (int, float) and timeout > 0 and np.isfinite(timeout * 30.0)),
        "无效的录制时限",
    )
    require(isinstance(meta.get("norm_stats_sha256", ""), (str, type(None))), "无效的归一化摘要")
    with np.load(scratch / f"{folder.name}.npz", allow_pickle=False) as data:
        human = data["human"]
        t = data["timestamp_ns"]
        lag = (t[:, None] - data["capture_ns"]) / 1e6
        # Unlike the raw CSV hash this stays identical when a copy receives a different trial ID.
        digest = hashlib.sha256()
        for key in ("timestamp_ns", "actions", "human"):
            digest.update(data[key].tobytes())
    boundaries = np.r_[0, np.flatnonzero(human[1:] != human[:-1]) + 1, len(human)]
    windows = [0, 0]
    for start, end in itertools.pairwise(boundaries):
        windows[int(human[start])] += max(0, int(end - start) - HORIZON + 1)
    for field, observed in (("human_steps", int(human.sum())), ("recorded_steps", len(human))):
        require(outcome.get(field, observed) == observed, f"{field} 与实际动作不一致")
    case = row["case"]
    require(isinstance(case, str) and case.strip(), "缺少摆位编号")
    return {
        **row,
        "model": meta.get("checkpoint_path") or row["model_id"],
        "norm": meta.get("norm_stats_sha256"),
        "protocol": {k: meta.get(k) for k in PROTOCOL},
        "trace": digest.hexdigest(),
        "max_camera_lag_ms": dict(zip(("base", "wrist"), lag.max(axis=0).round(2).tolist(), strict=True)),
        "autonomous_windows": windows[0],
        "approved_windows": windows[1] if row["corrections_approved"] else 0,
        "manual_windows": windows[1],
    }


def paired(rows):
    """Compare exact case IDs once. Never choose between repeated attempts using their outcomes."""
    by_model = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_model[row["model_sha256"]][row["case"]].append(row)
    reports = []
    for a, b in itertools.combinations(sorted(by_model), 2):
        left, right = by_model[a], by_model[b]
        outcomes = {"both": [], "a_only": [], "b_only": [], "neither": []}
        excluded = {}
        takeovers = [0, 0]
        for case in sorted(left.keys() | right.keys()):
            x, y = left.get(case, []), right.get(case, [])
            if not x or not y:
                excluded[case] = "缺少一侧"
                continue
            if len(x) != 1 or len(y) != 1:
                excluded[case] = "同摆位重复，需先指定比较轮次"
                continue
            first, second = x[0], y[0]
            if first["split"] != second["split"] or first["protocol"] != second["protocol"]:
                excluded[case] = "划分或运行设置不同"
                continue
            if first["trace"] == second["trace"]:
                excluded[case] = "两边动作及时间戳相同"
                continue
            result = {(True, True): "both", (True, False): "a_only", (False, True): "b_only", (False, False): "neither"}
            outcomes[result[first["success"], second["success"]]].append(case)
            for i, trial in enumerate((first, second)):
                takeovers[i] += int(trial["interventions"] > 0)
        reports.append(
            {
                "a": a,
                "b": b,
                "n": sum(map(len, outcomes.values())),
                "outcomes": outcomes,
                "takeovers": takeovers,
                "excluded": excluded,
            }
        )
    return reports


def audit(root, *, limit=900, max_lag_ms=80):
    require(limit >= HORIZON and 0 < max_lag_ms < float("inf"), "无效时限或滞后参数")
    base = Path(root).resolve(strict=True)
    reviewed = base if base.name == "reviewed" else base / "reviewed"
    require(reviewed.is_dir(), "请指定包含 reviewed/ 的录制根目录或 reviewed/ 本身")
    pending = reviewed.parent / "pending"
    rows, rejected = [], {}
    for folder in sorted(reviewed.iterdir()):
        if folder.is_dir():
            with tempfile.TemporaryDirectory(prefix="recap-audit-") as scratch:
                try:
                    rows.append(inspect_trial(folder, Path(scratch), max_lag_ms))
                except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
                    rejected[folder.name] = f"{type(exc).__name__} {exc}"
    blockers, warnings = [], []
    if rejected:
        blockers.append("存在不能完整导入的回合，详见逐条结果")
    try:
        prepare.check_split(rows)
    except ValueError as exc:
        blockers.append(str(exc))
    cases, copies, norms = defaultdict(set), defaultdict(list), defaultdict(set)
    models = {}
    for row in rows:
        case = unicodedata.normalize("NFKC", row["case"]).strip().casefold()
        cases[case].add(row["split"])
        copies[row["trace"]].append(row["name"])
        models[row["model_sha256"]] = row["model"]
        norms[row["model_sha256"]].add(row["norm"])
        name = row["name"]
        timeout = row["protocol"]["timeout_s"]
        if row["length"] > limit:
            blockers.append(f"{name} 超过价值模型 {limit} 步时限")
        if timeout is not None and round(timeout * 30) != limit:
            warnings.append(f"{name} 录制预算和价值模型时限不一致")
        if row["corrections_approved"] and not row["approved_windows"]:
            warnings.append(f"{name} 纠偏已获批，但没有连续 {HORIZON} 帧人工动作")
        if row["corrections_approved"] and not row["assisted"]:
            warnings.append(f"{name} 获批纠偏来自最终未成功的回合，需确认整段都适合标正")
    for key, splits in cases.items():
        if len(splits) > 1:
            blockers.append(f"训练与验证摆位冲突（忽略大小写、全半角与首尾空格） {key}")
    blockers.extend("动作、来源和时间戳完全重复 " + ", ".join(group) for group in copies.values() if len(group) > 1)
    for digest, hashes in norms.items():
        if len(hashes) > 1:
            warnings.append(f"同一权重 {digest[:12]} 出现不同归一化，请分开核对")
    if len(models) > 1:
        warnings.append("多个采集策略。导入器会合并所有通过的回合，请按实验目的选择训练批次")
    if any(any(v is None for v in r["protocol"].values()) for r in rows):
        warnings.append("部分运行设置或标定版本未记录，同编号仅能核对已有字段，需另查摆位照片和现场配置")
    coverage = {}
    for split in ("train", "val"):
        subset = [r for r in rows if r["split"] == split]
        successes = sum(r["success"] for r in subset)
        if subset and successes in (0, len(subset)):
            warnings.append(f"{split} 缺少自主成功或未自主完成样本，无法检查两类区分度")
        coverage[split] = {
            "episodes": len(subset),
            "cases": len({r["case"] for r in subset}),
            "autonomous_successes": successes,
            "assisted_successes": sum(r["assisted"] for r in subset),
            "autonomous_windows": sum(r["autonomous_windows"] for r in subset),
            "approved_windows": sum(r["approved_windows"] for r in subset),
        }
    if coverage["train"]["autonomous_windows"] < 2:
        blockers.append("train 自主窗口不足两个，无法同时产生正负优势标签")
    return {
        "root": str(reviewed),
        "limit": limit,
        "max_lag_ms": max_lag_ms,
        "pending": sorted(p.name for p in pending.iterdir() if p.is_dir()) if pending.is_dir() else [],
        "reviewed": rows,
        "rejected": rejected,
        "coverage": coverage,
        "models": models,
        "pairs": paired(rows),
        "blockers": blockers,
        "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description="逐条试导入已复核的真机记录，检查划分与配对，不更新模型")
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path("/media/changan/RTL9210C/pi_recording/training_raw/recap")
    )
    parser.add_argument("--limit", type=int, default=900)
    parser.add_argument("--max-lag-ms", type=float, default=80)
    parser.add_argument("--json", type=Path, help="另存为新的报告文件")
    parser.add_argument("--pretrain", action="store_true", help="存在整批训练阻断项时也返回非零退出码")
    args = parser.parse_args()
    report = audit(args.root, limit=args.limit, max_lag_ms=args.max_lag_ms)
    if args.json:
        require(Path(report["root"]).parent not in args.json.resolve().parents, "请将报告存到录制根目录之外")
        with args.json.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"试导入通过 {len(report['reviewed'])}，未通过 {len(report['rejected'])}，待处理 {len(report['pending'])}")
    for row in report["reviewed"]:
        lag = row["max_camera_lag_ms"]
        print(
            f"{row['name']}  {row['case']}  {row['split']}  最大图像滞后（全局/腕部） "
            f"{lag['base']:.2f}/{lag['wrist']:.2f} ms，连续窗口（自主/获批人工） "
            f"{row['autonomous_windows']}/{row['approved_windows']}"
        )
    for trial, reason in report["rejected"].items():
        print(f"未通过  {trial}  {reason}")
    for split, counts in report["coverage"].items():
        print(
            f"{split}  {counts['episodes']} 回合，{counts['cases']} 个摆位，自主成功 {counts['autonomous_successes']}，"
            f"辅助成功 {counts['assisted_successes']}，自主窗口 {counts['autonomous_windows']}，获批人工窗口 {counts['approved_windows']}"
        )
    for digest, path in report["models"].items():
        print(f"{digest[:12]}  {path}")
    for pair in report["pairs"]:
        x = pair["outcomes"]
        print(
            f"A {pair['a'][:12]}  B {pair['b'][:12]}  按摆位编号匹配 {pair['n']} 对，"
            f"仅 A 自主成功 {len(x['a_only'])}，仅 B {len(x['b_only'])}，都成功 {len(x['both'])}，"
            f"都未自主成功 {len(x['neither'])}，接管次数 A/B {pair['takeovers']}"
        )
        for case, reason in pair["excluded"].items():
            print(f"未配对  {case}  {reason}")
    for message in report["blockers"]:
        print(f"训练前需处理  {message}")
    for message in report["warnings"]:
        print(f"需复核  {message}")
    return int(bool(report["rejected"] or not report["reviewed"] or (args.pretrain and report["blockers"])))


if __name__ == "__main__":
    raise SystemExit(main())
