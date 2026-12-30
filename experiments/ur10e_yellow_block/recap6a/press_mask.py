"""Align reviewed control-frame intervals with an immutable RECAP-5 Clean plan."""
# ruff: noqa: RUF001 - exact Chinese column names in the operator review CSV.

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

HORIZON = 50
CLEAN_PLAN = "7ba33758b88553dbff80813f352c460e5796db6d8084da2ef7798f7e32080dbc"
CLEAN_SELECTION = "caceb99d3b9ae983b6dbbd61c74d57f9b6b576450455887861893979789649d6"
JUDGMENTS = "a4a481bbfc210de9ea07b8f96853490e7f6366376d236dbcb6c3afb25e1fe95b"


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reviewed_intervals(blob, rows, judgments):
    """Use full episode IDs. Display codes can refer to different trials in other audits."""
    hard = {j["id"]: j for j in judgments if j["status"] == "hard_press_failure"}
    intervals = {key: [] for key in hard}
    reader = csv.DictReader(io.StringIO(blob.decode("utf-8-sig"), newline=""))
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "bad CSV columns")
    for line, rec in enumerate(reader, 2):
        ep = rec["回合ID"]
        require(ep in hard and ep in rows, f"line {line}: unknown/non-press trial {ep}")
        row, judge = rows[ep], hard[ep]
        require(rec["状态"] == "已标注" and None not in rec, f"{ep}: incomplete review")
        require(row["kind"] == "rollout" and row["split"] == "train", f"{ep}: wrong split")
        require(not row["success"] and not row["assisted"] and row["terminal"] == -300, f"{ep}: outcome")
        require(row["policy"] == (judge["group"] == "policy"), f"{ep}: pool mismatch")
        require(rec["终审编号"] == judge["code"], f"{ep}: wrong code")
        require(rec["用途"] == ("策略和价值训练池" if row["policy"] else "仅价值训练池"), f"{ep}: role")
        require(int(rec["控制帧数"]) == row["frames"], f"{ep}: frame count")
        refs = [int(x) for x in rec["参考松爪帧（全部）"].split("/") if x.strip()]
        require(refs == row["motion"]["release_indices"], f"{ep}: release references changed")
        lo, hi = int(rec["硬摁开始帧（含）"]), int(rec["硬摁结束帧（含）"])
        require(0 <= lo <= hi < row["frames"], f"{ep}: invalid inclusive range {lo}..{hi}")
        require(all(hi < a or lo > b for a, b in intervals[ep]), f"{ep}: overlapping annotations")
        intervals[ep].append((lo, hi))
    missing = [key for key, parts in intervals.items() if not parts]
    require(not missing, f"missing intervals: {missing}")
    return {key: sorted(parts) for key, parts in intervals.items()}


def window_overlaps(count, parts, horizon=HORIZON):
    """Index i denotes the closed control-frame window [i, i + horizon - 1]."""
    require(horizon > 0 and count >= 0, "invalid size")
    excluded = np.zeros(max(0, count - horizon + 1), dtype=bool)
    for lo, hi in parts:
        require(0 <= lo <= hi < count, "invalid interval")
        excluded[max(0, lo - horizon + 1) : hi + 1] = True
    return excluded


def build(audit, annotation):
    base = audit / "input/bundle"
    selection = (base / "selection.jsonl").read_bytes()
    decisions = (audit / "user_judgments_20261229.json").read_bytes()
    frozen = (audit / "plan.npz").read_bytes()
    require(digest(selection) == CLEAN_SELECTION and digest(decisions) == JUDGMENTS, "Clean dataset mismatch")
    require(digest(frozen) == CLEAN_PLAN, "Clean sampling plan mismatch")
    with np.load(io.BytesIO(frozen), allow_pickle=False) as src:
        plan = dict(src)
    rows = [json.loads(line) for line in selection.splitlines()]
    by_id = {r["id"]: r for r in rows}
    judges = json.loads(decisions)["judgments"]
    parts = reviewed_intervals(annotation, by_id, judges)
    codes = {j["id"]: j["code"] for j in judges}
    require(len(rows) == len(by_id) == 530 and len(parts) == 25, "unexpected population")
    ix = plan["indices"]
    require(ix.shape == (2000, 16) and np.unique(ix).size == ix.size, "unexpected plan shape")
    sizes = [r["frames"] for r in rows]
    offsets = np.cumsum([0, *sizes])
    total = int(offsets[-1])
    gate = np.zeros(total, dtype=bool)
    excluded = np.zeros(total, dtype=bool)
    # -1 is outside this 25-episode review, 0 means outside the annotated span, not success.
    press = np.full(total, -1, dtype=np.int8)
    details = []
    sampled = np.full(total, -1, dtype=np.int64)
    require(np.all((ix >= 0) & (ix < total)), "out-of-range sample")
    sampled[ix.ravel()] = np.arange(ix.size)
    demoflags = np.zeros(total, dtype=bool)
    for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True):
        key, n = row["id"], row["frames"]
        if row["policy"]:
            require(row["split"] == "train" and not row["assisted"], "invalid policy source")
            stop = n if row["failure_at"] is None else row["failure_at"]
            gate[begin : begin + max(0, stop - HORIZON + 1)] = True
            demoflags[begin:end] = row["kind"] == "sft"
        if key not in parts:
            continue
        spans = parts[key]
        press[begin:end] = 0
        for lo, hi in spans:
            press[begin + lo : begin + hi + 1] = 1
        conflict = window_overlaps(n, spans)
        limit = begin + len(conflict)
        excluded[begin:limit] = conflict & gate[begin:limit]
        chosen = sampled[begin:end] >= 0
        drop = excluded[begin:end] & chosen
        details.append(
            {
                "code": codes[key],
                "id": key,
                "policy": row["policy"],
                "session": row["source_session"],
                "frames": n,
                "offset": int(begin),
                "intervals": spans,
                "release_indices": row["motion"]["release_indices"],
                "press_frames": int((press[begin:end] == 1).sum()),
                "candidates": int(excluded[begin:end].sum()),
                "drawn": int(chosen.sum()),
                "masked": int(drop.sum()),
                "retained": int(chosen.sum() - drop.sum()),
            }
        )
    require(gate[ix].all() and (demoflags[ix].sum(1) == 8).all(), "out of pool")
    keep = ~excluded[ix]
    # Independent frame-level check for every actual batch slot, including boundaries and unreviewed rows.
    frame_windows = np.lib.stride_tricks.sliding_window_view(press, HORIZON)
    require(np.array_equal(keep, ~(frame_windows[ix] == 1).any(axis=-1)), "frame-mask mismatch")
    require(
        not ((~keep) & (plan["positive"] | plan["conditional"] | plan["dropped"] | demoflags[ix])).any(),
        "mask intersects demo, positive, or dropped-positive",
    )
    require(not excluded[plan["starts"]].any() and len(plan["starts"]) == 108, "validation changed")
    require(keep.any(axis=1).all(), "empty global batch")
    plan["loss_keep"] = keep
    details.sort(key=lambda r: r["code"])
    metrics = {}
    for step in (500, 1000, 2000):
        receipt = json.loads((audit / f"policy/{step}/receipt.json").read_bytes())
        require(receipt["plan_sha256"] == CLEAN_PLAN and receipt["step"] == step, "receipt mismatch")
        s = keep[:step]
        metrics[step] = {
            "draws": s.size,
            "masked": int((~s).sum()),
            "retained": int(s.sum()),
            "positive_prompt": int(plan["conditional"][:step].sum()),
            "effective_plain": int((s & ~plan["conditional"][:step]).sum()),
            "affected_batches": int((~s).any(1).sum()),
            "min_active": int(s.sum(1).min()),
        }
    summary = {
        "variant": "RECAP-6A",
        "clean_plan_sha256": CLEAN_PLAN,
        "selection_sha256": CLEAN_SELECTION,
        "judgments_sha256": JUDGMENTS,
        "annotation_sha256": digest(annotation),
        "window": HORIZON,
        "rule": "Zero loss on whole 50-frame windows intersecting an inclusive press interval; no shift or padding.",
        "intervals": sum(map(len, parts.values())),
        "control_frames": int((press >= 0).sum()),
        "press_frames": int((press == 1).sum()),
        "policy_press_frames": sum(r["press_frames"] for r in details if r["policy"]),
        "covered_episodes": len(parts),
        "policy_episodes": sum(r["policy"] for r in details),
        "eligible_self": int((gate & ~demoflags).sum()),
        "excluded_candidates": int(excluded.sum()),
        "drawn_from_press": sum(r["drawn"] for r in details),
        "retained_from_press": sum(r["retained"] for r in details),
        "excluded_positive": 0,
        "checkpoints": metrics,
    }
    return plan, press, excluded, details, summary


def write(audit, csv_path, out):
    blob = csv_path.read_bytes()
    plan, press, excluded, details, summary = build(audit, blob)
    out.mkdir(parents=True, exist_ok=False)
    (out / "抓黄块_硬摁区间复核.csv").write_bytes(blob)
    np.savez(out / "plan.npz", **plan)
    np.savez(out / "frame_masks.npz", press=press, excluded_policy_start=excluded)
    summary["plan_sha256"] = digest((out / "plan.npz").read_bytes())
    summary["loss_keep_sha256"] = digest(plan["loss_keep"].tobytes())
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (out / "intervals.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in details))
    with (out / "逐回合核对.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        outcsv = csv.writer(fp)
        outcsv.writerow(
            [
                "终审编号",
                "回合ID",
                "训练池",
                "硬摁区间（含首尾）",
                "硬摁帧数",
                "相交候选窗",
                "Clean实际抽中窗",
                "屏蔽窗",
                "保留窗",
            ]
        )
        for r in details:
            outcsv.writerow(
                [
                    r["code"],
                    r["id"],
                    "Policy + Value" if r["policy"] else "仅 Value",
                    " / ".join(f"{a}–{b}" for a, b in r["intervals"]),
                    r["press_frames"],
                    r["candidates"],
                    r["drawn"],
                    r["masked"],
                    r["retained"],
                ]
            )
    with (out / "屏蔽窗口.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        outcsv = csv.writer(fp)
        outcsv.writerow(
            [
                "训练步数（从1起）",
                "批内序号（从0起）",
                "终审编号",
                "回合ID",
                "窗口首帧",
                "窗口末帧（含）",
                "交叠帧数",
                "全局起点",
            ]
        )
        for step, slot in np.argwhere(~plan["loss_keep"]):
            i = int(plan["indices"][step, slot])
            r = next(r for r in details if r["offset"] <= i < r["offset"] + r["frames"])
            t = i - r["offset"]
            outcsv.writerow(
                [step + 1, slot, r["code"], r["id"], t, t + HORIZON - 1, int((press[i : i + HORIZON] == 1).sum()), i]
            )
    hashes = [f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(out.iterdir())]
    (out / "SHA256SUMS").write_text("".join(hashes))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("audit", type=Path, help="Frozen RECAP-5 Clean local audit directory")
    cli.add_argument("csv", type=Path)
    cli.add_argument("out", type=Path, help="New output directory")
    args = cli.parse_args()
    write(args.audit, args.csv, args.out)
