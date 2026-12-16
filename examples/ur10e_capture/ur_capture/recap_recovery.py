"""Reconcile interrupted real recordings. Never promote an incomplete trial or replay actions."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import tempfile

if __package__:
    from . import recap_excel
    from . import recap_record as recorder
    from . import recap_storage as storage
else:
    import recap_excel
    import recap_record as recorder
    import recap_storage as storage


def replay_log(staging, trial):
    """Stop at the first torn line. Only confirmed controller samples can become actions."""
    journal = staging / "journal.jsonl"
    if not journal.is_file():
        return "没有日志"
    with journal.open("rb") as file:
        for line in file:
            if not line.endswith(b"\n"):
                return "忽略未写完整的末行"
            try:
                kind, item = json.loads(line)
                if kind == "trace" and item["command_id"] == len(trial.traces):
                    trial.end_ns = max(trial.end_ns, item["feedback_ns"])
                    trial.traces.append(item)
                elif kind == "event" and item["trial_id"] == trial.id:
                    trial.end_ns = max(trial.end_ns, item["timestamp_ns"])
                    trial.events.append(item)
                    if item["event_type"] == "failure_mark":
                        trial.first_failure = item["evidence_frame"]
                elif kind == "chunk":
                    index, chunk = item
                    if index == len(trial.chunks):
                        trial.chunks.append(chunk)
                    elif 0 <= index < len(trial.chunks):
                        trial.chunks[index] = chunk
                    else:
                        return "预测日志序号中断"
                else:
                    return "控制记录不连续"
            except (TypeError, KeyError, ValueError, IndexError):
                return "日志有损坏，保留此前连续部分"
    return "已读取完整日志行"


def readable_prefix(staging, trial_id):
    import cv2  # noqa: PLC0415

    parts = []
    count = 0
    while True:
        part = staging / f"{len(parts):06d}"
        if not part.is_dir() or part.is_symlink():
            break
        try:
            with (part / "frames.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            if (
                not rows
                or len(rows) % 2
                or any(
                    row["trial_id"] != trial_id
                    or row["camera_id"] != storage.CAMERAS[i % 2]
                    or int(row["video_index"]) != count + i // 2
                    for i, row in enumerate(rows)
                )
            ):
                break
            for key in storage.CAMERAS:
                video = cv2.VideoCapture(str(part / f"{key}.mp4"))
                try:
                    if (
                        not video.isOpened()
                        or any(not video.read()[0] for _ in range(len(rows) // 2))
                        or video.read()[0]
                    ):
                        return parts
                finally:
                    video.release()
        except (ValueError, KeyError, OSError, csv.Error, cv2.error):
            break
        count += len(rows) // 2
        parts.append(part)
    return parts


def needs_recovery(folder):
    if not (folder / "outcome.json").is_file():
        return True
    # Final merge errors can leave readable, sealed parts and a diagnostic outcome.
    return (folder / ".capture").is_dir() and not all(
        (folder / name).is_file() for name in ("base.mp4", "wrist.mp4", "frames.csv")
    )


def recover_trial(folder):
    """Recover only our own uncommitted folders. The original files remain untouched."""
    staging = folder / ".capture"
    dest = folder / "recovered"
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "录制中，跳过"
        if not needs_recovery(folder):
            return "已落盘，保留原判分"
        if dest.exists():
            return "已有恢复副本"
        if not staging.is_dir() or staging.is_symlink():
            return "缺少可恢复的分段，保留原件"
        meta = json.loads((folder / "meta.json").read_text())
        if meta["trial_id"] != folder.name or meta.get("data_origin") != "real":
            return "来源不符，保留原件"
        with tempfile.TemporaryDirectory(prefix=".recover-", dir=folder) as tmp:
            work = Path(tmp)
            # Reuse exactly the standard telemetry and action table layout. Journal poses
            # are already in model coordinates. Do not invent a controller close or result.
            trial = recorder.Trial.__new__(recorder.Trial)
            trial.id = folder.name
            trial.folder = work
            trial.schema = json.loads(recorder.TEMPLATE.read_text())
            trial.meta = {**meta, "train_allowed": False, "recovered": True}
            trial.transform = list
            trial.traces, trial.events, trial.chunks = [], [], []
            trial.end_ns = meta["start_ns"]
            trial.first_failure = None
            trial.held = False
            note = replay_log(staging, trial)
            trial.write_tables("interrupted", "录制中断，恢复副本仅用于诊断")
            parts = readable_prefix(staging, trial.id)
            frames = storage.merge_segments(staging, work, parts=parts) if parts else 0
            status = {
                "trial_id": trial.id,
                "journal": note,
                "confirmed_actions": len(trial.traces),
                "video_pairs": frames,
                "segments": len(parts),
                "train_allowed": False,
            }
            storage.write_json(work / "status.json", status)
            work.rename(dest)
            storage.sync_directory(folder)
        return f"已恢复 {len(trial.traces)} 条控制回读和 {frames} 对图像，仅用于诊断"
    finally:
        os.close(fd)


def recover(root):
    root = Path(root).resolve(strict=True)
    if recorder.CAPTURE_MOUNT in root.parents and not recorder.CAPTURE_MOUNT.is_mount():
        raise RuntimeError("采集盘未挂载")
    pending = root / "pending"
    results = {}
    if pending.is_dir():
        for folder in sorted(pending.iterdir()):
            if folder.is_symlink() or not folder.is_dir():
                continue
            try:
                if not needs_recovery(folder):
                    outcome = json.loads((folder / "outcome.json").read_text())
                    if outcome.get("valid_for_comparison"):
                        results[folder.name] = "上次归档中断，请重新确认判分"
                    continue
                results[folder.name] = recover_trial(folder)
            except Exception as exc:
                results[folder.name] = f"恢复失败，保留原件 {exc}"
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print("扫描历史回合，已保存的回合保持原样，异常恢复副本只供诊断。", flush=True)
    for name, message in recover(args.root).items():
        print(name, message, flush=True)
    if any(p.is_dir() and any(p.iterdir()) for p in (args.root / "pending", args.root / "reviewed")):
        recorder.schedule_audit(args.root)
        try:
            recap_excel.rebuild(args.root)
        except Exception as exc:
            print(f"Excel 重建失败，录制原件保留。{exc}", flush=True)
