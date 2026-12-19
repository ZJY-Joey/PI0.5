"""Update the value network and all D-window advantages after each completed DAgger round."""

from datetime import UTC
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

from cadence import STEPS
import numpy as np
from openpi.training.recap import HORIZON
from openpi.training.recap import sha256
from openpi.training.recap import value as round_value
from shared import RUN
from shared import read
from shared import require
from shared import write
from snapshot import BASE
from snapshot import LABELS
from snapshot import completed
from snapshot import snapshot
import torch

BATCH = 128
EPOCHS = 1
POLL = 30


def state(phase, step, **details):
    now = datetime.now(UTC).isoformat(timespec="seconds")
    status = dict(phase=phase, step=step, utc=now, pid=os.getpid(), **details)
    write(BASE / "status.json", status)
    if phase != "waiting":
        print(now, phase, step, details, flush=True)


def validate(root, folder, previous):
    rows = read(root / "manifest.json")
    report = read(folder / "report.json")
    require(report["manifest_sha256"] == sha256(root / "manifest.json"), "data changed during fit")
    require(report["horizon"] == HORIZON and report["schema"] == 1, "wrong window format")
    require(report.get("label_rule") == round_value.LABEL_RULE, "stale timeout policy")
    require(
        report["bins"] == 201 and report["reward_scale"] == 1800 and report["quantile"] == 0.6,
        "expected 201-bin valuation",
    )
    require(report["manual_windows"] == 0 and math.isfinite(report["best_val_mae"]), "invalid autonomous fit")
    for name, key in (("value.pt", "value"), ("predictions.npz", "predictions"), ("windows.jsonl", "windows")):
        require(sha256(folder / name) == report[key + "_sha256"], f"{name} changed")
    expected = sha256(previous / "value.pt") if previous else None
    require(report["initial_value_sha256"] == expected, "unexpected initial model")
    train = {r["name"]: r["length"] for r in rows if r["split"] == "train"}
    require(sum(train.values()) == report["train_frames"], "training frame count mismatch")
    expected_val = {r["name"] for r in rows if r["split"] == "val"}
    require(all(set(e["per_episode"]) == expected_val for e in report["validation"]), "validation mismatch")
    positives = total = dropped = reference_positive = 0
    reference = []
    by_name = {r["name"]: r for r in rows}
    # The standard writer orders windows by episode and start. Validate all windows before publication.
    with (folder / "windows.jsonl").open() as source:
        for name, n in train.items():
            row = by_name[name]
            drop = row.get("terminal_reason") == "timeout" and not row["success"] and not row["assisted"]
            dropped += int(drop)
            for start in range(n - HORIZON + 1 - int(drop)):
                w = json.loads(next(source))
                require(w["name"] == name and w["start"] == start and w["human"] is False, "unexpected window")
                a = w["advantage"]
                require(math.isfinite(a) and w["positive"] is (a > report["threshold"]), "invalid advantage")
                if row.get("advantage_reference", True):
                    reference.append(a)
                    reference_positive += int(w["positive"])
                positives += w["positive"]
                total += 1
        require(not source.readline(), "unexpected trailing windows")
    require(
        0 < positives == report["autonomous_positive"] < total == report["autonomous_windows"]
        and dropped == report["timeout_windows_dropped"]
        and len(reference) == report["reference_windows"]
        and float(np.quantile(reference, report["quantile"])) == report["threshold"]
        and reference_positive == report["reference_positive"],
        "label count mismatch",
    )
    return report


def fit(step, previous):
    state("preparing", step, previous=previous)
    root = snapshot(step)
    final = LABELS / str(step)
    parent = LABELS / str(previous) if previous else None
    if parent:
        prior = read(parent / "manifest.json")
        for row in prior:
            row["advantage_reference"] = False
        require(read(root / "manifest.json")[: len(prior)] == prior, "old rollout revisions changed")
    if not final.is_dir():
        state("fitting", step, previous=previous, batch=BATCH, epochs=EPOCHS, device="cpu")
        round_value.train(
            root, final, device="cpu", epochs=EPOCHS, batch=BATCH, limit=900, initial=parent, seed=42 + step
        )
    state("checking", step)
    report = validate(root, final, parent)
    shutil.copyfile(root / "manifest.json", final / "manifest.json")
    summary = {
        "step": step,
        "previous": previous,
        "RECAP_REAL": str(root),
        "RECAP_LABELS": str(final),
        "train_frames": report["train_frames"],
        "best_val_mae": report["best_val_mae"],
        "best_epoch": report["best_epoch"],
        "episodes": len(report["episodes"]),
        "positive": report["autonomous_positive"],
        "label_rule": report["label_rule"],
        "timeout_windows_dropped": report["timeout_windows_dropped"],
        "windows": report["autonomous_windows"],
        "threshold": report["threshold"],
        "bins": report["bins"],
        "reward_scale": report["reward_scale"],
        "reference_positive_rate": report["reference_positive"] / report["reference_windows"],
        "value_sha256": report["value_sha256"],
        "report_sha256": sha256(final / "report.json"),
        "code_sha256": sha256(Path(round_value.__file__)),
    }
    write(final / "ready.json", summary)
    write(BASE / "latest.json", summary)
    print("Published", summary, flush=True)


def run():
    require(
        Path(__file__).resolve().parent == BASE and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "wrong environment"
    )
    torch.set_num_interop_threads(1)
    torch.set_num_threads(8)
    write(BASE / "follower.pid.json", {"pid": os.getpid()})
    latest = BASE / "latest.json"
    attempts = 0
    while not (BASE / "STOP").exists():
        last = read(latest)["step"] if latest.exists() else None
        ready = completed()
        step = None
        if last is not None:
            require(last in ready and read(LABELS / str(last) / "ready.json") == read(latest), "invalid previous round")
            step = next((s for s in ready if s > last), None)
        elif ready:
            step = ready[-1]
        if step is None:
            if last is not None and (last == STEPS[-1] or read(RUN / "status.json")["phase"] == "completed"):
                state("completed", last)
                return
            state("waiting", last)
            time.sleep(POLL)
            continue
        try:
            fit(step, last)
            attempts = 0
        except Exception as exc:
            attempts += 1
            traceback.print_exc()
            state("retry" if attempts < 4 else "failed", step, error=str(exc), attempt=attempts)
            if attempts >= 4:
                raise
            time.sleep(POLL)
    state("stopped", read(latest)["step"] if latest.exists() else None)


if __name__ == "__main__":
    with (BASE / "follower.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
