"""Map the operator's review to command indices, independently of Value predictions."""

import csv
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from openpi.training.recap import HORIZON
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap.real import timeout_end

LABEL_RULE = "reviewed_segments_v3_motion"


def press_intervals(record, count):
    """Inclusive control-frame intervals. Old episodes carry no interval annotations."""
    spans = record.get("hard_press_intervals", [])
    require(isinstance(spans, list), "invalid hard press intervals")
    for pair in spans:
        require(isinstance(pair, list) and len(pair) == 2, "invalid hard press interval")
        lo, hi = pair
        require(type(lo) is int and type(hi) is int and 0 <= lo <= hi < count, "invalid hard press frames")
    return spans


def review_signals(folder: Path, outcome, times, human):
    """A frame id is a camera counter, never an applied-command index."""
    trial = folder.name
    path = folder / "events.jsonl"
    marks = []
    safety = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            require(event["trial_id"] == trial, "event trial mismatch")
            if event["event_type"] == "failure_mark":
                marks.append(int(event["timestamp_ns"]))
            safety.append(event["event_type"])
    spans = press_intervals(outcome, len(times))
    if spans:
        require(not outcome.get("autonomous_success") and not outcome.get("assisted_success"), "hard press scored success")
    frame_id = outcome.get("first_failure_frame")
    if not marks and frame_id is not None:
        with (folder / "frames.csv").open(encoding="utf-8-sig") as f:
            marks = [
                int(r["capture_ns"])
                for r in csv.DictReader(f)
                if r.get("frame_id") == str(frame_id) and r["trial_id"] == trial
            ]
    cutoff = int(np.searchsorted(times, min(marks))) if marks else None
    # A reported but unlocatable first error cannot be treated as a clean autonomous segment.
    if frame_id is not None and cutoff is None:
        cutoff = 0
    safety.extend(outcome.get(k) or "" for k in ("terminal_reason", "first_failure_code"))
    flags = [re.sub(r"[\s_-]+", "", unicodedata.normalize("NFKC", s).casefold()) for s in safety]
    stop = any(
        flag.endswith("保护") or re.search("保护性?停|急停|protectivestop|emergencystop|^estop", flag) for flag in flags
    )
    return {
        "events_sha256": sha256(path) if path.is_file() else None,
        "first_failure_code": outcome.get("first_failure_code"),
        "failure_at": cutoff,
        **({"hard_press_intervals": spans} if spans else {}),
        "protective_stop": stop,
        "takeovers": (np.flatnonzero(human[1:] & ~human[:-1]) + 1).tolist(),
    }


def verify_review(row, human):
    meta = row.get("review")
    require(isinstance(meta, dict), "missing review metadata; run prepare again")
    transitions = (np.flatnonzero(human[1:] & ~human[:-1]) + 1).tolist()
    require(meta["takeovers"] == transitions, "takeover indices differ from recorded control")
    press_intervals(meta, len(human))
    t = meta["failure_at"]
    require(t is None or (type(t) is int and 0 <= t <= len(human)), "invalid failure index")
    require(type(meta["protective_stop"]) is bool, "invalid stop flag")


def exclusion(row, start, manual, *, manual_drops=None):
    """Apply before percentile calibration AND on load. Rejected windows cannot become unconditional examples."""
    review = row["review"]
    if review["protective_stop"]:
        return "protective_stop"
    if any(start <= hi and start + HORIZON > lo for lo, hi in review.get("hard_press_intervals", [])):
        return "hard_press"
    if manual:
        if not row["corrections_approved"]:
            return "not_approved"
        require(manual_drops is not None, "missing manual segment screening")
        return manual_drops.get(start)
    end = start + HORIZON
    if timeout_end(row, start):
        return "timeout"
    if end in review["takeovers"]:
        return "takeover_end"
    if end == row["length"] and not row["success"]:
        return "failure_end"
    if review["failure_at"] is not None and end > review["failure_at"]:
        return "failure_mark"
    return None
