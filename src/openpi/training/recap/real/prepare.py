"""Convert reviewed robot recordings. Only past observations and actually applied targets are eligible."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import av
import numpy as np
from PIL import Image

from openpi.shared.ur10e_pose import pose_on_home_branch
from openpi.training.recap import HORIZON
from openpi.training.recap import PROMPT
from openpi.training.recap import new_directory
from openpi.training.recap import read_json
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap.real import real_policy
from openpi.training.recap.real.review import review_signals

STATE = ["tcp_x_m", "tcp_y_m", "tcp_z_m", "rx_rad", "ry_rad", "rz_rad", "gripper_feedback"]
ACTION = ["target_x_m", "target_y_m", "target_z_m", "target_rx_rad", "target_ry_rad", "target_rz_rad", "target_gripper"]


def table(path, trial):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(rows and all(row["trial_id"] == trial for row in rows), f"{path}: missing or inconsistent trial ID")
    return rows


def timestamps(rows, key):
    times = np.array([int(r[key]) for r in rows], np.int64)
    require(len(times) and np.all(np.diff(times) > 0), f"{key} must be strictly increasing")
    return times


def align(times, commands, max_lag_ms):
    i = np.searchsorted(times, commands, side="right") - 1
    require(np.all(i >= 0), "no past observation at command time")
    lag = (commands - times[i]) / 1e6
    require(lag.max() <= max_lag_ms, f"stale observation: {lag.max():.2f} ms")
    return i


def camera(folder, frames, camera_id, t, max_lag_ms, dest):
    rows = [r for r in frames if r["camera_id"] == camera_id]
    # The frame must already have arrived when the controller applies the command.
    captured = timestamps(rows, "capture_ns")
    received = timestamps(rows, "receipt_ns")
    require(np.all(received >= captured), f"{camera_id}: capture after receipt")
    index = align(received, t, max_lag_ms)
    require(np.all(t - captured[index] <= max_lag_ms * 1e6), f"{camera_id}: stale capture")
    frames = [int(r["video_index"]) for r in rows]
    require(frames[0] >= 0 and np.all(np.diff(frames) > 0), f"{camera_id}: invalid video index")
    requested = np.asarray(frames)[index]
    pos = 0
    with av.open(str(folder / f"{camera_id}.mp4")) as stream:
        for i, frame in enumerate(stream.decode(video=0)):
            if i == requested[pos]:
                image = frame.to_ndarray(format="rgb24")
                require(image.shape[1] * 3 == image.shape[0] * 4, "expected 4:3 input, no implicit crop")
                end = int(np.searchsorted(requested, i, side="right"))
                dest[pos:end] = np.asarray(Image.fromarray(image).resize((224, 168), Image.Resampling.BILINEAR))
                pos = end
                if pos == len(t):
                    break
    require(pos == len(t), f"{camera_id}: missing video frames")
    return captured[index]


def recording_info(folder):
    meta = read_json(folder / "meta.json")
    require(
        meta.get("data_origin") == "real" and meta.get("train_allowed") is True,
        "simulation or diagnostic run excluded from real training",
    )
    result = read_json(folder / "outcome.json")
    trial = meta["trial_id"]
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", trial) and trial == folder.name, "invalid trial_id")
    require(
        meta["split"] in ("train", "val") and meta["case_id"].strip(), f"{trial}: explicit train/val split required"
    )
    require(meta["task_prompt"] == PROMPT and meta["hz"] == 30, f"{trial}: wrong task/rate")
    require(
        meta["coordinate_frame"] == "ur_base"
        and meta["action_units"] == ["m", "m", "m", "rad", "rad", "rad", "open_positive"],
        "wrong frame or units",
    )
    require(
        real_policy(meta["model_id"]) and meta["model_id"] == meta["training_config"],
        f"{trial}: expected a real yellow policy",
    )
    for key in ("model_sha256", "norm_stats_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", meta[key]), f"{trial}: missing {key}")
    require(
        meta["horizon"] == HORIZON and np.isfinite(meta["timeout_s"]) and meta["timeout_s"] > 0,
        f"{trial}: invalid horizon or timeout",
    )
    return meta, result


def check_signals(folder, cache, max_lag_ms, meta, result):
    """Decode and align signals without granting a comparison label or any training approval."""
    trial = meta["trial_id"]
    actions = table(folder / "applied.csv", trial)
    t = timestamps(actions, "timestamp_ns")
    require(int(meta["start_ns"]) <= t[0] and t[-1] <= int(result["end_ns"]), "commands outside episode")
    source = [r["source"] for r in actions]
    require(set(source) <= {"model", "human"}, "expected applied.source = model or human")
    human = np.asarray(source) == "human"
    # Holding the robot for explicit handoff confirmation has no action targets.
    # Neither the value model nor the policy forms a window across this boundary.
    same_owner = human[1:] == human[:-1]
    intervals = np.diff(t)[same_owner]
    require(
        len(t) >= HORIZON and np.all((intervals >= 15_000_000) & (intervals <= 55_000_000)),
        f"{trial}: expected a continuous 30Hz segment for each control source",
    )
    require(not human[0], "expected an autonomous start")
    interventions = int(np.count_nonzero(human[1:] & ~human[:-1]))
    require(result["interventions"] == interventions, "takeover count disagrees with applied actions")
    require(
        result.get("recorded_steps", len(t)) == len(t) and result.get("human_steps", human.sum()) == human.sum(),
        "recorded lengths disagree with applied actions",
    )
    telemetry = table(folder / "telemetry.csv", trial)
    ti = align(timestamps(telemetry, "timestamp_ns"), t, max_lag_ms)
    state = np.asarray([[r[k] for k in STATE] for r in telemetry], np.float32)[ti]
    target = np.asarray([[r[k] for k in ACTION] for r in actions], np.float32)
    require(np.isfinite(state).all() and np.isfinite(target).all(), "non-finite robot values")
    state, target = pose_on_home_branch(state), pose_on_home_branch(target)
    require(np.max(abs(state[:, 6])) <= 1.001 and np.max(abs(target[:, 6])) <= 1.001, "gripper outside [-1,1]")
    frames = table(folder / "frames.csv", trial)
    images = np.lib.format.open_memmap(cache / f"{trial}.npy", "w+", np.uint8, (len(t), 2, 168, 224, 3))
    capture = [camera(folder, frames, key, t, max_lag_ms, images[:, j]) for j, key in enumerate(("base", "wrist"))]
    require(np.max(abs(capture[0] - capture[1])) <= max_lag_ms * 1e6, "unsynchronized camera pair")
    images.flush()
    np.savez(
        cache / f"{trial}.npz",
        state=state,
        actions=target,
        human=human,
        timestamp_ns=t,
        capture_ns=np.stack(capture, axis=1),
    )
    return t, human, interventions


def convert(folder, cache, max_lag_ms):
    meta, result = recording_info(folder)
    trial = meta["trial_id"]
    require(
        result["valid_for_comparison"] is True and not result["control_error"] and result["reviewer"],
        f"{trial}: invalid, unreviewed or controller error",
    )
    success = result["autonomous_success"]
    assisted = result["assisted_success"]
    require(type(success) is bool and type(assisted) is bool and result["terminal_reason"], "missing outcome")
    t, human, interventions = check_signals(folder, cache, max_lag_ms, meta, result)
    require((not success or not human.any()) and (not assisted or human.any()), "invalid takeover outcome")
    require(result["terminal_reason"] not in ("interrupted", "control_abort", "control_error"), "aborted recording")
    require(not result.get("corrections_approved") or human.any(), "approved intervention missing")
    limit = round(meta["timeout_s"] * 30)
    require(len(t) <= limit, f"{trial}: more applied actions than the time budget")
    with np.load(cache / f"{trial}.npz") as z:
        digest = hashlib.sha256(t.tobytes() + z["actions"].tobytes() + human.tobytes()).hexdigest()
    return {
        "name": trial,
        "kind": "rollout",
        "data_origin": "real",
        "limit": limit,
        "trace_sha256": digest,
        "norm_stats_sha256": meta["norm_stats_sha256"],
        "meta_sha256": sha256(folder / "meta.json"),
        "outcome_sha256": sha256(folder / "outcome.json"),
        **{
            key: meta.get(key)
            for key in (
                "test_session_id",
                "session_name",
                "weight_name",
                "checkpoint_name",
                "session_id",
                "checkpoint_path",
                "execute_steps",
                "rtc_version",
                "denoise_steps",
            )
        },
        "length": len(t),
        "split": meta["split"],
        "case": meta["case_id"].strip(),
        "model_id": meta["model_id"],
        "model_sha256": meta["model_sha256"],
        "success": success,
        "assisted": assisted,
        "interventions": interventions,
        "terminal_reason": result["terminal_reason"],
        "corrections_approved": result.get("corrections_approved") is True,
        "review": review_signals(folder, result, t, human),
        "applied_sha256": sha256(folder / "applied.csv"),
        "arrays_sha256": sha256(cache / f"{trial}.npz"),
        "images_sha256": sha256(cache / f"{trial}.npy"),
    }


def case_key(value):
    return unicodedata.normalize("NFKC", value).strip().casefold()


def check_split(rows):
    require(rows and {r["split"] for r in rows} == {"train", "val"}, "need separate train and val episodes")
    require(
        all(r["kind"] == "rollout" and r["data_origin"] == "real" and real_policy(r["model_id"]) for r in rows),
        "only reviewed real rollouts are supported",
    )
    for key in (
        "model_sha256",
        "norm_stats_sha256",
        "model_id",
        "limit",
        "rtc_version",
        "execute_steps",
        "denoise_steps",
    ):
        require(len({r[key] for r in rows}) == 1, f"mixed {key}: select a single collection policy and time budget")
    for key in ("name", "trace_sha256", "applied_sha256"):
        require(len({r[key] for r in rows}) == len(rows), f"duplicate {key}")
    train = {case_key(r["case"]) for r in rows if r["split"] == "train"}
    overlap = train & {case_key(r["case"]) for r in rows if r["split"] == "val"}
    require(not overlap, f"train/val case leak: {sorted(overlap)}")
    groups = {case_key(str(r.get("placement_group", r["case"]))) for r in rows if r["split"] == "train"}
    require(
        not any(case_key(str(r.get("placement_group", r["case"]))) in groups for r in rows if r["split"] == "val"),
        "train/val placement group overlap",
    )


def reviewed(recordings):
    path = recordings.resolve(strict=True)
    if path.name != "reviewed":
        path /= "reviewed"
    require(path.is_dir(), f"expected the recording root or reviewed/ folder: {path}")
    for d in sorted(path.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            require(not d.is_symlink(), f"unexpected symlink: {d}")
            yield d, read_json(d / "meta.json")


def inventory(recordings):
    counts = Counter()
    for folder, m in reviewed(recordings):
        result = read_json(folder / "outcome.json")
        key = tuple(
            m.get(k) for k in ("test_session_id", "session_name", "weight_name", "model_id", "model_sha256", "split")
        )
        counts[key] += 1
        if result.get("control_error") or not result.get("valid_for_comparison"):
            print("check review:", folder.name)
    print("test_session_id | session_name | weight_name | model_id | model_sha256 | split | reviewed")
    for key, count in counts.items():
        print(*key, count, sep=" | ")


def prepare(recordings, output, max_lag_ms=80, *, model_sha256=None, sessions=(), val_cases=(), exclude=()):
    root = recordings.resolve(strict=True)
    if root.name == "reviewed":
        root = root.parent
    require(root not in output.resolve().parents and root != output.resolve(), "place cache outside recordings")
    require(np.isfinite(max_lag_ms) and max_lag_ms > 0, "invalid lag bound")
    selected = []
    omitted = {}
    for folder, m in reviewed(recordings):
        if sessions and m.get("test_session_id") not in sessions:
            omitted[folder.name] = "other session"
        elif model_sha256 and m.get("model_sha256") != model_sha256:
            omitted[folder.name] = "other checkpoint"
        elif folder.name in exclude:
            omitted[folder.name] = "explicitly excluded"
        elif m.get("split") == "test":
            omitted[folder.name] = "test"
        else:
            selected.append((folder, m))
    require(selected, "no reviewed trials match the requested selection")
    require(
        not (set(exclude) - {k for k, v in omitted.items() if v == "explicitly excluded"}),
        "unknown excluded trial in this selection",
    )
    require(not (set(sessions) - {m.get("test_session_id") for _, m in selected}), "no matching trials for a session")
    require(len({m["model_sha256"] for _, m in selected}) == 1, "multiple weights: select --parent or --model-sha256")
    held = {case_key(case) for case in val_cases}
    require(held <= {case_key(m["case_id"]) for _, m in selected}, "unknown --val-case")
    manifest = []
    for folder, m in selected:
        split = "val" if case_key(m["case_id"]) in held else m["split"]
        manifest.append((folder, split))
    require(
        {s for _, s in manifest} == {"train", "val"},
        "collect val separately or reserve entire placements with --val-case",
    )

    with new_directory(output) as tmp:
        cache = tmp / "cache"
        cache.mkdir()
        rows = []
        for folder, split in manifest:
            try:
                row = convert(folder, cache, max_lag_ms)
            except Exception as exc:
                raise ValueError(f"{folder.name}: {exc}") from exc
            row["recorded_split"] = row["split"]
            row["split"] = split
            rows.append(row)
        check_split(rows)
        (tmp / "selection.json").write_text(
            json.dumps({"excluded": omitted, "max_lag_ms": max_lag_ms, "held_cases": sorted(held)}, indent=2)
        )
        (tmp / "manifest.json").write_text(json.dumps(rows, indent=2))
        print(f"{len(rows)} reviewed episodes, {sum(r['length'] for r in rows)} frames")
        for split in ("train", "val"):
            group = [r for r in rows if r["split"] == split]
            print(
                split,
                "autonomous successes",
                sum(r["success"] for r in group),
                "/",
                len(group),
                "assisted",
                sum(r["assisted"] for r in group),
            )
        print("Excluded:", dict(Counter(omitted.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--list-sessions", action="store_true")
    parser.add_argument("--session-id", dest="sessions", action="append", default=[])
    parser.add_argument("--val-case", dest="val_cases", action="append", default=[])
    parser.add_argument("--exclude-trial", dest="exclude", action="append", default=[])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model-sha256")
    group.add_argument("--parent", type=Path)
    parser.add_argument("--max-lag-ms", type=float, default=80)
    args = parser.parse_args()
    if args.list_sessions:
        inventory(args.recordings)
    else:
        if not args.output:
            parser.error("output required for conversion")
        digest = sha256(args.parent / "model.safetensors") if args.parent else args.model_sha256
        prepare(
            args.recordings,
            args.output,
            args.max_lag_ms,
            model_sha256=digest,
            sessions=args.sessions,
            val_cases=args.val_cases,
            exclude=args.exclude,
        )
