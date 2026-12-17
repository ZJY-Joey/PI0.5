"""CPU-only incremental Monte Carlo labels for verified autonomous MuJoCo rollouts."""

import argparse
from collections import Counter
import csv
from datetime import UTC
from datetime import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import time
import traceback
from zipfile import ZIP_DEFLATED
from zipfile import ZipFile

import numpy as np
from openpi.training.recap import HORIZON
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap import value

LIMIT = 900
SPLITS = {"D": "train", "V": "val"}
CODE = sha256(Path(value.__file__))
VERSION = "recap_returns_v2"
SCALE = value.reward_scale(LIMIT)
TEMPLATE = Path(__file__).with_name("view.html")
FIELDS = (
    "step",
    "case",
    "split",
    "success",
    "length",
    "first_target",
    "last_target",
    "grasped",
    "lifted",
    "first_grasp_s",
    "first_lift_s",
    "terminal",
    "model_id",
    "scene_seed",
    "policy_seed",
    "path",
    "labels",
    "labels_sha256",
    "model_sha256",
    "scene_sha256",
    "trajectory_sha256",
    "verification_sha256",
)


def utc():
    return datetime.now(UTC).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    # No partial file is ever published, including on an interrupted write.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".stage-") as td:
        f = Path(td) / path.name
        f.write_bytes(body if isinstance(body, bytes) else body.encode())
        f.replace(path)


def dump(path, data):
    atomic(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def targets(n, success):
    require(HORIZON <= n <= LIMIT and type(success) is bool, "unusable episode")
    y = value.returns({"success": success, "assisted": False}, np.zeros(n, dtype=bool), LIMIT)
    b = value.bin_indices(y)
    require(bool(np.isfinite(y).all() and b.min() >= 0 and b.max() < value.BINS), "invalid value")
    return y, b


def csv_frames(y, b):
    s = io.StringIO(newline="")
    w = csv.writer(s, lineterminator="\n")
    w.writerow(("frame", "reward", "value_target", "value_bin", "terminal"))
    for t, v in enumerate(y):
        last = t == len(y) - 1
        w.writerow(
            (t, format(float(v), ".9g") if last else str(-1 / SCALE), format(float(v), ".9g"), int(b[t]), int(last))
        )
    return s.getvalue().encode("ascii")


def signature(path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def checked_row(run, folder, step, group, model, reg):
    key = folder.name
    proof = read(folder / "verification.json")
    require(proof["verified"] is True and proof["source"] == "policy", "not verified")
    for fn in ("metadata.json", "summary.json", "trajectory.npz"):
        require(sha256(folder / fn) == proof["sha256"][fn], "invalid digest " + fn)
    m = read(folder / "metadata.json")
    s = read(folder / "summary.json")
    require(
        m["data_origin"] == "mujoco"
        and m["policy_branch"] == "autonomous"
        and m["action_source"] == "policy"
        and m["dagger_train_allowed"] is False
        and m["fps"] == 30
        and m["split"] == group
        and m["scene_id"] == key
        and m["global_step"] == step
        and m["model_sha256"] == model
        and m["model_id"] == f"mix4k_{step}",
        "wrong source",
    )
    require(
        m["scene_sha256"] == reg["sha256"]
        and m["scenario_seed"] == int(reg["scene_seed"])
        and m["seed"] == int(reg["policy_seed"]),
        "unregistered scene or seed",
    )
    n = s["executed_steps"]
    outcome = s["terminal_reason"]
    require(
        type(n) is int
        and 0 < n <= LIMIT
        and n == proof["steps"]
        and s["observation_frames"] == proof["frames_per_camera"] == n + 1
        and type(s["success"]) is bool
        and s["success"] == (outcome == "success")
        and outcome == proof["terminal_reason"]
        and s["reward"] == proof["reward"] == int(s["success"]),
        "outcome or length mismatch",
    )
    if outcome == "control_abort" or n < HORIZON:
        return {"step": step, "case": key, "excluded": "control_abort" if outcome == "control_abort" else "short"}
    require(outcome in ("success", "timeout") and (outcome != "timeout" or n == LIMIT), "unknown termination")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        require(z["actions"].shape == (n, 7) and z["state"].shape == (n + 1, 7), "frame alignment")
    return dict(
        step=step,
        case=key,
        split=SPLITS[group],
        length=n,
        success=s["success"],
        grasped=s["first_grasp_s"] is not None,
        lifted=s["first_lift_s"] is not None,
        first_grasp_s=s["first_grasp_s"],
        first_lift_s=s["first_lift_s"],
        terminal=outcome,
        scene_seed=m["scenario_seed"],
        policy_seed=m["seed"],
        model_id=m["model_id"],
        model_sha256=model,
        scene_sha256=m["scene_sha256"],
        path=folder.relative_to(run).as_posix(),
        trajectory_sha256=proof["sha256"]["trajectory.npz"],
        verification_sha256=sha256(folder / "verification.json"),
    )


def sidecar(row, out):
    if "excluded" in row:
        return row
    y, b = targets(row["length"], row["success"])
    body = csv_frames(y, b)
    name = f"{row['split']}/{row['step']}/{row['case']}.csv"
    p = out / "labels" / name
    h = hashlib.sha256(body).hexdigest()
    if not p.is_file() or sha256(p) != h:
        atomic(p, body)
    return dict(row, first_target=float(y[0]), last_target=float(y[-1]), labels=name, labels_sha256=h)


def scan(run, out, cache):
    require(sha256(Path(value.__file__)) == CODE, "RECAP code changed, recheck target version")
    with (run / "starts/splits.csv").open(encoding="utf-8-sig") as f:
        reg = {r["case_id"]: r for r in csv.DictReader(f)}
    rows = []
    pending = []
    errors = {}
    skipped = []
    seen = set()
    for root in sorted((run / "rounds").glob("[0-9]*"), key=lambda p: int(p.name)):
        step = int(root.name)
        if not (root / "checkpoint.json").is_file():
            pending.append(f"{step}/checkpoint")
            continue
        model = read(root / "checkpoint.json")["sha256"]["model.safetensors"]
        for g in SPLITS:
            group = root / "recap" / g
            ix = group.with_suffix(".json")
            index = {}
            if ix.is_file():
                data = read(ix)
                require(data["step"] == step and data["group"] == g, "wrong collection index")
                index = {r["case"]: r for r in data["episodes"]}
                require(len(index) == len(data["episodes"]), "duplicate collection index")
            elif (root / "DV.done").exists():
                errors[f"{step}/{g}"] = "missing final collection index"
            keys = {p.name for p in group.glob(g + "[0-9]*") if re.fullmatch(g + r"\d{3,}", p.name) and p.is_dir()}
            for key in sorted(keys | index.keys()):
                k = f"{step}/{key}"
                folder = group / key
                try:
                    require(re.fullmatch(g + r"\d{3,}", key) and not folder.is_symlink(), "invalid episode path")
                    if not (folder / "verification.json").exists():
                        if key in index:
                            errors[k] = "missing verified source"
                        else:
                            pending.append(k)
                        continue
                    src = reg[key]
                    fp = (
                        model,
                        src["sha256"],
                        src["scene_seed"],
                        src["policy_seed"],
                        *(
                            signature(folder / file)
                            for file in ("verification.json", "metadata.json", "summary.json", "trajectory.npz")
                        ),
                    )
                    prior = cache.get(k)
                    if (
                        prior
                        and fp == prior[0]
                        and (
                            "excluded" in prior[1]
                            or (
                                (out / "labels" / prior[1]["labels"]).is_file()
                                and signature(out / "labels" / prior[1]["labels"]) == prior[2]
                            )
                        )
                    ):
                        row = prior[1]
                    else:
                        row = sidecar(checked_row(run, folder, step, g, model, src), out)
                        cache[k] = (fp, row, None if "excluded" in row else signature(out / "labels" / row["labels"]))
                    if "excluded" in row:
                        skipped.append(row)
                        continue
                    if ix.is_file():
                        record = index[key]
                        require(
                            record["usable_for_value"] is True
                            and all(
                                record[field] == row[field]
                                for field in (
                                    "length",
                                    "success",
                                    "split",
                                    "terminal",
                                    "model_sha256",
                                    "scene_sha256",
                                    "trajectory_sha256",
                                    "path",
                                )
                            ),
                            "mismatched finalized index",
                        )
                    elif (root / "DV.done").exists():
                        raise ValueError("final index not found")
                    if g == "D":
                        require(row["scene_sha256"] not in seen, "duplicate training scene")
                        seen.add(row["scene_sha256"])
                    rows.append(row)
                except Exception as e:
                    errors[k] = f"{type(e).__name__}: {e}"
                    cache.pop(k, None)
    require(not any(x["scene_sha256"] in seen for x in rows if x["split"] == "val"), "validation overlap")
    return rows, skipped, pending, errors


def totals(rows):
    groups = Counter(r["split"] for r in rows)
    return {
        g: dict(
            episodes=groups[g],
            success=sum(r["success"] for r in rows if r["split"] == g),
            frames=sum(r["length"] for r in rows if r["split"] == g),
        )
        for g in SPLITS.values()
    }


def publish(run, out, scan_result, state):
    rows, skipped, pending, errors = scan_result
    public = out / "public"
    public.mkdir(exist_ok=True)
    summary = dict(
        schema=VERSION,
        run=run.name,
        updated_utc=utc(),
        phase=state["phase"],
        step=state["step"],
        limit=LIMIT,
        bins=value.BINS,
        reward_scale=SCALE,
        terminal_failure=-LIMIT / SCALE,
        value_range=[-1, 0],
        value_code_sha256=CODE,
        totals=totals(rows),
        by_step={step: totals([r for r in rows if r["step"] == step]) for step in sorted({r["step"] for r in rows})},
        excluded=skipped,
        pending=pending,
        errors=errors,
    )
    # Keep one stable CSV table and a self-contained archive, including split-specific folders.
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    index = buf.getvalue().encode("utf-8-sig")
    with tempfile.TemporaryDirectory(dir=out, prefix=".stage-") as td:
        bundle = Path(td) / "targets.zip"
        with ZipFile(bundle, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
            archive.writestr("episodes.csv", index)
            archive.writestr("summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
            for row in rows:
                payload = (out / "labels" / row["labels"]).read_bytes()
                require(hashlib.sha256(payload).hexdigest() == row["labels_sha256"], "damaged label")
                archive.writestr(row["labels"], payload)
        bundle.replace(public / "targets.zip")
    atomic(public / "episodes.csv", index)
    dump(public / "summary.json", summary)
    if TEMPLATE.is_file():
        snippets = [[r[x] for x in ("step", "case", "split", "success", "length", "grasped", "lifted")] for r in rows]
        body = json.dumps(dict(summary=summary, rows=snippets), ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        )
        atomic(public / "index.html", TEMPLATE.read_text().replace("@@PAYLOAD@@", body))
    files = ("targets.zip", "episodes.csv", "summary.json", "index.html")
    atomic(public / "SHA256SUMS", "".join(f"{sha256(public / f)}  {f}\n" for f in files if (public / f).exists()))
    print(
        utc(), summary["totals"], "errors", len(errors), "pending", len(pending), "excluded", len(skipped), flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    require((run / "rounds").is_dir() and (run / "m4.json").is_file(), "run missing")
    require(
        Path(value.__file__).resolve().is_relative_to(run / "recap_rounds_v2/code")
        and value.BINS == 201
        and SCALE == 1800,
        "wrong RECAP implementation",
    )
    out = run / "recap_value_v2"
    out.mkdir(exist_ok=True)
    with (out / "writer.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic(out / "watch.pid", str(os.getpid()) + "\n")
        cache = {}
        previous = None
        while True:
            try:
                state = read(run / "status.json")
                result = scan(run, out, cache)
                stamp = (result, state["phase"], state["step"], signature(TEMPLATE) if TEMPLATE.is_file() else None)
                if stamp != previous or not (out / "public/SHA256SUMS").exists():
                    publish(run, out, result, state)
                    previous = stamp
                done = state["phase"] == "completed" and not result[2] and not result[3]
                dump(
                    out / "health.json",
                    dict(
                        last_scan=utc(),
                        pid=os.getpid(),
                        host=socket.gethostname(),
                        phase=state["phase"],
                        step=state["step"],
                        labelled=len(result[0]),
                        pending=len(result[2]),
                        errors=result[3],
                        final=done,
                    ),
                )
                if not args.watch or done or (out / "STOP").exists():
                    break
            except Exception as e:
                traceback.print_exc()
                dump(out / "health.json", dict(last_scan=utc(), pid=os.getpid(), error=str(e), final=False))
                if not args.watch:
                    raise
            time.sleep(30)


if __name__ == "__main__":
    main()
