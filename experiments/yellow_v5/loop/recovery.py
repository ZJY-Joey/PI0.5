"""Additional post-error snapshots for the failed D branch only. No inference or state editing."""

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import tempfile

import branch
from cadence import PAUSED as FIRST_STEP
import cases
import numpy as np
import rollout
from scipy.spatial.transform import Rotation
from shared import ROOT
from shared import digest
from shared import model_hash
from shared import read
from shared import require
from shared import write

KINDS = ("low", "empty", "tilt", "insert", "drop")
EXPECTED = {
    "entry",
    "recontact",
    "unstable_block",
    "alignment",
    "budget",
    "ik",
    "lift",
    "wall",
    "seating",
    "Singular matrix",
}


def propose(summary, rows, blocked=()):
    """Use only pre-action snapshot observations. Previous row contains the post-step object/contact state."""
    if summary["success"] or summary["terminal_reason"] != "timeout":
        return {}
    options = {k: [] for k in KINDS}
    lift = summary["first_lift_s"]
    for t in range(10, min(len(rows), 680), 10):
        if t in blocked:
            continue
        before = rows[t - 1]
        arm = rows[t]["state"]
        block = np.asarray(before["block_xyz"])
        mat = Rotation.from_quat(np.roll(before["block_quat"], -1)).as_matrix()
        pitch, tilt = branch.block_angles(mat)
        off = math.hypot(*before["offset_from_cell_center_mm"])
        z = before["bottom_mm"]
        grip = before["gripper_pre"]
        tcp = Rotation.from_rotvec(arm[3:6]).as_matrix()
        pad = arm[:3] + tcp[:, 2] * 0.215
        xy = float(np.linalg.norm(pad[:2] - block[:2]) * 1000)
        free = all(r["released"] for r in rows[t - 3 : t])
        still = (
            free and tilt <= 8 and -2 <= z <= 7 and np.linalg.norm(np.asarray(rows[t - 5]["block_xyz"]) - block) < 0.002
        )
        if lift is None:
            if not still or t >= 570:
                continue
            # Aim at the first low, open miss. A failed close must be physically closed, not just requested.
            if grip <= 30 and 0.015 <= pad[2] < 0.09 and xy >= 10 and arm[6] > 0.80:
                options["low"].append((t, t))
            if grip >= 205 and arm[6] <= -0.70 and xy >= 10:
                options["empty"].append((t, t))
        elif rows[t]["sim_time_s"] >= lift:
            if still and off > 20 and t < 570:
                # Avoid contacting a moving object. Allow a short delay for clearance after release.
                options["drop"].append((t, t))
            if before["both_pads_touching"] and grip >= 160 and off < 75 and -2 <= z <= 125:
                if 8 < tilt < 60:
                    # Prefer an already tilted insertion or probing state over an early travel pose.
                    score = (int(abs(pitch) < 8), int(z > 85), -abs(pitch), -tilt, t)
                    options["tilt"].append((score, t))
                elif tilt <= 8 and z <= 68 and off >= 3:
                    options["insert"].append((t, t))
    select = {}
    for kind, options_for_kind in options.items():
        ticks = [x[1] for x in sorted(options_for_kind)]
        if not ticks:
            continue
        if kind == "drop":
            # Prefer a settled, released object several frames beyond first loss of grasp.
            ticks = [x for x in ticks if ticks[0] + 20 <= x <= ticks[0] + 40] + ticks
        select[kind] = list(dict.fromkeys(ticks))[:2]
    return select


def alternatives(kind, row):
    # The primary release depth may hit the rim with an off-centre grip.
    if kind in ("tilt", "insert"):
        return [(0.041, 0.0), (0.055, 0.0)]
    if kind == "drop" and math.hypot(*row["offset_from_cell_center_mm"]) < 200:
        # An upright object in an adjacent cell may expose only its upper edge.
        return [(0.041, 0.040), (0.041, 0.0)]
    return [(0.041, 0.0)]


def attempt(source, sample, meta, rows, snap, tick, kind, dest, name):
    stage = "approach" if kind in ("low", "empty") else "carry"
    evidence = {"kind": kind, "tick": tick, "stage": stage, "trials": []}
    for height, pickup in alternatives(kind, rows[tick - 1]):
        with ExitStack() as stack:
            env = rollout.Workcell(sample, 0, stack)
            branch.restore(env, snap, tick, rows)
            pitch, tilt = branch.block_angles(env.checks.block.xmat)
            evidence.update(pitch_deg=pitch, tilt_deg=tilt)
            trial = {"insert_height_m": height, "pickup_offset_m": pickup}
            try:
                proposal = branch.teach(env, tick, stage, recovery=kind, insert_height=height, pickup_offset=pickup)
            except (ValueError, np.linalg.LinAlgError) as exc:
                if str(exc) not in EXPECTED:
                    raise
                evidence["trials"].append(dict(trial, reason=str(exc)))
                continue
        dest.mkdir()
        row = branch.replay_and_save(dest, source, sample, snap, rows, tick, stage, name, meta, proposal)
        require(row["recovery"] == kind and row["handoff_frame"] == tick and row["approved"], "bad replay identity")
        evidence["trials"].append(dict(trial, reason="ok"))
        evidence.update(accepted=True, reason="ok")
        return evidence
    evidence.update(accepted=False, reason=evidence["trials"][-1]["reason"])
    return evidence


def promote(result, case_dir, root, key):
    """A previously uncorrectable scene may contribute exactly one primary correction."""
    kind = result["promoted"]
    if not kind:
        return
    src = case_dir / kind
    out = root / "expert_early" / key
    if out.exists():
        require(read(out / "branch.json") == read(src / "branch.json"), "promotion mismatch")
        return
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "promoted"
        stage.mkdir()
        for f in ("data.npz", "images.npy", "branch.json"):
            os.link(src / f, stage / f)
        stage.rename(out)


def add_recoveries(item, primary, *, destination=None):
    step, i, epoch = item
    require(step >= FIRST_STEP or destination is not None, "no retrospective change to 4k")
    scene, sample, sha, noise = cases.loadcase("D", i)
    key = scene.stem
    root = ROOT / str(step)
    out = destination if destination is not None else root
    source = root / "recap" / "D" / key
    meta, summary, proof = [read(source / f"{f}.json") for f in ("metadata", "summary", "verification")]
    require(
        meta["split"] == "D"
        and meta["scene_id"] == key
        and meta["global_step"] == step
        and meta["seed"] == noise + epoch * 10_000_000
        and meta["model_sha256"] == model_hash(step)
        and meta["scene_sha256"] == sha
        and meta["policy_branch"] == "autonomous"
        and meta["friction"] == sample["friction"]
        and proof["verified"],
        "wrong recovery source",
    )
    for f in ("metadata.json", "summary.json", "records.jsonl", "snapshots.npz"):
        require(digest(source / f) == proof["sha256"][f], "invalid source " + f)
    final = out / "recoveries" / key
    if (final / "index.json").is_file():
        result = read(final / "index.json")
        require(result["scene_sha256"] == sha and result["model_sha256"] == model_hash(step), "stale recovery")
        promote(result, final, out, key)
        return result
    final.parent.mkdir(exist_ok=True, parents=True)
    rows = [json.loads(r) for r in (source / "records.jsonl").read_text().splitlines()]
    initial = primary.get("row", {}).get("handoff_frame")
    options = propose(summary, rows, [initial])
    result = {
        "case": key,
        "step": step,
        "scene_sha256": sha,
        "model_sha256": model_hash(step),
        "primary_frame": initial,
        "promoted": None,
        "attempts": [],
        "accepted": [],
    }
    basename = "corr_" + meta["model_id"] + "_" + key
    with tempfile.TemporaryDirectory(dir=final.parent) as temp, np.load(source / "snapshots.npz") as snap:
        work = Path(temp) / "new"
        work.mkdir()
        used = {initial}
        for kind, ticks in options.items():
            for t in ticks:
                if t in used:
                    continue
                primary_slot = initial is None and result["promoted"] is None
                name = basename if primary_slot else f"{basename}_{kind}_{t}"
                ev = attempt(source, sample, meta, rows, snap, t, kind, work / kind, name)
                result["attempts"].append(ev)
                if not ev["accepted"]:
                    continue
                if primary_slot:
                    result["promoted"] = kind
                result["accepted"].append(kind)
                used.add(t)
                break
        write(work / "index.json", result)
        work.rename(final)
    promote(result, final, out, key)
    print("RECOVER", step, key, result["accepted"], "promoted", result["promoted"], flush=True)
    return result


def process(item):
    primary = branch.branch(item)
    if item[0] >= FIRST_STEP:
        add_recoveries(item, primary)
    return primary
