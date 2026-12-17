"""Each update requires 100 verified new expert episodes, independent of how many attempts were needed."""

import csv
import math

from cadence import before
from cadence import through
from shared import MIN_CORRECTIONS
from shared import ROOT
from shared import RUN
from shared import digest
from shared import model_hash
from shared import read
from shared import require
from shared import split_cases
from shared import write


def first_case(step):
    if step == 4000:
        return 1
    return read(ROOT / str(before(step)) / "plan.json")["last"] + 1


def plan_for(step):
    file = ROOT / str(step) / "plan.json"
    first = first_case(step)
    if file.exists():
        plan = read(file)
    else:
        # A batch is only an estimate. The release condition is checked after replay, for each round.
        n = 140
        if step > 4000:
            prev = read(ROOT / str(before(step)) / "quota.json")
            n = next_batch(0, prev["accepted"], prev["attempted"])
        plan = {"step": step, "target": MIN_CORRECTIONS, "first": first, "last": first + n - 1, "wave": 1}
        write(file, plan)
    require(
        plan["step"] == step and plan["first"] == first and plan["last"] >= first and plan["target"] == MIN_CORRECTIONS,
        "bad plan",
    )
    return plan


def next_batch(already, accepted, attempted):
    if already >= MIN_CORRECTIONS:
        return 0
    require(0 <= accepted <= attempted and attempted > 0, "invalid acceptance counts")
    rate = max(0.25, accepted / attempted)
    return min(240, 20 * math.ceil((MIN_CORRECTIONS - already) * 1.05 / (rate * 20)))


def registered(step):
    # Restrict new D ids to the exact files committed to this phase, including their content hashes.
    with (RUN / "starts/splits.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    keys = {f"D{i:03d}" for i, _ in split_cases(step, "D")}
    registry = {r["case_id"]: r["sha256"] for r in rows if r["case_id"] in keys and r["use"] == "回流训练"}
    require(
        set(registry) == keys and len(set(registry.values())) == len(keys), "missing or duplicate registered D starts"
    )
    return registry


def selected_branch(root, key):
    d = root / "expert_early" / key
    return d if (d / "branch.json").is_file() else root / "expert" / key


def tally(step):
    root = ROOT / str(step)
    keep = []
    for i, _ in split_cases(step, "D"):
        key = f"D{i:03d}"
        d = selected_branch(root, key)
        record = read(d / "branch.json")
        if "row" in record:
            require(record["row"]["case"] == key and len(set(record["starts"])) > 0, "missing eligible window")
            keep.append(record["row"])
    return keep


def audit(step, rows):
    registry = registered(step)
    prior = [r for s in through(step)[:-1] for r in read(ROOT / str(s) / "pool/manifest.json")]
    for r in rows:
        require(
            r["case"] in registry
            and registry[r["case"]] == r["scene_sha256"]
            and r["kind"] == "sim"
            and r["split"] == "train"
            and r["train_allowed"] is True
            and r["model_sha256"] == model_hash(step)
            and r["approved"] is True
            and r["approval"] == "automatic_physics_and_replay",
            "unapproved or foreign sample",
        )
    for field in ("case", "scene_seed", "scene_sha256", "name", "arrays_sha256", "snapshot_sha256"):
        values = [r[field] for r in prior + rows]
        require(len(values) == len(set(values)), f"duplicate D episode: {field}")
    if step == 4000:
        original = read(RUN / "bootstrap31.json")
        selected = {r["case"]: r for r in rows}
        require(len(original) == 31 and all(selected.get(r["case"]) == r for r in original), "initial 31 changed")
    add = next_batch(len(rows), len(rows), len(registry))
    return {
        "step": step,
        "target": MIN_CORRECTIONS,
        "attempted": len(registry),
        "accepted": len(rows),
        "approach": sum(r["stage"] == "approach" for r in rows),
        "carry": sum(r["stage"] == "carry" for r in rows),
        "previous": len(prior),
        "total": len(prior) + len(rows),
        "deficit": max(0, MIN_CORRECTIONS - len(rows)),
        "additional_attempts": add,
        "ready": add == 0,
        "plan_sha256": digest(ROOT / str(step) / "plan.json"),
    }


def require_quota(step, rows):
    report = audit(step, rows)
    require(report["ready"], f"round {step} is still missing {report['deficit']} unique corrections")
    return report
