"""Print a live read-only summary. Read actual completed episodes and never count partial directories."""

from collections import Counter
import json
from pathlib import Path
import re


def read_json(p):
    return json.loads(p.read_text())


def summary(path):
    plan = read_json(path / "plan.json")
    by_outcome = Counter()
    accepted = set()
    for i in range(plan["first"], plan["last"] + 1):
        key = f"D{i:03d}"
        trial = path / "recap/D" / key
        if not (trial / "verification.json").exists():
            continue
        by_outcome["autonomous"] += 1
        if read_json(trial / "summary.json")["success"]:
            by_outcome["success"] += 1
        for name in ("expert_early", "expert"):
            proof = path / name / key / "branch.json"
            if not proof.exists():
                continue
            report = read_json(proof)
            if "row" in report:
                row = report["row"]
                if row["approved"] and row["train_allowed"] and row["case"] == key and report["starts"]:
                    accepted.add(key)
                    by_outcome[row["stage"]] += 1
            elif report["reason"] != "autonomous_success":
                by_outcome["discarded"] += 1
            break
    source = path / "quota.json"
    locked = read_json(source)["accepted"] if source.is_file() else None
    return {
        "step": plan["step"],
        "planned_rollouts": plan["last"] - plan["first"] + 1,
        **{key: by_outcome[key] for key in ("autonomous", "success", "approach", "carry", "discarded")},
        "expert_replay_passed": len(accepted),
        "remaining": max(0, plan["target"] - len(accepted)),
        "new_in_pool": locked,
    }


def progress(run):
    status = read_json(run / "status.json")
    rows = [summary(d.parent) for d in sorted((run / "rounds").glob("*/plan.json"))]
    step = status["step"]
    if status["phase"] == "training":
        target = status["target"]
        log = run / "logs" / f"train-{step}-{target}.log"
        if log.is_file():
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 16384))
                recent = f.read().decode(errors="replace")
            steps = re.findall(r"(\d+)/" + str(target) + r"\s+\[", recent)
            if steps:
                step = int(steps[-1])
    return {
        "phase": status["phase"],
        "step": step,
        "rounds": rows,
        "confirmed_corrections": sum(r["new_in_pool"] or 0 for r in rows),
        "validation": read_json(run / "curve.json") if (run / "curve.json").exists() else [],
    }


if __name__ == "__main__":
    print(json.dumps(progress(Path(__file__).resolve().parents[1]), indent=2))
