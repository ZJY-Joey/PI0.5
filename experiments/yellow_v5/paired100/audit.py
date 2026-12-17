"""Read back the three autonomous branches, independently check the assignment and preserve their evidence."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parent
EXTRA = ROOT.name == "extra_8000"
MODELS = ("dagger",) if EXTRA else ("dagger", "round1", "round2")


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def check_one(model, case, row, plan, complete):
    folder = ROOT / "trials" / model / case
    source = plan["models"][model]
    v = read(folder / "verification.json")
    m = read(folder / "metadata.json")
    s = read(folder / "summary.json")
    r = read(folder / "result.json")
    files = v["sha256"]
    required = {
        "summary.json",
        "metadata.json",
        "records.jsonl",
        "chunks.jsonl",
        "preview.mp4",
        "result.json",
        "trajectory.npz",
    }
    assert required == set(files), (model, case, files.keys())
    for name in files:
        if complete or name in ("summary.json", "metadata.json", "result.json"):
            assert sha(folder / name) == files[name], (model, case, name)
    assert v["verified"]
    assert v["source"] == m["action_source"] == "policy"
    assert m["policy_branch"] == "autonomous"
    assert m["split"] == "test"
    assert not m["dagger_train_allowed"]
    assert not m["recap_train_allowed"]
    assert m["scene_id"] == r["case"] == case
    assert m["sample"] == str(ROOT / "starts" / (case + ".npz"))
    assert m["scene_sha256"] == r["scene_hash"] == row["sha256"]
    assert m["scenario_seed"] == int(row["scene_seed"])
    assert m["seed"] == r["seed"] == int(row["policy_seed"])
    assert all(m[k] == plan[k] for k in ("fps", "execute_steps", "rtc_delay", "denoise_steps", "start"))
    assert m["start_frame"] == 0
    assert m["mujoco_version"] == "3.5.0"
    assert m["checkpoint"] == source["path"]
    assert m["model_sha256"] == r["policy_hash"] == source["sha256"]
    assert m["config"] == source["config"]
    assert m["global_step"] == source["step"]
    assert m["model_id"] == r["checkpoint"] == source["id"]
    assert r["model"] == model
    assert m["physical_card"] in (4, 5, 6, 7)
    assert m["friction"] == {side: float(row["friction_" + side]) for side in ("left", "right")}
    assert v["steps"] == s["executed_steps"] == r["steps"]
    assert v["frames_per_camera"] == s["observation_frames"] == r["steps"] + 1
    assert 0 < r["steps"] <= 900
    assert r["terminal"] == v["terminal_reason"] == s["terminal_reason"]
    assert r["terminal"] in ("control_abort", "timeout", "success")
    if r["terminal"] == "timeout":
        assert r["steps"] == 900
    assert r["success"] == (r["stage"] == "success") == s["success"] == (r["terminal"] == "success")
    assert r["lift"] == (s["first_lift_s"] is not None)
    assert r["grasp"] == (s["first_grasp_s"] is not None)
    if r["success"]:
        assert r["lift"]
        assert s["stable_in_target_s"] >= 0.25
    signature = tuple(
        m[k] for k in ("scenario_seed", "seed", "friction", "prompt", "rtc_clock", "mujoco_version", "sample")
    )
    return {
        **r,
        "card": m["physical_card"],
        "trajectory_sha256": files["trajectory.npz"],
        "trial": str(folder),
    }, signature


def run(complete):
    plan = read(ROOT / "plan.json")
    path = ROOT / "starts/splits.csv"
    assert sha(path) == plan["registry_sha256"]
    with path.open(encoding="utf-8-sig") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}
    assert set(rows) == set(plan["ids"])
    assert len(rows) == 100
    assert Counter(r["sampling_branch"] for r in rows.values()) == {"near": 50, "wide": 50}
    for k in ("scene_seed", "policy_seed", "sha256"):
        assert len({r[k] for r in rows.values()}) == 100
    assert set(plan["models"]) == set(MODELS)
    if EXTRA:
        previous = ROOT.parent / "verified.json"
        assert sha(previous) == plan["base_results_sha256"]
        original = read(previous)
        assert original["completed"] and original["n"] == 100
        prior = {p["scene"]["case_id"]: p for p in original["paired"]}
    data = []
    for case, row in sorted(rows.items()):
        if not all((ROOT / "trials" / m / case / "verification.json").is_file() for m in MODELS):
            continue
        assert sha(ROOT / "starts" / (case + ".npz")) == row["sha256"]
        triples = [check_one(m, case, row, plan, complete) for m in MODELS]
        if EXTRA:
            assert prior[case]["scene"] == row
            current = triples[0][0]
            assert current["checkpoint"] == "dagger_8000"
            for previous_trial in prior[case]["trials"].values():
                for field in ("first_observation", "seed", "scene_hash"):
                    assert previous_trial[field] == current[field]
        else:
            assert triples[0][1] == triples[1][1] == triples[2][1]
        assert len({x["first_observation"] for x, _ in triples}) == 1, ("initial RGB/state", case)
        data.append({"scene": row, "trials": {x["model"]: x for x, _ in triples}})
    print("matched", len(data), "of 100")
    for m in MODELS:
        counts = Counter(g["trials"][m]["stage"] for g in data)
        print(m, dict(counts))
    if complete:
        assert len(data) == 100
        for m in MODELS:
            assert {p.name for p in (ROOT / "trials" / m).glob("H*")} == set(rows)
    name = "verified" if complete else "partial"
    report = dict(completed=complete, n=len(data), root=str(ROOT), validated_unix=time.time(), plan=plan, paired=data)
    temp = ROOT / (name + ".json.tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(ROOT / (name + ".json"))


if __name__ == "__main__":
    assert __debug__
    assert sys.argv[1:] in (["--complete"], ["--partial"])
    run(sys.argv[1] == "--complete")
