"""Summarize fixed trials only. Compare discordant pairs without mixing in the V development scenes."""

from collections import Counter
import csv
import hashlib
import json
from math import comb
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
FOUR = "--with8k" in sys.argv
OUT = HERE / "with8k" if FOUR else HERE
INITIAL = ("dagger", "round1", "round2")
MODELS = ("dagger", "dagger8k", "round1", "round2") if FOUR else INITIAL
COMPARISONS = [("round1", "dagger"), ("round2", "dagger"), ("round2", "round1")]
if FOUR:
    COMPARISONS = [("dagger8k", "dagger"), ("dagger8k", "round1"), ("dagger8k", "round2"), *COMPARISONS]
STAGES = ("no_grasp", "no_lift", "not_near", "not_seated", "control_abort", "success")


def read(p):
    return json.loads(p.read_text())


def join_runs(*, partial):
    """Link only on frozen ID and verified physical state. No new trials for the previous three policies."""
    prior = HERE
    old = read(prior / "verified.json")
    new = HERE / "extra_8000"
    filename = "partial.json" if partial else "verified.json"
    fresh = read(new / filename)
    plan = read(new / "plan.json")
    original_plan = read(prior / "plan.json")
    assert fresh["plan"] == plan
    assert old["plan"] == original_plan
    assert old["completed"]
    assert old["n"] == 100
    assert fresh["completed"] is not partial
    assert plan["base_results_sha256"] == hashlib.sha256((prior / "verified.json").read_bytes()).hexdigest()
    assert all(plan[k] == v for k, v in original_plan.items() if k != "models")
    assert (prior / "worker.py").read_bytes() == (new / "worker.py").read_bytes()
    assert (prior / "starts/splits.csv").read_bytes() == (new / "starts/splits.csv").read_bytes()
    candidate = plan["models"]["dagger"]
    ck = read(new / "checkpoint.json")
    assert candidate["step"] == ck["global_step"] == 8000
    assert candidate["sha256"] == ck["sha256"]["model.safetensors"]
    assert candidate["norm_sha256"] == original_plan["models"]["dagger"]["norm_sha256"]
    assert candidate["config"] == original_plan["models"]["dagger"]["config"]
    assert candidate["sha256"] != original_plan["models"]["dagger"]["sha256"]
    idx = {p["scene"]["case_id"]: p for p in old["paired"]}
    combined = []
    for p in fresh["paired"]:
        key = p["scene"]["case_id"]
        assert idx[key]["scene"] == p["scene"]
        assert (prior / "starts" / (key + ".npz")).read_bytes() == (new / "starts" / (key + ".npz")).read_bytes()
        trial = p["trials"]["dagger"]
        assert trial["checkpoint"] == "dagger_8000"
        scene_trials = {**idx[key]["trials"], "dagger8k": trial}
        combined.append({"scene": p["scene"], "trials": {k: scene_trials[k] for k in MODELS}})
    available = {**original_plan["models"], "dagger8k": candidate}
    merged_plan = {**original_plan, "models": {k: available[k] for k in MODELS}}
    merged = {**fresh, "root": old["root"], "extra_root": fresh["root"], "plan": merged_plan, "paired": combined}
    OUT.mkdir(exist_ok=True)
    (OUT / filename).write_text(json.dumps(merged, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    return merged, merged_plan


def mcnemar(a, b):
    """Two-sided exact conditional test of whether discordant outcomes are equally likely."""
    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2**n)


def compare(pairs, a, b):
    outcomes = Counter((p["trials"][a]["success"], p["trials"][b]["success"]) for p in pairs)
    win, lose = outcomes[True, False], outcomes[False, True]
    held = [p for p in pairs if p["trials"][a]["lift"] and p["trials"][b]["lift"]]
    return {
        "a": a,
        "b": b,
        "a_only": win,
        "b_only": lose,
        "both": outcomes[True, True],
        "neither": outcomes[False, False],
        "delta_pp": (win - lose) * 100 / len(pairs),
        "p": mcnemar(win, lose),
        "both_lifted": len(held),
        "a_success_if_both_lifted": sum(p["trials"][a]["success"] for p in held),
        "b_success_if_both_lifted": sum(p["trials"][b]["success"] for p in held),
    }


def metrics(trials):
    stages = Counter(x["stage"] for x in trials)
    n = len(trials)
    assert sum(stages[s] for s in STAGES) == n
    times = [x["duration_s"] for x in trials if x["success"]]
    lifted = sum(x["lift"] for x in trials)
    return {
        "n": n,
        "grasp": sum(x["grasp"] for x in trials),
        "lift": lifted,
        "timeouts": sum(x["terminal"] == "timeout" for x in trials),
        "success_median_seconds": median(times) if times else None,
        "success_rate": len(times) / n if n else None,
        "after_lift": len(times) / lifted if lifted else None,
        **{k: stages[k] for k in STAGES},
    }


def main(*, partial=False):
    base = HERE
    if FOUR:
        raw, plan = join_runs(partial=partial)
    else:
        raw = read(OUT / ("partial.json" if partial else "verified.json"))
        plan = read(OUT / "plan.json")
    assert raw["completed"] is not partial
    assert raw["plan"] == plan
    registry = {r["case_id"]: r for r in csv.DictReader((base / "starts/splits.csv").open(encoding="utf-8-sig"))}
    assert len(registry) == 100
    assert set(registry) == set(plan["ids"])
    selected_path = HERE.parent / "recap_rounds_v2/results.json"
    selected = read(selected_path)
    for name in INITIAL:
        original = selected[name]["source"]
        assert all(plan["models"][name][k] == v for k, v in original.items())
    pairs = raw["paired"]
    n = len(pairs)
    assert n == raw["n"] == len({p["scene"]["case_id"] for p in pairs})
    if not partial:
        assert n == 100
    for p in pairs:
        key = p["scene"]["case_id"]
        assert p["scene"] == registry[key]
        assert hashlib.sha256((base / "starts" / (key + ".npz")).read_bytes()).hexdigest() == registry[key]["sha256"]
        assert len({p["trials"][m]["first_observation"] for m in MODELS}) == 1
        for name in MODELS:
            t = p["trials"][name]
            assert t["policy_hash"] == plan["models"][name]["sha256"]
            assert t["scene_hash"] == registry[key]["sha256"]
            assert t["seed"] == int(registry[key]["policy_seed"])
            assert t["case"] == key
            assert t["success"] == (t["terminal"] == "success")
    summary = {
        "n": n,
        "final": not partial,
        "models": plan["models"],
        "remote_root": raw["root"],
        "matched_rgb_and_state": n,
        "by_region": {},
    }
    for area in ("all", "near", "wide"):
        rows = [p for p in pairs if area == "all" or p["scene"]["sampling_branch"] == area]
        if not rows:
            continue
        values = {k: metrics([r["trials"][k] for r in rows]) for k in MODELS}
        comparisons = [compare(rows, a, b) for a, b in COMPARISONS]
        # Adjust over all pairs in this report, using only the complete test as the primary comparison.
        if area == "all":
            running = 0.0
            for i, item in enumerate(sorted(comparisons, key=lambda c: c["p"])):
                running = max(running, min(1.0, (len(comparisons) - i) * item["p"]))
                item["holm_p"] = running
        patterns = Counter("".join(str(int(r["trials"][k]["success"])) for k in MODELS) for r in rows)
        for c in comparisons:
            assert c["a_only"] + c["both"] == values[c["a"]]["success"]
            assert c["b_only"] + c["both"] == values[c["b"]]["success"]
        lifted = [p for p in rows if all(p["trials"][m]["lift"] for m in MODELS)]
        summary["by_region"][area] = {
            "models": values,
            "comparisons": comparisons,
            "success_patterns": dict(patterns),
            "all_lifted": len(lifted),
            "success_if_all_lifted": {k: sum(p["trials"][k]["success"] for p in lifted) for k in MODELS},
        }
        print(area, [(m, v["n"], v["grasp"], v["lift"], v["success"]) for m, v in values.items()])
    if FOUR:
        for tag, winner, loser in (("new_wins", "dagger8k", "dagger"), ("lost_wins", "dagger", "dagger8k")):
            summary[tag] = {
                p["scene"]["case_id"]: p["trials"][loser]["stage"]
                for p in pairs
                if p["trials"][winner]["success"] and not p["trials"][loser]["success"]
            }
    if not partial:
        print(json.dumps(summary["by_region"]["all"], indent=2))
    path = OUT / "partial-analysis.json" if partial else OUT / "analysis.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    chart_data = []
    for pair in pairs:
        scene = pair["scene"]
        trials = [pair["trials"][k] for k in MODELS]
        chart_data.append(
            [
                scene["case_id"],
                1 if scene["sampling_branch"] == "near" else 2,
                float(scene["block_x_mm"]),
                float(scene["block_y_mm"]),
                [STAGES.index(t["stage"]) for t in trials],
                [int(t["grasp"]) for t in trials],
                [int(t["lift"]) for t in trials],
            ]
        )
    template = (HERE / "results.html").read_text()
    html = template.replace("__TEST_ROWS__", json.dumps(chart_data, separators=(",", ":")))
    assert len(html.encode()) < 512 * 1024
    chart = OUT / "partial.html" if partial else OUT / "matched-results.html"
    chart.write_text(html)


if __name__ == "__main__":
    assert __debug__
    main(partial="--partial" in sys.argv)
