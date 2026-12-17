"""Offline counterfactual. Fixed draws per scene determine the histogram for a balanced rotation."""

from collections import Counter
from collections import defaultdict

from shared import RUN
from shared import read
from shared import require
from shared import write


def compare(trace):
    scenes = defaultdict(list)
    for row in trace["details"]:
        scenes[(row["from_step"], row["case"])].append(row)
    equal = []
    sparse = []
    for (origin, case), rows in scenes.items():
        n = sum(r["draws"] for r in rows)
        k = len(rows)
        require(all(r["family_size"] == k for r in rows), "grouping drift")
        base, extra = divmod(n, k)
        equal.extend([base + 1] * extra + [base] * (k - extra))
        if n < k:
            sparse.append({"origin": origin, "case": case, "scene_draws": n, "branches": k})
    require(len(equal) == trace["branches"]["n"] and sum(equal) == trace["branches"]["draws"], "changed budget")
    return {
        "start": trace["start"],
        "target": trace["target"],
        "total_draws": sum(equal),
        "total_branches": len(equal),
        "scene_count": len(scenes),
        "random_histogram": dict(sorted(Counter(r["draws"] for r in trace["details"]).items())),
        "rotation_histogram": dict(sorted(Counter(equal).items())),
        "random_unseen": trace["branches"]["none"],
        "rotation_unseen": equal.count(0),
        "random_at_most_two": trace["branches"]["at_most_two"],
        "rotation_at_most_two": sum(n <= 2 for n in equal),
        "scenes_without_enough_draws": sparse,
    }


if __name__ == "__main__":
    root = RUN / "reports"
    source = read(root / "branch-coverage-5000.json")
    result = {name: compare(source[name]) for name in ("trained_sequence_replay", "projection_only")}
    result["note"] = (
        "Counterfactual only. Same draws per scene. Each branch once per shuffled cycle, reset at the start of the segment."
    )
    write(root / "branch-rotation-5000.json", result)
    print(result)
