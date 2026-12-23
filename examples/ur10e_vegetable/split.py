"""Keep connected components of similar initial scenes and identical trajectories intact."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def assign(groups, stages):
    # One binary decision per group and split. Minimize absolute errors in totals and stage coverage.
    g = len(groups)
    ng = 3 * g
    obs = np.array([[sum(stages[i] == s for i in group) for s in range(3)] for group in groups])
    counts = np.column_stack([obs.sum(axis=1), obs])
    fractions = np.array([110, 24, 24]) / 158
    equal = []
    target = []
    cost = list(np.random.default_rng(42).uniform(0, 0.0001, ng)) + [0.0] * 24
    for j in range(g):
        line = np.zeros(ng + 24)
        line[j * 3 : j * 3 + 3] = 1
        equal.append(line)
        target.append(1)
    for k in range(3):
        for l in range(4):
            i = k * 4 + l
            line = np.zeros(ng + 24)
            line[k:ng:3] = counts[:, l]
            line[ng + 2 * i : ng + 2 * i + 2] = [1, -1]
            cost[ng + 2 * i : ng + 2 * i + 2] = [5 if l == 0 else 1] * 2
            equal.append(line)
            target.append(counts[:, l].sum() * fractions[k])
    cover = []
    for k in range(3):
        for j in range(3):
            row = np.zeros(ng + 24)
            row[k:ng:3] = obs[:, j]
            cover.append(row)
    res = milp(
        cost,
        integrality=[1] * ng + [0] * 24,
        bounds=Bounds(np.zeros(ng + 24), [1] * ng + [np.inf] * 24),
        constraints=[LinearConstraint(equal, target, target), LinearConstraint(cover, 1, np.inf)],
        options={"time_limit": 30},
    )
    if res.x is None:
        raise RuntimeError(res.message)
    return res.x[:ng].reshape(g, 3).argmax(1)


def main(folder, out):
    rows = json.loads((folder / "audit.json").read_text())
    ready = [r for r in rows if r["status"] == "READY" and not r["issues"]]
    names = sorted({r["session"] for r in ready})
    stages = [names.index(r["session"]) for r in ready]
    masks = []
    centers = []
    for r in ready:
        mask = np.unpackbits(np.load(folder / (r["episode"] + ".npz"))["masks"], axis=-1).astype(bool)
        masks.append(mask)
        centers.append([np.mean(np.where(m), axis=1) if m.any() else None for m in mask])
        if r["episode"] == "episode_20261205_212301_248317285":
            r["stop"] = min(r["stop"], 295)
            r["manual_trim"] = "human resets apple after release"
    par = list(range(len(ready)))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(len(ready)):
        for j in range(i):
            same = True
            for k, (dist, iou) in enumerate([(10, 0.54), (10, 0.73), (12, 0.48)]):
                a, b = centers[i][k], centers[j][k]
                if a is None and b is None:
                    continue
                if a is None or b is None or np.linalg.norm(a - b) > dist:
                    same = False
                    break
                m, n = masks[i][k], masks[j][k]
                if (m & n).sum() / (m | n).sum() < iou:
                    same = False
                    break
            if same or ready[i]["trajectory_sha256"] == ready[j]["trajectory_sha256"]:
                par[root(i)] = root(j)
    components = {}
    for i in range(len(ready)):
        components.setdefault(root(i), []).append(i)
    groups = list(components.values())
    allocation = assign(groups, stages)
    for g, (group, k) in enumerate(zip(groups, allocation)):
        for i in group:
            r = ready[i]
            r.update(stage=stages[i] + 1, scene_group=g, split=["train", "val", "test"][k])
    manifest = {"fps": 30, "horizon": 10, "task": "Place the vegetable in the basket.", "episodes": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1))
    from collections import Counter

    print(len(groups), sorted(map(len, groups), reverse=True)[:8])
    print(Counter((r["split"], r["stage"]) for r in ready))
    print(
        "frame count",
        sum(r["stop"] - r["start"] for r in ready),
        "valid starts",
        sum(r["stop"] - r["start"] - 9 for r in ready),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    main(a.folder, a.manifest)
