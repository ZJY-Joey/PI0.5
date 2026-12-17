"""Preserve uniform scene sampling when a failed D scene has several expert continuations."""

from collections import Counter
import hashlib
import json

import numpy as np
from shared import digest
from shared import read
from shared import require


def branches_for_scene(root, key, primary, sha, registered):
    """Read at most one clean branch per error mode. The first accepted branch may already be primary."""
    src = root / "recoveries" / key
    index = read(src / "index.json")
    require(
        index["case"] == key and index["scene_sha256"] == registered[key] and index["model_sha256"] == sha,
        "unregistered recovery",
    )
    accepted = index["accepted"]
    require(
        len(set(accepted)) == len(accepted)
        and set(accepted) <= {"low", "empty", "insert", "drop", "tilt"}
        and (not accepted or primary is not None),
        "invalid recovery index",
    )
    if not accepted:
        return []
    require(
        primary["case"] == key
        and primary["scene_sha256"] == registered[key]
        and primary["model_sha256"] == sha
        and key.startswith("D"),
        "foreign or held-out branch",
    )
    promoted = index["promoted"]
    if promoted:
        require(
            promoted == accepted[0] and primary["recovery"] == promoted and index["primary_frame"] is None, "promotion"
        )
    else:
        require(index["primary_frame"] == primary["handoff_frame"], "primary not matched")
    taken = {primary["handoff_frame"]}
    hashes = {primary["arrays_sha256"]}
    extras = []
    for label in accepted:
        item = read(src / label / "branch.json")
        r = item["row"]
        t = r["handoff_frame"]
        require(
            r["recovery"] == label
            and any(a["accepted"] and a["kind"] == label and a["tick"] == t for a in index["attempts"]),
            "replay not recorded",
        )
        if label == promoted:
            require(r == primary, "promoted recovery differs")
            continue
        require(
            t not in taken
            and r["arrays_sha256"] not in hashes
            and r["name"] == f"{primary['name']}_{label}_{t}"
            and all(
                r[k] == primary[k]
                for k in (
                    "case",
                    "split",
                    "model_sha256",
                    "scene_seed",
                    "scene_sha256",
                    "policy_seed",
                    "snapshot_sha256",
                    "source_policy",
                    "kind",
                )
            )
            and r["kind"] == "sim"
            and r["split"] == "train"
            and r["approved"] is True
            and r["train_allowed"] is True
            and r["approval"] == "automatic_physics_and_replay"
            and r["stable_s"] >= 0.25
            and r["replay_stable_s"] >= 0.25
            and r["entry_error"] < 1e-5
            and r["entry_pixel_mae"] <= 0.5
            and r["jaw_wall_s"] == 0
            and r["block_wall_s"] <= 0.001
            and r["length"] + t <= 900
            and r["first_lift_s"] is not None,
            "invalid auxiliary target",
        )
        starts = item["starts"]
        require(
            starts
            and starts[0] == 0
            and len(set(starts)) == len(starts)
            and all(0 <= i <= r["length"] - 50 for i in starts),
            "unexpected recovery windows",
        )
        taken.add(t)
        hashes.add(r["arrays_sha256"])
        extras.append(item)
    return extras


def collect_extras(root, step, rows, sha, registered):
    by_case = {r["case"]: r for r in rows}
    extras = []
    for key in sorted(registered):
        extras.extend(branches_for_scene(root, key, by_case.get(key), sha, registered))
    summary = {
        "step": step,
        "scenes": len(rows),
        "extra": len(extras),
        "promoted": sum("recovery" in r for r in rows),
        "extra_windows": sum(len(b["starts"]) for b in extras),
        "kinds": dict(Counter(r["recovery"] for r in rows + [b["row"] for b in extras] if "recovery" in r)),
        "digest": hashlib.sha256(json.dumps(extras, sort_keys=True).encode()).hexdigest(),
    }
    return extras, summary


class ScenePool:
    """The original replay sampler chooses an episode. Here it chooses a scene, then a branch, then a start."""

    def __init__(self):
        self.episodes = []
        self.choices = []
        self.start_phases = []
        self.families = []
        self.scene_counts = {}
        self.count = 0
        self.revisions = []

    def append(self, pool, rows, root, extras, *, step):
        # ExtraPool orders by episode name, not the manifest's incidental row order.
        where = {}
        require(not self.scene_counts or step > max(self.scene_counts), "out-of-order scene revision")
        require(len(pool.episodes) == len(rows), "primary scene count mismatch")
        for i, row in enumerate(sorted(rows, key=lambda x: x["name"])):
            path = pool.episodes[i][2].with_suffix(".npz")
            require(path.stem == row["name"], "episode order changed")
            with np.load(path, allow_pickle=False) as z:
                self.start_phases.append(start_phases(z, pool.choices[i], row["length"]))
            where[row["case"]] = len(self.families)
            self.families.append([len(self.episodes) + len(where) - 1])
        self.scene_counts[step] = len(self.families)
        self.episodes.extend(pool.episodes)
        self.choices.extend(pool.choices)
        self.count += pool.count
        for item in extras:
            r = item["row"]
            path = root / "recoveries" / r["case"] / r["recovery"]
            require(
                digest(path / "data.npz") == r["arrays_sha256"] and digest(path / "images.npy") == r["images_sha256"],
                "recovery cache changed",
            )
            n = r["length"]
            choices = [(j, 0) for j in item["starts"]]
            with np.load(path / "data.npz", allow_pickle=False) as z:
                self.start_phases.append(start_phases(z, choices, n))
                state, actions = z["state"], z["actions"]
                require(
                    state.shape == actions.shape == (n, 7) and np.isfinite(state).all() and np.isfinite(actions).all(),
                    "bad state or action",
                )
            im = np.load(path / "images.npy", mmap_mode="r")
            require(im.shape == (n, 2, 168, 224, 3) and im.dtype == np.uint8, "bad recovery camera data")
            self.families[where[r["case"]]].append(len(self.episodes))
            self.episodes.append((state, actions, path / "images.npy"))
            self.choices.append(choices)
            self.count += len(item["starts"])

    def draw(self, rng, *, scene_count=None, scene_start=0):
        """Choose a scene uniformly within one contiguous slice, then a branch and a window."""
        size = len(self.families) - scene_start if scene_count is None else scene_count
        require(0 <= scene_start < scene_start + size <= len(self.families), "invalid correction slice")
        family = self.families[scene_start + int(rng.integers(size))]
        ep = family[0] if len(family) == 1 else family[int(rng.integers(len(family)))]
        options = self.choices[ep]
        start, label = options[int(rng.integers(len(options)))]
        return ep, start, label

    def sample(self, ep, t):
        from openpi.training.recap.policy import ExtraPool  # noqa: PLC0415

        return ExtraPool.sample(self, ep, t)


def start_phases(archive, choices, length):
    phases = archive["phase"]
    require(phases.shape == (length,) and phases.dtype.kind == "U", "invalid expert phase labels")
    require(choices and all(0 <= j <= length - 50 and label == 0 for j, label in choices), "invalid expert window")
    return phases[[j for j, _ in choices]]
