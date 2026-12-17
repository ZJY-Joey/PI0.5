"""Deterministic sampling of verified expert windows, shared by all ranks before sharding."""

from collections import defaultdict

from cadence import PAUSED
from cadence import STEPS
import numpy as np
from shared import require

DRAWS = 6
SPLIT_FROM = 6500
LATEST_DRAWS = 3
LR_FLOOR = 1e-5
ENTRY_FRAMES = 10
PRIORITY_PHASES = frozenset({"open_empty", "clear_open", "descend", "realign", "insert"})
BOOST = 2.0


def revision_plan(start, chain):
    """The correction source has unit window weights and its own mean, shared over all four ranks."""
    require(start >= SPLIT_FROM and chain[-1]["step"] == start, "wrong latest revision")
    return {
        "from_step": SPLIT_FROM,
        "latest_step": start,
        "latest_scenes": chain[-1]["accepted"],
        "historical_scenes": sum(r["accepted"] for r in chain[:-1]),
        "batch": {"sim": 23, "history": DRAWS - LATEST_DRAWS, "latest": LATEST_DRAWS, "demo": 3},
        "loss": {"sim": 0.70, "history": 0.10, "latest": 0.10, "demo": 0.10},
        "lr_floor": LR_FLOOR,
    }


def specification():
    return {
        "version": 1,
        "from_step": PAUSED,
        "draws_per_update": DRAWS,
        "within_branch": "weighted permutation, repeat only after exhaustion",
        "history": "replay global draws, excluding previously selected starts in the first cycle",
        "entry_frames": ENTRY_FRAMES,
        "priority_start_phases": sorted(PRIORITY_PHASES),
        "priority_weight": BOOST,
        "other_weight": 1.0,
        "combine": "max",
    }


def priority(start, phase):
    return start < ENTRY_FRAMES or phase in PRIORITY_PHASES


def permutations(choices, phases, consumed, seed, ep, boost):
    """Each positive-rate exponential clock fires once. Earlier arrivals are more likely at higher rates."""
    require(choices and len(choices) == len(phases), "missing correction phase")
    starts = [t for t, _ in choices]
    require(len(set(starts)) == len(starts), "duplicate branch start")
    weights = np.array([boost if priority(t, phase) else 1.0 for t, phase in zip(starts, phases, strict=True)])
    # Independent of the scene/branch stream. Append-only pools keep episode indices stable across revisions.
    rng = np.random.default_rng([seed, ep, PAUSED, 2])
    while True:
        for index in np.argsort(rng.exponential(size=len(starts)) / weights, kind="stable"):
            if starts[index] not in consumed:
                yield choices[index]
        consumed = ()


def batches(pool, seed, start, *, switch_step=PAUSED, boost=BOOST):
    """Rebuild the cursor from committed steps, never from prefetched batches or worker state."""
    require(STEPS[0] <= start < STEPS[-1] and np.isfinite(boost) and boost > 0, "invalid sampler parameters")
    require(
        tuple(pool.scene_counts) == STEPS[: len(pool.scene_counts)]
        and pool.scene_counts.get(max(pool.scene_counts, default=0)) == len(pool.families),
        "missing scene boundaries",
    )
    previous = defaultdict(set)
    streams = {}
    n_scenes = 0
    historical = 0
    split = False
    for step in range(STEPS[0], STEPS[-1]):
        # Replaying earlier segments must use the split at that time, including on later restarts.
        if step in pool.scene_counts:
            historical, n_scenes = n_scenes, pool.scene_counts[step]
            split = step >= SPLIT_FROM
            if split:
                require(0 < historical < n_scenes, "empty correction cohort")
        require(n_scenes > 0, "missing initial scene pool")
        rng = np.random.default_rng([seed, step, 1])
        batch = []
        for slot in range(DRAWS):
            # Consume the legacy start draw too, or every subsequent scene/branch draw would shift.
            if not split:
                ep, t, label = pool.draw(rng, scene_count=n_scenes)
            elif slot < DRAWS - LATEST_DRAWS:
                ep, t, label = pool.draw(rng, scene_count=historical)
            else:
                ep, t, label = pool.draw(rng, scene_start=historical, scene_count=n_scenes - historical)
            if split:
                # ScenePool appends all branches of a revision before loading the next.
                require((ep >= pool.families[historical][0]) == (slot >= DRAWS - LATEST_DRAWS), "revision leakage")
            if step < switch_step:
                previous[ep].add(t)
            else:
                if ep not in streams:
                    streams[ep] = permutations(
                        pool.choices[ep], pool.start_phases[ep], previous.pop(ep, ()), seed, ep, boost
                    )
                t, label = next(streams[ep])
            batch.append((ep, t, label))
        if step >= start:
            yield batch
