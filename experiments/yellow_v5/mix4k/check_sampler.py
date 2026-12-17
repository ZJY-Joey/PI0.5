"""Compare fixed scene/branch draws on the two actual pools, with no training or policy inference."""

import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path

from cadence import PAUSED
from cadence import after
import correction_windows as windows
import numpy as np
from shared import read
from shared import require
from shared import write
from train import Order
from train import Round
from train import cfg_for
from train import merged_pool
from train import policy
from train import yellow_v3


def baseline(pool, seed, start, steps, size):
    """Independent reconstruction of the original sampler, including its RNG consumption."""
    out = []
    for step in range(start, start + steps):
        rng = np.random.default_rng([seed, step, 1])
        for _ in range(6):
            family = pool.families[int(rng.integers(size))]
            ep = family[0] if len(family) == 1 else family[int(rng.integers(len(family)))]
            opts = pool.choices[ep]
            out.append((ep, *opts[int(rng.integers(len(opts)))]))
    return out


def sample(pool, seed, start, steps, **options):
    return [x for batch in islice(windows.batches(pool, seed, start, **options), steps) for x in batch]


def compare(pool, seed, start, steps, history):
    size = pool.scene_counts[start]
    old = baseline(pool, seed, start, steps, size)
    switch = min(start, PAUSED)
    uniform = sample(pool, seed, start, steps, switch_step=switch, boost=1.0)
    new = sample(pool, seed, start, steps, switch_step=switch)
    branch_ids = [ep for ep, _, _ in old]
    seen = set(history)
    phase_by_start = [
        dict(zip(opts, labels, strict=True)) for opts, labels in zip(pool.choices, pool.start_phases, strict=True)
    ]

    def summarize(seq):
        require(branch_ids == [ep for ep, _, _ in seq], "branch drift")
        phases = Counter()
        priority_count = 0
        for ep, t, label in seq:
            phase = phase_by_start[ep][t, label]
            require(t + 50 <= len(pool.episodes[ep][1]) and label == 0, "invalid action target")
            phases[str(phase)] += 1
            priority_count += int(windows.priority(t, phase))
        return {
            "unique": len(set(seq)),
            "repeated_draws": len(seq) - len(set(seq)),
            "repeat_pct": round(100 * (1 - len(set(seq)) / len(seq)), 3),
            "hits_on_prior_steps": sum(x in seen for x in seq),
            "unique_unseen": len(set(seq) - seen),
            "priority_starts": priority_count,
            "priority_pct": round(100 * priority_count / len(seq), 3),
            "first_10": sum(t < 10 for _, t, _ in seq),
            "start_phases": dict(phases),
            "sha256": hashlib.sha256(json.dumps(seq).encode()).hexdigest(),
        }

    for seq in [uniform, new]:
        require(len(set(seq) - seen) == len(seq), "unexpected repeat on the recorded pool")
    return (
        {
            "start": start,
            "steps": steps,
            "draws": len(old),
            "scenes": size,
            "branches_sampled": len(set(branch_ids)),
            "fixed_branch_sequence": True,
            "replacement": summarize(old),
            "no_replacement": summarize(uniform),
            "weighted_no_replacement": summarize(new),
        },
        old,
        new,
    )


def check_order(pool, cfg, expected):
    start = PAUSED
    raw = policy.Windows(yellow_v3.Episodes("train", ["sim", "real"]), {1: pool})
    streams = [iter(Order(raw, cfg.seed, rank, 4, start)) for rank in range(4)]
    common = Order(raw, cfg.seed, 0, 1, start)
    full = iter(common)
    prior = iter(yellow_v3.BatchOrder(raw.old, 32, cfg.seed, mix=True, real_count=3, rank=0, world_size=1))
    next(islice(prior, start * 32 - 1, None))
    for i in range(after(start) - start):
        ranks = [list(islice(stream, 8)) for stream in streams]
        batch = [x for items in zip(*ranks, strict=True) for x in items]
        require(batch == list(islice(full, 32)), "rank order drift")
        ref = list(islice(prior, 32))
        require([s for s, *_ in batch] == [0] * 23 + [1] * 6 + [2] * 3, "batch recipe")
        require([t for s, _, t, _ in batch if s != 1] == ref[:23] + ref[29:], "sim or real order drift")
        require(
            [(e, t, label) for s, e, t, label in batch if s == 1] == expected[i * 6 : (i + 1) * 6],
            "loader bypassed sampler",
        )
    # A fresh iterator after speculative prefetch and a mid-segment restart must reproduce exactly the same suffix.
    list(islice(full, 32 * 7))
    pivot = 137
    replay = list(islice(iter(common), pivot * 32, (pivot + 25) * 32))
    resumed = list(islice(iter(Order(raw, cfg.seed, 0, 1, start + pivot)), 25 * 32))
    require(replay == resumed, "restart drift")


def check(output):
    stage = Round(PAUSED)
    cfg = cfg_for(PAUSED)
    seed = cfg.seed
    parent = read(stage.parent / "sources.json")
    require(
        parent["seed"] == seed and parent["start_step"] == 4000 and parent["end_step"] == PAUSED, "incorrect history"
    )
    pool = merged_pool(PAUSED, stage.chain)
    require(
        pool.scene_counts == {4000: 107, PAUSED: 222} and len(pool.episodes) == 322 and pool.count == 35173,
        "pool mismatch",
    )
    first, history, _ = compare(pool, seed, 4000, PAUSED - 4000, [])
    require(history == sample(pool, seed, 4000, PAUSED - 4000), "original history changed")
    require(first["replacement"]["repeated_draws"] == 622, "failed to reproduce prior draws")
    upcoming, _, chosen = compare(pool, seed, PAUSED, after(PAUSED) - PAUSED, history)
    check_order(pool, cfg, chosen)
    require(
        upcoming["weighted_no_replacement"]["priority_starts"] > upcoming["no_replacement"]["priority_starts"],
        "priority regression",
    )
    # Exercise full exhaustion, a partially seen branch, and non-contiguous local start indices.
    opts = [(0, 0), (11, 0), (31, 0)]
    for blocked in (set(), {0}, {0, 11, 31}):
        stream = windows.permutations(opts, ["open_empty", "transport", "insert"], blocked, seed, 12, windows.BOOST)
        require(
            set(islice(stream, len(opts) - len(blocked))) == {opt for opt in opts if opt[0] not in blocked},
            "history ignored",
        )
        for _ in range(3):
            require(set(islice(stream, len(opts))) == set(opts), "lost start during wrap")
    result = {
        "seed": seed,
        "counts": policy.recipe(cfg)[0],
        "loss_fractions": policy.recipe(cfg)[1],
        "sampler": windows.specification(),
        "parent_sha256": stage.proof,
        "revisions": stage.chain,
        "recovery_pools": pool.revisions,
        "optimizer_updates": 0,
        "counterfactual_first_segment": first,
        "planned_next_segment": upcoming,
        "checks": [
            "history",
            "same scenes and branches",
            "all targets eligible",
            "four ranks",
            "sim and real order",
            "restart",
            "exhaustion",
        ],
    }
    write(output, result)
    print(json.dumps({"first": first, "next": upcoming}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    check(parser.parse_args().output)
