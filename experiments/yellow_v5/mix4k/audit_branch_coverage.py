"""Count actual sampler exposure by verified scene and handoff. No model or optimizer updates."""

from collections import Counter
import hashlib
from itertools import islice
import json
from statistics import median

from cadence import PAUSED
from cadence import after
from correction_windows import DRAWS
from correction_windows import batches
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import read
from shared import require
from shared import write
from train import merged_pool


def counts(values):
    return {
        "n": len(values),
        "draws": sum(values),
        "none": values.count(0),
        "once": values.count(1),
        "at_most_two": sum(n <= 2 for n in values),
        "median": median(values),
        "max": max(values),
    }


def trace(pool, rows, start, seed):
    n_scenes = pool.scene_counts[start]
    families = pool.families[:n_scenes]
    entries = [(e, len(f)) for f in families for e in f]
    times = after(start) - start
    seq = [x for batch in islice(batches(pool, seed, start), times) for x in batch]
    hits = Counter(e for e, _, _ in seq)
    frequency = [sum(hits[e] for e in family) for family in families]
    require(len(seq) == times * DRAWS == sum(frequency), "inconsistent draws")
    kind = [
        {
            "from_step": int(rows[e]["source_policy"].split("_")[-1]),
            "case": rows[e]["case"],
            "frame": rows[e]["handoff_frame"],
            "kind": rows[e].get("recovery", rows[e]["stage"]),
            "family_size": n,
            "draws": hits[e],
        }
        for e, n in entries
    ]
    digest = hashlib.sha256(json.dumps(seq).encode()).hexdigest()
    if start == PAUSED:
        audit = read(RUN / "sampler_4610/audit.json")
        require(digest == audit["planned_next_segment"]["weighted_no_replacement"]["sha256"], "sampler mismatch")

    def grouped(field, table):
        return {k: counts([r["draws"] for r in table if r[field] == k]) for k in sorted({r[field] for r in table})}

    recent = [r for r in kind if r["from_step"] == start]
    sizes = sorted({len(f) for f in families})
    summary = {
        "start": start,
        "target": after(start),
        "steps": times,
        "draws_sha256": digest,
        "scenes": counts(frequency),
        "branches": counts([r["draws"] for r in kind]),
        "per_scene_by_family_size": {
            n: counts([total for total, f in zip(frequency, families, strict=True) if len(f) == n]) for n in sizes
        },
        "per_branch_by_family_size": grouped("family_size", kind),
        "per_kind": grouped("kind", kind),
        "current_revision": counts([r["draws"] for r in recent]),
        "current_kinds": grouped("kind", recent),
        "unseen": [r for r in kind if r["draws"] == 0],
    }
    print(json.dumps(summary), flush=True)
    return {**summary, "details": kind}


if __name__ == "__main__":
    end = after(PAUSED)
    meta = read(checkpoint(end) / "sources.json")
    require(meta["start_step"] == PAUSED and meta["end_step"] == end and meta["counts"][1] == DRAWS, "wrong sampler")
    chain = read(ROOT / str(end) / "chain.json")
    require(chain[:-1] == meta["corrections"], "pool changed")
    pool = merged_pool(end, chain)
    main = {r["name"]: r for c in chain for r in read(ROOT / str(c["step"]) / "pool/manifest.json")}
    rows = [
        read(p.parent / "branch.json")["row"] if p.name == "images.npy" else main[p.stem] for _, _, p in pool.episodes
    ]
    for family in pool.families:
        require(len({rows[e]["case"] for e in family}) == 1, "cross-scene family")
    write(
        RUN / "reports/branch-coverage-5000.json",
        {
            "seed": meta["seed"],
            "trained_sequence_replay": trace(pool, rows, PAUSED, meta["seed"]),
            "projection_only": trace(pool, rows, end, meta["seed"]),
            "optimizer_updates": 0,
        },
    )
