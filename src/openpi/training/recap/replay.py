"""Source quotas for cumulative autonomous rollouts. Untagged datasets keep the original sampler."""

from collections import Counter
import dataclasses

import numpy as np

from openpi.training.recap import require

GROUPS = ("best", "history", "recap")


@dataclasses.dataclass(frozen=True)
class Mix:
    episodes: dict
    best_hash: str

    @classmethod
    def from_rows(cls, rows):
        train = [r for r in rows if r["split"] == "train"]
        if not any("replay_group" in r for r in train):
            return None
        counts = Counter(r.get("replay_group") for r in train)
        require(counts["best"] and counts["history"] and not counts.keys() - set(GROUPS), "incomplete replay groups")
        hashes = {}
        for row in train:
            group = row["replay_group"]
            digest = row["model_sha256"]
            require(row["kind"] == "rollout" and hashes.setdefault(digest, group) == group, "inconsistent source group")
        best = [h for h, g in hashes.items() if g == "best"]
        require(len(best) == 1, "expected one selected DAgger source")
        return cls(dict(counts), best[0])

    def cumulative(self, total):
        # Round cumulative draws, so odd batches and restarts preserve each split.
        if "recap" not in self.episodes:
            best = (2 * total + 2) // 5  # 40% selected DAgger, 60% history.
            return {"best": best, "history": total - best, "recap": 0}
        new = (3 * total + 5) // 10  # 30% RECAP, 35% each DAgger group.
        other = (total - new) // 2
        return {"best": total - new - other, "history": other, "recap": new}

    def batch(self, rng, step, count):
        start = self.cumulative(step * count)
        end = self.cumulative((step + 1) * count)
        groups = [g for g in GROUPS for _ in range(end[g] - start[g])]
        rng.shuffle(groups)
        return groups


class FrameSampler:
    """Shuffle within each training source, visiting all of it before repeating any frame."""

    def __init__(self, rows, items, mix, seed):
        self.seed = seed
        self.epoch = 0
        self.size = len(items)
        self.mix = mix
        indices = {key: [] for key in mix.episodes}
        for i, (ep, _) in enumerate(items):
            row = rows[ep]
            require(row["split"] == "train", "validation frame in training sampler")
            indices[row["replay_group"]].append(i)
        require(all(indices.values()), "empty replay frame group")
        self.groups = {key: np.array(ids, dtype=np.int64) for key, ids in indices.items()}

    def __len__(self):
        return self.size

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        start = self.mix.cumulative(self.epoch * self.size)
        self.epoch += 1
        end = self.mix.cumulative(self.epoch * self.size)
        draws = []
        for group, indices in self.groups.items():
            count = end[group] - start[group]
            # Retain the unseen tail across epochs for the larger group.
            offset = start[group]
            while count:
                cycle, lo = divmod(offset, len(indices))
                order = np.random.default_rng([self.seed, GROUPS.index(group), cycle]).permutation(indices)
                length = min(count, len(indices) - lo)
                draws.append(order[lo : lo + length])
                offset += length
                count -= length
        batch = np.concatenate(draws)
        rng.shuffle(batch)
        yield from batch
