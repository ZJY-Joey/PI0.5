"""Normalized per-step records -> overlapping chunks -> replay and durable episode journal."""

from dataclasses import dataclass
from dataclasses import fields
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from openpi.rlt.config import sha
from openpi.rlt.stage2.config import RTC_LEAD
from openpi.rlt.stage2.config import Stage2Config
from openpi.rlt.stage2.config import atomic_file

DEFAULT = Stage2Config()


@dataclass(frozen=True)
class ChunkTransition:
    z: np.ndarray
    state: np.ndarray
    a_tilde: np.ndarray
    action: np.ndarray
    rewards: np.ndarray
    next_z: np.ndarray
    next_state: np.ndarray
    next_a_tilde: np.ndarray
    done: bool
    source: str
    t: int


@dataclass(frozen=True)
class RTCTransition(ChunkTransition):
    # Each row holds the committed, normalized 7-D command and a validity bit.
    pending: np.ndarray
    next_pending: np.ndarray


def with_pending(rows, queues, count):
    """Attach the two decision-time queues, excluding any trimmed reaction-time tail."""
    result = []
    for row in rows:
        i = row.t // count
        following = np.zeros_like(queues[i]) if row.done else queues[i + 1]
        result.append(RTCTransition(**vars(row), pending=queues[i], next_pending=following))
    return result


@dataclass(frozen=True)
class Observation:
    z: np.ndarray
    state: np.ndarray
    reference: np.ndarray


class EpisodeTransitionBuilder:
    """One observation per step including the final endpoint. Missing intermediate camera samples stay missing."""

    def __init__(self, c=DEFAULT):
        self.c = c

    def build(self, obs, actions, sources, success, *, start=0):
        c = self.c.chunk_length
        actions = np.asarray(actions, dtype=np.float32)
        if len(obs) != len(actions) + 1 or len(sources) != len(actions):
            raise ValueError("expected T+1 observations, T actions and T sources")
        if len(actions) < c:
            return []
        if actions.shape != (len(actions), 7) or not np.isfinite(actions).all():
            raise ValueError("bad executed actions")
        for item in obs:
            if item is None:
                continue
            if (
                np.shape(item.z) != (self.c.z_rl_dim,)
                or np.shape(item.state) != (7,)
                or np.shape(item.reference) not in ((c, 7), (50, 7))
                or not all(np.isfinite(x).all() for x in (item.z, item.state, item.reference))
            ):
                raise ValueError("invalid replay observation")
        result = []
        # Trim reaction time at the end, retaining all earlier pauses.
        moving = np.flatnonzero(np.max(abs(np.diff(actions, axis=0)), axis=1) > self.c.stationary_epsilon)
        if not len(moving):
            return []
        # Round forward to the first observed chunk endpoint containing the last motion.
        # This keeps a partly moving block when the driver reports only chunk boundaries.
        last_motion = int(moving[-1]) + 2
        endpoints = range(start + c, len(actions) + 1, self.c.subsample_stride)
        end = next((i for i in endpoints if i >= last_motion and obs[i] is not None), len(actions))

        def reference(t):
            if list(sources[t : t + c]) in (["human"] * c, ["demo"] * c):
                return actions[t : t + c]
            return obs[t].reference[:c]

        for t in range(start, end - c + 1, self.c.subsample_stride):
            u = t + c
            if obs[t] is None or obs[u] is None:
                continue
            if self.c.exclude_mixed_source_windows and len(set(sources[t:u])) > 1:
                continue
            result.append(
                ChunkTransition(
                    obs[t].z,
                    obs[t].state,
                    reference(t),
                    actions[t:u],
                    np.zeros(c, np.float32),
                    obs[u].z,
                    obs[u].state,
                    reference(u),
                    done=False,
                    source=sources[t],
                    t=t,
                )
            )
        if result:
            result[-1].rewards[-1] = float(success)
            result[-1] = replace(result[-1], done=True)
        return result


def pack(rows):
    if not rows:
        raise ValueError("empty episode")
    return {field.name: np.asarray([getattr(r, field.name) for r in rows]) for field in fields(rows[0])}


def save_rows(path, rows, identity):
    with atomic_file(path) as f:
        np.savez(f, identity=identity, **pack(rows))


def load_rows(path, identity):
    with np.load(path, allow_pickle=False) as data:
        if str(data["identity"]) != identity:
            raise ValueError("replay contract mismatch")
        cls = RTCTransition if "pending" in data else ChunkTransition
        columns = [data[f.name] for f in fields(cls)]
    return [cls(*row) for row in zip(*columns, strict=True)]


class DualReplayBuffer:
    def __init__(self, c=DEFAULT):
        self.c = c
        self.demo_pool = []
        self.online_pool = []
        self.total_online = 0

    @property
    def size(self):
        return len(self.demo_pool) + len(self.online_pool)

    def extend(self, rows, *, demo=False):
        pool = self.demo_pool if demo else self.online_pool
        for row in rows:
            if isinstance(row, RTCTransition):
                if not self.c.rtc or demo:
                    raise ValueError("Unexpected queued RTC replay")
                for queue in (row.pending, row.next_pending):
                    if (
                        queue.shape != (RTC_LEAD, 8)
                        or not np.isfinite(queue).all()
                        or not (np.all(queue[:, -1] == 1) or np.all(queue == 0))
                    ):
                        raise ValueError("Invalid committed RTC action queue")
            elif self.c.rtc:
                if not demo:
                    raise ValueError("RTC training requires decision-time queues in online replay")
                empty = np.zeros((RTC_LEAD, 8), np.float32)
                row = RTCTransition(**vars(row), pending=empty, next_pending=empty)
            if (
                row.action.shape != (self.c.chunk_length, 7)
                or row.next_a_tilde.shape != row.action.shape
                or row.z.shape != (self.c.z_rl_dim,)
            ):
                raise ValueError("replay shape mismatch")
            pool.append(row)
        if not demo:
            self.total_online += len(rows)
        if len(pool) > self.c.buffer_capacity:
            del pool[: -self.c.buffer_capacity]

    def sample(self):
        n = self.c.batch_size
        online = self.online_pool
        demo = self.demo_pool

        def draw(pool, count):
            return [pool[i] for i in np.random.randint(len(pool), size=count)]

        if not self.size:
            raise ValueError("empty replay")
        if (not online or not demo) and self.c.sampling_strategy != "stratified":
            return draw(online or demo, n)
        if self.c.sampling_strategy == "rlpd_50_50":
            half = int(n * self.c.demo_ratio)
            return draw(demo, half) + draw(online, n - half)
        if self.c.sampling_strategy == "uniform" or not online:
            return [demo[i] if i < len(demo) else online[i - len(demo)] for i in np.random.randint(self.size, size=n)]
        rows = []
        for pool, ratio in [
            (online[-1000:], 0.4),
            ([r for r in online if r.source == "warmup"], 0.3),
            ([r for r in online if r.source == "human"], 0.2),
        ]:
            rows.extend(draw(pool or online, int(n * ratio)))
        return rows + draw(online, n - len(rows))

    def batch(self, device):
        rows = self.sample()
        return {
            f.name: torch.as_tensor(np.asarray([getattr(r, f.name) for r in rows]), device=device, dtype=torch.float32)
            for f in fields(rows[0])
            if f.name not in ("source", "t")
        }


class TransitionJournal:
    """Single writer. Commit immutable shards before publishing the index to concurrent readers."""

    def __init__(self, path, identity):
        self.path = Path(path)
        self.index = self.path / "transitions.jsonl"
        self.identity = identity
        self.checkpoint_request = self.path / "checkpoint.request"

    def request_checkpoint(self):
        with atomic_file(self.checkpoint_request) as f:
            f.write(self.identity.encode())

    def entries(self):
        if not self.index.exists():
            return []
        return [json.loads(line) for line in self.index.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]

    def append(self, rows):
        if not rows:
            return
        entries = self.entries()
        name = f"episode_{len(entries):07d}.npz"
        path = self.path / name
        save_rows(path, rows, self.identity)
        entries.append({"file": name, "sha": sha(path), "count": len(rows)})
        with atomic_file(self.index) as f:
            for item in entries:
                f.write((json.dumps(item) + "\n").encode())

    def read(self, offset=0, stop=None):
        for item in self.entries()[offset:stop]:
            path = self.path / item["file"]
            if sha(path) != item["sha"]:
                raise ValueError(f"corrupt journal shard {path}")
            yield load_rows(path, self.identity)
