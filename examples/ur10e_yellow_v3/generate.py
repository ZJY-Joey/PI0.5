from collections import Counter
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path

from expert import build
from expert import sample
import numpy as np

target = Path("sim")


@lru_cache(maxsize=1)
def worker_model():
    return build()


def pose_limits(i):
    """Half-ranges in mm and degrees. Ten consecutive IDs cover all three behaviours."""
    if i >= 1050:
        return 20, 5
    if i >= 1000:
        return 10, 3
    bands = [(3, 1)] * 2 + [(5, 2)] * 3 + [(10, 3)] * 4 + [(15, 5)]
    return bands[(i // 10) % len(bands)]


def run(i):
    m = worker_model()
    path = target / f"{i:04}.npz"
    if path.exists():
        return "existing"
    mode = ["direct"] * 6 + ["offset"] * 3 + ["recover"]
    mode = mode[i % 10]
    for k in range(25):
        try:
            translation, yaw = pose_limits(i)
            x = sample(m, 810000 + i + k * 10000, mode, translation_mm=translation, yaw_deg=yaw)
            st = x["state"]
            ac = x["actions"]
            assert np.isfinite(st).all()
            assert np.isfinite(ac).all()
            if np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1).max() > 0.010:
                raise ValueError("jump")
            if np.linalg.norm(np.diff(ac[:, 3:6], axis=0), axis=1).max() > 0.045:
                raise ValueError("rotation")
            np.savez_compressed(path.with_suffix(".tmp.npz"), **x)
            path.with_suffix(".tmp.npz").replace(path)
            return mode
        except ValueError as exc:
            print("reject", i, k, exc, flush=True)
    raise RuntimeError(i)


if __name__ == "__main__":
    target.mkdir(exist_ok=True)
    with mp.Pool(14) as pool:
        c = Counter()
        for n, k in enumerate(pool.imap_unordered(run, range(1100))):
            c[k] += 1
            if n % 25 == 0:
                print(n, c, flush=True)
        print(c)
