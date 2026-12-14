from collections import Counter
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path

from expert import HOME_ROTATION
from expert import build
from expert import cfg
from expert import sample
import numpy as np
from sampling import PAIRED_COUNT
from sampling import block_pose
from sampling import mode_for
from sampling import pose_limits
from sampling import rot
from sampling import sample_grasp

target = Path("sim")


@lru_cache(maxsize=1)
def worker_model():
    return build()


def check_trajectory(x):
    st = x["state"]
    ac = x["actions"]
    assert np.isfinite(st).all()
    assert np.isfinite(ac).all()
    if np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1).max() > 0.010:
        raise ValueError("jump")
    if np.linalg.norm(np.diff(ac[:, 3:6], axis=0), axis=1).max() > 0.045:
        raise ValueError("rotation")


def make_pair_configs(pair_seed, translation, yaw_deg):
    rng = np.random.default_rng(pair_seed)
    uniform = rng.uniform
    tr = cfg["tray"]
    R0 = rot(tr[2])[:2, :2]
    for _ in range(128):
        delta_a = uniform(-translation, translation)
        delta_b = uniform(-translation, translation)
        dyaw_a = uniform(-yaw_deg, yaw_deg)
        dyaw_b = uniform(-yaw_deg, yaw_deg)
        if np.linalg.norm(delta_a - delta_b) >= 0.050 or abs(dyaw_a - dyaw_b) >= 6.0:
            break
    else:
        raise ValueError("pair separation")
    tpos_a = np.r_[tr[:2] + R0 @ delta_a, 0.0]
    tpos_b = np.r_[tr[:2] + R0 @ delta_b, 0.0]
    yaw_a = tr[2] + np.deg2rad(dyaw_a)
    yaw_b = tr[2] + np.deg2rad(dyaw_b)
    pos, angle = block_pose(rng, tpos_a, yaw_a, extra_trays=[(tpos_b, yaw_b)])
    at, grasp_rotation, err, axial, tilt = sample_grasp(rng, pos, rot(angle) @ HOME_ROTATION)
    base = {
        "pos": pos,
        "angle": angle,
        "at": at,
        "grasp_rotation": grasp_rotation,
        "err": err,
        "axial": axial,
        "tilt": tilt,
        "frictions": [uniform(0.75, 1.05), uniform(0.75, 1.05)],
        "grip": uniform(236, 249),
        "lift_dz": uniform(0.103, 0.139),
    }
    return {**base, "delta": delta_a, "yaw": yaw_a}, {**base, "delta": delta_b, "yaw": yaw_b}


def run_pair(pair_id):
    m = worker_model()
    i0, i1 = 2 * pair_id, 2 * pair_id + 1
    p0, p1 = target / f"{i0:04}.npz", target / f"{i1:04}.npz"
    if p0.exists() and p1.exists():
        for p in (p0, p1):
            with np.load(p) as saved:
                if str(saved.get("profile")) != "v4":
                    raise ValueError("Use a new output directory for v4")
        return ["existing", "existing"]
    mode = mode_for(i0)
    assert mode == mode_for(i1) == "direct"
    translation, yaw = pose_limits(i0)
    for k in range(100):
        try:
            pair_seed = 4000000 + pair_id + k * 10000
            sh_a, sh_b = make_pair_configs(pair_seed, translation, yaw)
            xa = sample(m, pair_seed * 2, mode, translation=translation, yaw_deg=yaw, shared=sh_a, pair_id=pair_id)
            check_trajectory(xa)
            xb = sample(m, pair_seed * 2 + 1, mode, translation=translation, yaw_deg=yaw, shared=sh_b, pair_id=pair_id)
            check_trajectory(xb)
            # Store pair_seed in both so check_scene.py can replay deterministically.
            xa["pair_seed"] = pair_seed
            xb["pair_seed"] = pair_seed
            np.savez_compressed(p0.with_suffix(".tmp.npz"), **xa)
            np.savez_compressed(p1.with_suffix(".tmp.npz"), **xb)
            p0.with_suffix(".tmp.npz").replace(p0)
            p1.with_suffix(".tmp.npz").replace(p1)
            return [mode, mode]
        except ValueError as exc:
            print("reject_pair", pair_id, k, exc, flush=True)
    raise RuntimeError(f"pair {pair_id}")


def run_single(i):
    m = worker_model()
    path = target / f"{i:04}.npz"
    if path.exists():
        with np.load(path) as saved:
            if str(saved.get("profile")) != "v4":
                raise ValueError("Use a new output directory for v4")
        return ["existing"]
    mode = mode_for(i)
    for k in range(80):
        try:
            translation, yaw = pose_limits(i)
            x = sample(m, 4100000 + i + k * 10000, mode, translation=translation, yaw_deg=yaw, pair_id=-1)
            check_trajectory(x)
            x["pair_seed"] = -1
            np.savez_compressed(path.with_suffix(".tmp.npz"), **x)
            path.with_suffix(".tmp.npz").replace(path)
            return [mode]
        except ValueError as exc:
            print("reject", i, k, exc, flush=True)
    raise RuntimeError(i)


def run_job(job):
    kind, idx = job
    return run_pair(idx) if kind == "pair" else run_single(idx)


if __name__ == "__main__":
    target.mkdir(exist_ok=True)
    jobs = [("pair", p) for p in range(PAIRED_COUNT // 2)] + [("single", i) for i in range(PAIRED_COUNT, 1100)]
    with mp.Pool(14) as pool:
        c = Counter()
        done = 0
        for res in pool.imap_unordered(run_job, jobs):
            for k in res:
                c[k] += 1
                done += 1
            if done % 25 == 0 or done == 1100:
                print(done, c, flush=True)
        print(c)
