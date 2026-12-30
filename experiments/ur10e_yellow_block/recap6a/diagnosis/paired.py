"""Paired open-loop replay at the ten marked hard-press onsets. No robot connection."""

import gc, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from engine import Data, CONFIG, sha, NORM, read
from prepare import ROOT, FRAMES, NORM_FILE
from train import obs
from openpi.policies import recap5 as cfg
from openpi.policies.policy_config import create_trained_policy
from openpi.training.config import get_config


def log(*args):
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), *args, flush=True)


def summary(y, state):
    dis = (y[:15, :3] - state[None, :3]) * 1000.0
    return dict(down=max(0.0, -float(dis[:, 2].min())), xy=float(np.linalg.norm(dis[-1, :2])), dz=float(dis[-1, 2]))


def main():
    assert __debug__ and Path.cwd() == ROOT and torch.cuda.device_count() == 1
    assert (
        torch.cuda.get_device_properties(0).uuid.__str__().removeprefix("GPU-")
        == os.environ["CUDA_VISIBLE_DEVICES"][4:]
    )
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.70, 0)
    torch.manual_seed(42)
    np.random.seed(42)
    diag = ROOT / "diagnosis"
    assert (ROOT / "train.rc").read_text().strip() == "0"
    d = Data(images=False)
    review = [json.loads(l) for l in (ROOT / "intervals.jsonl").read_text().splitlines() if json.loads(l)["policy"]]
    assert len(review) == 10 and len({e["id"] for e in review}) == 10
    with np.load(ROOT / "plan.npz") as plan:
        starts = plan["starts"].copy()
        ix = plan["indices"][plan["loss_keep"]].copy()
    assert len(starts) == 108
    inputs = []
    for j, e in enumerate(review):
        a, b = e["intervals"][0]
        p = e["offset"]
        r = d.rows[d.ep[p]]
        assert r["id"] == e["id"] and r["policy"] and r["split"] == "train" and r["terminal"] == -300
        assert not ((ix + 49 >= p + a) & (ix <= p + b)).any()
        for offset in [-8, -3, 0]:
            i = p + a + offset
            assert d.ep[i + 14] == d.ep[p] == d.ep[i]
            for rep in range(3):
                seed = [245, j, offset + 8, rep]
                inputs.append(
                    dict(code=e["code"], episode=e["id"], start=i, frame=a + offset, offset=offset, rep=rep, seed=seed)
                )
    assert len(inputs) == 90 and not d.train[starts].any()
    needed = set(d.ep[starts]) | {int(d.ep[x["start"]]) for x in inputs}
    assert len(needed) == 19
    for idx, r in enumerate(d.rows):
        if idx not in needed:
            d.im.append(None)
            continue
        f = FRAMES / (r["id"] + ".npy")
        assert sha(f) == r["images_sha256"]
        d.im.append(np.load(f, mmap_mode="r", allow_pickle=False))
    for label, folder in [("Clean", diag / "clean-2000"), ("6A", ROOT / "policy/2000")]:
        rec = read(folder / "receipt.json")
        assert rec["strict_reload"] and rec["step"] == 2000 and sha(folder / NORM_FILE) == NORM
        assert cfg.resolve_scale(folder, CONFIG, "v2") == 1.5
        assert sha(folder / "model.safetensors") == rec["sha256"]
        log("load", label, rec["sha256"])
        policy = create_trained_policy(
            get_config(CONFIG), str(folder), pytorch_device="cuda:0", rtc_mode="v2", rtc_denoise_steps=10
        )
        policy._model.eval()
        for scale, key in [(1.5, "validation"), (1.0, "validation_scale_1")]:
            target = cfg.guided_policy(policy, scale)
            ref = rec[key]["0"]
            assert ref["starts"] == starts.tolist()
            rng = np.random.default_rng(245)
            checks = []
            with torch.no_grad():
                for i in starts:
                    noise = rng.normal(size=(50, 32)).astype(np.float32)
                    y = target.infer(obs(d, i), noise=noise)["actions"]
                    assert y.shape == (50, 7) and np.isfinite(y).all()
                    delta = y[:15] - d.actions[i : i + 15]
                    checks.append(np.mean(delta**2, axis=0).astype("float64"))
                m = np.mean(checks, axis=0)
                xyz = float(np.sqrt(m[:3].mean()) * 1000)
                grip = float(np.sqrt(m[6]))
                log("validation", label, scale, xyz, grip, ref["xyz_rmse_mm"], ref["gripper_rmse"])
                assert abs(xyz - ref["xyz_rmse_mm"]) < 0.005 and abs(grip - ref["gripper_rmse"]) < 0.0005
                rows = []
                for job in inputs:
                    i = job["start"]
                    noise = np.random.default_rng(job["seed"]).normal(size=(50, 32)).astype(np.float32)
                    keyhash = hashlib.sha256(
                        d.pixels([i]).tobytes() + d.state[i].tobytes() + noise.tobytes()
                    ).hexdigest()
                    y = target.infer(obs(d, i), noise=noise)["actions"]
                    assert y.shape == (50, 7) and np.isfinite(y).all()
                    rows.append(dict(**job, inputs_sha256=keyhash, **summary(y, d.state[i]), actions=y[:15].tolist()))
                res = dict(
                    tag=label, scale=scale, model=rec["sha256"], validation_xyz=xyz, validation_gripper=grip, rows=rows
                )
                out = diag / f"{label}-{scale}.json"
                out.with_suffix(".writing").write_text(json.dumps(res, allow_nan=False))
                out.with_suffix(".writing").replace(out)
                del target
                log("saved", out, len(rows))
        del policy
        gc.collect()
        torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
