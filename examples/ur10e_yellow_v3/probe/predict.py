"""Paired visual sensitivity test. Run from calibrated V3 with remote.env sourced."""

import argparse
import dataclasses
import io
import os
from pathlib import Path
import time

import jax
import numpy as np
import safetensors.torch
import torch

from openpi.models.model import Observation
from openpi.shared import normalize
from openpi.training import config as conf
from openpi.training import data_loader
from openpi.transforms import Unnormalize


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "models", type=Path, nargs="+", help="Each directory must contain a checkpoint and its own assets"
    )
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument(
        "--probe-rz", action="store_true", help="Offline control only: bound normalized RTC rz in real_slot"
    )
    return parser.parse_args()


def variant(path):
    options = [
        v for v in ("sim", "mix") if (path / "assets" / f"yellow_v3_{v}" / "train" / "norm_stats.json").is_file()
    ]
    if len(options) != 1:
        raise ValueError(f"Expected a unique sim/mix normalization file at {path}")
    return options[0]


def observation(pair, state, actions):
    return {
        "image": pair[0],
        "wrist_image": pair[1],
        "state": state.copy(),
        "actions": actions.copy(),
        "prompt": "Insert the yellow block into the first slot of the tray.",
    }


def examples(pairs, cache):
    with np.load(pairs) as z:
        x = dict(z)
    samples = [observation(*t) for t in zip(x["images"], x["state"], x["actions"], strict=True)]
    labels = x["labels"].tolist()
    for i in range(12):
        name = cache / f"real_val_{i:04d}"
        im = np.load(name.with_suffix(".npy"), mmap_mode="r")
        with np.load(name.with_suffix(".npz")) as z:
            s, a = z["state"], z["actions"]
        g = np.flatnonzero(s[:, 6] < 0.2)
        for phase, requested in [("real_home", 0), ("real_grasp", g[0] - 25), ("real_slot", g[-1] - 30)]:
            idx = max(0, min(len(s) - 50, requested))
            images = np.pad(im[idx], ((0, 0), (28, 28), (0, 0), (0, 0)))
            samples.append(observation(images, s[idx], a[idx : idx + 50]))
            labels.append([str(i), phase, str(idx)])
    return samples, np.array(labels)


def main():
    args = options()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    raw, labels = examples(args.pairs, Path(os.environ["YELLOW_CACHE"]))
    model = None
    for path in args.models:
        kind = variant(path)
        name = f"{kind}-{path.name}"
        output = args.output / (f"{name}-rz.npz" if args.probe_rz else f"{name}.npz")
        if output.exists():
            raise FileExistsError(output)
        then = time.monotonic()
        cfg = conf.get_config("pi05_ur10e_yellow_v3_" + kind)
        dc = cfg.data.create(cfg.assets_dirs, cfg.model)
        norm = normalize.load(path / "assets" / dc.repo_id)
        dc = dataclasses.replace(dc, norm_stats=norm)
        undo = Unnormalize({"actions": norm["actions"]}, use_quantiles=True)
        ds = data_loader.transform_dataset(raw, dc)
        weights = str(path / "model.safetensors")
        if model is None:
            model = cfg.model.load_pytorch(cfg, weights)
        else:
            safetensors.torch.load_model(model, weights, strict=True)
        model.eval()
        print("loaded", name, round(time.monotonic() - then, 1))
        result = np.zeros((len(labels), 50, 7))
        with torch.inference_mode():
            for phase, delay in [
                ("start", 0),
                ("tray_y", 5),
                ("tray_x", 5),
                ("real_home", 0),
                ("real_grasp", 5),
                ("real_slot", 5),
            ]:
                ids = np.flatnonzero(labels[:, 1] == phase)
                for j in range(0, len(ids), 4):
                    group = ids[j : j + 4]
                    batch = jax.tree.map(lambda *v: torch.as_tensor(np.stack(v)), *[ds[int(i)] for i in group])
                    obs = Observation.from_dict(batch)
                    seeds = [1234 + (int(labels[i, 0]) if not phase.startswith("real_") else 0) for i in group]
                    noise = torch.stack(
                        [torch.randn((50, 32), generator=torch.Generator().manual_seed(seed)) for seed in seeds]
                    )
                    control = args.probe_rz and phase == "real_slot"
                    if control:
                        batch["actions"][:, :delay, 5].clamp_(-1, 1)
                    pred = model.sample_actions(
                        "cpu",
                        obs,
                        noise=noise,
                        num_steps=10,
                        prefix_actions=batch["actions"][:, :delay, :7] if delay else None,
                        prefix_delay=delay,
                    )
                    result[group] = undo({"actions": pred[:, :, :7].float().numpy()})["actions"]
                    assert np.isfinite(result[group]).all()
                    if delay:
                        expected = np.stack([raw[int(i)]["actions"][:delay] for i in group])
                        if control:
                            stats = norm["actions"]
                            expected[:, :, 5] = np.clip(expected[:, :, 5], stats.q01[5], stats.q99[5] + 1e-6)
                        np.testing.assert_allclose(result[group, :delay], expected, atol=1e-5)
                    print(name, phase, j, round(time.monotonic() - then, 1), result[group, 29, 1].round(4))
        partial = output.with_suffix(".tmp.npz")
        buffer = io.BytesIO()
        np.savez(
            buffer,
            pred=result,
            labels=labels,
            states=[d["state"] for d in raw],
            actions=[d["actions"] for d in raw],
            checkpoint=str(path.resolve()),
        )
        partial.write_bytes(buffer.getbuffer())
        partial.replace(output)


if __name__ == "__main__":
    main()
