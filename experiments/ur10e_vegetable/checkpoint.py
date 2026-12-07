"""Persist trainable weights and optimizer state against an immutable base checkpoint."""

import json
from pathlib import Path

import numpy as np
import torch


def latest(run):
    markers = sorted((run / "checkpoints").glob("step-*.ready"))
    if not markers:
        raise FileNotFoundError(f"No completed checkpoint in {run}")
    return markers[-1].with_suffix(".pt")


def save(run, step, model, optimizer, device):
    directory = run / "checkpoints"
    directory.mkdir(exist_ok=True)
    path = directory / f"step-{step:05d}.pt"
    names = {name: p.detach() for name, p in model.named_parameters() if p.requires_grad}
    algo, keys, pos, gaussian, cached = np.random.get_state()
    state = {
        "step": step,
        "weights": names,
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": (algo, keys.tolist(), pos, gaussian, cached),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    torch.save(state, path)
    # Publish only after the payload closes. Other attempts ignore incomplete payloads.
    path.with_suffix(".ready").write_text(json.dumps({"bytes": path.stat().st_size}))
    for previous in directory.glob("step-*.ready"):
        if previous < path.with_suffix(".ready"):
            previous.unlink()
            previous.with_suffix(".pt").unlink(missing_ok=True)


def restore(run: Path, model, optimizer, device):
    path = latest(run)
    if path.stat().st_size != json.loads(path.with_suffix(".ready").read_text())["bytes"]:
        raise OSError(f"Incomplete checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if params.keys() != state["weights"].keys():
        raise ValueError("Trainable parameter names changed")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(state["weights"][name])
    optimizer.load_state_dict(state["optimizer"])
    algo, keys, pos, gaussian, cached = state["numpy_rng"]
    np.random.set_state((algo, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return state["step"]
