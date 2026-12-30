"""RECAP-6A: only suppress gradients for human-reviewed hard-press windows."""

import json

import numpy as np
from press_mask import CLEAN_PLAN
from press_mask import HORIZON
from press_mask import digest
from press_mask import require
import torch


def micro_order(world):
    """Global microbatch IDs. Preserve Clean's four CUDA RNG streams."""
    require(world == 4, "Clean uses four ranks")
    return tuple((2 * i, 2 * i + 1) for i in range(world))


def attach_review(root, clean):
    meta = json.loads((root / "summary.json").read_text())
    require(meta["clean_plan_sha256"] == CLEAN_PLAN and meta["window"] == HORIZON, "wrong base experiment")
    require(digest((root / "抓黄块_硬摁区间复核.csv").read_bytes()) == meta["annotation_sha256"], "changed review")
    path = root / "plan.npz"
    require(digest(path.read_bytes()) == meta["plan_sha256"], "changed plan")
    with np.load(path, allow_pickle=False) as frozen:
        require(set(frozen.files) == {*clean, "loss_keep"}, "unexpected training fields")
        for name, original in clean.items():
            require(np.array_equal(frozen[name], original), f"changed Clean schedule: {name}")
        keep = frozen["loss_keep"]
    require(keep.shape == clean["indices"].shape and keep.dtype == np.bool_, "invalid mask")
    require(digest(keep.tobytes()) == meta["loss_keep_sha256"], "wrong mask")
    require(keep.any(1).all() and not (clean["positive"] & ~keep).any(), "invalid sample selection")
    with np.load(root / "frame_masks.npz", allow_pickle=False) as frames:
        reviewed = np.lib.stride_tricks.sliding_window_view(frames["press"], HORIZON)
        require(np.array_equal(keep, ~(reviewed[clean["indices"]] == 1).any(-1)), "frame mismatch")
    return {**clean, "loss_keep": keep}


def masked_objective(per, keep, active, world):
    """DDP averages rank gradients. Use one denominator for the whole step, including accumulated micros."""
    if active < 1 or world < 1 or per.ndim != 1 or per.shape != keep.shape or keep.dtype != torch.bool:
        raise ValueError("invalid loss mask or global count")
    selected = per.masked_fill(~keep, 0.0)
    return selected, selected.sum() / (active / world)
