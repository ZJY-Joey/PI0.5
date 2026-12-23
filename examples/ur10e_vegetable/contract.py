"""Vegetable task: shared observation, rotation and sample contracts for training and deployment."""

import json
from pathlib import Path

import numpy as np

from openpi.shared.ur10e_cameras import CAMERAS
from openpi.shared.ur10e_cameras import FPS
from openpi.shared.ur10e_cameras import rgb224
from openpi.shared.ur10e_pose import pose_on_home_branch

HORIZON = 10
TASK = "Place the vegetable in the basket."

# Existing export and replay scripts import the camera contract from here.
__all__ = [
    "CAMERAS",
    "FPS",
    "HORIZON",
    "TASK",
    "deployment_actions",
    "deployment_inputs",
    "normalize",
    "pose_on_home_branch",
    "rgb224",
    "weak_pair",
]


def weak_pair(images, brightness, contrast):
    # Same change for both views. Preserve the zero-valued letterbox of the 640x480 cameras.
    if not (0.95 <= brightness <= 1.05 and 0.95 <= contrast <= 1.05):
        raise ValueError("Photometric gain outside configured range")
    result = []
    for image in images:
        assert image.shape == (224, 224, 3)
        out = image.copy()
        roi = image[28:196].astype(np.float32)
        center = roi.mean(axis=(0, 1), keepdims=True)
        out[28:196] = np.clip(np.rint((center + (roi - center) * contrast) * brightness), 0, 255).astype(np.uint8)
        result.append(out)
    return result


def normalize(x, stats):
    x = np.asarray(x, dtype=np.float32)
    lo, hi = (np.asarray(stats[k], np.float32) for k in ("q01", "q99"))
    return ((x - lo) / (hi - lo + 1e-6) * 2 - 1).astype(np.float32)


def deployment_inputs(root, raw_state, external, wrist):
    stats = json.loads((Path(root) / "norm_stats.json").read_text())["norm_stats"]
    return {
        "state": normalize(pose_on_home_branch(raw_state), stats["state"]),
        "image": rgb224(external),
        "wrist_image": rgb224(wrist),
        "prompt": TASK,
    }


def deployment_actions(root, predicted):
    stats = json.loads((Path(root) / "norm_stats.json").read_text())["norm_stats"]["actions"]
    lo, hi = (np.asarray(stats[k], np.float32) for k in ("q01", "q99"))
    return (np.asarray(predicted, np.float32)[..., :7] + 1) / 2 * (hi - lo + 1e-6) + lo
