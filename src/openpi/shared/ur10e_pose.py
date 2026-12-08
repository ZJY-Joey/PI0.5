"""UR10e TCP rotation-vector representation used in the vegetable demonstrations."""

import numpy as np

_ROTATION_REFERENCE = np.array([np.pi / np.sqrt(2), np.pi / np.sqrt(2), 0.0])


def pose_on_home_branch(values) -> np.ndarray:
    """Choose the equivalent rotation vector closest to the home reference."""
    pose = np.array(values, dtype=np.float64, copy=True)
    rotation = pose[..., 3:6]
    angle = np.linalg.norm(rotation, axis=-1, keepdims=True)
    axis = rotation / np.maximum(angle, 1e-12)
    turns = np.rint(((axis @ _ROTATION_REFERENCE)[..., None] - angle) / (2 * np.pi))
    pose[..., 3:6] = rotation + 2 * np.pi * turns * axis
    return pose.astype(np.float32)
