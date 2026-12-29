"""Physical pose checks including the measured pose to first waypoint."""

import numpy as np

from openpi.rlt.stage2.config import SafetyConfig

DEFAULT = SafetyConfig()


class SafetyAbortError(ValueError):
    pass


def quaternion(rotvec):
    angle = np.linalg.norm(rotvec, axis=1, keepdims=True)
    return np.hstack((rotvec * 0.5 * np.sinc(angle / (2 * np.pi)), np.cos(angle / 2)))


def bound_gripper(actions):
    """Match the backend's clip((1 - grip) / 2, 0, 1) after validating the raw proposal."""
    bounded = actions.copy()
    bounded[:, 6] = np.clip(actions[:, 6], -1, 1)
    return bounded


class UR10eSafetyGuard:
    def __init__(self, c=DEFAULT):
        self.c = c
        if c.violation not in ("fallback_to_vla", "abort") or not (
            0 < c.max_step_m <= DEFAULT.max_step_m
            and 0 < c.max_step_rad <= DEFAULT.max_step_rad
            and 0 < c.deviation_abort_threshold <= DEFAULT.deviation_abort_threshold
        ):
            raise ValueError("invalid UR10e limits")
        if c.workspace is not None:
            w = np.asarray(c.workspace)
            if w.shape != (3, 2) or not np.isfinite(w).all() or (w[:, 0] >= w[:, 1]).any():
                raise ValueError("invalid workspace")

    def reason(self, actions, state, ref, *, residual=None, limit=0.05):
        if (
            actions.ndim != 2
            or actions.shape[1] != 7
            or not len(actions)
            or actions.shape != ref.shape
            or np.shape(state) != (7,)
        ):
            return "shape"
        if not all(np.isfinite(x).all() for x in (actions, state, ref)):
            return "nonfinite"
        if abs(actions - ref).max() > self.c.deviation_abort_threshold:
            return "deviation"
        if residual is not None and (not np.isfinite(residual).all() or abs(residual).max() > limit + 1e-6):
            return "residual"
        poses = np.vstack((state, actions)).astype(np.float64)
        xyz = poses[:, :3]
        if self.c.workspace is not None:
            w = np.asarray(self.c.workspace)
            if (xyz < w[:, 0]).any() or (xyz > w[:, 1]).any():
                return "workspace"
        if np.any(np.linalg.norm(np.diff(xyz, axis=0), axis=1) > self.c.max_step_m):
            return "translation"
        q = quaternion(poses[:, 3:6])
        dot = np.abs((q[1:] * q[:-1]).sum(axis=1))
        if not np.isfinite(dot).all() or (dot < np.cos(self.c.max_step_rad / 2)).any():
            return "rotation"
        return None

    def enforce(self, actions, state, ref, **kwargs):
        reason = self.reason(actions, state, ref, **kwargs)
        if reason is None:
            return actions, None
        if self.c.violation == "fallback_to_vla" and self.reason(ref, state, ref) is None:
            return ref, reason
        raise SafetyAbortError(reason)
