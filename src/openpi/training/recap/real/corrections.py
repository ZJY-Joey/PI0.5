"""Screen approved teleoperation windows without changing the timeline or Value targets."""

from pathlib import Path

import numpy as np

from openpi.training.recap import HORIZON
from openpi.training.recap import require
from openpi.training.recap import sha256


def _runs(mask):
    """Half-open ranges of consecutive true samples."""
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def _quaternion(rotvec):
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    return np.concatenate([np.cos(angle / 2), 0.5 * np.sinc(angle / (2 * np.pi)) * rotvec], axis=-1)


def _degrees(a, b):
    # Quaternion sign flips and changes of rotation-vector branch are not physical motion.
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(axis=-1)), 0, 1)))


def _smooth(x):
    return np.convolve(np.pad(x, (2, 2), mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid")


def _pause_overlap(pos, q, grip, times, starts, ends):
    """Longest overlap in seconds with a sustained hold, considering feedback AND commands."""
    dt = np.diff(times)
    speeds = np.linalg.norm(np.diff(pos, axis=0), axis=-1) / dt[:, None]
    speed = _smooth(speeds.max(axis=1))
    rotation = _smooth(_degrees(q[1:], q[:-1]).max(axis=1) / dt)
    still = (speed < 4) & (rotation < 1.5) & (np.abs(np.diff(grip, axis=0)).max(axis=1) <= 0.02)
    overlap = np.zeros(len(starts))
    for i, j in _runs(still):
        # An interval of still velocities i:j covers observations i through j inclusive.
        # Slow, continuous adjustment can look stationary near a turning point.
        # Require a sustained near-zero commanded speed as well as small pose variation.
        if times[j] - times[i] < 0.65 or np.median(speeds[i:j, 1]) >= 1.0:
            continue
        if np.linalg.norm(np.ptp(pos[i : j + 1], axis=0), axis=1).max() > 2:
            continue
        if _degrees(q[i], q[i : j + 1]).max() > 1 or np.ptp(grip[i : j + 1], axis=0).max() > 0.04:
            continue
        duration = np.minimum(times[ends], times[j]) - np.maximum(times[starts], times[i])
        overlap = np.maximum(overlap, duration)
    return overlap


def _returns_to_start(pos, q, grip, times, starts, ends):
    """Find searches that travel out and back with little net translation, depth or rotation."""
    found = np.zeros(len(starts), bool)
    xyz = pos[:, 0]
    # Average path length over three interlaced traces to suppress frame-scale sensor jitter.
    arc = np.r_[np.zeros(3), np.cumsum(np.linalg.norm(xyz[3:] - xyz[:-3], axis=1) / 3)]
    for lag in range(3, min(int(np.ceil(3.6 / np.diff(times).min())) + 1, len(times))):
        a = np.arange(len(times) - lag)
        b = a + lag
        duration = times[b] - times[a]
        delta = pos[b] - pos[a]
        net = np.linalg.norm(delta, axis=-1).max(axis=1)
        path = arc[b] - arc[a + 2]
        candidate = (
            (duration >= 0.8)
            & (duration <= 3.6)
            & (path >= 12)
            & (net <= 3.5)
            & (net <= 0.22 * path)
            & (np.abs(delta[:, :, 2]).max(axis=1) <= 1.8)
            & (_degrees(q[b], q[a]).max(axis=1) <= 1.8)
        )
        for i in a[candidate]:
            j = i + lag
            if np.ptp(grip[i : j + 1], axis=0).max() > 0.04:
                continue
            if np.linalg.norm(xyz[i : j + 1] - xyz[i], axis=1).max() < 5:
                continue
            # Ignore windows containing just a small part of the approach or recovery.
            overlap = np.minimum(times[ends], times[j]) - np.maximum(times[starts], times[i])
            found |= overlap >= np.minimum(0.85 * (times[j] - times[i]), 0.75 * (times[ends] - times[starts]))
    return found


def _screen_segment(state, actions, timestamp_ns):
    """Return rejected start offsets within one continuous human control segment."""
    if len(state) < HORIZON:
        return {}
    times = (timestamp_ns - timestamp_ns[0]).astype(np.float64) * 1e-9
    require(np.all(np.diff(times) > 0), "non-increasing teleoperation timestamps")
    poses = np.stack([state, actions], axis=1).astype(np.float64)
    require(np.isfinite(poses).all(), "non-finite teleoperation pose")
    pos = poses[:, :, :3] * 1000  # millimetres
    q = _quaternion(poses[:, :, 3:6])
    grip = poses[:, :, 6]
    starts = np.arange(len(times) - HORIZON + 1)
    ends = starts + HORIZON - 1
    pause = _pause_overlap(pos, q, grip, times, starts, ends)
    loop = _returns_to_start(pos, q, grip, times, starts, ends)

    # Retain deliberate descent or rotation despite a short wait. Long waits are screened
    # even near a release, provided another original window still covers the gripper event.
    descent = (pos[starts, :, 2] - pos[ends, :, 2]).min(axis=1)
    turning = _degrees(q[starts], q[ends]).min(axis=1)
    transitions = np.flatnonzero(np.abs(np.diff(grip, axis=0)).max(axis=1) > 0.02)
    moving_grip = np.ptp(np.lib.stride_tricks.sliding_window_view(grip, HORIZON, axis=0), axis=-1).max(axis=1) > 0.02
    progress = (descent >= 5) | (turning >= 4) | moving_grip
    reject = (pause >= 0.8) | (~progress & ((pause >= 0.45) | loop))
    # Cover both sides of each opening/closing step, preferring the least idle context.
    for event in transitions:
        options = starts[(starts <= event) & (ends > event)]
        if reject[options].all():
            reject[options[np.argmin(pause[options])]] = False
    return {int(i): "manual_pause" if pause[i] >= 0.45 else "manual_reversal" for i in starts[reject]}


def manual_exclusions(root: Path, row):
    """Per-trial rejected 50-step starts. Never score validation or unapproved human actions."""
    if row["split"] != "train" or not row["corrections_approved"] or row["review"]["protective_stop"]:
        return {}
    path = root / "cache" / (row["name"] + ".npz")
    require(sha256(path) == row["arrays_sha256"], "teleoperation recording differs from manifest")
    rejected = {}
    with np.load(path, allow_pickle=False) as z:
        human, state, actions, times = (z[k] for k in ("human", "state", "actions", "timestamp_ns"))
        require(state.shape == actions.shape == (row["length"], 7), "bad teleoperation pose shape")
        require(human.dtype == bool and human.shape == times.shape == (len(state),), "bad control source or time")
        for lo, hi in _runs(human):
            local = _screen_segment(state[lo:hi], actions[lo:hi], times[lo:hi])
            rejected.update({int(lo) + start: why for start, why in local.items()})
    return rejected
