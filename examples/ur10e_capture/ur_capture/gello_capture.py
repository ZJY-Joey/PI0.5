"""Convert successive GELLO encoder positions into independent joint increments."""

import numpy as np

GELLO_DELTA_TOPIC = "Gello_Joint_Delta"
GELLO_QUEUE_DEPTH = 32
RADIANS_PER_TICK = 2 * np.pi / 4096
MAX_DELTA_TICKS = 170  # Largest whole-number step below 15 degrees.
TRIGGER_RELEASED_TICKS = 2305
TRIGGER_PRESSED_TICKS = 1652
TRIGGER_CLOSE_THRESHOLD = 0.10


def trigger_fraction(
    ticks: int, released_ticks: int = TRIGGER_RELEASED_TICKS, pressed_ticks: int = TRIGGER_PRESSED_TICKS
) -> float:
    """Measure trigger travel before applying the binary gripper threshold."""
    fraction = (ticks - released_ticks) / (pressed_ticks - released_ticks)
    return 0.0 if fraction <= 0.02 else min(1.0, fraction)


def is_gripper_closed(fraction: float) -> bool:
    """Use the same open/closed boundary for the gripper command and GELLO."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("invalid gripper closure")
    return fraction >= TRIGGER_CLOSE_THRESHOLD


def trigger_closure(
    ticks: int, released_ticks: int = TRIGGER_RELEASED_TICKS, pressed_ticks: int = TRIGGER_PRESSED_TICKS
) -> float:
    """Use only fully open or fully closed commands for GELLO."""
    fraction = trigger_fraction(ticks, released_ticks, pressed_ticks)
    return float(is_gripper_closed(fraction))


class GelloDeltas:
    def __init__(self):
        self.previous = None
        self.reference = None

    def update(self, ticks):
        joints = np.asarray(ticks, dtype=np.int64)
        if self.previous is None:
            self.previous = self.reference = joints
            return np.zeros(6, dtype=np.int64)

        raw_step = (joints - self.previous + 2048) % 4096 - 2048
        if np.any(np.abs(raw_step) > MAX_DELTA_TICKS):
            raise ValueError("GELLO 相邻采样跳变超过 15°，请重新初始化")
        self.previous = joints

        # Keep one count of hysteresis per joint. Slow motion still emits its
        # full increment once it exceeds this band; idle encoder jitter doesn't.
        step = (joints - self.reference + 2048) % 4096 - 2048
        moving = np.abs(step) > 1
        self.reference = np.where(moving, joints, self.reference)
        step = np.where(moving, step, 0)
        if np.any(np.abs(step) > MAX_DELTA_TICKS):
            raise ValueError("GELLO 单次增量超过 15°，请重新初始化")
        return step
