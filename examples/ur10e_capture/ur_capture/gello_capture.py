"""GELLO samples for one capture initialization, with angles in UR joint order."""

import numpy as np


def trigger_closure(ticks):
    fraction = (2305 - ticks) / (2305 - 1652)
    return 0.0 if fraction <= 0.02 else min(1.0, fraction)


class GelloMapping:
    def __init__(self, origin, signs):
        self.origin = np.asarray(origin, dtype=float)
        self.signs = np.asarray(signs)
        if self.origin.shape != (6,) or not np.isfinite(self.origin).all():
            raise ValueError("invalid UR joint feedback")
        if self.signs.shape != (6,) or not np.isin(self.signs, [-1, 1]).all():
            raise ValueError("请配置已验证的 GELLO_J1_SIGN 到 GELLO_J6_SIGN")
        self.previous = None
        self.goal = self.origin.copy()

    def update(self, ticks):
        joints = np.asarray(ticks[:6], dtype=np.int64)
        trigger = trigger_closure(ticks[6])
        if self.previous is None:
            if trigger:
                return None
        else:
            change = (joints - self.previous + 2048) % 4096 - 2048
            delta = change * (2 * np.pi / 4096)
            if np.max(np.abs(delta)) > np.deg2rad(15):
                raise ValueError("GELLO 相邻采样跳变超过 15°，请按 q 重新初始化")
            self.goal += self.signs * delta
        self.previous = joints.copy()
        return self.goal.copy(), trigger
