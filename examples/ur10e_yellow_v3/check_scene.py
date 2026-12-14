"""Check the exact runtime scene and replay one demonstration of each behaviour."""

from expert import build
from expert import sample
from geometry import BLOCK_HALF
from geometry import GOAL
from geometry import OPENING
from geometry import WRIST
import mujoco
import numpy as np
from replay_gello_workcell import ContactChecks
from sampling import pose_limits


def test_scene():
    m = build()
    d = mujoco.MjData(m)
    checks = ContactChecks(m, d, half_size=BLOCK_HALF)
    np.testing.assert_allclose(checks.cell_high - checks.cell_low, OPENING, atol=1e-8)
    np.testing.assert_allclose((checks.cell_high + checks.cell_low) / 2, GOAL, atol=1e-8)
    np.testing.assert_allclose(m.cam("field_detail").pos, WRIST[:3])
    assert m.cam("field_detail").bodyid == m.body("field_robotiq_adapter").id
    assert m.cam("field_overview").bodyid == 0
    for i in (0, 17, 19, 59, 1000, 1059):
        with np.load(f"sim/{i:04d}.npz") as v:
            t, y = pose_limits(i)
            new = sample(m, int(v["seed"]), str(v["mode"]), translation=t, yaw_deg=y)
            for key in ("actions", "state", "q"):
                np.testing.assert_allclose(new[key], v[key], atol=1e-6)
            print("Verified", i)


if __name__ == "__main__":
    test_scene()
