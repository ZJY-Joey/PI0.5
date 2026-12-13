"""Replay logged joints offline and compare calibrated FK to raw TCP feedback."""

import json
from pathlib import Path

from expert import build
from expert import pose
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

m = build()
d = mujoco.MjData(m)
errors = []
per_episode = {}


def summary(values):
    return {"samples": len(values), "p50_p95_max": np.round(np.percentile(values, [50, 95, 100], axis=0), 6).tolist()}


for source in sorted(Path.cwd().glob("*/records")):
    vals = []
    for i, line in enumerate(source.open()):
        # Calibration used 0,4,8... for the base and rotation offsets.
        if i % 4 == 0:
            continue
        t = json.loads(line)["telemetry"]
        d.qpos[:6] = t["extended_state"]["actual_q"]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        mujoco.mj_fwdPosition(m, d)
        p, A = pose(d)
        ref = np.asarray(t["actual_tcp_pose_rotvec"])
        err = Rotation.from_matrix(A).inv() * Rotation.from_rotvec(ref[3:])
        vals.append([np.linalg.norm(p - ref[:3]) * 1000, np.degrees(err.magnitude())])
    per_episode[source.parent.name] = summary(vals)
    errors.extend(vals)
out = {"columns": ["position_mm", "rotation_deg"], "overall": summary(errors), "by_episode": per_episode}
print(out["overall"])
Path("kinematics.json").write_text(json.dumps(out, indent=2, allow_nan=False))
