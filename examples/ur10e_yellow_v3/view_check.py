"""Check top-face correspondence between two real views without using held-out episodes."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

cfg = json.loads(Path("cal.json").read_text())


def yellow(p, threshold):
    im = cv2.imread(str(p)).astype(float)
    b, g, r = im.transpose(2, 0, 1)
    mask = ((r > threshold) & (g > 130) & (b < 115) & (r > g + 20)).astype(np.uint8)
    _n, _l, stats, ct = cv2.connectedComponentsWithStats(mask)
    i = 1 + np.argmax(stats[1:, -1])
    x, y, w, h, a = stats[i]
    # Skip clipped regions.
    if x < 2 or x + w >= 638 or y < 2 or y + h >= 478 or a < 50:
        return None
    return ct[i]


res = []
for folder in sorted(Path.cwd().glob("[0-9]*")):
    if not folder.is_dir() or folder.name == "0":
        continue
    wrist = yellow(folder / "wrist0.png", 231)
    external = yellow(folder / "opst0.png", 228)
    if wrist is None or external is None:
        continue
    with open(folder / "records") as f:
        pose = json.loads(next(f))["telemetry"]["actual_tcp_pose_rotvec"]
    A = Rotation.from_rotvec(pose[3:]).as_matrix()
    p = pose[:3] + A @ cfg["wrist"][:3]
    ray = A @ Rotation.from_rotvec(cfg["wrist"][3:]).as_matrix() @ np.linalg.inv(cfg["K1"]) @ np.r_[wrist, 1.0]
    target = p + ray * (0.064 - p[2]) / ray[2]
    proj = cfg["K0"] @ np.array(cfg["axes"]).T @ (target - cfg["fixed"])
    uv = proj[:2] / proj[2]
    res.append(
        {
            "episode": int(folder.name),
            "fixed": external.tolist(),
            "wrist": wrist.tolist(),
            "project": uv.tolist(),
            "error": float(np.linalg.norm(uv - external)),
        }
    )
print(res)
print("median", np.median([r["error"] for r in res]))
Path("cross_view.json").write_text(json.dumps(res, indent=2))
