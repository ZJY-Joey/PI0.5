import json
from pathlib import Path

import cv2
from geometry import FLANGE_CAMERA
from geometry import TRAY_SIZE
from geometry import WRIST
import mujoco
import numpy as np
from replay_gello_workcell import workcell_spec
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

root = Path.cwd()
meta = json.loads((root / "0/metadata").read_text())


def intrinsics(cam):
    a = meta["cameras"][cam + "_cam"]["intrinsics"]
    return np.array([[a["fx"], 0, a["ppx"]], [0, a["fy"], a["ppy"]], [0, 0, 1]])


spec = workcell_spec()
m = spec.compile()
d = mujoco.MjData(m)
src = [[json.loads(left)["telemetry"] for left in f.open()] for f in sorted(root.glob("*/records"))]
rec = src[0]


def tcp(t):
    p = t["actual_tcp_pose_rotvec"]
    return np.array(p[:3]), Rotation.from_rotvec(p[3:]).as_matrix()


dp = []
dr = []
vel = []
grasp = []
hold = []
turn = []
close = []
for seq in src:
    gs = np.array([t["gripper_actual_open_positive"] for t in seq])
    c, r = np.where(np.diff((gs < 0.2).astype(int)) != 0)[0][[0, -1]]
    close.append((c - np.flatnonzero(gs[:c] < 0.95)[0]) / 30)
    grasp.append(tcp(seq[c])[0])
    hold.append(np.median(gs[c + 15 : r - 15]))
    for t in seq[::4]:
        d.qpos[:6] = t["extended_state"]["actual_q"]
        mujoco.mj_forward(m, d)
        p, orientation = tcp(t)
        b = d.site("attachment_site")
        dp.append(b.xpos - p)
        dr.append(Rotation.from_matrix(b.xmat.reshape(3, 3).T @ orientation).as_rotvec())
        vel.append(np.linalg.norm(t["extended_state"]["actual_tcp_speed"][:3]))
        turn.append(np.linalg.norm(t["extended_state"]["actual_tcp_speed"][3:]))
print(
    "tcp",
    np.mean(dp, 0),
    np.std(dp, 0),
    np.mean(dr, 0),
    "v",
    np.percentile(vel, [75, 90, 95, 99]),
    np.percentile(turn, [90, 95, 99]),
    "grasp",
    np.round(grasp, 3),
    "hold",
    np.median(hold),
    "close",
    np.median(close),
)
# Observed outer lip corners (x-,y-), (x-,y+), (x+,y-), (x+,y+) on moving camera.
marks = {
    0: [(99, 163), (341, 159), (102, 366), (345, 360)],
    60: [None, (312, 261)],
    90: [None, (352, 200), None, None],
    120: [None, (140, 208)],
    150: [None, (76, 199)],
    180: [None, (125, 191)],
    270: [None, (205, 353)],
    300: [(25, 326), (424, 315)],
    330: [(43, 421), (478, 387)],
    390: [(1, 442), (482, 404)],
    450: [(39, 249), (389, 219)],
    480: [(30, 279), (363, 237)],
}


def tray(x):
    a, b, yaw, sx, sy, z = x[:6]
    return (
        np.array([a, b, z])
        + np.array([[-sx, -sy, 0], [-sx, sy, 0], [sx, -sy, 0], [sx, sy, 0]])
        @ Rotation.from_euler("z", yaw).as_matrix().T
        / 2
    )


def proj(pts, p, orientation, key):
    uv = (pts - p) @ orientation @ intrinsics(key).T
    return uv[:, :2] / uv[:, 2:]


def wrist(x, i):
    p, orientation = tcp(rec[i])
    return p + orientation @ x[6:9], orientation @ Rotation.from_rotvec(x[9:12]).as_matrix()


def residual(x):
    out = []
    for i, coords in marks.items():
        uv = proj(tray(x), *wrist(x, i), "wrist")
        for q, k in zip(uv, coords, strict=False):
            if k:
                out.extend(q - k)
    for i, pt in [
        (0, [488, 224]),
        (60, [500, 356]),
        (90, [577, 388]),
        (120, [333, 393]),
        (150, [295, 410]),
        (180, [400, 390]),
    ]:
        out.extend((proj(np.array([[x[12], x[13], 0.064]]), *wrist(x, i), "wrist")[0] - pt) * 0.55)
    # The opening, wall thickness and wrist transform are fixed by the rig.
    # The block centre is constrained by the measured grasp location.
    return np.r_[
        out,
        (x[[0, 1, 2, 5, 12, 13]] - [-0.721, -0.05, -0.04, 0.042, -0.728, 0.152])
        / [0.012, 0.012, 0.05, 0.003, 0.005, 0.005],
    ]


def expand(v):
    return np.r_[v[:3], TRAY_SIZE, v[3], WRIST, v[4:]]


x = expand(
    least_squares(lambda v: residual(expand(v)), [-0.70, -0.05, 0, 0.055, -0.728, 0.152], loss="soft_l1", f_scale=3).x
)
print("fit", x, "res", residual(x).round(1))
for i in marks:
    print(i, proj(tray(x), *wrist(x, i), "wrist").round(1).tolist())
obj = np.vstack([tray(x), [x[12], x[13], 0.064], [0, 0, 0.0]])
img = np.array([[459, 300], [311, 306], [432, 220], [305, 225], [221, 280], [297, 76]], float)
ok, rot, t = cv2.solvePnP(obj, img, intrinsics("opst"), None)


def fixed(x):
    orientation = Rotation.from_rotvec(x[:3]).as_matrix().T
    return -orientation @ x[3:], orientation


def cost(a):
    p, orientation = fixed(a)
    return ((proj(obj, p, orientation, "opst") - img) * np.array([1, 1, 1, 1, 0.9, 0.3])[:, None]).flatten()


a = least_squares(cost, np.r_[rot.ravel(), t.ravel()]).x
print("fixed", fixed(a), cost(a))
cfg = {
    "flange_camera": FLANGE_CAMERA,
    "tray": x[:6],
    "wrist": x[6:12],
    "fixed": fixed(a)[0],
    "axes": fixed(a)[1],
    "K0": intrinsics("opst"),
    "K1": intrinsics("wrist"),
    "home": rec[0]["extended_state"]["actual_q"],
    "dp": np.mean(dp, 0),
    "dr": np.mean(dr, 0),
    "hold": np.median(hold),
    "v95": np.percentile(vel, 95),
    "omega95": np.percentile(turn, 95),
    "wrist_fit_residual": residual(x)[:40],
    "fixed_fit_residual": cost(a),
}
Path("cal.json").write_text(json.dumps(cfg, default=lambda o: o.tolist(), indent=2) + "\n")
