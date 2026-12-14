"""Pose distribution for a single upright block, in metres and radians."""

from itertools import product

from geometry import BLOCK_HALF
from geometry import PITCH
from geometry import TRAY_SIZE
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

CORNERS = np.array(list(product((-1, 1), repeat=3))) * BLOCK_HALF
# Purple-box dense zone (50%) + wide visible tabletop (50%).
NEAR = np.array([[-0.875, 0.115], [-0.550, 0.310]])
WIDE = np.array([[-1.06, -0.30], [-0.39, 0.45]])
TRAY_MAX = np.array([0.070, 0.070])
PAIRED_COUNT = 400  # 200 counterfactual pairs (i = 0..399)


def rot(z):
    return Rotation.from_euler("z", z).as_matrix()


def mode_for(i):
    if i >= 1000:
        return (["direct"] * 8 + ["offset", "recover"])[i % 10]
    if i < PAIRED_COUNT:
        return "direct"
    # 600 unpaired train episodes (50 x 12) -> 450 direct + 100 offset + 50 recover
    # Total train (1,000) -> 850 direct (400 paired + 450 unpaired) + 100 offset + 50 recover
    return (["direct"] * 9 + ["offset"] * 2 + ["recover"])[(i - PAIRED_COUNT) % 12]


def pose_limits(i):
    """Half ranges in tray-local metres and degrees."""
    if i >= 1000 or i < PAIRED_COUNT:
        return TRAY_MAX, 10
    # 600 unpaired train episodes -> 200 @ 0.25x (±17.5mm), 200 @ 0.5x (±35mm), 200 @ 1.0x (±70mm)
    # Total train (1,000) -> 200 @ ±17.5mm, 200 @ ±35mm, 600 @ ±70mm (all ±10 deg)
    scale = (0.25, 0.5, 1.0)[((i - PAIRED_COUNT) // 20) % 3]
    return TRAY_MAX * scale, 10


def block_pose(rng, tray, yaw, extra_trays=()):
    bounds = NEAR if rng.random() < 0.50 else WIDE
    trays = [(tray, yaw), *extra_trays]
    for _ in range(96):
        xy = rng.uniform(*bounds)
        if np.linalg.norm(xy) > 1.05:
            continue
        ok = True
        for tpos, tyaw in trays:
            local = rot(tyaw)[:2, :2].T @ (xy - tpos[:2])
            if not np.any(np.abs(local) > TRAY_SIZE / 2 + 0.085):
                ok = False
                break
        if ok:
            return np.r_[xy, BLOCK_HALF[2] + 0.0002], rng.uniform(-np.pi / 2, np.pi / 2)
    raise ValueError("no free tabletop")


def visible_pixels(m, d, cfg):
    """Check the actual home view, including occlusion, before moving the arm."""
    camera = d.cam("field_overview")
    block = d.body("field_target_block")
    rays = block.xpos + CORNERS @ block.xmat.reshape(3, 3).T - camera.xpos
    optical = rays @ camera.xmat.reshape(3, 3) * [1, -1, -1]
    # render.py uses fovy for both axes and offsets the principal point.
    k = np.array(cfg["K0"])
    pixels = optical[:, :2] / optical[:, 2:] * k[1, 1] + k[:2, 2]
    if np.any(optical[:, 2] <= 0) or np.any(pixels < 10) or np.any(pixels > [630, 470]):
        raise ValueError("outside overview")
    hit = np.empty(1, dtype=np.int32)
    for ray in block.xpos - camera.xpos + np.array([[0, 0, z] for z in (-0.02, 0, 0.02)]):
        mujoco.mj_ray(m, d, camera.xpos, ray, None, flg_static=True, bodyexclude=-1, geomid=hit)
        if hit[0] < 0 or m.geom_bodyid[hit[0]] != block.id:
            raise ValueError("occluded")
    return np.r_[pixels.min(axis=0), pixels.max(axis=0)] * (224 / 640)


def sample_grasp(rng, pos, nominal):
    """Pivot the TCP around the pad centre so angular noise does not swing the jaws away."""
    hard = rng.random() < 0.4
    lateral = rng.uniform(-1, 1) * (0.008 if hard else 0.003)
    axial = rng.uniform(-1, 1) * (0.003 if hard else 0.001)
    depth = rng.uniform(0.251, 0.258)
    tilt = np.deg2rad(rng.uniform(0, 5 if hard else 1.5))
    axis = rot(rng.uniform(-np.pi, np.pi))[:, 0]
    orientation = Rotation.from_rotvec(tilt * axis).as_matrix() @ nominal
    tcp = pos + nominal @ [axial, lateral, 0]
    tcp[2] = depth
    tcp += (nominal[:, 2] - orientation[:, 2]) * 0.215
    return tcp, orientation, lateral, axial, tilt
