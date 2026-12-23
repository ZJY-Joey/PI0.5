"""Build the basket and produce around the shared UR10e arm."""

from itertools import combinations
from itertools import pairwise
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
START_Q = np.array([3.320013285, -1.489132912, -1.909712076, -1.324488283, 1.578111172, 0.19658865])
TABLE_Z = 0.014
# Approximate UR RTDE tool transform from recorded measured joints and TCP.
TCP_OFFSET = [-0.0015, 0.0002, 0.0172]
BASKET_INNER = np.array([0.096, 0.067])
TARGET_GEOMS = ("stem_collision", "leaf_collision")
PAD_GEOMS = ("left_tip_grip", "right_tip_grip")
LAYOUTS = ("training", "apple", "photo")
TWIN_LAYOUTS = ("none", *LAYOUTS)


def add_gripper(spec):
    spec.delete(spec.body("tool"))
    flange = spec.site("attachment_site")
    adapter = spec.body("wrist_3_link").add_body(name="tool_mount", pos=flange.pos, quat=flange.quat, gravcomp=1)
    adapter.add_site(name="tcp", pos=TCP_OFFSET, size=[0.001, 0, 0], rgba=[0, 0, 0, 0])
    adapter.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.025, -0.045, 0.024],
        size=[0.045, 0.013, 0.012],
        rgba=[0.52, 0.55, 0.56, 1],
        contype=0,
        conaffinity=0,
        mass=0,
    )
    tilt = np.deg2rad(3.0)
    adapter.add_camera(
        name="wrist_cam",
        pos=[-0.044, -0.063, 0.018],
        xyaxes=[1, 0, 0, 0, -np.cos(tilt), -np.sin(tilt)],
        resolution=[640, 480],
        sensor_size=[6.4, 4.8],
        focal_pixel=[608.43, 608.01],
        principal_pixel=[1.69, 1.05],
    )
    # Same 2F-85 and printed tip models as the recorded GELLO workcell.
    mount = adapter.add_site(name="robotiq_mount", pos=[0, 0, 0.041], size=[0.001, 0, 0], rgba=[0, 0, 0, 0])
    gripper = mujoco.MjSpec.from_file(str(HERE / "robotiq_2f85" / "2f85.xml"))
    spec.attach(gripper, prefix="rf85_", site=mount)
    spec.actuator("rf85_fingers_actuator").forcerange = [-12, 12]
    spec.option.cone = gripper.option.cone
    spec.option.impratio = gripper.option.impratio
    spec.add_mesh(name="tip_shell", file=str(HERE / "gripper_tips" / "adaptor-7.15.stl"), scale=[0.001] * 3)
    spec.add_mesh(
        name="tip_insert", file=str(HERE / "gripper_tips" / "adaptor-7.15-lower-insert-flush-M2.stl"), scale=[0.001] * 3
    )
    half = np.sqrt(0.5)
    for side in ("left", "right"):
        pad = spec.body(f"rf85_{side}_pad")
        spec.delete(spec.geom(f"rf85_{side}_pad1"))
        spec.delete(spec.geom(f"rf85_{side}_pad2"))
        tip = pad.add_body(name=f"{side}_tip", pos=[0.04924, 0.0155, 0.178375], quat=[0, half, -half, 0])
        tip.add_geom(
            name=f"{side}_tip_shell",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="tip_shell",
            mass=0.014,
            rgba=[0.16, 0.18, 0.20, 1],
        )
        insert = tip.add_body(pos=[0, 0.002, 0.0354692], quat=[half, -half, 0, 0])
        insert.add_geom(
            name=f"{side}_tip_grip",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="tip_insert",
            mass=0.021,
            priority=1,
            condim=4,
            friction=[1.6, 0.02, 0.001],
            rgba=[0.32, 0.33, 0.34, 1],
        )


def add_basket(spec):
    basket = spec.body("basket")
    white = spec.find_default("basket")
    # Approximate rounded corners with short segments and leave slots for both handles.
    x, y, radius = 0.111, 0.081, 0.015
    outline = []
    for angle, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        angles = (angle + np.linspace(0, 1, 5)) * (np.pi / 2)
        arc = radius * np.column_stack([np.cos(angles), np.sin(angles)])
        center = np.array([sx * (x - radius), sy * (y - radius)])
        outline.extend(arc + center)
    for a, b in pairwise([*outline, outline[0]]):
        end = np.isclose(a[0], b[0]) and abs(a[1] - b[1]) > 0.05
        sections = (
            [(0, 1, 0.004, 0.050), (0, 1, 0.066, 0.074), (0, 0.31, 0.050, 0.066), (0.69, 1, 0.050, 0.066)]
            if end
            else [(0, 1, 0.004, 0.074)]
        )
        for left, right, zmin, zmax in sections:
            lo, hi = a + (b - a) * left, a + (b - a) * right
            middle = (lo + hi) / 2
            yaw = np.arctan2(*(hi - lo)[::-1])
            basket.add_geom(
                white,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[*middle, (zmax + zmin) / 2],
                size=[np.linalg.norm(hi - lo) / 2 + 0.001, 0.0027, (zmax - zmin) / 2],
                euler=[0, 0, yaw],
            )
        basket.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[*a, 0.073, *b, 0.073],
            size=[0.003, 0, 0],
            rgba=[0.96, 0.95, 0.90, 1],
            contype=0,
            conaffinity=0,
        )


def add_leaf(spec, body, i, start, tip, width, crown, color):
    # A cambered surface with a tapered blade and a main vein.
    start, tip = np.asarray(start), np.asarray(tip)
    direction = tip - start
    cross = np.array([-direction[1], direction[0], 0])
    cross /= np.linalg.norm(cross)
    n, m = 13, 9
    vertices, uv = [], []
    for j, s in enumerate(np.linspace(0, 1, n)):
        half_width = width * (0.045 + 0.955 * np.sin(np.pi * s) ** 0.86) * (0.64 + 0.48 * s)
        for t in np.linspace(-1, 1, m):
            xyz = start + s * direction + cross * half_width * t
            xyz[2] += crown * np.sin(np.pi * s) * (1 - 0.75 * t**2) + 0.0017 * np.sin(j * 1.3) * t**4
            vertices.append(xyz)
            uv.append([(t + 1) / 2, s])
    faces = []
    for j in range(n - 1):
        for k in range(m - 1):
            a = j * m + k
            faces.extend([(a, a + m, a + 1), (a + 1, a + m, a + m + 1)])
    v, u = np.mgrid[0:64, 0:64] / 63
    base_weight = np.exp(-6 * (1 - v)) * 0.78
    vein = 0.16 * np.exp(-abs(u - 0.5) * 31)
    edge = 0.88 + 0.12 * np.cos((u - 0.5) * np.pi)
    base = np.array([156, 177, 88])
    skin = (1 - base_weight[..., None]) * (np.asarray(color) * 255) + base_weight[..., None] * base
    skin = skin * edge[..., None] + vein[..., None] * base
    texture = spec.add_texture(
        name=f"leaf_tex_{i}",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=64,
        height=64,
        nchannel=3,
        data=skin.astype(np.uint8).ravel(),
    )
    material = spec.add_material(name=f"leaf_material_{i}", specular=0.12, shininess=0.30)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
    mesh = spec.add_mesh(
        name=f"leaf_{i}",
        uservert=np.ravel(vertices),
        userface=np.ravel(faces),
        usertexcoord=np.ravel(uv),
        userfacetexcoord=np.ravel(faces),
    )
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, material=material.name, contype=0, conaffinity=0, mass=0
    )
    centerline = np.array(vertices)[m // 2 :: m]
    for a, b in pairwise(centerline[1:8]):
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[*a, *b],
            size=[0.0011, 0, 0],
            rgba=[0.32, 0.47, 0.18, 1],
            contype=0,
            conaffinity=0,
            mass=0,
        )


def add_produce(spec):
    vegetable = spec.body("bok_choy")
    for i, y in enumerate([-0.015, -0.007, 0.005, 0.015]):
        vegetable.add_geom(
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[-0.012 + 0.003 * i, y, -0.003 + 0.002 * (i % 2)],
            size=[0.032, 0.012, 0.018],
            euler=[0, -0.08, y * 8],
            rgba=[0.86 - 0.035 * i, 0.87 - 0.024 * i, 0.67 - 0.035 * i, 1],
            contype=0,
            conaffinity=0,
            mass=0,
        )
    vegetable.add_geom(
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0.016, 0, -0.004],
        size=[0.027, 0.027, 0.019],
        rgba=[0.55, 0.72, 0.33, 1],
        contype=0,
        conaffinity=0,
        mass=0,
    )
    leaves = [
        ((0.002, 0, 0.005), (0.072, -0.047, -0.012), 0.027, 0.013, (0.071, 0.32, 0.073)),
        ((0.002, 0.006, 0.009), (0.083, 0.047, -0.010), 0.031, 0.013, (0.083, 0.37, 0.071)),
        ((0.010, -0.005, 0.010), (0.111, -0.024, -0.005), 0.032, 0.017, (0.086, 0.43, 0.088)),
        ((0.008, 0.003, 0.015), (0.102, 0.021, 0.000), 0.035, 0.020, (0.105, 0.48, 0.10)),
        ((0.003, -0.003, 0.017), (0.093, -0.005, 0.011), 0.024, 0.022, (0.16, 0.52, 0.10)),
    ]
    for i, leaf in enumerate(leaves):
        add_leaf(spec, vegetable, i, *leaf)

    # Apple skin wraps a shallow five-lobed shape, with red and yellow streaking.
    apple = spec.body("apple")
    n = 64
    vertices, uv, faces = [], [], []
    for j, theta in enumerate(np.linspace(0.005, np.pi - 0.005, 33)):
        for i, phi in enumerate(np.linspace(0, 2 * np.pi, n + 1)):
            r = 0.035 * np.sin(theta) * (1 + 0.035 * np.cos(5 * phi) + 0.07 * np.cos(theta))
            vertices.append([r * np.cos(phi), r * np.sin(phi), 0.038 * np.cos(theta) - 0.008 * np.cos(theta) ** 11])
            uv.append([i / n, 1 - j / 32])
            if i < n and j < 32:
                a = j * (n + 1) + i
                faces.extend([(a, a + 1, a + n + 1), (a + 1, a + n + 2, a + n + 1)])
    rng = np.random.default_rng(1)
    v, u = np.mgrid[0:96, 0:192] / np.array([96, 192])[:, None, None]
    yellow = np.clip(
        0.16
        + 0.45 * (v - 0.50) ** 2 * 4
        + 0.18 * np.sin(2 * np.pi * u)
        + 0.085 * np.sin(2 * np.pi * (23 * u + 0.7 * v))
        + rng.normal(0, 0.026, u.shape),
        0,
        1,
    )
    colors = (1 - yellow[..., None]) * [166, 45, 29] + yellow[..., None] * [230, 157, 63]
    spec.add_texture(
        name="apple_skin",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=192,
        height=96,
        nchannel=3,
        data=colors.astype(np.uint8).ravel(),
    )
    material = spec.add_material(name="apple_material", specular=0.38)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "apple_skin"
    mesh = spec.add_mesh(
        name="apple_skin_mesh",
        uservert=np.ravel(vertices),
        userface=np.ravel(faces),
        usertexcoord=np.ravel(uv),
        userfacetexcoord=np.ravel(faces),
    )
    apple.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, material=material.name, contype=0, conaffinity=0, mass=0
    )


def randomize_placement(spec, stage, seed):
    rng = np.random.default_rng(seed)
    vegetable = spec.body("bok_choy")
    if stage == 1:
        yaw = rng.uniform(-np.deg2rad(15), np.deg2rad(15))
        vegetable.quat = Rotation.from_euler("z", yaw).as_quat(scalar_first=True)
        return

    basket = spec.body("basket")
    # Bound the complete props inside the fixed camera's tabletop view, with
    # clearance between their conservative rotated footprints.
    bounds_low, bounds_high = np.array([-0.92, -0.235]), np.array([-0.47, 0.345])
    footprints = {
        "basket": (0.0, 0.114, 0.085),
        "bok_choy": (0.032, 0.082, 0.061),
        "apple": (0.0, 0.041, 0.041),
    }
    for _ in range(1000):
        poses = {
            "basket": (*basket.pos[:2], 0.0),
            "bok_choy": (
                *rng.uniform([-0.86, 0.055 if stage == 2 else -0.16], [-0.57, 0.29]),
                rng.uniform(-np.pi, np.pi),
            ),
        }
        if stage == 3:
            poses["basket"] = (*rng.uniform([-0.80, -0.115], [-0.57, 0.225]), rng.uniform(-np.pi, np.pi))
            poses["apple"] = (*rng.uniform([-0.87, -0.18], [-0.53, 0.285]), rng.uniform(-np.pi, np.pi))

        boxes = []
        for name, (x, y, yaw) in poses.items():
            offset, half_x, half_y = footprints[name]
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, -s], [s, c]])
            center = np.array([x, y]) + offset * rotation[:, 0]
            half = np.abs(rotation) @ [half_x, half_y]
            boxes.append((center - half, center + half))
        if any(np.any(lo < bounds_low) or np.any(hi > bounds_high) for lo, hi in boxes):
            continue
        if any(
            not np.any((hi_a + 0.012 <= lo_b) | (hi_b + 0.012 <= lo_a))
            for (lo_a, hi_a), (lo_b, hi_b) in combinations(boxes, 2)
        ):
            continue
        for name, (x, y, yaw) in poses.items():
            body = spec.body(name)
            body.pos = [x, y, body.pos[2]]
            body.quat = Rotation.from_euler("z", yaw).as_quat(scalar_first=True)
        return
    raise RuntimeError(f"Could not sample a clear placement for stage {stage} and scene seed {seed}")


def make_model(layout, *, stage=None, scene_seed=None):
    if not hasattr(mujoco, "MjSpec"):
        raise RuntimeError("Use the MuJoCo 3.5.0 interpreter from examples/ur10e_slot/.venv.")
    spec = mujoco.MjSpec.from_file(str(HERE / "scene.xml"))
    for mesh in spec.meshes:
        source = Path(mesh.file)
        mesh.file = str(source.parent / "assets" / source.name)
    spec.body("base").pos = [0, 0, 0]
    add_gripper(spec)
    add_basket(spec)
    add_produce(spec)
    if layout == "training":
        spec.delete(spec.body("apple"))
    if layout == "photo":
        spec.body("bok_choy").pos = [-0.709, 0.194, 0.038]
        spec.body("bok_choy").quat = Rotation.from_euler("z", 1.97).as_quat(scalar_first=True)
        spec.body("basket").pos = [-0.688, -0.078, TABLE_Z]
        spec.body("basket").quat = Rotation.from_euler("z", 0.31).as_quat(scalar_first=True)
    if stage is not None:
        randomize_placement(spec, stage, scene_seed)
    return spec.compile()


def _load_scene_spec():
    if not hasattr(mujoco, "MjSpec"):
        raise RuntimeError("Use the MuJoCo 3.5.0 interpreter from examples/ur10e_slot/.venv.")
    spec = mujoco.MjSpec.from_file(str(HERE / "scene.xml"))
    for mesh in spec.meshes:
        source = Path(mesh.file)
        mesh.file = str(source.parent / "assets" / source.name)
    spec.body("base").pos = [0, 0, 0]
    add_gripper(spec)
    return spec


def make_twin_model(layout="none", *, ghost_alpha=0.38):
    """Build the UR10e workcell with a live solid arm and a semi-transparent ghost arm."""
    if layout not in TWIN_LAYOUTS:
        raise ValueError(f"Unsupported twin layout: {layout!r}")
    spec = _load_scene_spec()
    if layout == "none":
        for name in ("basket", "bok_choy", "apple"):
            spec.delete(spec.body(name))
    else:
        add_basket(spec)
        add_produce(spec)
        if layout == "training":
            spec.delete(spec.body("apple"))
        elif layout == "photo":
            spec.body("bok_choy").pos = [-0.709, 0.194, 0.038]
            spec.body("bok_choy").quat = Rotation.from_euler("z", 1.97).as_quat(scalar_first=True)
            spec.body("basket").pos = [-0.688, -0.078, TABLE_Z]
            spec.body("basket").quat = Rotation.from_euler("z", 0.31).as_quat(scalar_first=True)
        for name in ("bok_choy", "apple"):
            body = spec.body(name)
            if body is None:
                continue
            for joint in list(body.joints):
                spec.delete(joint)

    ghost = _load_scene_spec()
    for child in list(ghost.worldbody.bodies):
        if child.name != "base":
            ghost.delete(child)
    for geom in list(ghost.worldbody.geoms):
        ghost.delete(geom)
    for geom in list(ghost.body("base").geoms):
        ghost.delete(geom)
    for light in list(ghost.worldbody.lights):
        ghost.delete(light)
    for camera in list(ghost.cameras):
        ghost.delete(camera)
    for equality in list(ghost.equalities):
        ghost.delete(equality)
    for actuator in list(ghost.actuators):
        ghost.delete(actuator)
    for tendon in list(ghost.tendons):
        ghost.delete(tendon)

    tip_alpha = float(np.clip(ghost_alpha + 0.16, 0.0, 0.9))
    arm_mat = ghost.add_material(
        name="arm_mat", rgba=[0.10, 0.85, 0.98, float(ghost_alpha)], specular=0.25, shininess=0.4
    )
    tip_mat = ghost.add_material(name="tip_mat", rgba=[0.12, 1.00, 0.55, tip_alpha], specular=0.35, shininess=0.5)
    for geom in list(ghost.geoms):
        if geom.group == 3:
            ghost.delete(geom)
            continue
        geom.contype = 0
        geom.conaffinity = 0
        geom.group = 2
        geom.rgba = [0.5, 0.5, 0.5, 1.0]
        geom.material = tip_mat.name if "tip" in (geom.name or "") else arm_mat.name

    origin = spec.worldbody.add_site(name="ghost_origin", pos=[0, 0, 0], size=[0.001, 0, 0], rgba=[0, 0, 0, 0])
    spec.attach(ghost, prefix="ghost_", site=origin)
    return spec.compile()
