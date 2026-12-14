"""Geometry in metres. URDF flange axes differ from the RTDE tool0 axes."""

import numpy as np
from scipy.spatial.transform import Rotation

BLOCK_HALF = np.array([0.01485, 0.01215, 0.032])
OPENING = np.array([0.032, 0.0395])
WALL = 0.0036
PITCH = OPENING + WALL
TRAY_SIZE = 4 * PITCH + WALL
GOAL = np.array([-1.5, 1.5]) * PITCH
FLANGE_CAMERA = np.array(
    [
        [0.007377, 0.021919, 0.999733, 0.026036],
        [0.999823, -0.017450, -0.006995, -0.032299],
        [0.017292, 0.999607, -0.022044, -0.062982],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
TOOL_FLANGE = np.eye(4)[[1, 2, 0, 3]]
TOOL_CAMERA = TOOL_FLANGE @ FLANGE_CAMERA
WRIST = np.r_[TOOL_CAMERA[:3, 3], Rotation.from_matrix(TOOL_CAMERA[:3, :3]).as_rotvec()]
