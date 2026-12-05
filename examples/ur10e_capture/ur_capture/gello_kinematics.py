"""UR calibrated DH parameters and active TCP from the read-only primary interface."""

import socket
import struct
import time
from dataclasses import dataclass

import numpy as np
from teleop_ur10e_rtde.math_utils import (
    quat_multiply_wxyz,
    quat_wxyz_to_rotvec,
    rotvec_to_quat_wxyz,
)
from teleoperation.preprocessing.transforms import rotation_matrix_to_quat_wxyz


@dataclass
class GelloKinematics:
    dh: np.ndarray  # Standard DH rows: joint zero offsets, a, d, alpha.
    tcp_offset: np.ndarray

    @classmethod
    def read(cls, host):
        dh = tcp = None
        deadline = time.monotonic() + 3
        with socket.create_connection((host, 30011), timeout=2) as sock, sock.makefile("rb") as stream:
            while time.monotonic() < deadline:
                header = stream.read(5)
                if len(header) != 5:
                    break
                size, kind = struct.unpack("!IB", header)
                if not 5 <= size <= 2**20:
                    raise RuntimeError("invalid UR primary message size")
                packet = stream.read(size - 5)
                if len(packet) != size - 5:
                    break
                if kind != 16:  # Robot State
                    continue
                i = 0
                while i + 5 <= len(packet):
                    length, field = struct.unpack_from("!IB", packet, i)
                    if not 5 <= length <= len(packet) - i:
                        raise RuntimeError("invalid UR state subpackage")
                    if field == 5 and length >= 5 + 24 + 192:  # Kinematics Info after six checksums
                        dh = np.array(struct.unpack_from("!24d", packet, i + 29)).reshape(4, 6)
                    if field == 4 and length >= 5 + 96:  # Cartesian Info after measured TCP
                        tcp = np.array(struct.unpack_from("!6d", packet, i + 53))
                    i += length
                if dh is not None and tcp is not None and np.isfinite(dh).all() and np.isfinite(tcp).all():
                    return cls(dh, tcp)
        raise RuntimeError("无法从 UR 只读接口获取关节标定参数和当前工具偏移")

    def pose(self, joints):
        theta, a, d, alpha = self.dh
        angles = np.asarray(joints) + theta
        transform = np.eye(4)
        for c, s, ca, sa, link, offset in zip(
            np.cos(angles), np.sin(angles), np.cos(alpha), np.sin(alpha), a, d, strict=True
        ):
            transform = transform @ np.array(
                [
                    [c, -s * ca, s * sa, link * c],
                    [s, c * ca, -c * sa, link * s],
                    [0, sa, ca, offset],
                    [0, 0, 0, 1],
                ]
            )
        rotation = transform[:3, :3]
        position = transform[:3, 3] + rotation @ self.tcp_offset[:3]
        orientation = quat_multiply_wxyz(
            rotation_matrix_to_quat_wxyz(rotation), rotvec_to_quat_wxyz(self.tcp_offset[3:])
        )
        return np.r_[position, quat_wxyz_to_rotvec(orientation)]

    def verify(self, joints, actual):
        measured = np.asarray(actual, dtype=float)
        if measured.shape != (6,) or not np.isfinite(measured).all():
            raise RuntimeError("invalid measured TCP feedback")
        expected = self.pose(joints)
        distance = np.linalg.norm(expected[:3] - measured[:3])
        cosine = abs(np.dot(rotvec_to_quat_wxyz(expected[3:]), rotvec_to_quat_wxyz(measured[3:])))
        angle = 2 * np.arccos(np.clip(cosine, 0, 1))
        if not (distance <= 0.002 and angle <= np.deg2rad(0.5)):
            raise RuntimeError(
                f"GELLO 正解与 UR TCP 反馈不一致：{distance * 1000:.2f} mm, {np.rad2deg(angle):.2f}°"
            )
