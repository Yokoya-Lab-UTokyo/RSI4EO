"""Poses, view areas, discrete moves and the lookahead mover of CityNav.

Ported from the official CityNav code (github.com/water-cookie/citynav, MIT licence):
gsamllavanav/space.py, actions.py, teacher/algorithm/lookahead.py, teacher/trajectory.py,
trajectory.py. Behaviour is unchanged; only what the task needs is kept.

Coordinates are the scene's own metres: x to the east, y to the north, z up. yaw is the
heading in radians, counter-clockwise from +x.
"""
from __future__ import annotations

from math import pi
from typing import NamedTuple

import numpy as np


class Pose(NamedTuple):
    x: float
    y: float
    z: float
    yaw: float


# Discrete actions (forward metres, yaw change, vertical metres), as in the official code.
STOP = (0.0, 0.0, 0.0)
MOVE_FORWARD = (5.0, 0.0, 0.0)
TURN_RIGHT = (0.0, -pi / 6, 0.0)
TURN_LEFT = (0.0, pi / 6, 0.0)
GO_UP = (0.0, 0.0, 2.0)
GO_DOWN = (0.0, 0.0, -2.0)
ACTIONS = [STOP, MOVE_FORWARD, TURN_RIGHT, TURN_LEFT, GO_UP, GO_DOWN]


def modulo_radians(theta: float) -> float:
    """Project an angle to [-pi, pi)."""
    return (theta + pi) % (2 * pi) - pi


def moved_pose(pose: Pose, forward: float, d_yaw: float, dz: float) -> Pose:
    x, y, z, yaw = pose
    yaw2 = modulo_radians(yaw + d_yaw)
    return Pose(x + forward * np.cos(yaw2), y + forward * np.sin(yaw2), z + dz, yaw2)


def view_area_corners(pose: Pose, ground_level: float) -> np.ndarray:
    """[front-left, front-right, back-right, back-left] corners (x, y) of the downward view.

    The camera looks straight down; the view is a square of side 2 x (altitude above ground).
    """
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    front, left = np.array([c, s]), np.array([-s, c])
    center = np.array([pose.x, pose.y])
    h = pose.z - ground_level
    return np.array([center + h * (front + left), center + h * (front - left),
                     center + h * (-front - left), center + h * (-front + left)])


def image_to_world(pose: Pose, ground_level: float, col: float, row: float, size: int) -> tuple[float, float]:
    """Ground point (x, y) seen at pixel (col, row) of a size x size view rendered at `pose`
    (row 0 is ahead of the drone, column 0 on its left)."""
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    h = pose.z - ground_level
    a = 1 - 2 * row / (size - 1)               # +1 at the front edge, -1 at the back
    b = 1 - 2 * col / (size - 1)               # +1 at the left edge, -1 at the right
    return (float(pose.x + h * (a * c - b * s)), float(pose.y + h * (a * s + b * c)))


def lookahead_action(pose: Pose, trajectory: np.ndarray, lookahead: int = 3, stop_distance: float = 5.0,
                     turn_threshold: float = pi / 6, vertical_threshold: float = 1.0):
    """The official lookahead teacher: one discrete action towards the next point of `trajectory`."""
    cur = np.array(pose[:3], dtype=np.float64)
    traj = np.asarray(trajectory, dtype=np.float64)
    if np.linalg.norm(traj[-1] - cur) < stop_distance:
        return STOP
    i = int(np.argmin(np.linalg.norm(traj - cur, axis=-1)))
    nxt = traj[min(i + lookahead, len(traj) - 1)]
    dx, dy, dz = nxt - cur
    stride = float(np.hypot(dx, dy))
    d_yaw = 0.0 if stride < 0.01 else modulo_radians(np.arctan2(dy, dx) - pose.yaw)
    if dz > vertical_threshold:
        return GO_UP
    if dz < -vertical_threshold:
        return GO_DOWN
    if d_yaw > turn_threshold:
        return TURN_LEFT
    if d_yaw < -turn_threshold:
        return TURN_RIGHT
    return MOVE_FORWARD


def move_towards(pose: Pose, goal_xy, iterations: int = 5) -> tuple[Pose, list[Pose]]:
    """The official evaluation's move: `iterations` lookahead actions towards goal_xy at constant
    altitude. Returns the final pose and every intermediate pose (for the path length)."""
    dst = np.array([[float(goal_xy[0]), float(goal_xy[1]), pose.z]])
    poses = []
    for _ in range(iterations):
        pose = moved_pose(pose, *lookahead_action(pose, dst))
        poses.append(pose)
    return pose, poses


def straight_line(src, dst, stride: float = 5.0) -> list[np.ndarray]:
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    d = np.linalg.norm(dst - src)
    step = (dst - src) / (d + 0.01) * stride
    return [src + i * step for i in range(int(d / stride))] + [dst]


def teacher_actions(start: Pose, trajectory: list, lookahead: int = 1) -> tuple[list[int], list[Pose]]:
    """Discrete teacher actions replaying a human trajectory (official generate.py, lookahead=1)."""
    traj = np.asarray(trajectory, dtype=np.float64)
    actions, poses = [], [start]
    cur = start
    while (a := lookahead_action(cur, traj, lookahead)) is not STOP:
        actions.append(ACTIONS.index(a))
        cur = moved_pose(cur, *a)
        poses.append(cur)
        traj = traj[int(np.argmin(np.linalg.norm(traj - np.array(cur[:3]), axis=-1))):]
        if len(actions) > 600:          # the official filter drops anything above 500 anyway
            break
    actions.append(0)
    return actions, poses
