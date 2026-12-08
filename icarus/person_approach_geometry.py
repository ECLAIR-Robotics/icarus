"""Stereo projection and planar approach geometry."""

import math

import numpy as np

from .yolo_pose import Box

Point3 = tuple[float, float, float]
Point2 = tuple[float, float]


def target_from_depth(
    depth: np.ndarray,
    region: Box,
    projection: np.ndarray,
    rectification: np.ndarray,
) -> np.ndarray | None:
    fx, fy = projection[0, 0], projection[1, 1]
    cx, cy = projection[0, 2], projection[1, 2]
    if not (
        np.isfinite(projection).all()
        and fx > 0
        and fy > 0
        and np.allclose(rectification.T @ rectification, np.eye(3), atol=1e-3)
    ):
        return None

    left, top, right, bottom = region
    height, width = depth.shape
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return None
    roi = depth[top:bottom, left:right]
    rows, cols = np.nonzero(np.isfinite(roi) & (roi >= 0.25) & (roi <= 5.0))
    if rows.size < max(16, roi.size // 8):
        return None

    z = roi[rows, cols]
    near = np.abs(z - np.quantile(z, 0.25)) <= 0.20
    if np.count_nonzero(near) < max(12, roi.size // 20):
        return None

    xyz = np.array(
        [
            np.median((cols[near] + left - cx) * z[near] / fx),
            np.median((rows[near] + top - cy) * z[near] / fy),
            np.median(z[near]),
        ]
    )
    # Innate stamps rectified images with the original optical frame.
    return rectification.T @ xyz


def transform_point(
    point: np.ndarray, translation: Point3, rotation: tuple[float, ...]
) -> Point3:
    vector = np.asarray(rotation[:3])
    cross = 2.0 * np.cross(vector, point)
    x, y, z = point + rotation[3] * cross + np.cross(vector, cross) + translation
    return float(x), float(y), float(z)


def stand_off_pose(base: Point2, target: Point2, clearance: float) -> Point3 | None:
    dx, dy = target[0] - base[0], target[1] - base[1]
    distance = math.hypot(dx, dy)
    if distance <= clearance + 0.10:
        return None
    return (
        target[0] - clearance * dx / distance,
        target[1] - clearance * dy / distance,
        math.atan2(dy, dx),
    )
