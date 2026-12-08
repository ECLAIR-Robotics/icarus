import math

import numpy as np
import pytest

from icarus.person_approach_geometry import (
    stand_off_pose,
    target_from_depth,
    transform_point,
)
from icarus.yolo_pose import classify_posture


@pytest.mark.parametrize(
    ("box", "shoulder", "hip", "knee", "knee_score", "expected"),
    [
        ((0, 0, 120, 55), (20, 25), (60, 26), (85, 29), 0.9, "lying"),
        ((0, 0, 120, 55), (100, 25), (60, 26), (35, 29), 0.9, "lying"),
        ((0, 0, 55, 120), (30, 20), (31, 60), (31, 85), 0.9, "not_lying"),
        ((0, 0, 90, 90), (20, 20), (23, 59), (60, 60), 0.9, "not_lying"),
        ((0, 0, 120, 90), (20, 25), (60, 26), (60, 60), 0.9, "unknown"),
        ((0, 0, 120, 55), (20, 25), (60, 26), (85, 29), 0.1, "unknown"),
    ],
)
def test_posture_from_visible_side(box, shoulder, hip, knee, knee_score, expected):
    keypoints = np.zeros((17, 3))
    keypoints[5] = (*shoulder, 0.9)
    keypoints[11] = (*hip, 0.9)
    keypoints[13] = (*knee, knee_score)
    assert classify_posture(box, keypoints, min_confidence=0.45) == expected


def test_depth_projected_from_torso_and_missing_data_rejected():
    depth = np.full((80, 100), 4.0, dtype=np.float32)
    depth[25:36, 45:56] = 2.5
    projection = np.array([[100, 0, 50, 0], [0, 100, 30, 0], [0, 0, 1, 0]])
    region = (45, 25, 56, 36)
    assert target_from_depth(depth, region, projection, np.eye(3)) == pytest.approx(
        [0.0, 0.0, 2.5]
    )
    depth[:] = 0
    assert target_from_depth(depth, region, projection, np.eye(3)) is None
    assert target_from_depth(depth, (10, 25, -1, 36), projection, np.eye(3)) is None


def test_unrectify_and_transform_before_computing_standoff():
    depth = np.full((80, 100), 2.5, dtype=np.float32)
    projection = np.array([[100, 0, 50, 0], [0, 100, 30, 0], [0, 0, 1, 0]])
    rectification = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    point = target_from_depth(depth, (55, 25, 66, 36), projection, rectification)
    assert point == pytest.approx([0.0, -0.25, 2.5])
    rotated = transform_point(
        np.array([0.0, 0.0, 2.5]),
        (0.5, 0.0, 0.0),
        (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)),
    )
    assert rotated == pytest.approx([3.0, 0.0, 0.0])
    assert stand_off_pose((0.0, 0.0), rotated[:2], 1.5) == pytest.approx(
        (1.5, 0.0, 0.0)
    )
    assert stand_off_pose((2.0, 0.0), rotated[:2], 1.5) is None
