import numpy as np
import pytest

from lidar_road.convert import ego_motion, sweep_start_ns


def pose(x, y, yaw):
    matrix = np.eye(4)
    matrix[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    matrix[:2, 3] = x, y
    return matrix


def test_ego_motion_uses_the_neighbour_in_time():
    # Straight at 10 m/s heading 1 rad, then turning left at 0.5 rad/s.
    ms = 1_000_000
    heading = np.array([np.cos(1.0), np.sin(1.0)])
    poses = {i * 100 * ms: pose(*(heading * i), 1.0) for i in range(50)}
    for i in (0, 1, 40):
        assert ego_motion(poses, i * 100 * ms) == pytest.approx((10.0, 0.0), abs=1e-9)
    poses[5000 * ms] = pose(*(heading * 50), 1.05)
    speed, yaw_rate = ego_motion(poses, 5000 * ms)
    assert yaw_rate == pytest.approx(0.5) and speed == pytest.approx(10, abs=0.02)


def test_ego_motion_rejects_gaps():
    with pytest.raises(ValueError):
        ego_motion({0: np.eye(4), 10**9: np.eye(4)}, 10**9)


def test_sweep_start():
    assert sweep_start_ns("a/1749649027_600067584.pcd") == 1749649027600067584
