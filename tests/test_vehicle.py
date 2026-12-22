import numpy as np
import pytest

from lidar_road.preprocess import EGO_BOX, in_max_range, valid_mask
from lidar_road.segmenter import voxelize
from lidar_road.vehicle import motion_compensate, to_vehicle


@pytest.mark.parametrize("speed, yaw_rate", [(13.0, 0.0), (8.0, 0.6), (-2.0, 0.3), (0.0, 0.0)])
def test_static_points_line_up_again(speed, yaw_rate):
    """Simulate a moving vehicle seeing fixed world points one by one."""
    rng = np.random.default_rng(1)
    world = rng.uniform(-30, 30, (500, 3))  # = vehicle frame at the reference time
    dt = rng.uniform(-0.1, 0.0, 500)
    # Integrate the pose numerically, independent of the closed form under test.
    steps = 2000
    position, angle = np.zeros((500, 2)), np.zeros(500)
    for _ in range(steps):
        h = dt / steps
        middle = angle + yaw_rate * h / 2
        position += (speed * h)[:, None] * np.stack([np.cos(middle), np.sin(middle)], 1)
        angle += yaw_rate * h
    d = world[:, :2] - position
    c, s = np.cos(angle), np.sin(angle)
    seen = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], world[:, 2]], 1)
    assert np.abs(motion_compensate(seen, dt, speed, yaw_rate) - world).max() < 1e-4


def test_to_vehicle():
    matrix = np.eye(4)
    matrix[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # 90 degrees left
    matrix[:3, 3] = [1.6, 0.5, 1.5]
    np.testing.assert_allclose(to_vehicle([[2.0, 0, 0]], matrix), [[1.6, 2.5, 1.5]])


def test_valid_mask():
    points = np.array([[10, 0, 0], [1, 0, 1], [100, 0, 0], [np.nan, 0, 0]], np.float32)
    assert valid_mask(points).tolist() == [True, False, False, False]
    assert valid_mask(points, ego_box=None).tolist() == [True, True, False, False]
    assert EGO_BOX[0] < 0 < EGO_BOX[3]


def test_max_range_is_horizontal():
    points = np.array([[0, 30, 0], [-18, 24, 19], [25, 25, 0], [30.1, 0, 0]], np.float32)
    assert in_max_range(points).tolist() == [True, True, False, False]


def test_voxelize_round_trip():
    xyz = np.random.default_rng(2).uniform(-5, 5, (5000, 3)).astype(np.float32)
    grid, first, inverse = voxelize(xyz, 0.5)
    assert grid.min() == 0 and len(np.unique(grid, axis=0)) == len(grid)
    full = np.floor(xyz / 0.5).astype(int)
    np.testing.assert_array_equal(grid[inverse], full - full.min(0))
    np.testing.assert_array_equal(inverse[first], np.arange(len(first)))
    # The chosen point is the one closest to the middle of its voxel.
    off_centre = np.linalg.norm(xyz / 0.5 - full - 0.5, axis=1)
    closest = np.full(len(first), np.inf)
    np.minimum.at(closest, inverse, off_centre)
    np.testing.assert_allclose(off_centre[first], closest)


def test_voxelize_does_not_depend_on_the_order_of_the_points():
    rng = np.random.default_rng(3)
    xyz = rng.uniform(-5, 5, (5000, 3)).astype(np.float32)
    shuffled = xyz[rng.permutation(len(xyz))]
    (grid, first, _), (grid2, first2, _) = voxelize(xyz, 0.5), voxelize(shuffled, 0.5)
    np.testing.assert_array_equal(grid, grid2)
    np.testing.assert_array_equal(xyz[first], shuffled[first2])
