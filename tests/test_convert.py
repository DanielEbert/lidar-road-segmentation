import json
from types import SimpleNamespace

import numpy as np
import pytest

from lidar_road.convert import BadFrame, convert_scene, ego_motion, sweep_start_ns
from lidar_road.preprocess import SENSORS

MS = 1_000_000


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


def test_ego_motion_uses_the_next_pose_after_a_gap():
    poses = {0: pose(0, 0, 0), 1000 * MS: pose(5, 0, 0), 1100 * MS: pose(6, 0, 0)}
    assert ego_motion(poses, 1000 * MS) == pytest.approx((10.0, 0.0))


@pytest.mark.parametrize("times", [[10**9], [0, 10**9], [0, 10**9, 2 * 10**9]])
def test_ego_motion_rejects_gaps(times):
    with pytest.raises(BadFrame):
        ego_motion({t: np.eye(4) for t in times}, 10**9)


def test_sweep_start():
    assert sweep_start_ns("a/1749649027_600067584.pcd") == 1749649027600067584


class Frame:
    """Stands in for an SDK frame. All LiDARs see the same points, 100 ms before the frame."""

    def __init__(self, timestamp_ns, xyz, t=1, class_names=None):
        self.timestamp_ns, self.xyz, self.class_names = timestamp_ns, np.asarray(xyz, float), class_names
        self.t = np.broadcast_to(t, len(xyz))

    def calibration(self):
        return SimpleNamespace(base_from_sensor=lambda name: np.eye(4))

    def load_lidar_semantic_pair(self, sensor, stage):
        assert stage == "raw"
        start = self.timestamp_ns - 100 * MS
        fields = dict(t=self.t, reflectivity=np.full(len(self.xyz), 7.0))
        cloud = SimpleNamespace(xyz=self.xyz, field=fields.get, path=f"{start // 10**9}_{start % 10**9:09d}.pcd")
        return cloud, SimpleNamespace(semantic_id=np.ones(len(self.xyz), np.uint32), class_names=self.class_names)


def scene(frames, times):
    """Drives straight ahead at 13 m/s."""
    samples = [dict(timestamp_ns=t, ego_pose=dict(position=[13 * t / 1e9, 0, 0], orientation_xyzw=[0, 0, 0, 1]))
               for t in times]
    return SimpleNamespace(scene_id="a|1", frames=lambda **_: frames, load_samples=lambda: samples)


def test_bad_frames_are_skipped(tmp_path):
    second = 10**9
    frames = [
        Frame(1 * second, [[10, 0, 0]]),
        Frame(5 * second, [[10, 0, 0]]),                      # no pose nearby
        Frame(9 * second, [[10, 0, 0]], t=400 * MS),          # measured after the frame
        Frame(13 * second, np.zeros((0, 3))),                 # empty
        Frame(17 * second, [[10, 0, 0]]),
    ]
    times = [f.timestamp_ns for f in frames] + [f.timestamp_ns - 100 * MS for f in frames if f is not frames[1]]
    index = convert_scene(scene(frames, times), tmp_path / "a_1")
    assert [f["frame"] for f in index["frames"]] == [str(1 * second), str(17 * second)]
    assert [f["frame"] for f in index["skipped"]] == [str(5 * second), str(9 * second), str(13 * second)]
    assert json.loads((tmp_path / "a_1" / "index.json").read_text()) == json.loads(json.dumps(index))
    assert not (tmp_path / "a_1" / str(5 * second)).exists()


def test_changed_class_names_still_stop_the_conversion(tmp_path):
    frames = [Frame(10**9, [[10, 0, 0]], class_names={1: "something else"})]
    with pytest.raises(ValueError, match="labels.py"):
        convert_scene(scene(frames, [10**9 - 100 * MS, 10**9]), tmp_path / "a_1")
    assert not (tmp_path / "a_1" / "index.json").exists()


def test_points_on_the_car_are_removed_before_motion_compensation(tmp_path):
    # Rear bumper, a wall 10 m ahead, and the same wall without a time stamp.
    frames = [Frame(10**9, [[-2.0, 0, 0.5], [10, 0, 0.5], [10, 0, 0.5]], t=np.array([1, 1, 0]))]
    convert_scene(scene(frames, [10**9 - 100 * MS, 10**9]), tmp_path)
    folder = tmp_path / str(10**9)
    np.testing.assert_allclose(np.load(folder / "coord.npy"), [[8.7, 0, 0.5]] * len(SENSORS), atol=1e-5)
    assert np.load(folder / "sensor.npy").tolist() == [0, 1, 2, 3]
    assert np.load(folder / "strength.npy").tolist() == [7] * 4
