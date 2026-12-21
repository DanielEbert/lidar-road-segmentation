import numpy as np
import pytest

from lidar_road.metrics import RANGES, compute
from lidar_road.segmenter import decide


def test_metrics():
    confusion = np.zeros((len(RANGES) - 1, 3, 3))
    confusion[0] = [[90, 8, 2], [10, 35, 5], [1, 3, 196]]  # rows: road, flat, object
    per_class = np.zeros((35, 3))
    per_class[1], per_class[2], per_class[7], per_class[5] = [90, 8, 2], [10, 35, 5], [0, 0, 190], [1, 3, 6]
    m = compute(confusion, per_class)
    assert m["road_iou"] == pytest.approx(90 / 111)
    assert m["flat_iou"] == pytest.approx(35 / 61)
    assert m["object_iou"] == pytest.approx(196 / 207)
    assert m["flat_as_road"] == pytest.approx(10 / 50)
    assert m["object_as_road"] == pytest.approx(1 / 200)
    assert m["road_blocked"] == pytest.approx(10 / 100)
    assert m["vulnerable_as_road"] == pytest.approx(1 / 10)
    assert m["score"] == pytest.approx((90 / 111 + 0.8 + 0.9) / 3)
    assert m["by_range"]["0-5 m"]["road_blocked"] == m["road_blocked"]
    assert np.isnan(m["by_range"]["over 50 m"]["road_blocked"])
    assert m["wrong_by_class"]["person"] == dict(wrong=pytest.approx(0.1), points=10)
    assert m["wrong_by_class"]["road"] == dict(wrong=pytest.approx(0.1), points=100)


def test_score_without_people():
    confusion = np.zeros((len(RANGES) - 1, 3, 3))
    confusion[0] = np.eye(3) * 10
    assert compute(confusion, np.zeros((35, 3)))["score"] == 1


def test_road_needs_enough_probability():
    p = np.array([[0.6, 0.1, 0.3], [0.4, 0.35, 0.25], [0.1, 0.2, 0.7], [np.nan] * 3])
    assert decide(p)[:3].tolist() == [0, 1, 2]  # 40% road is 60% not road
    assert decide(p, 0.7)[:3].tolist() == [2, 1, 2]
    assert decide(p, 0.3)[:3].tolist() == [0, 0, 2]
