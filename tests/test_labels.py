from lidar_road.labels import AURA_CLASSES, FLAT, IGNORE, OBJECT, ROAD, VULNERABLE_IDS, to_target


def test_label_mapping():
    assert to_target([1]).tolist() == [ROAD]
    # Parking, sidewalk, rail track, terrain and AURA's "ground" (28).
    assert to_target([3, 2, 4, 26, 28]).tolist() == [FLAT] * 5
    assert to_target([0, 27, 31, 200]).tolist() == [IGNORE] * 4
    others = set(AURA_CLASSES) - {1, 4, 3, 2, 26, 28, 0, 27, 31}
    assert set(to_target(sorted(others)).tolist()) == {OBJECT}
    assert set(VULNERABLE_IDS) <= others
