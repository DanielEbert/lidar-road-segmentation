import numpy as np
import pytest

from lidar_road.sampling import RotatingSampler

SCENES = ["a"] * 40 + ["b"] * 39 + ["c"] * 5 + ["d"]


def epochs(sampler, count):
    for epoch in range(count):
        sampler.set_epoch(epoch)
        yield list(sampler)


def test_all_frames_are_used_after_stride_epochs():
    sampler = RotatingSampler(SCENES, stride=4, seed=1)
    seen = list(epochs(sampler, 4))
    assert {len(frames) for frames in seen} == {len(sampler)} == {10 + 10 + 2 + 1}
    assert all(len(set(frames)) == len(frames) for frames in seen)
    assert set().union(*seen) == set(range(len(SCENES)))
    # Scene a: every fourth frame, another quarter each time.
    quarters = [sorted(i for i in frames if i < 40) for frames in seen]
    assert all((np.diff(q) == 4).all() for q in quarters)
    assert sorted(q[0] for q in quarters) == [0, 1, 2, 3]


def test_scenes_start_at_different_offsets():
    sampler = RotatingSampler([i // 40 for i in range(40 * 50)], stride=4)
    assert set(sampler.one_pass(0) % 40 % 4) == {0, 1, 2, 3}


def test_order_is_repeatable_but_differs_between_epochs():
    first, second = (list(epochs(RotatingSampler(SCENES, stride=1, seed=7), 2)) for _ in range(2))
    assert first == second
    assert first[0] != first[1] and sorted(first[0]) == sorted(first[1]) == list(range(len(SCENES)))


def test_passes_rotate_within_an_epoch():
    sampler = RotatingSampler(["a"] * 8, stride=4, passes=4)
    assert sorted(sampler) == list(range(8))


@pytest.mark.parametrize("world_size", [2, 4])
def test_gpus_share_the_frames(world_size):
    parts = [RotatingSampler(SCENES, stride=4, rank=rank, world_size=world_size) for rank in range(world_size)]
    frames = [list(part) for part in parts]
    assert {len(f) for f in frames} == {len(parts[0])}
    assert set().union(*frames) == set(RotatingSampler(SCENES, stride=4))
