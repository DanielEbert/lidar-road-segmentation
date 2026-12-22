"""Which keyframes the training sees in which epoch."""

from itertools import groupby

import numpy as np


class RotatingSampler:
    """Every n-th keyframe of each scene, but other ones in every pass: 0, 4, 8, ..., then 1, 5, 9, ...

    After n passes every keyframe was used, at the cost of a fixed stride. Each scene starts
    at its own random offset. All passes have the same length, which the learning rate schedule
    and multi-GPU training rely on.

    scenes   the scene of every frame of the dataset, in recording order
    stride   n
    passes   passes per epoch (LitePT's `loop`)

    LitePT keeps its data loading workers alive between epochs, so the dataset inside them never
    learns the epoch. The sampler runs in the main process. Call set_epoch before each epoch.
    """

    def __init__(self, scenes, stride=1, passes=1, seed=0, rank=0, world_size=1):
        self.scenes = [np.array(list(group)) for _, group in groupby(range(len(scenes)), key=lambda i: scenes[i])]
        self.stride, self.passes, self.seed = stride, passes, seed
        self.rank, self.world_size = rank, world_size
        self.offsets = np.random.default_rng(seed).integers(stride, size=len(self.scenes))
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def one_pass(self, number):
        """Frame indices of one pass, not shuffled."""
        picks = []
        for frames, offset in zip(self.scenes, self.offsets):
            start, count = (offset + number) % self.stride, -(-len(frames) // self.stride)
            # A step past the end of the scene takes its last frame instead.
            picks.append(frames[np.minimum(start + self.stride * np.arange(count), len(frames) - 1)])
        return np.concatenate(picks)

    def __len__(self):
        """Frames per epoch and GPU."""
        total = self.passes * sum(-(-len(frames) // self.stride) for frames in self.scenes)
        return -(-total // self.world_size)

    def __iter__(self):
        first = self.epoch * self.passes
        frames = np.concatenate([self.one_pass(number) for number in range(first, first + self.passes)])
        np.random.default_rng([self.seed, self.epoch]).shuffle(frames)
        # Same order on all GPUs, filled up from the start so that each gets equally many.
        frames = np.resize(frames, len(self) * self.world_size)
        return iter(frames[self.rank::self.world_size].tolist())
