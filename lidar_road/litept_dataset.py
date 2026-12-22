"""LitePT dataset for the converted AURA frames. Import only with LitePT on sys.path."""

import os
from pathlib import Path

import numpy as np
from datasets.builder import DATASETS
from datasets.defaults import DefaultDataset
from datasets.transform import TRANSFORMS

from .labels import to_target
from .preprocess import SENSORS, in_max_range
from .report import load_entries
from .segmenter import voxelize


@TRANSFORMS.register_module()
class InferenceVoxels:
    """The voxels of segmenter.py instead of LitePT's GridSample, which picks random points.
    Validation then sees exactly what the model sees in use."""

    def __init__(self, grid_size):
        self.grid_size = grid_size

    def __call__(self, data):
        data["grid_coord"], chosen, data["inverse"] = voxelize(data["coord"], self.grid_size)
        for key in ("coord", "strength", "segment"):
            data[key] = data[key][chosen]
        return data


@DATASETS.register_module()
class LidarRoadDataset(DefaultDataset):
    """
    frame_stride       use every n-th keyframe of each scene (neighbours look alike)
    rotate             other keyframes in every epoch, see sampling.py (training only)
    limit              use only this many frames, evenly spread; for quick tests
    sensor_drop_prob   chance to remove one random LiDAR (training only)
    use_strength       True feeds reflectivity; False (default) feeds zeros
    """

    def __init__(self, frame_stride=1, rotate=False, limit=None, sensor_drop_prob=0.0, use_strength=False,
                 **kwargs):
        self.frame_stride = frame_stride
        self.rotate = rotate
        self.limit = limit
        self.sensor_drop_prob = sensor_drop_prob
        self.use_strength = use_strength
        super().__init__(**kwargs)

    def get_data_list(self):
        splits = [self.split] if isinstance(self.split, str) else self.split
        # With rotate, the list holds all frames and the sampler applies the stride.
        stride = 1 if self.rotate else self.frame_stride
        frames = [str(Path(self.data_root) / split / scene / entry["frame"])
                  for split in splits for scene, entry in load_entries(self.data_root, split, stride)]
        if self.limit is not None and self.limit < len(frames):
            pick = np.linspace(0, len(frames) - 1, self.limit).round().astype(int)
            frames = [frames[i] for i in pick]
        if not frames:
            raise FileNotFoundError(f"no converted frames for {splits} in {self.data_root}")
        return frames

    def get_data_name(self, idx):
        folder = self.data_list[idx % len(self.data_list)]
        return f"{os.path.basename(os.path.dirname(folder))}_{os.path.basename(folder)}"

    def get_data(self, idx):
        folder = Path(self.data_list[idx % len(self.data_list)])
        data = {k: np.load(folder / f"{k}.npy") for k in ("coord", "strength", "segment", "sensor")}
        near = in_max_range(data["coord"])
        data = {k: v[near] for k, v in data.items()}
        if self.sensor_drop_prob and np.random.rand() < self.sensor_drop_prob:
            keep = data["sensor"] != np.random.randint(len(SENSORS))
            data = {k: v[keep] for k, v in data.items()}

        strength = data["strength"].astype(np.float32)[:, None] / 255.0
        return dict(
            coord=data["coord"],
            strength=strength if self.use_strength else np.zeros_like(strength),
            segment=to_target(data["segment"]).astype(np.int32),
            # Full-resolution copies for the evaluator; not resampled by GridSample.
            origin_class=data["segment"].astype(np.int64),
            origin_range=np.hypot(data["coord"][:, 0], data["coord"][:, 1]),
            name=self.get_data_name(idx),
            split=self.get_split_name(idx),
        )
