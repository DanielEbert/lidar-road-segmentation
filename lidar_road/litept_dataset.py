"""LitePT dataset for the converted AURA frames. Import only with LitePT on sys.path."""

import json
import os
from pathlib import Path

import numpy as np
from datasets.builder import DATASETS
from datasets.defaults import DefaultDataset

from .labels import to_target
from .preprocess import SENSORS


@DATASETS.register_module()
class LidarRoadDataset(DefaultDataset):
    """
    frame_stride       use every n-th keyframe of each scene (neighbours look alike)
    limit              use only this many frames, evenly spread; for quick tests
    sensor_drop_prob   chance to remove one random LiDAR (training only)
    use_strength       True feeds reflectivity; False (default) feeds zeros
    """

    def __init__(self, frame_stride=1, limit=None, sensor_drop_prob=0.0, use_strength=False, **kwargs):
        self.frame_stride = frame_stride
        self.limit = limit
        self.sensor_drop_prob = sensor_drop_prob
        self.use_strength = use_strength
        super().__init__(**kwargs)

    def get_data_list(self):
        splits = [self.split] if isinstance(self.split, str) else self.split
        frames = []
        for split in splits:
            for index in sorted((Path(self.data_root) / split).glob("*/index.json")):
                for entry in json.loads(index.read_text())["frames"][::self.frame_stride]:
                    frames.append(str(index.parent / entry["frame"]))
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
