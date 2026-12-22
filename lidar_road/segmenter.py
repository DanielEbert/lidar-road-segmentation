"""Use a trained model.

    from lidar_road.segmenter import Segmenter
    model = Segmenter("exp/full")
    label, probability = model(xyz, reflectivity)
"""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .labels import FLAT, NAMES, OBJECT, ROAD
from .preprocess import EGO_BOX, POINT_RANGE, in_max_range, reflectivity_to_uint8, valid_mask

NOT_EVALUATED = 255


def voxelize(xyz, grid_size):
    """Same grid as LitePT's GridSample. Returns (grid_coord, point per voxel, voxel per point).

    The point closest to the middle stands for its voxel, whatever the order of the points.
    Taking the first one would prefer the LiDAR that comes first in the cloud.
    """
    scaled = xyz / grid_size
    grid = np.floor(scaled).astype(np.int64)
    off_centre = ((scaled - grid - 0.5) ** 2).sum(axis=1)
    grid -= grid.min(axis=0)
    size = grid.max(axis=0) + 1
    key = (grid[:, 0] * size[1] + grid[:, 1]) * size[2] + grid[:, 2]
    voxels, inverse = np.unique(key, return_inverse=True)
    inverse = inverse.reshape(-1)
    smallest = np.full(len(voxels), np.inf)
    np.minimum.at(smallest, inverse, off_centre)
    best = np.flatnonzero(off_centre == smallest[inverse])
    chosen = np.empty(len(voxels), dtype=np.int64)
    chosen[inverse[best]] = best
    return grid[chosen], chosen, inverse


def decide(probability, threshold=0.5):
    """Label from (N, 3) probabilities: road if likely enough, otherwise flat or object."""
    label = np.where(probability[:, FLAT] > probability[:, OBJECT], FLAT, OBJECT).astype(np.uint8)
    label[probability[:, ROAD] >= threshold] = ROAD
    return label


def fix_orders(model):
    """Switch off LitePT's random point orders, so that the same cloud gives the same labels.

    Set on the layers, because LitePT does not pass its shuffle_orders option on to its
    pooling layers, and those are what shuffles.
    """
    for module in model.modules():
        if hasattr(module, "shuffle_orders"):
            module.shuffle_orders = False


@contextmanager
def fixed_orders(model):
    """fix_orders for a while, for validation between training epochs."""
    before = [(m, m.shuffle_orders) for m in model.modules() if hasattr(m, "shuffle_orders")]
    fix_orders(model)
    try:
        yield
    finally:
        for module, value in before:
            module.shuffle_orders = value


class Segmenter:
    """
    xyz            (N, 3) metres, x forward, y left, z up, z = 0 at road level
    reflectivity   (N,) 0-255, the same scale as in training; ignored unless trained with use_strength
    ego_box        box around your own vehicle, or None if already removed
    threshold      road if its probability >= threshold; raise it to be more careful
    """

    def __init__(self, experiment, checkpoint="model_best.pth", ego_box=EGO_BOX, threshold=0.5):
        from . import litept_path  # noqa: F401
        import torch
        from models import build_model
        from utils.config import Config

        experiment = Path(experiment)
        cfg = Config.fromfile(str(experiment / "config.py"))
        self.torch = torch
        self.grid_size = cfg.grid_size
        self.use_strength = cfg.data.val.get("use_strength", False)
        self.ego_box = ego_box
        self.threshold = threshold
        self.model = build_model(cfg.model).cuda().eval()
        fix_orders(self.model)
        state = torch.load(experiment / "model" / checkpoint, map_location="cuda", weights_only=False)["state_dict"]
        self.model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})

    def __call__(self, xyz, reflectivity):
        """Return per input point: label and the probabilities of the three classes, (N, 3).

        Label: 0 road, 1 flat, 2 object, 255 not evaluated (probabilities are NaN),
        for example beyond preprocess.MAX_RANGE.
        """
        torch = self.torch
        xyz = np.asarray(xyz, dtype=np.float32)
        label = np.full(len(xyz), NOT_EVALUATED, dtype=np.uint8)
        probability = np.full((len(xyz), len(NAMES)), np.nan, dtype=np.float32)
        keep = np.flatnonzero(valid_mask(xyz, POINT_RANGE, self.ego_box) & in_max_range(xyz))
        if not len(keep):
            return label, probability
        points = xyz[keep]
        strength = reflectivity_to_uint8(np.asarray(reflectivity)[keep]).astype(np.float32)[:, None] / 255.0
        if not self.use_strength:
            strength[:] = 0
        grid, chosen, inverse = voxelize(points, self.grid_size)
        coord = torch.from_numpy(points[chosen]).cuda()
        batch = dict(
            coord=coord,
            grid_coord=torch.from_numpy(grid).cuda(),
            feat=torch.cat([coord, torch.from_numpy(strength[chosen]).cuda()], dim=1),
            offset=torch.tensor([len(chosen)], device="cuda"),
        )
        with torch.no_grad():
            logits = self.model(batch)["seg_logits"].float()
        probability[keep] = logits.softmax(1).cpu().numpy()[inverse]
        label[keep] = decide(probability[keep], self.threshold)
        return label, probability
