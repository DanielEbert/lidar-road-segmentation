"""Segment point clouds with a trained model.

    python tools/infer.py --experiment exp/full --out results cloud1.npy cloud2.pcd

Input .npy: (N, 4) x, y, z, reflectivity. Input .pcd: binary, with those fields.
All LiDARs already merged, in the vehicle frame (z = 0 at road level). Points on your own car
should be removed before motion compensation; --ego-box only catches those still in the box.
Output <name>.npz: label (0 road, 1 flat, 2 object, 255 not evaluated) and
probability (N, 3), one column per class.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from lidar_road.labels import NAMES
from lidar_road.preprocess import EGO_BOX
from lidar_road.segmenter import Segmenter


def load(path):
    if path.suffix == ".npy":
        data = np.load(path)
        if data.ndim != 2 or data.shape[1] < 4:
            raise SystemExit(f"{path}: expected shape (N, 4), got {data.shape}")
        return data[:, :3], data[:, 3]
    if path.suffix == ".pcd":
        from fzi_aura.pointcloud import read_pcd_binary

        cloud = read_pcd_binary(path)
        return cloud.xyz, cloud.field("reflectivity")
    raise SystemExit(f"{path}: use .npy or .pcd")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", type=Path, required=True, help="folder with config.py and model/")
    p.add_argument("--checkpoint", default="model_best.pth")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.5, help="road if at least this likely; higher = more careful")
    ego = p.add_mutually_exclusive_group()
    ego.add_argument("--ego-box", type=float, nargs=6, default=EGO_BOX,
                     metavar=("X_MIN", "Y_MIN", "Z_MIN", "X_MAX", "Y_MAX", "Z_MAX"),
                     help="box around your own car, in metres; points inside are removed (default: AURA's car)")
    ego.add_argument("--keep-ego", action="store_true", help="do not remove any points on the car")
    p.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    if any(low >= high for low, high in zip(args.ego_box[:3], args.ego_box[3:])):
        p.error("--ego-box: give the three minimum values first, then the three maximum values")
    ego_box = None if args.keep_ego else args.ego_box
    model = Segmenter(args.experiment, args.checkpoint, ego_box=ego_box, threshold=args.threshold)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.files:
        xyz, reflectivity = load(path)
        start = time.perf_counter()
        label, probability = model(xyz, reflectivity)
        ms = (time.perf_counter() - start) * 1000
        np.savez_compressed(args.out / f"{path.stem}.npz", label=label, probability=probability)
        shares = ", ".join(f"{name} {np.mean(label == k):.1%}" for k, name in enumerate(NAMES))
        print(f"{path.name}: {len(xyz)} points, {shares}, {ms:.0f} ms")


if __name__ == "__main__":
    main()
