"""Score a trained model at several road thresholds on converted frames.

    python tools/evaluate.py --experiment exp/full --root data/aura --split val
"""

import argparse
from pathlib import Path

import lidar_road.litept_path  # noqa: F401  (must be first)
import numpy as np
import torch

from lidar_road.labels import IGNORE, to_target
from lidar_road.litept_evaluator import Counts
from lidar_road.report import load_entries
from lidar_road.segmenter import Segmenter, decide


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--checkpoint", default="model_best.pth")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--stride", type=int, default=5, help="use every n-th frame of each scene; 5 as in training")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    args = p.parse_args()
    # Points on the car were already removed by the converter.
    model = Segmenter(args.experiment, args.checkpoint, ego_box=None)
    counts = {t: Counts("cpu") for t in args.thresholds}
    entries = load_entries(args.root, args.split, args.stride)
    if not entries:
        raise SystemExit(f"no frames in {args.root / args.split}")
    for number, (scene, entry) in enumerate(entries, 1):
        folder = args.root / args.split / scene / entry["frame"]
        xyz, strength, raw = (np.load(folder / f"{k}.npy") for k in ("coord", "strength", "segment"))
        _, probability = model(xyz, strength)
        target = to_target(raw).astype(np.int64)
        target[np.isnan(probability[:, 0])] = IGNORE
        shared = [torch.from_numpy(a) for a in (
            target, raw.astype(np.int64), np.hypot(xyz[:, 0], xyz[:, 1]))]
        for threshold, table in counts.items():
            table.add(torch.from_numpy(decide(probability, threshold).astype(np.int64)), *shared)
        if number % 100 == 0:
            print(f"{number}/{len(entries)} frames", flush=True)
    columns = {
        "flat as road": "flat_as_road", "people+bikes as road": "vulnerable_as_road",
        "objects as road": "object_as_road", "road blocked": "road_blocked", "IoU road": "road_iou",
    }
    print("threshold  " + "  ".join(columns))
    for threshold, table in counts.items():
        m = table.metrics()
        print(f"{threshold:9.2f}  " + "  ".join(f"{m[key]:{len(title)}.2%}" for title, key in columns.items()))


if __name__ == "__main__":
    main()
