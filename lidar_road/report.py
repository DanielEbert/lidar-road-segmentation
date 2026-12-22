"""Summarise the labels of converted data.

    python -m lidar_road.report --root data/aura
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .labels import AURA_CLASSES, IGNORE, NAMES, to_target


def load_entries(root, split, stride=1):
    """[(scene name, frame entry), ...] in recording order; every stride-th frame of each scene."""
    entries = []
    for path in sorted((Path(root) / split).glob("*/index.json")):
        for entry in json.loads(path.read_text())["frames"][::stride]:
            entries.append((path.parent.name, entry))
    return entries


def summarise(entries):
    points = Counter()
    for _, entry in entries:
        points.update({int(k): v for k, v in entry["class_points"].items()})
    total = max(1, sum(points.values()))
    share = Counter()
    for class_id, count in points.items():
        share[int(to_target(class_id))] += count / total

    print(f"  frames {len(entries)}, scenes {len({s for s, _ in entries})}, "
          f"points per frame {total // max(1, len(entries)):,}")
    print("  points: " + ", ".join(f"{name} {share[k]:.1%}" for k, name in enumerate(NAMES))
          + f", ignored {share[IGNORE]:.1%}")
    print("  classes: " + ", ".join(f"{AURA_CLASSES[c]} {n / total:.2%}" for c, n in points.most_common(12)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    for split in ("train", "val", "test"):
        entries = load_entries(args.root, split)
        if entries:
            print(split)
            summarise(entries)


if __name__ == "__main__":
    main()
