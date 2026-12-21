"""Download AURA block by block, convert it, and delete the originals again.

    python -m lidar_road.prepare --out data/aura --work /scratch/aura \
        --train-blocks 8 --val-blocks 2            # pilot
    python -m lidar_road.prepare --out data/aura --work /scratch/aura --all
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from .convert import convert_root
from .preprocess import SENSORS

# FZI-AURA v1.0.2. Pinned so that everyone trains on the same labels.
REVISION = "c6a70da075f525f542c3f07a13981addb7410b39"
# Raw clouds: convert.py does the motion compensation itself, see fuse_frame().
LAYERS = ("base_keyframes", "lidar_raw_keyframes")


def labelled_blocks(downloader):
    """{(split, block): [scene_id, ...]} for scenes that have semantic labels."""
    _, scene_blocks = downloader._release_tables()
    manifest = json.loads((downloader.metadata_dir / "dataset.json").read_text())
    excluded = {row["scene_id"] for row in manifest.get("consumer_excluded_scenes", [])}
    labelled = {
        row["scene_id"] for row in manifest["scenes"]
        if row["counts"].get("semantic_lidar_sensors", 0) >= len(SENSORS)
    } - excluded
    blocks = {}
    for row in scene_blocks.to_dict("records"):
        if row["scene_id"] in labelled:
            blocks.setdefault((row["split"], int(row["scene_block"])), []).append(row["scene_id"])
    return dict(sorted(blocks.items()))


def spread(items, count):
    """Pick `count` evenly spaced items, so a pilot covers different recording days."""
    if count is None or count >= len(items):
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, count).round().astype(int)] if count else []


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="converted dataset (keep)")
    p.add_argument("--work", type=Path, required=True, help="temporary downloads (needs ~40 GB free)")
    p.add_argument("--all", action="store_true", help="every labelled train and val block")
    p.add_argument("--train-blocks", type=int, default=0)
    p.add_argument("--val-blocks", type=int, default=0)
    p.add_argument("--test", action="store_true", help="also the test split; only for the final score")
    p.add_argument("--block", action="append", default=[], metavar="SPLIT:N", help="an exact block, e.g. val:12")
    p.add_argument("--workers", type=int, default=4, help="scenes converted in parallel")
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--dry-run", action="store_true", help="only print the selection and its size")
    return p.parse_args()


def main():
    args = parse_args()
    from fzi_aura.download import FZIAURADownloader

    args.work.mkdir(parents=True, exist_ok=True)
    release = FZIAURADownloader(args.work / "release", revision=args.revision)
    release.fetch_metadata()
    blocks = labelled_blocks(release)
    of = {s: [k for k in blocks if k[0] == s] for s in ("train", "val", "test")}

    chosen = spread(of["train"], None if args.all else args.train_blocks)
    chosen += spread(of["val"], None if args.all else args.val_blocks)
    chosen += of["test"] if args.test else []
    for text in args.block:
        split, number = text.split(":")
        if (split, int(number)) not in blocks:
            raise SystemExit(f"{text}: unknown block, or it has no semantic labels")
        chosen.append((split, int(number)))
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        raise SystemExit("nothing selected: use --all, --train-blocks/--val-blocks or --block")

    selections = {
        key: release.select(layers=LAYERS, splits=[key[0]], scene_ids=blocks[key]) for key in chosen
    }
    total = sum(s.size_bytes for s in selections.values()) / 1e9
    scenes = sum(len(blocks[key]) for key in chosen)
    print(f"{len(chosen)} blocks, {scenes} labelled scenes, {total:.1f} GB to download")
    if args.dry_run:
        for key in chosen:
            print(f"  {key[0]}:{key[1]:<4} {len(blocks[key]):3d} scenes {selections[key].size_bytes / 1e9:6.1f} GB")
        return

    for number, key in enumerate(chosen, 1):
        split, block = key
        done = args.out / split / f".block-{block:06d}.done"
        if done.is_file():
            print(f"[{number}/{len(chosen)}] {split}:{block} already converted")
            continue
        print(f"[{number}/{len(chosen)}] {split}:{block} downloading {selections[key].size_bytes / 1e9:.1f} GB", flush=True)
        folder = args.work / f"{split}-block-{block:06d}"
        loader = FZIAURADownloader(folder, revision=args.revision)
        loader.fetch_metadata()
        selection = loader.select(layers=LAYERS, splits=[split], scene_ids=blocks[key])
        loader.download(selection)
        loader.extract(selection, jobs=args.workers, verify=True)
        frames = convert_root(folder, split, args.out, args.workers, set(blocks[key]))
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text(f"{args.revision} {frames} frames\n")
        shutil.rmtree(folder)
        print(f"  {frames} frames converted, temporary files deleted", flush=True)


if __name__ == "__main__":
    main()
