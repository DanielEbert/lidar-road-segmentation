"""Build a 3D viewer page for converted frames, with camera photos if wanted.

    python -m lidar_road.view3d --root data/aura --cameras                     # 30 frames, evenly spread
    python -m lidar_road.view3d --root data/aura --cameras --frame SCENE/TIME  # exactly this frame

Then open review/viewer/index.html in a browser. It needs no server and no internet.
"""

import argparse
import base64
import json
import shutil
from pathlib import Path

import numpy as np

from .labels import AURA_CLASSES, IGNORE, to_target
from .preprocess import EGO_BOX, SENSORS
from .report import load_entries

SCALE = 0.0025  # metres per step of the stored 16-bit coordinates (up to 81 m)


def export(number, folder, out):
    """Write one frame; return its entry for the frame list."""
    xyz, raw, sensor = (np.load(folder / f"{k}.npy") for k in ("coord", "segment", "sensor"))
    # Same order as LABELS in viewer.html: road, flat, object, not used.
    target = to_target(raw)
    label = np.where(target == IGNORE, 3, target).astype(np.uint8)
    packed = b"".join([
        np.round(xyz / SCALE).astype("<i2").tobytes(),
        raw.astype(np.uint8).tobytes(), sensor.astype(np.uint8).tobytes(), label.tobytes(),
    ])
    # A script instead of a binary file: browsers do not let local pages read files.
    (out / "frames" / f"{number}.js").write_text(f'frameData({number},"{base64.b64encode(packed).decode()}")')
    cameras = {}
    if (folder / "cameras" / "calibration.json").is_file():
        cameras = json.loads((folder / "cameras" / "calibration.json").read_text())
        shutil.copytree(folder / "cameras", out / "cameras" / str(number), ignore=shutil.ignore_patterns("*.json"))
    return dict(number=number, scene=folder.parent.name, frame=folder.name, points=len(xyz), cameras=cameras)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--count", type=int, default=30, help="number of frames, evenly spread")
    p.add_argument("--frame", nargs="+", metavar="SCENE/TIME", help="show exactly these frames instead")
    p.add_argument("--cameras", action="store_true", help="download the photos of these frames (about 5 MB each)")
    p.add_argument("--out", type=Path, default=Path("review/viewer"))
    args = p.parse_args()
    folders = {f"{scene}/{entry['frame']}": args.root / split / scene / entry["frame"]
               for split in args.splits for scene, entry in load_entries(args.root, split)}
    if not folders:
        raise SystemExit(f"no converted frames in {args.root}")
    names = list(folders)
    if args.frame:
        unknown = [name for name in args.frame if name not in folders]
        if unknown:
            raise SystemExit(f"not in {args.root}: {', '.join(unknown)}")
        names = sorted(set(args.frame))
    elif len(names) > args.count:
        names = [names[i] for i in np.linspace(0, len(names) - 1, args.count).round().astype(int)]
    if args.cameras:
        from .cameras import fetch
        fetch([folders[name] for name in names])
    for part in ("frames", "cameras"):
        shutil.rmtree(args.out / part, ignore_errors=True)
    (args.out / "frames").mkdir(parents=True)
    settings = dict(
        frames=[export(number, folders[name], args.out) for number, name in enumerate(names, 1)],
        scale=SCALE, classes=AURA_CLASSES, sensors=SENSORS, egoBox=EGO_BOX,
    )
    page = Path(__file__).with_name("viewer.html").read_text()
    (args.out / "index.html").write_text(page.replace("/*SETTINGS*/null", json.dumps(settings)))
    print(f"{len(names)} frames\nopen {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
