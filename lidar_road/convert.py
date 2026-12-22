"""Turn AURA scenes into one folder of .npy files per keyframe.

<out>/<split>/<scene>/<timestamp_ns>/
    coord.npy     float32 (N, 3)  xyz in base_link
    strength.npy  uint8   (N,)    reflectivity 0-255
    segment.npy   uint8   (N,)    original AURA class ID
    sensor.npy    uint8   (N,)    index into preprocess.SENSORS
<out>/<split>/<scene>/index.json  written last, so it marks a finished scene;
                                also lists the frames that were skipped, and why
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from fzi_aura.geometry import transform_matrix

from .labels import AURA_CLASSES
from .preprocess import EGO_BOX, SENSORS, inside, reflectivity_to_uint8, valid_mask
from .vehicle import motion_compensate, to_vehicle


MAX_POSE_GAP = 0.25  # seconds


class BadFrame(ValueError):
    """This frame cannot be converted. It is skipped; the rest of the scene is fine."""


def ego_motion(poses, timestamp_ns):
    """(speed m/s, yaw rate rad/s) over the 0.1 s before a frame.
    Falls back to the 0.1 s after it if there is no pose shortly before.

    poses: {timestamp_ns: 4x4 odom_from_vehicle} of the whole scene. Looked up by time on
    purpose: the SDK's frame.index counts filtered frames, not samples of the scene.
    """
    times = sorted(poses)
    i = times.index(timestamp_ns)
    neighbours = times[max(0, i - 1):i] + times[i + 1:i + 2]
    close = [t for t in neighbours if abs(t - timestamp_ns) <= MAX_POSE_GAP * 1e9]
    if not close:
        raise BadFrame(f"no other ego pose within {MAX_POSE_GAP} s")
    other = close[0]
    dt = (other - timestamp_ns) / 1e9
    relative = np.linalg.inv(poses[timestamp_ns]) @ poses[other]
    return relative[0, 3] / dt, np.arctan2(relative[1, 0], relative[0, 0]) / dt


def sweep_start_ns(path):
    """Raw files are named <seconds>_<nanoseconds>.pcd after the start of the sweep.
    (The SDK's cloud.timestamp_ns is the frame time, not the sweep start.)"""
    seconds, nanoseconds = Path(path).stem.split("_")
    return int(seconds) * 10**9 + int(nanoseconds)


def fuse_frame(frame, poses):
    """Fuse the four LiDARs of one SDK frame at the frame's timestamp (end of sweep).

    Starts from AURA's raw clouds. In AURA 1.0.2 the published motion-compensated clouds
    stretch the point times of LiDARs that record only part of a turn (front_left covers
    68 ms) to the full sweep. At 13 m/s that shifts points by up to ~35 cm.
    """
    calibration = frame.calibration()
    speed, yaw_rate = ego_motion(poses, frame.timestamp_ns)
    parts = {"coord": [], "strength": [], "segment": [], "sensor": []}
    for index, sensor in enumerate(SENSORS):
        cloud, labels = frame.load_lidar_semantic_pair(sensor, stage="raw")
        for class_id, name in (labels.class_names or {}).items():
            if AURA_CLASSES.get(class_id) != name:
                raise ValueError(
                    f"AURA class {class_id} is now {name!r}; update lidar_road/labels.py"
                )
        t = cloud.field("t").astype(np.int64)
        if not len(t):
            raise BadFrame(f"{sensor}: no points")
        dt = (sweep_start_ns(cloud.path) - frame.timestamp_ns + t) / 1e9
        if dt.min() < -0.25 or dt.max() > 0.05:
            raise BadFrame(f"{sensor}: point times {dt.min():.3f}..{dt.max():.3f} s do not fit the frame")
        xyz = to_vehicle(cloud.xyz, calibration.base_from_sensor(f"lidar/{sensor}"))
        # Before motion compensation, which would move points on the car out of the box.
        on_car = inside(xyz, EGO_BOX)
        xyz = motion_compensate(xyz, dt, speed, yaw_rate).astype(np.float32)
        # t = 0 means "time unknown": about 1% of the points, at the two edges of each LiDAR's
        # view. They cannot be motion compensated, so they would end up in the wrong place.
        keep = valid_mask(xyz) & ~on_car & (t > 0)
        parts["coord"].append(xyz[keep])
        parts["strength"].append(reflectivity_to_uint8(cloud.field("reflectivity"))[keep])
        parts["segment"].append(labels.semantic_id[keep].astype(np.uint8))
        parts["sensor"].append(np.full(int(keep.sum()), index, dtype=np.uint8))
    return {name: np.concatenate(values) for name, values in parts.items()}


def convert_scene(scene, scene_dir):
    scene_dir = Path(scene_dir)
    index_path = scene_dir / "index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text())
    frames = scene.frames(
        sample_filter="semantic_lidar",
        require_lidars=list(SENSORS),
        lidar_stage="raw",
        require_semantics_for=list(SENSORS),
    )
    poses = {
        int(s["timestamp_ns"]): transform_matrix(s["ego_pose"]["position"], s["ego_pose"]["orientation_xyzw"])
        for s in scene.load_samples()
    }
    entries, skipped = [], []
    for i in range(len(frames)):
        frame = frames[i]
        name = str(frame.timestamp_ns)
        try:
            data = fuse_frame(frame, poses)
        except BadFrame as error:
            skipped.append({"frame": name, "reason": str(error)})
            continue
        (scene_dir / name).mkdir(parents=True, exist_ok=True)
        for key, value in data.items():
            np.save(scene_dir / name / f"{key}.npy", value)
        entries.append({
            "frame": name,
            "points": len(data["coord"]),
            "class_points": {
                int(k): int(v) for k, v in zip(*np.unique(data["segment"], return_counts=True))
            },
        })
    index = {"scene_id": scene.scene_id, "frames": entries, "skipped": skipped}
    scene_dir.mkdir(parents=True, exist_ok=True)
    temporary = index_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(index))
    os.replace(temporary, index_path)
    return index


def _worker(root, split, position, scene_dir):
    from fzi_aura import FZIAURADataset

    return convert_scene(FZIAURADataset(root, split=split)[position], scene_dir)


def convert_root(root, split, out, workers=4, scene_ids=None):
    """Convert all (or the given) labelled scenes of one extracted SDK root."""
    from fzi_aura import FZIAURADataset

    dataset = FZIAURADataset(root, split=split)
    jobs = []
    for position in range(len(dataset)):
        scene = dataset[position]
        if scene_ids is not None and scene.scene_id not in scene_ids:
            continue
        if not scene.counts.get("semantic_lidar_frames") or not Path(scene.path).is_dir():
            continue
        jobs.append((position, Path(out) / split / Path(scene.path).name))
    frames = 0
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_worker, str(root), split, p, str(d)): d for p, d in jobs}
        for future in as_completed(futures):
            index = future.result()
            frames += len(index["frames"])
            print(f"  {futures[future].name}: {len(index['frames'])} frames", flush=True)
            for entry in index.get("skipped", []):
                print(f"    skipped {entry['frame']}: {entry['reason']}", flush=True)
    return frames
