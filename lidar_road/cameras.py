"""Fetch the camera photos of single converted frames, for the 3D viewer.

AURA's archives are plain .tar files, so we can read the file list and only download
the photos we need, instead of several GB per block.
"""

import http.client
import io
import json
import re
import tarfile
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from fzi_aura.geometry import transform_matrix

from .prepare import REVISION, labelled_blocks

BASE = "https://huggingface.co/{}datasets/fzi-forschungszentrum-informatik/FZI-AURA/{}/" + REVISION + "/chunks/v1.0/"
# Around the car, from the left rear to the right rear.
CAMERAS = ("left_rearward", "left_forward", "front_wide", "front_medium", "front_tele",
           "right_forward", "right_rearward", "rear_wide")
MAX_TIME_GAP = 0.05  # seconds between photo and LiDAR frame


class RemoteFile(io.RawIOBase):
    """Read parts of a file over HTTP."""

    def __init__(self, url, block=4096):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as reply:
            self.url, self.size = urlsplit(reply.geturl()), int(reply.headers["Content-Length"])
        self.block, self.position, self.start, self.data, self.connection = block, 0, 0, b"", None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.size, self.position + count)
        if self.position >= end:
            return b""
        if not (self.start <= self.position and end <= self.start + len(self.data)):
            self.data = self._fetch(self.position, min(self.size, max(end, self.position + self.block)))
            self.start = self.position
        part = self.data[self.position - self.start:end - self.start]
        self.position = end
        return part

    def _fetch(self, start, end):
        for attempt in range(4):
            try:
                if self.connection is None:
                    self.connection = http.client.HTTPSConnection(self.url.netloc, timeout=60)
                self.connection.request("GET", f"{self.url.path}?{self.url.query}",
                                        headers={"Range": f"bytes={start}-{end - 1}"})
                reply = self.connection.getresponse()
                if reply.status != 206:
                    raise OSError(f"HTTP {reply.status} for {self.url.path}")
                data = reply.read()
                if len(data) == end - start:
                    return data
            except (OSError, http.client.HTTPException):
                if attempt == 3:
                    raise
            self.connection = None
        raise OSError(f"incomplete download of {self.url.path}")


def _archive(split, block, layer):
    """Yield (tar, member) for every file of one layer of a block."""
    folder = f"{split}/{layer}/block-{block:06d}"
    with urllib.request.urlopen(BASE.format("api/", "tree") + folder, timeout=60) as reply:
        parts = sorted(x["path"].split("/")[-1] for x in json.load(reply))
    for part in parts:
        with tarfile.open(fileobj=RemoteFile(BASE.format("", "resolve") + f"{folder}/{part}"), mode="r:") as tar:
            for member in tar:
                if member.isfile():
                    yield tar, member


def _projections(calibration):
    """{camera: 3x4 matrix from the vehicle frame to pixels, and the photo size}"""
    result = {}
    for name in CAMERAS:
        sensor = calibration["sensors"][f"camera/{name}"]
        pose = sensor["transform_base_link_from_sensor"]
        camera_from_vehicle = np.linalg.inv(transform_matrix(pose["translation_xyz"], pose["rotation_xyzw"]))
        matrix = np.reshape(sensor["intrinsics"]["P"], (3, 4)) @ camera_from_vehicle
        result[name] = dict(matrix=matrix.ravel().tolist(), width=sensor["intrinsics"]["width"],
                            height=sensor["intrinsics"]["height"])
    return result


def _fetch_block(split, block, folders):
    """Save photos and calibration of the given frame folders, all from one block."""
    scenes = {f.parent.name for f in folders}
    projections = {}
    for tar, member in _archive(split, block, "base_keyframes"):
        scene = member.name.split("/")[1]
        if scene in scenes and member.name.endswith("/calibration.json"):
            projections[scene] = _projections(json.load(tar.extractfile(member)))
            if len(projections) == len(scenes):
                break
    missing = {(f, name) for f in folders for name in CAMERAS}
    for tar, member in _archive(split, block, "camera_keyframes"):
        # scenes/<scene>/camera/<camera>/<seconds>_<nanoseconds>.jpg
        match = re.fullmatch(r"scenes/([^/]+)/camera/([^/]+)/(\d+)_(\d+)\.jpg", member.name)
        if not match:
            continue
        time = int(match[3]) * 10**9 + int(match[4])
        for folder, name in list(missing):
            if (folder.parent.name, name) == match.groups()[:2] and abs(time - int(folder.name)) < MAX_TIME_GAP * 1e9:
                (folder / "cameras").mkdir(exist_ok=True)
                (folder / "cameras" / f"{name}.jpg").write_bytes(tar.extractfile(member).read())
                missing.discard((folder, name))
        if not missing:
            break
    for folder in folders:
        have = {n: p for n, p in projections[folder.parent.name].items() if (folder, n) not in missing}
        (folder / "cameras").mkdir(exist_ok=True)
        (folder / "cameras" / "calibration.json").write_text(json.dumps(have))
    return f"{split}:{block} photos for {len(folders)} frames" + (f", {len(missing)} photos missing" if missing else "")


def fetch(folders):
    """Download photos for <root>/<split>/<scene>/<frame> folders that have none yet."""
    from fzi_aura.download import FZIAURADownloader

    todo = [Path(f) for f in folders if not (Path(f) / "cameras" / "calibration.json").is_file()]
    if not todo:
        return
    with tempfile.TemporaryDirectory() as work:
        release = FZIAURADownloader(Path(work), revision=REVISION)
        release.fetch_metadata()
        # Scene IDs are written "a|1", folders "a_1".
        block_of = {scene.replace("|", "_"): key for key, scenes in labelled_blocks(release).items() for scene in scenes}
    jobs = {}
    for folder in todo:
        jobs.setdefault(block_of[folder.parent.name], []).append(folder)
    print(f"fetching photos for {len(todo)} frames from {len(jobs)} blocks", flush=True)
    with ThreadPoolExecutor(6) as pool:
        for line in pool.map(lambda job: _fetch_block(*job[0], job[1]), jobs.items()):
            print(" ", line, flush=True)
