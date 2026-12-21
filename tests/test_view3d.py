import base64
import json
import sys

import numpy as np

from lidar_road import view3d


def test_viewer_page(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    xyz = np.c_[rng.uniform(-10, 10, (20000, 2)), np.zeros(20000)].astype(np.float32)
    raw = np.where(xyz[:, 1] > 3, 2, 1).astype(np.uint8)
    folder = tmp_path / "data" / "val" / "a" / "1"
    folder.mkdir(parents=True)
    for name, value in dict(coord=xyz, segment=raw, sensor=np.zeros_like(raw)).items():
        np.save(folder / f"{name}.npy", value)
    (folder.parent / "index.json").write_text(json.dumps(dict(frames=[dict(frame="1")])))
    out = tmp_path / "viewer"
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path / "data"), "--out", str(out)])
    view3d.main()

    page = (out / "index.html").read_text()
    settings = json.loads(page.split("const S = ")[1].split(";\n")[0])
    assert [f["points"] for f in settings["frames"]] == [len(xyz)]
    packed = base64.b64decode((out / "frames" / "1.js").read_text().split('"')[1])
    n = len(xyz)
    assert len(packed) == 9 * n
    np.testing.assert_allclose(np.frombuffer(packed, "<i2", 3 * n).reshape(-1, 3) * view3d.SCALE, xyz, atol=0.0013)
    np.testing.assert_array_equal(np.frombuffer(packed, "u1", n, 8 * n), raw == 2)  # sidewalk is flat (1)
