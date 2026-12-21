"""Geometry shared by conversion and inference. Keep both identical."""

import numpy as np

# The four roof-corner Ousters. The order defines the stored sensor index.
SENSORS = ("front_left", "front_right", "rear_left", "rear_right")

# base_link: x forward, y left, z up, z = 0 at road level.
# (x_min, y_min, z_min, x_max, y_max, z_max) in metres.
POINT_RANGE = (-75.0, -75.0, -10.0, 75.0, 75.0, 20.0)

# The recording car itself. Points inside are removed without using labels,
# because labels do not exist at inference. Adapt this for your own vehicle.
EGO_BOX = (-2.2, -1.1, -0.5, 3.6, 1.1, 2.0)


def inside(xyz, box):
    lo, hi = np.asarray(box[:3]), np.asarray(box[3:])
    return np.all((xyz >= lo) & (xyz <= hi), axis=1)


def valid_mask(xyz, point_range=POINT_RANGE, ego_box=EGO_BOX):
    """Points the model should see: finite, in range, not on the vehicle."""
    keep = np.isfinite(xyz).all(axis=1) & inside(xyz, point_range)
    if ego_box is not None:
        keep &= ~inside(xyz, ego_box)
    return keep


def reflectivity_to_uint8(values):
    return np.clip(np.nan_to_num(values), 0, 255).astype(np.uint8)
