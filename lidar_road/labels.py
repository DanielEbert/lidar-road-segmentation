"""The only place that decides which AURA class counts as what.

Converted data stores the original AURA class IDs. They are mapped to
road/flat/object when a frame is loaded, so changing the lists below needs no
new download or conversion, only a new training.
"""

import numpy as np

AURA_CLASSES = {
    0: "unlabeled", 1: "road", 2: "sidewalk", 3: "parking", 4: "rail track",
    5: "person", 6: "rider", 7: "car", 8: "truck", 9: "bus", 10: "on rails",
    11: "motorcycle", 12: "bicycle", 13: "portable", 14: "caravan",
    15: "trailer", 16: "building", 17: "wall", 18: "fence", 19: "guard rail",
    20: "bridge", 21: "tunnel", 22: "pole", 23: "traffic sign",
    24: "traffic light", 25: "vegetation", 26: "terrain", 27: "noise",
    28: "ground", 29: "dynamic", 30: "static", 31: "ego", 32: "bicyclist",
    33: "motorcyclist", 34: "portable-rider",
}

NAMES = ("road", "flat", "object")
ROAD, FLAT, OBJECT = 0, 1, 2
IGNORE = -1

ROAD_IDS = (1,)
# Flat, but not road. Rail tracks (4) mostly have their own bed beside the road. What matters is road or not road; flat and object are both "not
# road", and mixing them up is harmless. AURA's own class 28 "ground" is often the
# raised side of a curb.
FLAT_IDS = (2, 3, 4, 26, 28)
IGNORE_IDS = (0, 27, 31)
# Everything else is an object.

# People and light vehicles. Few points, so they get their own metric.
VULNERABLE_IDS = (5, 6, 11, 12, 13, 32, 33, 34)

_LUT = np.full(256, IGNORE, dtype=np.int8)
for _id in AURA_CLASSES:
    if _id in ROAD_IDS:
        _LUT[_id] = ROAD
    elif _id in FLAT_IDS:
        _LUT[_id] = FLAT
    elif _id not in IGNORE_IDS:
        _LUT[_id] = OBJECT


def to_target(raw):
    """Map AURA class IDs to ROAD / FLAT / OBJECT / IGNORE. Unknown IDs are ignored."""
    return _LUT[np.asarray(raw, dtype=np.uint8)]
