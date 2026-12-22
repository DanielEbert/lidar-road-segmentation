"""Validation numbers from point counts.

They ask one question: road or not road? Flat called object, or the other way round, is
harmless. People called road hide in a plain IoU, so they get their own number.
"""

import numpy as np

from .labels import AURA_CLASSES, FLAT, NAMES, OBJECT, ROAD, VULNERABLE_IDS, to_target
from .preprocess import MAX_RANGE

RANGES = (0, 5, 10, 15, 20, MAX_RANGE)


def ratio(a, b):
    return float(a / b) if b else float("nan")


def errors(c):
    """Shares of wrong points. c[target, prediction] holds point counts."""
    return dict(
        flat_as_road=ratio(c[FLAT, ROAD], c[FLAT].sum()),
        object_as_road=ratio(c[OBJECT, ROAD], c[OBJECT].sum()),
        road_blocked=ratio(c[ROAD, [FLAT, OBJECT]].sum(), c[ROAD].sum()),
    )


def compute(confusion, per_class):
    """confusion[range, target, prediction] and per_class[AURA class, prediction] hold point counts."""
    total = confusion.sum(0)
    ious = {f"{name}_iou": ratio(total[k, k], total[k].sum() + total[:, k].sum() - total[k, k])
            for k, name in enumerate(NAMES)}
    small = per_class[list(VULNERABLE_IDS)].sum(0)
    ranges = [f"{a}-{b} m" for a, b in zip(RANGES, RANGES[1:])]
    result = dict(
        **ious,
        vulnerable_as_road=ratio(small[ROAD], small.sum()),
        **errors(total),
        by_range={name: errors(confusion[i]) for i, name in enumerate(ranges)},
        wrong_by_class={
            AURA_CLASSES[c]: dict(
                wrong=ratio(per_class[c, [FLAT, OBJECT] if to_target(c) == ROAD else [ROAD]].sum(), per_class[c].sum()),
                points=int(per_class[c].sum()),
            ) for c in AURA_CLASSES if per_class[c].sum()
        },
    )
    # Picks the best checkpoint.
    parts = [result["road_iou"], 1 - result["flat_as_road"], 1 - result["vulnerable_as_road"]]
    parts = [v for v in parts if not np.isnan(v)]
    result["score"] = sum(parts) / len(parts) if parts else 0.0
    return result
