"""Long jump: the same jump moves less in the picture when the child stands further from the camera.

    factor(points, t, side, events) -> float         how much to stretch the way toward the camera
    seen_from_usual(clues, points, t, side, events)   the task 3 clues as if the child stood at the usual
                                                      distance
events is timeline(3, points, t) when the caller has it already.

The child jumps toward the camera. Then the way shows only as feet that come down in the picture and as a
body that grows, and both depend on how far away the child stands. With Z the distance, d the jump and
r = d / (Z - d) the growth, the same jump from the usual distance U gives r * k with
    k = 1 / (U / Z * (1 + r) - r)
Z is measured in body lengths (neck to ankles): the longer side of the picture divided by the length of the
standing body in pixels. That compares cameras only when their lenses see about equally wide: group B's
camera sees very roughly 70 degrees (57 to 89, from its 3D distances), like a usual webcam, but nobody measured
ours. If ours sees 20% wider, 5 instead of 8 testing-day scores go up.

Why (Daryn, 2026-12-23): on group B's front camera, forest trained without the child, the score was lower than the
expert's in 26% of the jumps of children who stood far away and in 13% of those who stood close. Corrected
like this it is 18% for the far ones; macro-F1 0.576 -> 0.589 and kappa 0.559 -> 0.566 on that camera, and of the
60 Bad jumps 75% instead of 76% are still found, 11% instead of 9% are called Perfect
(`python scripts/experiments/questions/jump_distance.py`). On testing day most children stood further away than in group B.
Only a child who stands further away than USUAL is corrected: up close the scores already fitted. The
forest (models/task3_rf.joblib) is not trained again. dx, the way to the side, does not depend on this.
"""

from __future__ import annotations

import warnings

import numpy as np

from common import body25 as b
from common.geometry import normalize, torso_length
from features.clues import _T3_FILL, timeline

USUAL = (
    4.85  # median of group B's front camera: picture width / neck-to-ankle length, both in pixels
)
MOST_AWAY = 1.3  # further away than this many times USUAL counts as this far: group B, where the
# correction was checked, has 90% of its children below 1.27. On testing day most stood further away
MOST_GROWTH = 0.6  # a larger growth than this is a bad point
MOST = 2.0
STAND_S = 0.35  # the standing body is measured until this long before take-off


def _growth(p: np.ndarray, t: np.ndarray, up: float, down: float) -> float:
    """How much bigger the torso looks just after the landing than just before the take-off."""
    torso = np.linalg.norm(p[:, b.NECK, :2] - p[:, b.MID_HIP, :2], axis=1)
    before = np.nanmedian(torso[(t >= up - STAND_S) & (t < up)])
    after = np.nanmedian(torso[(t >= down) & (t <= down + STAND_S)])
    return float(after / before - 1)


def factor(
    points: np.ndarray, t: np.ndarray, side: float | None, events: list[dict] | None = None
) -> float:
    """1.0 at the usual distance or closer, without a jump, or when the picture size is unknown.
    side: the longer side of the picture in pixels."""
    if not side:
        return 1.0
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without a foot give NaN
        try:
            p = normalize(points)
            torso_px = torso_length(points)
        except ValueError:  # no torso in the try
            return 1.0
        events = timeline(3, points, t) if events is None else events
        air = next((e for e in events if e["state"] == "air"), None)
        if air is None:
            return 1.0
        body = p[:, b.NECK, 1] - np.nanmean(p[:, [b.R_ANKLE, b.L_ANKLE], 1], axis=1)
        body = body[(t <= max(air["start_s"] - STAND_S, t[0] + 0.2)) & np.isfinite(body)]
        if len(body) < 3:
            return 1.0
        away = side / (np.percentile(body, 75) * torso_px) / USUAL
        growth = _growth(p, t, air["start_s"], air["end_s"])
    if not np.isfinite(away) or away <= 1:
        return 1.0
    away = min(away, MOST_AWAY)
    growth = min(max(growth, 0.0), MOST_GROWTH) if np.isfinite(growth) else 0.0
    return float(np.clip(1 / ((1 + growth) / away - growth), 1.0, MOST))


def seen_from_usual(
    clues: dict[str, float],
    points: np.ndarray,
    t: np.ndarray,
    side: float | None,
    events: list[dict] | None = None,
) -> dict[str, float]:
    """The task 3 clues with the way toward the camera (dy, scale_gain and that part of the two jump
    sizes) stretched by factor(). Clues that were not measured stay as they are."""
    k = factor(points, t, side, events)
    if k == 1.0:
        return clues
    out = dict(clues)
    for name in ("dy", "scale_gain"):
        if out[name] != _T3_FILL:
            out[name] *= k
    dx = max(out["dx"], 0.0)  # _T3_FILL is negative
    for name in ("jump_size", "best_jump_size"):  # hypot(way to the side, way toward the camera)
        if out[name] > 0:
            aside = min(dx, out[name])
            out[name] = float(np.hypot(aside, k * np.sqrt(out[name] ** 2 - aside**2)))
    return out
