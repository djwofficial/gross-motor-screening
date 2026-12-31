"""Question 3.1 of the observation sheet, the knees: do both knees bend before the jump?

    chance(points, t) -> float | None     the chance of YES; None without a jump to look at

Measured on the legs, in the last second before the longest jump. One camera is enough, also from
the front: a knee that bends toward the camera looks straight, but the leg still gets shorter in
the picture. An observation says what was seen. It is not a score.

WEIGHTS were learned from Daryn's answers on group B clips. On children the fit did not see it gave
the same answer in 41 of 43 clips with three cameras, and in 37 of 40 with the front camera alone
(37 of 40 and 38 of 41 with a side camera). Always saying YES gives 35 of 43: only 8 answers were
NO. The measures were chosen while looking at the same answers, so this is a little too good.
Source: `python scripts/experiments/questions/knee_rule.py runs/labels/task3_check.json`, 2026-12-21.

Only a standing jump is looked at: the feet are still before it and the hips rise after it. Without
this check it also answered for a child who walks and for a person on a chair (6 of 39 testing-day
videos). STILL_MOST and RISE_LEAST let 95% of the group B front-camera jumps through, each.
Source: the same script with --limits, 2026-12-21.
"""

from __future__ import annotations

import warnings

import numpy as np

from common import body25 as b
from common.geometry import normalize
from features.clues import timeline

BEFORE_S = 1.0  # the part before take-off that is looked at
AFTER_S = 0.3  # the longest leg length may come from here: straight legs in the air
NEAR_S = 0.07  # the middle value of the frames this close removes a single bad frame
GAP_S = 0.2  # a point that is gone no longer than this is filled in
STILL_S, STILL_MOST = 0.5, 0.57  # in this time before a standing jump no foot moves further,
RISE_S, RISE_LEAST = 0.45, 0.13  # and in this time after take-off the hips rise at least so much
EPS_S = 1e-6
LEGS = [[b.R_HIP, b.R_KNEE, b.R_ANKLE], [b.L_HIP, b.L_KNEE, b.L_ANKLE]]
WEIGHTS = (12.151, 13.5188, -0.0246)  # for the three numbers of measure(), in that order
SHIFT = -2.3481


def _steady_legs(points: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(T, 2 legs, hip / knee / ankle, x y) in torso lengths, short gaps filled, outliers removed."""
    xy = normalize(points)[:, LEGS, :2]
    flat = xy.reshape(len(t), -1)
    for x in flat.T:
        found = np.flatnonzero(np.isfinite(x))
        for i, j in zip(found, found[1:], strict=False):
            if j > i + 1 and t[j] - t[i] <= GAP_S + EPS_S:
                x[i + 1 : j] = np.interp(t[i + 1 : j], [t[i], t[j]], [x[i], x[j]])
    near = np.abs(t[:, None] - t) <= NEAR_S
    return np.stack([np.nanmedian(flat[k], axis=0) for k in near]).reshape(xy.shape)


def standing_jump(legs: np.ndarray, t: np.ndarray, a: int) -> tuple[float, float]:
    """How far a foot moves just before frame a and how far the hips rise after it, in torso
    lengths. A step moves a foot before, and a person on a chair does not rise."""
    feet, hips = legs[:, :, 2], legs[:, :, 0, 1].mean(axis=1)
    before = (t >= t[a] - STILL_S - EPS_S) & (t <= t[a] - NEAR_S + EPS_S)
    after = (t >= t[a]) & (t <= t[a] + RISE_S + EPS_S)
    if before.sum() < 2:
        return np.nan, np.nan
    low, high = np.nanpercentile(feet[before], [5, 95], axis=0)
    return float(np.nanmax(high - low)), float(np.nanmax(hips[after]) - hips[a])


def _takeoff(legs: np.ndarray, points: np.ndarray, t: np.ndarray, check=True) -> int | None:
    """The last frame on the floor before the longest standing jump."""
    ankles, best = legs[:, :, 2].mean(axis=1), None
    for e in timeline(3, points, t):
        if e["state"] != "air":
            continue
        start = max(int(np.searchsorted(t, e["start_s"])) - 1, 0)
        end = min(int(np.searchsorted(t, e["end_s"])), len(t) - 1)
        size = float(np.linalg.norm(ankles[end] - ankles[start]))
        if not np.isfinite(size) or (best is not None and size <= best[0]):
            continue
        if check:
            moved, rise = standing_jump(legs, t, start)
            if not (moved <= STILL_MOST and rise >= RISE_LEAST):  # also when one is unknown
                continue
        best = (size, start)
    return None if best is None else best[1]


def measure(points: np.ndarray, t: np.ndarray) -> tuple[float, float, float] | None:
    """Before the jump: how much shorter the legs get (share of their longest length), how far the
    hips sink (the same share), and the smallest angle of both knees together in degrees."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without a leg give NaN
        try:
            legs = _steady_legs(points, t)
        except ValueError:  # no torso in the attempt
            return None
        hip, knee, ankle = legs[:, :, 0], legs[:, :, 1], legs[:, :, 2]
        a = _takeoff(legs, points, t)
        if a is None:
            return None
        whole = t <= t[a] + AFTER_S + EPS_S
        last = (t >= t[a] - BEFORE_S - EPS_S) & (t <= t[a])
        length = np.linalg.norm(hip - ankle, axis=2)
        up = hip.mean(axis=1) - ankle.mean(axis=1)
        thigh, shank = hip - knee, ankle - knee
        cos = (thigh * shank).sum(axis=2)
        cos /= np.linalg.norm(thigh, axis=2) * np.linalg.norm(shank, axis=2)
        angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        shorter = 1 - length / np.nanpercentile(length[whole], 95, axis=0)
        sink = 1 - up[:, 1] / np.nanpercentile(np.linalg.norm(up[whole], axis=1), 95)
        out = (
            float(np.nanpercentile(shorter[last].mean(axis=1), 95)),
            float(np.nanpercentile(sink[last], 95)),
            float(np.nanpercentile(angle[last].mean(axis=1), 5)),
        )
    return out if np.isfinite(out).all() else None


def chance(points: np.ndarray, t: np.ndarray) -> float | None:
    """The chance that the answer is YES (0 to 1), None when it can't be measured."""
    seen = measure(points, t)
    if seen is None:
        return None
    return float(1 / (1 + np.exp(-(np.dot(WEIGHTS, seen) + SHIFT))))
