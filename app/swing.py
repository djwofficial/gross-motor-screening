"""Long jump, question 3.swing: do both arms swing during the jump?

    chance(points, t) -> float | None        the chance (0 to 1) that both arms swing, for the card
    reach_late(points, t) -> tuple | None    two of the three numbers it comes from
    measure(points, t) -> dict | None        up, and three older numbers (scripts/experiments/questions/swing_measure.py)

None without a standing jump or with an arm out of sight. One camera is enough. The part that counts
runs from 1.2 s before take-off until the feet land. Of the two arms the one that moves LESS counts:
when that one swings, both do. The direction does not matter (Daryn, 2026-12-21).

    reach  the two places of the hand, seen from its own shoulder, that are the furthest apart, in arm
           lengths: a body that sinks, leans or flies with hanging arms is no swing
    late   the two places of the hand, seen from the hips, that are the furthest apart from 0.35 s
           before take-off, in torso lengths: a swing long before the jump counts less
    up     how far the hand goes up and down against its own shoulder, in torso lengths

The chance comes from the logarithms of the three. Freya answered 30 jumps and said No only 6 times, too few
to learn where "still" ends. So WEIGHTS were learned from the key of the jumps of group B (Claude's
look at stick figures from three cameras, blind, and the way of the arms in 3D), and Freya's answers are the
test: `python scripts/experiments/questions/key_rules.py`, 2026-12-23. Numbers: app/observe.py.

The hands start to move faster about 0.6 s before take-off (mean of 324 group B jumps), so 1.2 s holds
the whole swing. The jump is the one that app/knees.py finds. An observation says what was seen. It is
not a score and never says that a child failed.

The numbers of measure(), in torso lengths: far as reach, quick the longest way of the hand within a
third of a second, up how far it goes up and down, elbow the same as far for the elbow.
"""

from __future__ import annotations

import warnings

import numpy as np

from app.knees import EPS_S, GAP_S, NEAR_S, _steady_legs, _takeoff
from common import body25 as b
from common.geometry import normalize
from features.clues import timeline

BEFORE_S = 1.2
LATE_S = 0.35
ARM_SHARE = 90  # the arm is as long as in this percentile of the frames (shorter = seen end on)
LEAST = 0.05  # added before the logarithm
# the start, then one weight for the logarithm of reach, late and up
WEIGHTS = (3.3135, 1.2717, 1.5772, 0.8657)
QUICK_S = 1 / 3
SEEN_LEAST = 0.7  # share of the frames in which both arms must be found
FOUND = 0.05  # lowest point score; the usual 0.1 loses a hand at the top of a clear swing
NAMES = ("far", "quick", "up", "elbow")
ARMS = [[b.R_SHOULDER, b.R_ELBOW, b.R_WRIST], [b.L_SHOULDER, b.L_ELBOW, b.L_WRIST]]


def _steady(xy: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Short gaps filled, single bad frames removed (the same way as for the legs)."""
    flat = xy.reshape(len(t), -1).copy()
    for x in flat.T:
        found = np.flatnonzero(np.isfinite(x))
        for i, j in zip(found, found[1:], strict=False):
            if j > i + 1 and t[j] - t[i] <= GAP_S + EPS_S:
                x[i + 1 : j] = np.interp(t[i + 1 : j], [t[i], t[j]], [x[i], x[j]])
    near = np.abs(t[:, None] - t) <= NEAR_S
    return np.stack([np.nanmedian(flat[k], axis=0) for k in near]).reshape(xy.shape)


def jump(points: np.ndarray, t: np.ndarray) -> tuple[float, float] | None:
    """(take-off, landing) in seconds of the longest standing jump that this camera sees."""
    a = _takeoff(_steady_legs(points, t), points, t)
    if a is None:
        return None
    ends = [
        e["end_s"]
        for e in timeline(3, points, t)
        if e["state"] == "air" and max(int(np.searchsorted(t, e["start_s"])) - 1, 0) == a
    ]
    return (float(t[a]), float(ends[0])) if ends else None


def _furthest(way: np.ndarray) -> float:
    return float(np.linalg.norm(way[:, None] - way[None], axis=2).max())


def measure(points: np.ndarray, t: np.ndarray) -> dict[str, float] | None:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without an arm give NaN
        try:
            when = jump(points, t)
            arms = _steady(normalize(points, FOUND)[:, ARMS, :2], t)
        except ValueError:  # no torso in the attempt
            return None
        if when is None:
            return None
        part = (t >= when[0] - BEFORE_S - EPS_S) & (t <= when[1] + EPS_S)
        arms, t = arms[part], t[part]
        each = []
        for side in (0, 1):
            hand, elbow = (arms[:, side, k] - arms[:, side, 0] for k in (2, 1))
            ok = np.isfinite(hand).all(axis=1) & np.isfinite(elbow).all(axis=1)
            if ok.mean() < SEEN_LEAST:
                return None
            hand, elbow, s = hand[ok], elbow[ok], t[ok]
            near = np.abs(s[:, None] - s) <= QUICK_S + EPS_S
            step = np.linalg.norm(hand[:, None] - hand[None], axis=2)
            each.append(
                (_furthest(hand), step[near].max(), np.ptp(hand[:, 1]), _furthest(elbow)),
            )
        return dict(zip(NAMES, np.min(each, axis=0).astype(float).tolist(), strict=True))


def reach_late(points: np.ndarray, t: np.ndarray) -> tuple[float, float] | None:
    """(reach in arm lengths, late in torso lengths) of the arm that moves less, or None."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without an arm give NaN
        try:
            when = jump(points, t)
            body = _steady(normalize(points, FOUND)[..., :2], t)
        except ValueError:  # no torso in the attempt
            return None
        if when is None:
            return None
        part = (t >= when[0] - BEFORE_S - EPS_S) & (t <= when[1] + EPS_S)
        body, t = body[part], t[part]
        each = []
        for arm in ARMS:
            ok = np.isfinite(body[:, [*arm, b.MID_HIP]]).all(axis=(1, 2))
            if ok.mean() < SEEN_LEAST:
                return None
            shoulder, elbow, hand = (body[ok, k] for k in arm)
            upper, fore = (
                np.linalg.norm(elbow - shoulder, axis=1),
                np.linalg.norm(hand - elbow, axis=1),
            )
            late = t[ok] >= when[0] - LATE_S - EPS_S
            if not late.any():
                return None
            length = np.percentile(upper + fore, ARM_SHARE)
            each.append(
                (_furthest(hand - shoulder) / length, _furthest((hand - body[ok, b.MID_HIP])[late]))
            )
    reach, late_way = np.min(each, axis=0)
    return float(reach), float(late_way)


def numbers(points: np.ndarray, t: np.ndarray) -> np.ndarray | None:
    """The logarithms of reach, late and up, or None."""
    first, second = reach_late(points, t), measure(points, t)
    if first is None or second is None:
        return None
    return np.log(np.array([*first, second["up"]]) + LEAST)


def chance(points: np.ndarray, t: np.ndarray) -> float | None:
    """The chance that both arms swing during the jump, or None."""
    seen = numbers(points, t)
    return None if seen is None else float(1 / (1 + np.exp(-(WEIGHTS[0] + seen @ WEIGHTS[1:]))))
