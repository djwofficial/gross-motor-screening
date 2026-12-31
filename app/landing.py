"""Long jump, questions 3.3, 3.4, 3.6, 3.7 and 3.8 of the observation sheet, for one camera in FRONT of
the child.

    measure(points, t, side) -> dict | None  the numbers below; None without a jump to look at
    chances(points, t, side) -> dict         the chance of YES per question; None without a jump

side is the longer side of the picture in pixels: a child who stands far away moves less in it
(features.distance). Without it nearer is not corrected.

    3.3 both feet took off together  off_uneven, off_gap_s, air_s
    3.4 both feet landed together    on_uneven, apart_after, air_s
    3.6 stayed balanced after it     on_gap_s, away_after, hands_low
    3.7 jumped half a body or more   nearer, arm_range, dx
    3.8 more than one jump           jumps, second_rise, jump_size

Own measures, of the longest jump of features.clues.timeline, in torso lengths and seconds:
    off_uneven   how much one foot is higher than the other around the take-off, against how they stood
    off_gap_s    time between the two feet getting FAR from where they stood
    on_uneven    how much further one foot is from its landing place than the other around the landing
    on_gap_s     time between the two feet getting within FAR of their landing places for good
    apart_after  one foot higher than the other in the picture after the landing (one in front)
    away_after   how far a foot goes away in the 1.5 s after the landing: a step; needs SEEN_S of it
    nearer       how far the feet come down in the picture: a jump toward the camera
    jumps        how often both feet rise together by RISE or more
    second_rise  how far the hips rise in the second longest jump, 0 without one
The others are clues of features.clues.

WEIGHTS (first the constant) were learned on group B, camera 1, the front camera, by
`python scripts/experiments/questions/key_rules.py` (2026-12-23), which also says how often they are right on children
left out. The key holds one answer per question for all 366 jumps: the team's answers, Claude's blind look at
stick figures from three cameras (a second, closer look where the first, the team and the cameras
disagreed), and the same movement measured in 3D. For 3.3 and 3.4 a NO is rare, so it counts more than
a YES (NO_COUNTS there): a foot that came late should rather be asked about than missed.
An observation is not a score.
"""

from __future__ import annotations

import warnings

import numpy as np

from app.observe import NOT_MEASURED
from app.swing import _steady
from common import body25 as b
from common.geometry import normalize
from features.clues import compute, timeline
from features.distance import factor

FEET = [b.R_ANKLE, b.R_HEEL, b.R_BIG_TOE, b.L_ANKLE, b.L_HEEL, b.L_BIG_TOE]
FAR = 0.15  # a foot this far from its place has left it
RISE = 0.08  # both feet rise together at least this much: a jump
EPS_S = 1e-6
SEEN_S = 0.9  # less than this after the landing does not show whether the child stays in balance
NEEDS = {
    "3.3": ("off_uneven", "off_gap_s", "air_s"),
    "3.4": ("on_uneven", "apart_after", "air_s"),
    "3.6": ("on_gap_s", "away_after", "hands_low"),
    "3.7": ("nearer", "arm_range", "dx"),
    "3.8": ("jumps", "second_rise", "jump_size"),
}
WEIGHTS = {
    "3.3": (0.9874, -4.3360, -6.0542, 11.3677),
    "3.4": (1.1278, -3.5773, -7.0017, 10.3488),
    "3.6": (1.3726, -6.5229, -2.2723, 0.5569),
    "3.7": (-3.3600, 2.9270, 1.0764, 1.0596),
    "3.8": (-4.6881, 1.6425, 3.8333, -0.2564),
}


def _jump(feet: np.ndarray, points: np.ndarray, t: np.ndarray) -> tuple[float, float] | None:
    """(take-off, landing) in seconds of the jump in which the feet move the furthest."""
    middle, best = np.nanmean(feet, axis=(1, 2)), None
    for e in timeline(3, points, t):
        if e["state"] != "air":
            continue
        i = max(int(np.searchsorted(t, e["start_s"])) - 1, 0)
        j = min(int(np.searchsorted(t, e["end_s"])), len(t) - 1)
        size = float(np.linalg.norm(middle[j] - middle[i]))
        if np.isfinite(size) and (best is None or size > best[0]):
            best = (size, e["start_s"], e["end_s"])
    return None if best is None else best[1:]


def _part(t: np.ndarray, start: float, end: float) -> np.ndarray:
    return (t >= start - EPS_S) & (t <= end + EPS_S)


def _rises(feet: np.ndarray, hips: np.ndarray, points: np.ndarray, t: np.ndarray) -> dict:
    """How many jumps there are, and how high the hips go in the second longest one."""
    ankles, seen = feet[:, :, 0], []
    for e in timeline(3, points, t):
        if e["state"] != "air":
            continue
        i = max(int(np.searchsorted(t, e["start_s"])) - 2, 0)
        j = min(int(np.searchsorted(t, e["end_s"])) + 2, len(t) - 1)
        s = t[i : j + 1]

        def over(y: np.ndarray, i=i, j=j, s=s) -> np.ndarray:  # above the line from start to end
            return y[i : j + 1] - np.interp(s, [t[i], t[j]], [y[i], y[j]])

        both = np.minimum(over(ankles[:, 0, 1]), over(ankles[:, 1, 1]))
        way = float(np.linalg.norm(ankles[j].mean(axis=0) - ankles[i].mean(axis=0)))
        seen.append((way, float(np.nanmax(both)), float(np.nanmax(over(hips)))))
    seen.sort(key=lambda x: -x[0])
    return {
        "jumps": sum(rise >= RISE for _, rise, _ in seen),
        "second_rise": seen[1][2] if len(seen) > 1 else 0.0,
    }


def _apart(when: list[float], longest: float) -> float:
    """Seconds between two feet; one that never did it counts as `longest` later, both never as 0."""
    found = [w for w in when if np.isfinite(w)]
    return abs(when[0] - when[1]) if len(found) == 2 else longest * len(found)


def measure(
    points: np.ndarray, t: np.ndarray, side: float | None = None
) -> dict[str, float] | None:
    """Every number of NEEDS (NaN when it can't be measured), None without a jump."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without a foot give NaN
        try:
            q = normalize(points)[..., :2]
        except ValueError:  # no torso in the attempt
            return None
        feet = _steady(q[:, FEET], t).reshape(len(t), 2, 3, 2)
        hips = _steady(q[:, [b.MID_HIP]], t)[:, 0, 1]
        jump = _jump(feet, points, t)
        if jump is None:
            return None
        off, land = jump
        stood = np.nanmedian(feet[_part(t, off - 0.7, off - 0.25)], axis=0)
        first = np.nanmedian(feet[_part(t, off - 0.6, off - 0.05)], axis=0)
        landed = np.nanmedian(feet[_part(t, land + 0.1, land + 0.6)], axis=0)
        away_off = np.nanmean(np.linalg.norm(feet - stood, axis=3), axis=2)
        away_on = np.nanmean(np.linalg.norm(feet - landed, axis=3), axis=2)
        left, back = [], []
        for foot in (0, 1):
            gone = np.flatnonzero(_part(t, off - 0.5, land) & (away_off[:, foot] > FAR))
            left.append(t[gone[0]] if len(gone) else np.nan)
            far = np.flatnonzero(_part(t, off, land + 0.4) & (away_on[:, foot] > FAR))
            back.append(t[far[-1]] if len(far) else np.nan)
        near_off, near_on = _part(t, off - 0.27, off + 0.2), _part(t, land - 0.2, land + 0.27)
        height = np.nanmean(feet[:, :, :, 1], axis=2) - np.nanmean(stood[:, :, 1], axis=1)
        after = np.nanmean(feet[_part(t, land + 0.25, land + 1.5)], axis=2)
        way = np.nanpercentile(after, 95, axis=0) - np.nanpercentile(after, 5, axis=0)
        long = t[-1] - land >= SEEN_S - EPS_S and len(after) > 3
        clues = compute(3, points, t)
        out = {
            "off_uneven": np.nanmax(np.abs(height[near_off, 0] - height[near_off, 1])),
            "off_gap_s": _apart(left, 0.3),
            "on_uneven": np.nanmax(np.abs(away_on[near_on, 0] - away_on[near_on, 1])),
            "on_gap_s": _apart(back, 0.3),
            "apart_after": abs(np.nanmean((landed[0] - landed[1])[:, 1])),
            "away_after": np.nanmax(np.linalg.norm(way, axis=1)) if long else np.nan,
            "nearer": np.nanmean((first - landed)[..., 1]) * factor(points, t, side),
            **_rises(feet, hips, points, t),
            **{k: clues[k] for k in ("air_s", "arm_range", "dx", "hands_low", "jump_size")},
        }
    return {k: float(v) if v != NOT_MEASURED else np.nan for k, v in out.items()}


def chances(
    points: np.ndarray, t: np.ndarray, side: float | None = None
) -> dict[str, float | None]:
    seen = measure(points, t, side)
    if seen is None:
        return dict.fromkeys(NEEDS)
    odds = {q: w[0] + np.dot(w[1:], [seen[k] for k in NEEDS[q]]) for q, w in WEIGHTS.items()}
    return {q: float(1 / (1 + np.exp(-v))) if np.isfinite(v) else None for q, v in odds.items()}
