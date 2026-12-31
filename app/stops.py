"""Questions 2.2 and 2.3 of the observation sheet (hop on one leg).

    measure(points, t) -> dict | None   the numbers below; None with fewer than two hops
    chances(points, t) -> dict          {"2.2": chance, "2.3": chance} that the answer is YES, or None

2.2 "Raised foot touched the floor" (Marty: Never = NO; Once, Twice or more = YES), counted only
between the first and the last hop. 2.3 "Stopped between hops" (the child visibly stops and then hops
again; one smooth run of hops is Never). With fewer than two hops nothing lies between hops, so both
are not measured.

One camera is enough. Between the first and the last hop of the timeline of features.clues:
    slow_s   the longest time the hips move up or down slower than SLOW torso lengths per second
    calm_s   the same, slower than CALM
    foot_up  how high the ankle of the raised foot is above the floor when it is lowest (5% point),
             torso lengths; the floor is the lowest ankle within a second
    switch   1 when the child goes on hopping on the other leg: then the raised foot came down
2.2 also takes the touch-downs that features.clues counts.

Learned and tested on the front camera of group B, like our webcam. 2.3 by
`python scripts/experiments/questions/stops_rule.py <result_marty.json>` (2026-12-22) from Marty's answers; 2.2 by
`python scripts/experiments/questions/key_rules.py` (2026-12-23) from the key of the hop clips, with Marty's answers
as the test. Both print WEIGHTS and how often the app was right on children it did not see. The measures
were chosen with the answers in view, so those numbers are a little too good. An observation says what was seen. It is not a score
and never says that a child failed.
"""

from __future__ import annotations

import warnings

import numpy as np

from app.one_leg import _near_median, filled
from common import body25 as b
from common.geometry import normalize
from features.clues import (
    FLOOR_WIN_S,
    HOP_LIFT,
    HOP_SEP_S,
    _hop_frames,
    _rolling_min,
    _smooth,
    compute,
    timeline,
)

SLOW, CALM = 0.6, 0.4  # torso lengths per second
HIP_SMOOTH_S = 0.1  # the hip height, and once more its speed
NEAR_S = 1 / 30  # the middle value of the frames this close removes a single bad frame
SMALL_BOUNCE, SMALL_LIFT = 0.08, 0.2  # a hop for `switch`; a little less than HOP_BOUNCE, HOP_LIFT
NEEDS = {"2.2": ("slow_s", "touchdowns", "switch"), "2.3": ("calm_s", "foot_up")}
# first number: the start; then one weight per measure of NEEDS
WEIGHTS = {"2.2": (-1.7044, 0.9664, 1.5989, 1.2095), "2.3": (1.8064, 3.0753, -6.2530)}


def _longest(mask: np.ndarray, t: np.ndarray) -> float:
    """Seconds of the longest stretch of True."""
    best, start = 0.0, None
    for i, on in enumerate(mask):
        if on:
            start = i if start is None else start
            best = max(best, float(t[i] - t[start]))
        else:
            start = None
    return best


def _ankle(q: np.ndarray, t: np.ndarray, ankle: int, heel: int) -> np.ndarray:
    """Ankle height (T,); the heel stands in when the ankle is missing."""
    y = np.where(np.isnan(q[:, ankle, 1]), q[:, heel, 1], q[:, ankle, 1])
    return _near_median(filled(y[:, None], t), t, NEAR_S)[:, 0]


def switched(q: np.ndarray, t: np.ndarray, right: np.ndarray, left: np.ndarray) -> bool:
    """Does the child hop on one leg and then on the other?"""
    _on, _missing, gap, fast = _hop_frames(q, t)
    tops: list[int] = []
    for i in range(1, len(t) - 1):
        top = fast[i] >= fast[i - 1] and fast[i] > fast[i + 1] and fast[i] > SMALL_BOUNCE
        if not top or gap[i] < SMALL_LIFT:
            continue
        if tops and t[i] - t[tops[-1]] < HOP_SEP_S:
            if fast[i] > fast[tops[-1]]:
                tops[-1] = i
        else:
            tops.append(i)
    return len({bool(right[i] > left[i]) for i in tops}) == 2


def measure(points: np.ndarray, t: np.ndarray) -> dict[str, float] | None:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            q = normalize(points)
        except ValueError:  # no torso in the try
            return None
        hops = [e for e in timeline(2, points, t) if e["state"] == "hop"]
        if len(hops) < 2:
            return None
        right = _ankle(q, t, b.R_ANKLE, b.R_HEEL)
        left = _ankle(q, t, b.L_ANKLE, b.L_HEEL)
        hip = filled(q[:, b.MID_HIP, 1:2], t)[:, 0]
        if not (np.isfinite(right).all() and np.isfinite(left).all() and np.isfinite(hip).all()):
            return None
        part = (t >= hops[0]["start_s"]) & (t <= hops[-1]["end_s"])
        # the raised foot is the one that is clearly up most of the time
        raised = (
            right if (right - left > HOP_LIFT).sum() >= (left - right > HOP_LIFT).sum() else left
        )
        up = (raised - _rolling_min(np.minimum(right, left), t, FLOOR_WIN_S))[part]
        clear = np.flatnonzero(up >= HOP_LIFT)
        if len(clear) < 2:
            clear = np.flatnonzero(up >= 0.6 * up.max())
        up = up[
            clear[0] : clear[-1] + 1
        ]  # lifting it at the start and coming down at the end is no touch
        speed = _smooth(np.abs(np.gradient(_smooth(hip, t, HIP_SMOOTH_S), t)), t, HIP_SMOOTH_S)[
            part
        ]
        return {
            "slow_s": _longest(speed < SLOW, t[part]),
            "calm_s": _longest(speed < CALM, t[part]),
            "foot_up": float(np.percentile(up, 5)),
            "touchdowns": compute(2, points, t)["touchdowns"],
            "switch": float(switched(q, t, right, left)),
        }


def chances(points: np.ndarray, t: np.ndarray) -> dict[str, float | None]:
    seen = measure(points, t)
    if seen is None:
        return dict.fromkeys(NEEDS)
    out = {}
    for q, names in NEEDS.items():
        first, *w = WEIGHTS[q]
        z = first + sum(a * seen[n] for a, n in zip(w, names, strict=True))
        out[q] = float(1 / (1 + np.exp(-z)))
    return out
