"""Questions 1.1 to 1.5 of the observation sheet (stand on one leg). 1.3 and 1.5 were learned from
Louise's answers and 1.4 from Theresia's; 1.1 and 1.2 are a time and a count.

    lifts(points, t) -> list | None         every stretch with one foot up: (from s, to s, raised foot)
    foot_up_s(points, t) -> float | None    1.1: the longest of them, in seconds
    foot_downs(points, t) -> float | None   1.2: how often the foot came down and one went up again
    foot_moved(points, t) -> float | None   1.3: the chance that the standing foot slid, shuffled or
                                            hopped; None without a stretch on one foot
    arm_travel(points, t) -> float | None   1.4: how fast the hands travel against their shoulders
                                            while the child stands on one foot, torso lengths per
                                            second; None without a stretch on one foot or the arms
    lean_off(points, t) -> float | None     1.5: how far the upper body tips away from its usual
                                            lean, in degrees; None without a stretch on one foot

One camera is enough, also from the front: the numbers below were learned on camera 2 of group B,
which stands at 45 degrees; from the front (camera 1) they hold too (front_rules.py). Both look at the try until AFTER_S after the last lift,
so a child who walks off afterwards does not count.

1.1 "Foot up for 3 s or more", 1.2 "Raised foot touched the floor". features.clues counts a foot as up
while the two ankles differ in height. On a real camera that is not enough: a foot that is raised behind
the standing leg is hidden, and the pose model then draws it on top of the standing foot, as if it had
come down (4 of the team's 9 clips of 2026-11-15: 0.5 to 1.0 s instead of 3 to 4 s). It shows: the ankles
lie closer together than two feet can stand, and the pose model is less sure of them. Such a foot is
still up. When the other foot takes over, the time starts again. features.clues.one_foot finds the
stretches; the score of task 1 uses the same ones. How often 1.1 and 1.2 are right is in app/observe.py, from
`python scripts/experiments/questions/foot_up_rule.py`, 2026-12-23.

1.3 "Standing foot moved" (Louise: Stays in place = NO; Slides or shuffles, Hops = YES). Three
numbers: how far a point of the standing foot (big toe, small toe or heel, the one that gets
furthest) gets from where it stood when the other foot went up, in torso lengths; how far the line
from heel to big toe gets from its first place (a turn of the foot: one end moves, the other one
stays); and the wobble time of features.clues, in seconds. Many slides are such turns, and the
middle of the foot hardly moves then (Louise's rounds 1-7, 2026-12-21). On children the fit did
not see it gave her answer in 85 of 93 clips (always YES: 50). Fitted on her rounds 1-7 only, it
gave her answer in 26 of 28 clips of rounds 8-10. The measures were chosen while looking at rounds
1-7, so the first number is a little too good. At 15 and 10 frames per second 97% and 98% of its
answers stay the same.

1.5 "Body clearly tipped" (Louise: Stays upright, Small wobble = NO; Clearly tips = YES): the line
from mid-hip to neck, how far it tips away from its usual direction (98% point), in degrees. With
the limit in app/observe.py it gave her answer in 40 of 46 clips on children it did not see
(always NO: 33). At 15 and 10 frames per second 100% and 98% of its answers stay the same.

1.4 "Arms waved to keep balance" (Theresia: Still, Small moves = NO; Big, repeated moves = YES):
the path of each hand against its own shoulder, smoothed, per second of the stand, the mean of the two
hands. Its limit and how often it gave her answer are in app/observe.py, from
`python scripts/experiments/questions/arms_legs_rule.py <result_theresia.json>`.

Source of WEIGHTS, MEAN, SCALE, SHIFT and of the 1.5 row in app/observe.py:
`python scripts/experiments/questions/one_leg_rule.py <result_louise.json>`, 2026-12-21; how often the app
then gives Louise's answer is in that script's output and in app/observe.py. An observation says
what was seen. It is not a score and never says that a child failed.
"""

from __future__ import annotations

import warnings

import numpy as np

from common import body25 as b
from common.geometry import normalize
from features.clues import ONE_FOOT_GAP, _near_median, lifts, timeline

ON_ONE_FOOT = ("steady", "wobble")  # the timeline states of features.clues for one foot
STEP_S = 0.5  # a shorter stretch on one foot is a step and does not start the stand (as on the
# label pages: scripts/experiments/label_check/label_check_marks.foot_start), unless there is nothing longer
AFTER_S = 3.0  # the try counts until this long after the last lift. Louise also counted a foot that
# slides while the child comes down: with 1.5 s the app gave her answer in 82 of 93 clips, with 3 s
# in 84, the same as without a limit (scripts/experiments/questions/one_leg_rule.py, 2026-12-21)
RING_S = (0.06, 0.38)  # where the standing foot stood: this part of the first lift (frames 2-11
# at 30 fps, the ring on the label pages)
NEAR_S = 0.07  # the middle value of the frames this close removes a single bad frame
LEAN_NEAR_S = 0.1  # 7 frames at 30 fps: one jittery frame is not a lean
FLOOR = 0.01  # measures are compared as logarithms; below this they all count the same
MIN_FRAMES = 10  # fewer frames with a trunk: no lean
EPS_S = 1e-6
FEET = {"L": [b.L_BIG_TOE, b.L_SMALL_TOE, b.L_HEEL], "R": [b.R_BIG_TOE, b.R_SMALL_TOE, b.R_HEEL]}
ARMS = ((b.R_SHOULDER, b.R_WRIST), (b.L_SHOULDER, b.L_WRIST))
SMOOTH_S = 2 / 30  # the middle value of the frames this close: 5 frames at 30 fps, as the measure
# that matched Theresia's answers was made (research_notes, enhance_features.smooth, 2026-12-22)
STEP_SMOOTH_S = 1 / 30  # and once more over 3 frames before the steps are added up
ARM_MIN_S = 0.5  # the stand counts at least this long for the arms (15 frames, the label pages)
FOUND = 0.7  # a hand found in fewer of the frames of the stand does not count

# 1.3: log of the three measures of measure_foot(), minus MEAN, divided by SCALE, then weighted
MEAN = (-1.9196, -2.2717, -2.0069)
SCALE = (1.2823, 0.9528, 2.2381)
WEIGHTS = (0.9121, 0.949, 0.8145)
SHIFT = 0.3652
# A standing foot that gets this far (torso lengths) moved, whatever the other two numbers say: the
# weights alone call a clean slide without a turn or a wobble NO (made-up clips), and above it 35 of
# Louise's 36 answers were YES (the other one is a stretch of bad points); (35 + 1) / (36 + 2) = 0.95
BIG_MOVE, BIG_MOVE_CHANCE = 0.2, 0.95


def _p(x: np.ndarray, share: float) -> float:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, share)) if len(x) else np.nan


def _height(q: np.ndarray, ankle: int, heel: int) -> np.ndarray:
    """Ankle height (torso lengths, y up); the heel stands in when the ankle is missing."""
    return np.where(np.isnan(q[:, ankle, 1]), q[:, heel, 1], q[:, ankle, 1])


def foot_up_s(points: np.ndarray, t: np.ndarray) -> float | None:
    """1.1: the longest time with the same foot up without a touch, in seconds (0 without a lift)."""
    found = lifts(points, t)
    return None if found is None else max((s1 - s0 for s0, s1, _ in found), default=0.0)


def foot_downs(points: np.ndarray, t: np.ndarray) -> float | None:
    """1.2: how often the raised foot came down and a foot went up again. A child who changes feet
    without standing on both in between is not counted (as Marty answered)."""
    found = lifts(points, t)
    if found is None:
        return None
    return float(
        sum(b0 > a1 + EPS_S for (_, a1, _), (b0, _, _) in zip(found, found[1:], strict=False))
    )


def stand(q: np.ndarray, t: np.ndarray, events: list[dict]) -> tuple[float, float, str] | None:
    """(first lift s, end of the last lift s, standing foot "L"/"R") from the timeline of task 1.

    The standing foot is the one the child stands on longest in all; the stand starts with its
    first stretch of STEP_S or more, or with its longest one when none is that long.
    """
    stretches: list[list[float]] = []
    joined = False
    for e in events:
        on = e["state"] in ON_ONE_FOOT
        if on and joined:
            stretches[-1][1] = e["end_s"]
        elif on:
            stretches.append([e["start_s"], e["end_s"]])
        joined = on
    up = _height(q, b.R_ANKLE, b.R_HEEL) - _height(q, b.L_ANKLE, b.L_HEEL)  # > 0: stands on left
    sides = []
    for s0, s1 in stretches:
        gap = up[(t >= s0) & (t <= s1)]
        gap = np.nanmedian(gap[np.abs(gap) > ONE_FOOT_GAP])  # not while the raised foot is hidden
        sides.append("L" if gap > 0 else "R" if gap < 0 else "")
    time = {
        s: sum(s1 - s0 for (s0, s1), x in zip(stretches, sides, strict=True) if x == s)
        for s in "LR"
    }
    side = "L" if time["L"] >= time["R"] else "R"
    mine = [r for r, x in zip(stretches, sides, strict=True) if x == side]
    if not mine:
        return None
    first = next(
        (s0 for s0, s1 in mine if s1 - s0 >= STEP_S), max(mine, key=lambda r: r[1] - r[0])[0]
    )
    return first, mine[-1][1], side


def measure_foot(points: np.ndarray, t: np.ndarray) -> tuple[float, float, float] | None:
    """(how far the standing foot gets, how far it turns, both in torso lengths, wobble s) or None."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without a foot give NaN
        try:
            q = normalize(points)
        except ValueError:  # no torso in the try
            return None
        events = timeline(1, points, t)
        found = stand(q, t, events)
        if found is None:
            return None
        t0, t1, side = found
        raw = q[:, FEET[side], :2]
        ring = (t >= t0 + RING_S[0] - EPS_S) & (t <= t0 + RING_S[1] + EPS_S)
        spot = np.nanmedian(raw[ring], axis=0)  # (3 points, x y)
        foot = _near_median(raw, t, NEAR_S)
        part = (t >= t0 - EPS_S) & (t <= t1 + AFTER_S + EPS_S)
        moved = np.nanmax(
            [_p(np.linalg.norm(foot[part, i] - spot[i], axis=1), 95) for i in range(3)]
        )
        line = foot[:, 0] - foot[:, 2]  # heel to big toe
        turned = _p(np.linalg.norm(line[part] - (spot[0] - spot[2]), axis=1), 95)
        wobble = sum(e["end_s"] - e["start_s"] for e in events if e["state"] == "wobble")
    out = (float(moved), float(turned), float(wobble))
    return out if np.isfinite(out).all() else None


def filled(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(T, d) with missing frames filled in along the time line (the first and last value held)."""
    out = np.array(x, dtype=np.float64)
    for k in range(out.shape[1]):
        ok = np.isfinite(out[:, k])
        if ok.any():
            out[:, k] = np.interp(t, t[ok], out[ok, k])
    return out


def path_per_s(x: np.ndarray, t: np.ndarray) -> float:
    """How far a point travels per second (its units per second), smoothed so that jitter of the
    body points adds little, at any frame rate."""
    s = _near_median(_near_median(filled(x, t), t, SMOOTH_S), t, STEP_SMOOTH_S)
    seconds = t[-1] - t[0] + (float(np.median(np.diff(t))) if len(t) > 1 else 0.0)
    if seconds <= 0:
        return np.nan
    return float(np.nansum(np.linalg.norm(np.diff(s, axis=0), axis=1)) / seconds)


def arm_travel(points: np.ndarray, t: np.ndarray) -> float | None:
    """1.4: how fast the hands travel against their shoulders during the stand (torso lengths per
    second, the mean of the hands that were found), or None."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            q = normalize(points)
        except ValueError:  # no torso in the try
            return None
        found = stand(q, t, timeline(1, points, t))
        if found is None:
            return None
        part = (t >= found[0] - EPS_S) & (t <= max(found[1], found[0] + ARM_MIN_S) + EPS_S)
        if part.sum() < MIN_FRAMES:
            return None
        hands = []
        for shoulder, wrist in ARMS:
            hand = q[part][:, wrist, :2] - q[part][:, shoulder, :2]
            if np.isfinite(hand).all(axis=1).mean() >= FOUND:
                hands.append(path_per_s(hand, t[part]))
    hands = [h for h in hands if np.isfinite(h)]
    return float(np.mean(hands)) if hands else None


def foot_moved(points: np.ndarray, t: np.ndarray) -> float | None:
    """1.3: the chance (0 to 1) that the standing foot slid, shuffled or hopped; None if unknown."""
    seen = measure_foot(points, t)
    return None if seen is None else chance_of(*seen)


def chance_of(moved: float, turned: float, wobble_s: float) -> float:
    """1.3 from the three numbers of measure_foot()."""
    z = (np.log(np.maximum((moved, turned, wobble_s), FLOOR)) - MEAN) / np.asarray(SCALE)
    chance = float(1 / (1 + np.exp(-(np.dot(WEIGHTS, z) + SHIFT))))
    return max(chance, BIG_MOVE_CHANCE) if moved >= BIG_MOVE else chance


def lean_off(points: np.ndarray, t: np.ndarray) -> float | None:
    """1.5: how far the trunk tips away from its usual direction (98% point, degrees), or None."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            q = normalize(points)
        except ValueError:
            return None
        found = stand(q, t, timeline(1, points, t))
        if found is None:
            return None
        up = q[:, b.NECK, :2] - q[:, b.MID_HIP, :2]
        angle = np.degrees(np.arctan2(up[:, 0], up[:, 1]))  # 0 = upright, y points up
        angle = _near_median(angle[:, None], t, LEAN_NEAR_S)[:, 0]
        a = angle[(t <= found[1] + AFTER_S + EPS_S) & np.isfinite(angle)]
    if len(a) < MIN_FRAMES:
        return None
    return float(np.percentile(np.abs(a - np.median(a)), 98))
