"""Questions 2.4 and 2.5 of the observation sheet (hop on one leg), for one camera in FRONT of the child.

    measure(points, t) -> dict | None   the numbers below; None without a trunk or a hop, NaN what is
                                        not seen
    chances(points, t) -> dict          {"2.4": chance, "2.5": chance} that the answer is YES, or None

2.4 "Arms swung forward to help" (Theresia: Held still, Move but not forward = NO; Swing forward = YES;
her page: "bent arms move forward together with the hops. Flapping sideways is not forward").
2.5 "Free leg swung to help" (Held still, Moves but no swing = NO; Swings = YES; "the raised leg goes
forward and back like a pendulum, together with the hops").

Forward and back can't be seen from the front, so the front camera learned them from the three cameras
of group B together (2026-12-23). In 3D the hands count as forward when they get 0.20 torso lengths in
front of the shoulders, and the raised leg swings when its ankle goes 0.58 torso lengths forward and back
against the hip. These two limits fit Theresia's answers best (23 of 28 and 28 of 38). What the front
camera uses instead, during the hops (from the first take-off to the last landing), in torso lengths:

    hand_high    how high the hands get against the shoulders (95% point), the mean of the arms
    hand_beat    do the hands go up while the body goes up? (correlation, the mean of the arms)
    arms_bent    the middle bend of the elbows in degrees (0 = straight), the mean of the arms
    ankle_side   how much the raised ankle beats sideways against its hip
    shank_way    how much longer and shorter the raised lower leg looks (it shortens when it points at us)
    thigh_way    the same for the thigh
    pause_s      the longest pause between two hops (features.clues): a smooth run swings more

WEIGHTS (first the constant) are from `python scripts/experiments/questions/key_rules.py`, which also says how
often the app was right on children it did not see. An observation says what was seen. It is not a score
and never says that a child failed.
"""

from __future__ import annotations

import warnings

import numpy as np

from app.one_leg import EPS_S, MIN_FRAMES, _near_median, filled
from common import body25 as b
from common.geometry import normalize
from features.clues import _smooth, compute, timeline

HOPS_MIN_S = 1.0  # shorter hops: the whole try counts (30 frames, as when the measure was made)
NEAR_S = 1 / 30  # the middle value of the frames this close removes a single bad frame
BEAT_S = 0.5  # what goes up and down faster than this is the beat of the hops
ARMS = ((b.R_SHOULDER, b.R_ELBOW, b.R_WRIST), (b.L_SHOULDER, b.L_ELBOW, b.L_WRIST))
LEGS = ((b.R_HIP, b.R_KNEE, b.R_ANKLE), (b.L_HIP, b.L_KNEE, b.L_ANKLE))
NEEDS = {
    "2.4": ("hand_high", "hand_beat", "arms_bent"),
    "2.5": ("ankle_side", "shank_way", "thigh_way", "pause_s"),
}
WEIGHTS = {
    "2.4": (0.7352, 3.2816, -2.7771, 0.0157),
    "2.5": (-5.7946, 22.5925, 4.0337, 5.5796, 0.6388),
}


def _hopping(points: np.ndarray, t: np.ndarray) -> np.ndarray | None:
    """The frames from the first take-off to the last landing (or all of them), as a mask; None without
    a hop."""
    hops = [e for e in timeline(2, points, t) if e["state"] == "hop"]
    if not hops:
        return None
    if hops[-1]["end_s"] - hops[0]["start_s"] >= HOPS_MIN_S:
        return (t >= hops[0]["start_s"] - EPS_S) & (t <= hops[-1]["end_s"] + EPS_S)
    return np.ones(len(t), bool)


def _way(x: np.ndarray) -> float:
    return float(np.percentile(x, 95) - np.percentile(x, 5))


def _together(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-6 and np.std(y) > 1e-6 else 0.0


def _bend(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray) -> float:
    """The middle bend of an elbow in degrees, from the frames in which the whole arm was found."""
    upper, fore = elbow - shoulder, wrist - elbow
    long = np.linalg.norm(upper, axis=1) * np.linalg.norm(fore, axis=1)
    angle = np.degrees(np.arccos(np.clip(np.sum(upper * fore, axis=1) / long, -1, 1)))
    return float(np.nanmedian(angle)) if np.isfinite(angle).sum() >= MIN_FRAMES else np.nan


def measure(points: np.ndarray, t: np.ndarray) -> dict[str, float] | None:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without a point give NaN
        try:
            q = normalize(points)[..., :2]
        except ValueError:  # no torso in the try
            return None
        part = _hopping(points, t)
        if part is None:
            return None
        s, raw = t[part], q[part]
        if len(s) < MIN_FRAMES:
            return None
        flat = _near_median(filled(q.reshape(len(t), -1), t), t, NEAR_S)
        xy = flat.reshape(q.shape)[part]

        def beat(x: np.ndarray) -> np.ndarray:
            return x - _smooth(x, s, BEAT_S)

        hips = beat(xy[:, b.MID_HIP, 1])
        arms = []
        for shoulder, elbow, wrist in ARMS:
            hand = xy[:, wrist, 1] - xy[:, shoulder, 1]
            bend = _bend(raw[:, shoulder], raw[:, elbow], raw[:, wrist])
            if np.isfinite(hand).all() and np.isfinite(bend):
                up = _together(np.gradient(hand, s), hips) if np.isfinite(hips).all() else np.nan
                arms.append((np.percentile(hand, 95), up, bend))
        high, together, bent = np.mean(arms, axis=0) if arms else (np.nan,) * 3
        out = {"hand_high": high, "hand_beat": together, "arms_bent": bent}
        height = np.median(xy[:, [b.R_ANKLE, b.L_ANKLE], 1], axis=0)
        side = thigh = shank = np.nan
        if np.isfinite(height).all():
            hip, knee, ankle = (xy[:, k] for k in LEGS[int(np.argmax(height))])  # the raised leg
            side = np.std(beat((ankle - hip)[:, 0]))
            thigh = _way(np.linalg.norm(knee - hip, axis=1))
            shank = _way(np.linalg.norm(ankle - knee, axis=1))
        out |= {"ankle_side": side, "shank_way": shank, "thigh_way": thigh}
        out["pause_s"] = compute(2, points, t)["longest_pause_s"]
    return {k: float(v) for k, v in out.items()}


def chances(points: np.ndarray, t: np.ndarray) -> dict[str, float | None]:
    seen = measure(points, t)
    if seen is None:
        return dict.fromkeys(NEEDS)
    odds = {q: w[0] + np.dot(w[1:], [seen[k] for k in NEEDS[q]]) for q, w in WEIGHTS.items()}
    return {q: float(1 / (1 + np.exp(-v))) if np.isfinite(v) else None for q, v in odds.items()}
