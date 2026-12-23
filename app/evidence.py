"""What each answer on the result card was looking at: which part of the try, which part of the body, and
how strong it was in every frame. app/label_videos.py plays this as one small video per question.

    evidence(task, points, t, size=None) -> dict[item, Evidence]    one per question of the card

Nothing here answers a question. The answers come from app.observe; this module only repeats the measures
behind them frame by frame (the same functions, windows and units: seconds and torso lengths), so that
somebody can look and disagree. Positions are camera pixels, like the points.

Heat goes from 0 (nothing) to 1 (hot). What it stands for is in Evidence.about, and gauge holds the same
number as the bar under the video; tick is where a YES starts, for the questions that have a fixed limit.
Hot is not good and not bad: a bent knee is wanted before a jump, a tipped body is not.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app import hop, knees, landing, one_leg, stops, swing
from app.observe import RULES
from common import body25 as b
from common.geometry import normalize, torso_length
from features.clues import (
    FLOOR_WIN_S,
    ONE_FOOT_GAP,
    _near_median,
    _rolling_min,
    _smooth,
    compute,
    lifts,
    timeline,
)

LONGEST_S = 6.0  # a longer part of the try is cut to this
SEEN = 0.1  # lowest point score that counts as found
STEADY_S = 1 / 30  # the middle value of the frames this close removes a single bad frame
FLOOR_GAP = 0.15  # a raised foot lower than this counts as on the floor on the picture

LEG = {
    "R": (b.R_HIP, b.R_KNEE, b.R_ANKLE, b.R_BIG_TOE),
    "L": (b.L_HIP, b.L_KNEE, b.L_ANKLE, b.L_BIG_TOE),
}
FOOT = {"R": (b.R_ANKLE, b.R_HEEL, b.R_BIG_TOE), "L": (b.L_ANKLE, b.L_HEEL, b.L_BIG_TOE)}
HANDS = ((b.R_SHOULDER, b.R_ELBOW, b.R_WRIST), (b.L_SHOULDER, b.L_ELBOW, b.L_WRIST))


@dataclass
class Glow:
    """A part of the body that glows. heat: one value per frame of the try."""

    kind: str  # "spot": a ball on every joint, "limb": along the joints, "trail": the way of a joint
    joints: tuple[int, ...]
    heat: np.ndarray
    size: float = 0.3  # radius in torso lengths


@dataclass
class Place:
    """A spot on the floor that stays hot from at_s on (a landing)."""

    at_s: float
    xy: np.ndarray
    heat: float
    size: float = 0.32


@dataclass
class Strip:
    """The way on the floor between two pairs of feet; grow: how much of it is covered per frame."""

    start: np.ndarray  # (2, 2) right and left foot
    end: np.ndarray
    grow: np.ndarray
    heat: float  # at the far end; it starts cold


@dataclass
class Evidence:
    item: str
    question: str
    start_s: float
    end_s: float
    about: str = ""
    glows: list[Glow] = field(default_factory=list)
    places: list[Place] = field(default_factory=list)
    strips: list[Strip] = field(default_factory=list)
    rings: list[np.ndarray] = field(default_factory=list)  # places to compare with, (x, y, radius)
    line: np.ndarray | None = None  # (T, 2, 2) a dashed line to compare with
    gauge: np.ndarray | None = None  # (T,) 0..1
    tick: float | None = None
    said: list[str] | None = None  # the number in words, per frame
    zoom: str = "body"  # "legs": only from the hips down

    @property
    def length_s(self) -> float:
        return max(self.end_s - self.start_s, 1e-3)


class Body:
    """The points of one try, ready to draw: gaps filled, single bad frames removed."""

    def __init__(self, points: np.ndarray, t: np.ndarray):
        self.points, self.t = np.asarray(points, np.float32), np.asarray(t, np.float64)
        self.torso = torso_length(self.points)  # raises ValueError without a torso
        raw = np.where(self.points[..., 2:] > SEEN, self.points[..., :2], np.nan)
        flat = one_leg.filled(raw.reshape(len(self.t), -1), self.t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a point that was never found
            self.xy = _near_median(flat, self.t, STEADY_S).reshape(raw.shape)
            size = np.linalg.norm(self.xy[:, b.NECK] - self.xy[:, b.MID_HIP], axis=1)
            self.size = _near_median(size, self.t, 0.1)  # pixels per torso length, per frame
        self.size = np.where(self.size > 0.4 * self.torso, self.size, self.torso)

    @property
    def end(self) -> float:
        return float(self.t[-1])

    def up(self, joints: tuple[int, ...]) -> np.ndarray:
        """Height of the middle of some points in torso lengths, y up."""
        return -np.nanmean(self.xy[:, list(joints), 1], axis=1) / self.torso

    def at(self, joints, when: np.ndarray) -> np.ndarray:
        """Where the middle of some points was, in pixels, over the frames of the mask."""
        return np.nanmedian(np.nanmean(self.xy[when][:, list(joints)], axis=1), axis=0)

    def frame(self, second: float) -> int:
        return int(np.clip(np.searchsorted(self.t, second), 0, len(self.t) - 1))


def _part(t: np.ndarray, start: float, end: float) -> np.ndarray:
    """The frames from start to end; at least the nearest one."""
    part = (t >= start - 1e-6) & (t <= end + 1e-6)
    if not part.any():
        part[int(np.argmin(np.abs(t - (start + end) / 2)))] = True
    return part


def _busiest(t: np.ndarray, x: np.ndarray, start: float, end: float, most: float):
    """The `most` seconds between start and end in which x is highest on average."""
    if end - start <= most:
        return start, end
    begins = t[(t >= start) & (t <= end - most)]
    if not len(begins):
        return start, start + most
    return max(((s, s + most) for s in begins), key=lambda w: np.nanmean(x[_part(t, *w)]))


def _clip(x) -> np.ndarray:
    return np.clip(np.nan_to_num(np.asarray(x, np.float64)), 0.0, 1.0)


# ------------------------------------------------------------------------------------- task 1


def _foot_up(body: Body, e: Evidence) -> None:
    e.about = "The raised leg gets hotter the longer it stays up. The mark on the bar is 3 seconds."
    t, found = body.t, lifts(body.points, body.t) or []
    if not found:
        e.said = ["0.0 s"] * len(t)
        return
    s0, s1, foot = max(found, key=lambda s: s[1] - s[0])
    up = np.clip(t - s0, 0, s1 - s0)
    full = max(4.5, s1 - s0)
    e.start_s, e.end_s = s0 - 0.4, s1 + 0.4
    e.gauge, e.tick = _clip(up / full), 3.0 / full
    heat = np.where(t <= s1 + 1e-6, e.gauge, 0)
    e.glows = [Glow("limb", LEG[foot][1:], heat, 0.2), Glow("spot", (LEG[foot][2],), heat, 0.34)]
    e.said = [f"{v:.1f} s" for v in up]


def _height_words(height: np.ndarray, when: np.ndarray) -> list[str]:
    """How high the raised foot is, in words; when: the frames that count."""
    return [
        "" if not w else "on the floor" if h < FLOOR_GAP else f"{h:.1f} torso lengths up"
        for h, w in zip(np.nan_to_num(height), when, strict=True)
    ]


def _touch_stand(body: Body, e: Evidence) -> None:
    e.about = "The raised foot gets hotter the closer it comes to the floor."
    t, found = body.t, lifts(body.points, body.t) or []
    if not found:
        return
    lift = body.up((b.R_ANKLE,)) - body.up((b.L_ANKLE,))
    height, right = np.zeros(len(t)), np.zeros(len(t), bool)
    for k, (s0, _s1, foot) in enumerate(found):
        until = found[k + 1][0] if k + 1 < len(found) else t[-1] + 1
        now = (t >= s0) & (t < until)
        height[now], right[now] = (lift if foot == "R" else -lift)[now], foot == "R"
    up = np.zeros(len(t), bool)
    for s0, s1, _foot in found:
        up |= (t >= s0) & (t <= s1)
    seen = ~up | (height > ONE_FOOT_GAP)  # up but level: only hidden behind the standing leg
    height = np.maximum(np.interp(t, t[seen], height[seen]), 0) if seen.any() else height
    whole = (t >= found[0][0]) & (t <= found[-1][1])
    downs = [(a[1], c[0]) for a, c in zip(found, found[1:], strict=False) if c[0] > a[1] + 1e-6]
    if downs:
        middle = sum(downs[0]) / 2
        half = (downs[0][1] - downs[0][0]) / 2 + 0.7
    else:  # the lowest moment, not the lift itself and not the end
        inner = _part(t, found[0][0] + 0.3, found[-1][1] - 0.3) & whole
        inner = inner if inner.any() else whole
        middle, half = float(t[inner][int(np.argmin(height[inner]))]), 0.9
    e.start_s, e.end_s = middle - half, middle + half
    e.gauge = np.where(whole, _clip(1 - height / 0.6), 0)
    e.glows = [
        Glow("spot", LEG["R"][2:], np.where(right, e.gauge, 0), 0.3),
        Glow("spot", LEG["L"][2:], np.where(right, 0, e.gauge), 0.3),
    ]
    e.said = _height_words(height, whole)


def _hand_speeds(body: Body) -> np.ndarray:
    """(T, 2) how fast each hand moves against its own shoulder, torso lengths per second."""
    out = []
    for shoulder, _elbow, wrist in HANDS:
        way = (body.xy[:, wrist] - body.xy[:, shoulder]) / body.torso
        way = _near_median(way, body.t, one_leg.SMOOTH_S)
        step = np.linalg.norm(np.gradient(way, body.t, axis=0), axis=1)
        out.append(_smooth(np.nan_to_num(step), body.t, 0.2))
    return np.stack(out, 1)


def _arms_waved(body: Body, e: Evidence) -> None:
    e.about = "The way of both hands while the child stands on one foot. Fast moves are hotter."
    q = normalize(body.points)
    found = one_leg.stand(q, body.t, timeline(1, body.points, body.t))
    if found is None:
        return
    fast = _hand_speeds(body)
    limit = next(r.limit for r in RULES[1] if r.item == e.item)
    mean = _smooth(fast.mean(axis=1), body.t, 1.0)
    e.start_s, e.end_s = _busiest(body.t, mean, found[0], found[1], 4.5)
    e.gauge, e.tick = _clip(mean / (2 * limit)), 0.5
    e.glows = [
        Glow("trail", (arm[2],), _clip(fast[:, k] / (2 * limit)), 0.16)
        for k, arm in enumerate(HANDS)
    ]
    measured = one_leg.arm_travel(body.points, body.t)
    if measured is not None:
        e.said = [f"average {measured:.1f} torso lengths/s"] * len(body.t)


def _tipped(body: Body, e: Evidence) -> None:
    e.about = "The upper body gets hotter the further it tips away from its usual line (dashed)."
    t, found = body.t, None
    q = normalize(body.points)
    found = one_leg.stand(q, t, timeline(1, body.points, t))
    if found is None:
        return
    up = body.xy[:, b.NECK] - body.xy[:, b.MID_HIP]
    angle = np.degrees(np.arctan2(up[:, 0], -up[:, 1]))  # 0 = upright
    angle = _near_median(angle, t, one_leg.LEAN_NEAR_S)
    counts = (t <= found[1] + one_leg.AFTER_S) & np.isfinite(angle)
    if not counts.any():
        return
    usual = float(np.median(angle[counts]))
    off = np.abs(angle - usual)
    top = float(t[counts][int(np.argmax(off[counts]))])
    limit = next(r.limit for r in RULES[1] if r.item == e.item)
    full = 1.75 * limit
    e.start_s, e.end_s = top - 1.1, top + 1.1
    e.gauge, e.tick = _clip(off / full), limit / full
    e.glows = [Glow("limb", (b.MID_HIP, b.NECK), e.gauge, 0.24)]
    way = np.array([np.sin(np.radians(usual)), -np.cos(np.radians(usual))])
    hip = body.xy[:, b.MID_HIP]
    e.line = np.stack([hip, hip + way * (1.25 * body.size)[:, None]], axis=1)
    e.said = [f"{v:.0f}°" for v in np.nan_to_num(off)]


# ------------------------------------------------------------------------------------- task 2


def _hops(body: Body) -> list[dict]:
    return [e for e in timeline(2, body.points, body.t) if e["state"] == "hop"]


def _count_hops(body: Body, e: Evidence) -> None:
    e.about = "Every landing of the hopping foot leaves a hot spot. The mark on the bar is 3 hops."
    t, hops = body.t, _hops(body)
    ends = np.array([h["end_s"] for h in hops])
    count = np.searchsorted(ends, t + 1e-6, side="right") if len(hops) else np.zeros(len(t), int)
    full = max(5, len(hops))
    e.gauge, e.tick = _clip(count / full), 3 / full
    e.said = [f"{n} hop{'' if n == 1 else 's'}" for n in count]
    if not hops:
        return
    e.start_s, e.end_s = hops[0]["start_s"] - 0.3, hops[-1]["end_s"] + 0.4
    lower = np.where(body.up((b.R_ANKLE,)) < body.up((b.L_ANKLE,)), "R", "L")
    for k, h in enumerate(hops):
        inside = _part(t, h["start_s"], h["end_s"])
        foot = max("RL", key=lambda f: int((lower[inside] == f).sum()))
        down = body.at(FOOT[foot], _part(t, h["end_s"] - 0.04, h["end_s"] + 0.04))
        if np.isfinite(down).all():
            e.places.append(Place(float(h["end_s"]), down, (k + 1) / full))
    for foot in "RL":
        e.glows.append(Glow("spot", LEG[foot][2:], np.where(lower == foot, e.gauge, 0), 0.24))


def _touch_hops(body: Body, e: Evidence) -> None:
    e.about = "The raised foot gets hotter the closer it comes to the floor between the hops."
    t, hops = body.t, _hops(body)
    if len(hops) < 2:
        return
    q = normalize(body.points)
    right = stops._ankle(q, t, b.R_ANKLE, b.R_HEEL)
    left = stops._ankle(q, t, b.L_ANKLE, b.L_HEEL)
    if not (np.isfinite(right).all() and np.isfinite(left).all()):
        return
    floor = _rolling_min(np.minimum(right, left), t, FLOOR_WIN_S)
    height, side = np.maximum(right, left) - floor, right > left
    between = _part(t, hops[0]["end_s"], hops[-1]["start_s"])
    low = np.flatnonzero(between & (height < FLOOR_GAP))
    middle = float(t[low[0]] if len(low) else t[between][int(np.argmin(height[between]))])
    e.start_s, e.end_s = middle - 0.9, middle + 0.9
    during = _part(t, hops[0]["start_s"], hops[-1]["end_s"])
    e.gauge = np.where(during, _clip(1 - height / 0.7), 0)
    e.glows = [
        Glow("spot", LEG["R"][2:], np.where(side, e.gauge, 0), 0.3),
        Glow("spot", LEG["L"][2:], np.where(side, 0, e.gauge), 0.3),
    ]
    e.said = _height_words(height, during)


def _stopped(body: Body, e: Evidence) -> None:
    e.about = "The hips get hotter the longer they stay still between two hops."
    t, hops = body.t, _hops(body)
    if len(hops) < 2:
        return
    hip = body.up((b.MID_HIP,))
    if not np.isfinite(hip).all():
        return
    speed = _smooth(np.abs(np.gradient(_smooth(hip, t, stops.HIP_SMOOTH_S), t)), t, 0.1)
    during = _part(t, hops[0]["start_s"], hops[-1]["end_s"])
    calm = during & (speed < stops.CALM)
    still, start = np.zeros(len(t)), None
    for i, on in enumerate(calm):
        start = (i if start is None else start) if on else None
        still[i] = t[i] - t[start] if on else 0.0
    last = int(np.argmax(still))
    middle = float(t[last] - still[last] / 2) if still[last] > 0 else float(t[during][0]) + 0.9
    half = still[last] / 2 + 0.7
    e.start_s, e.end_s = middle - half, middle + half
    e.gauge = _clip(still / 1.2)
    e.glows = [
        Glow("limb", (b.R_HIP, b.MID_HIP, b.L_HIP), e.gauge, 0.3),
        Glow("spot", (b.MID_HIP,), e.gauge, 0.42),
    ]
    e.said = [f"still for {v:.1f} s" for v in still]


def _hopping_span(body: Body, e: Evidence, busy: np.ndarray) -> np.ndarray | None:
    """Sets the part of the try to the hops (the busiest 4 s of them) -> the frames of the hops."""
    hops = _hops(body)
    if not hops:
        return None
    first, last = hops[0]["start_s"], hops[-1]["end_s"]
    if last - first < 1.0:
        first, last = first - 0.4, last + 0.4
    e.start_s, e.end_s = _busiest(body.t, busy, first, last, 4.0)
    return _part(body.t, first, last)


def _arms_forward(body: Body, e: Evidence) -> None:
    e.about = "Both arms during the hops. The higher the hands come, the hotter they get."
    t = body.t
    high = []
    for shoulder, _elbow, wrist in HANDS:
        below = body.up((wrist,)) - body.up((shoulder,))  # -1.2: hanging, 0: at the shoulder
        high.append(_clip((below + 1.2) / 1.2))
    e.gauge = np.mean(high, axis=0)
    if _hopping_span(body, e, e.gauge) is None:
        e.gauge = None
        return
    fast = _hand_speeds(body)
    for k, arm in enumerate(HANDS):
        e.glows.append(Glow("limb", arm, high[k], 0.16))
        moving = _clip(fast[:, k] / 2.5)
        e.glows.append(Glow("trail", (arm[2],), high[k] * (0.35 + 0.65 * moving), 0.13))
    e.said = [""] * len(t)


def _leg_swung(body: Body, e: Evidence) -> None:
    e.about = "The raised leg gets hotter the further it swings away from its middle place."
    height = [np.nanmedian(body.up((LEG[f][2],))) for f in "RL"]
    if not np.isfinite(height).all():
        return
    hip, knee, ankle, toe = LEG["RL"[int(np.argmax(height))]]
    way = (body.xy[:, ankle] - body.xy[:, hip]) / body.torso
    part = _hopping_span(body, e, np.zeros(len(body.t)))
    if part is None or not np.isfinite(way).all():
        return
    off = np.linalg.norm(way - np.median(way[part], axis=0), axis=1)
    e.start_s, e.end_s = _busiest(body.t, off, e.start_s, body.t[part][-1], 4.0)
    e.gauge = np.where(part, _clip(off / 0.7), 0)
    e.glows = [
        Glow("limb", (hip, knee, ankle, toe), e.gauge, 0.2),
        Glow("trail", (ankle,), e.gauge, 0.14),
    ]


# ------------------------------------------------------------------------------------- task 3


def _feet(body: Body) -> tuple[np.ndarray, tuple[float, float] | None]:
    """(T, 2 feet, 3 points, x y) as app.landing sees them, and the longest jump."""
    q = normalize(body.points)[..., :2]
    feet = swing._steady(q[:, landing.FEET], body.t).reshape(len(body.t), 2, 3, 2)
    return feet, landing._jump(feet, body.points, body.t)


def _around_jump(body: Body, e: Evidence, before: float, after: float) -> tuple | None:
    """Sets the part of the try around the jump -> its (take-off, landing), or None without one."""
    when = swing.jump(body.points, body.t) or _feet(body)[1]
    if when is None:
        return None
    e.start_s, e.end_s = when[0] - before, when[1] + after
    return when


def _knees_bent(body: Body, e: Evidence) -> None:
    e.about = "Each knee gets hotter the more its leg folds in the second before the take-off."
    when = _around_jump(body, e, 1.0, 0.0)
    if when is None:
        return
    off = when[0]
    e.end_s = off + 0.15
    legs = knees._steady_legs(body.points, body.t)
    long = np.linalg.norm(legs[:, :, 0] - legs[:, :, 2], axis=2)
    whole = body.t <= off + knees.AFTER_S + 1e-6
    fold = 1 - long / np.nanpercentile(long[whole], 95, axis=0)
    fold = np.where((body.t <= off + 1e-6)[:, None], np.nan_to_num(fold), 0)
    e.gauge = _clip(fold.mean(axis=1) / 0.45)
    for k, leg in enumerate((LEG["R"], LEG["L"])):
        heat = _clip(fold[:, k] / 0.45)
        e.glows += [Glow("limb", leg[:3], 0.75 * heat, 0.16), Glow("spot", (leg[1],), heat, 0.42)]
    e.said = [f"legs {max(v, 0):.0%} shorter" for v in fold.mean(axis=1)]


def _arms_swung(body: Body, e: Evidence) -> None:
    e.about = "The way of both hands up to the landing. The further a hand gets, the hotter it is."
    when = _around_jump(body, e, swing.BEFORE_S, 0.1)
    if when is None:
        return
    t = body.t
    part = _part(t, when[0] - swing.BEFORE_S, when[1])
    reach = np.zeros((len(t), 2))
    for k, (shoulder, elbow, wrist) in enumerate(HANDS):
        hand = body.xy[:, wrist] - body.xy[:, shoulder]
        arm = np.linalg.norm(body.xy[:, elbow] - body.xy[:, shoulder], axis=1)
        arm = arm + np.linalg.norm(body.xy[:, wrist] - body.xy[:, elbow], axis=1)
        length = np.nanpercentile(arm[part], swing.ARM_SHARE)
        if not np.isfinite(hand).all() or not length > 0:
            return
        first = int(np.flatnonzero(part)[0])
        for i in np.flatnonzero(part):
            way = np.linalg.norm(hand[first : i + 1] - hand[i], axis=1).max() / length
            reach[i, k] = max(way, reach[i - 1, k] if i > first else 0.0)
        reach[t > when[1], k] = reach[part, k].max()
        now = np.linalg.norm(hand - hand[first], axis=1) / length
        e.glows.append(Glow("trail", (wrist,), _clip(now / 1.5), 0.17))
        e.glows.append(Glow("limb", (elbow, wrist), _clip(now / 1.5), 0.13))
    both = reach.min(axis=1)  # the arm that moves less counts: both have to swing
    e.gauge = _clip(both / 1.5)
    e.said = [f"both hands {v:.1f} arm lengths" for v in both]


def _feet_together(body: Body, e: Evidence, off: bool) -> None:
    """3.3 (off: the take-off) and 3.4 (the landing): when does each foot leave, or reach, its place?"""
    e.zoom = "legs"
    e.about = (
        "A foot gets hot when it leaves its place (ring). Both hot at once: they left together."
        if off
        else "A foot gets hot when it reaches its landing place (ring). Both hot at once: together."
    )
    feet, when = _feet(body)
    if when is None:
        return
    t, moment = body.t, when[0] if off else when[1]
    e.start_s, e.end_s = (moment - 0.35, moment + 0.25) if off else (moment - 0.25, moment + 0.4)
    rest = (moment - 0.7, moment - 0.25) if off else (moment + 0.1, moment + 0.6)
    place = np.nanmedian(feet[_part(t, *rest)], axis=0)
    away = np.nan_to_num(np.nanmean(np.linalg.norm(feet - place, axis=3), axis=2))
    times = []
    for k, side in enumerate("RL"):
        if off:
            heat = np.where(t >= moment - 0.5, _clip(away[:, k] / 0.4), 0)
            gone = np.flatnonzero(_part(t, when[0] - 0.5, when[1]) & (away[:, k] > landing.FAR))
            times.append(t[gone[0]] if len(gone) else np.nan)
        else:
            heat = np.where(t >= when[0], _clip(1 - away[:, k] / 0.4), 0)
            far = np.flatnonzero(_part(t, when[0], when[1] + 0.4) & (away[:, k] > landing.FAR))
            times.append(t[min(far[-1] + 1, len(t) - 1)] if len(far) else np.nan)
        e.glows.append(Glow("spot", FOOT[side], heat, 0.24))
        e.rings.append(_ring(body, side, _part(t, *rest)))
    e.gauge = np.min([g.heat for g in e.glows], axis=0)
    if np.isfinite(times).all():
        gap, late = abs(times[0] - times[1]), max(times)
        e.said = [f"{gap:.2f} s apart" if s >= late - 1e-6 else "" for s in t]


def _ring(body: Body, side: str, when: np.ndarray) -> np.ndarray:
    """(x, y, radius) in pixels around the place of a foot."""
    size = float(np.median(body.size[when]))
    return np.append(body.at(FOOT[side], when), 0.3 * size)


def _balanced(body: Body, e: Evidence) -> None:
    e.about = (
        "The feet get hotter the further they move away from where the child landed (rings)."
    )
    feet, when = _feet(body)
    if when is None:
        return
    t, land = body.t, when[1]
    e.start_s, e.end_s = land - 0.1, land + 1.6
    rest = _part(t, land + 0.1, land + 0.3)
    place = np.nanmedian(feet[rest], axis=0)
    away = np.nan_to_num(np.nanmean(np.linalg.norm(feet - place, axis=3), axis=2))
    away = np.where((t >= land + 0.1)[:, None], away, 0)
    e.gauge = _clip(away.max(axis=1) / 0.8)
    for k, side in enumerate("RL"):
        heat = _clip(away[:, k] / 0.8)
        e.glows += [Glow("spot", FOOT[side], heat, 0.28), Glow("trail", (FOOT[side][0],), heat)]
        e.rings.append(_ring(body, side, rest))
    e.said = [f"feet moved {v:.1f} torso lengths" for v in away.max(axis=1)]


def _far(body: Body, e: Evidence, size: float | None = None) -> None:
    e.about = "The way on the floor from the take-off to the landing. A longer way is hotter."
    _feet_xy, when = _feet(body)
    if when is None:
        return
    t, (off, land) = body.t, when
    e.start_s, e.end_s = off - 0.3, land + 0.45
    stood, landed = _part(t, off - 0.6, off - 0.05), _part(t, land + 0.1, land + 0.6)
    start = np.stack([body.at(FOOT[s], stood) for s in "RL"])
    end = np.stack([body.at(FOOT[s], landed) for s in "RL"])
    if not (np.isfinite(start).all() and np.isfinite(end).all()):
        return
    if size is None:
        size = float(compute(3, body.points, t)["jump_size"])
    grow = np.clip((t - off) / max(land - off, 1e-3), 0, 1)
    full = 2.5  # torso lengths: the middle Perfect jump of group B is 2.2
    e.gauge = _clip(grow * size / full)
    e.strips = [Strip(start, end, grow, float(min(size / full, 1.0)))]
    e.glows = [Glow("spot", FOOT[s], np.where(t >= off, e.gauge, 0), 0.22) for s in "RL"]
    e.said = [f"{v:.2f} torso lengths" for v in grow * size]


def _count_jumps(body: Body, e: Evidence) -> None:
    e.about = "Both feet glow while they are in the air together. The number counts the jumps."
    t, feet = body.t, _feet(body)[0]
    airs = []
    for a in timeline(3, body.points, t):
        if a["state"] != "air":
            continue
        i, j = max(body.frame(a["start_s"]) - 2, 0), min(body.frame(a["end_s"]) + 2, len(t) - 1)
        line = np.linspace(0, 1, j - i + 1)[:, None]
        up = feet[i : j + 1, :, 0, 1]
        rise = np.nanmin(up - (up[:1] * (1 - line) + up[-1:] * line), axis=1)
        if np.nanmax(rise) >= landing.RISE:  # as app.landing counts them
            airs.append((a["start_s"], a["end_s"]))
    count = np.zeros(len(t), int)
    flying = np.zeros(len(t))
    for start, end in airs:
        count += t >= end - 1e-6
        now = (t >= start) & (t <= end)
        flying[now] = np.sin(np.pi * np.clip((t[now] - start) / max(end - start, 1e-3), 0.12, 0.88))
    e.said = [f"{n} jump{'' if n == 1 else 's'}" for n in count]
    e.gauge, e.tick = _clip(count / 3), 2 / 3
    if not airs:
        return
    e.start_s, e.end_s = airs[0][0] - 0.5, max(airs[-1][1] + 0.8, airs[0][1] + 2.5)
    e.glows = [Glow("spot", FOOT[s], flying, 0.34) for s in "RL"]
    for k, (_start, end) in enumerate(airs):
        for side in "RL":
            down = body.at(FOOT[side], _part(t, end + 0.03, end + 0.15))
            if np.isfinite(down).all():
                e.places.append(Place(float(end), down, min((k + 1) / 3, 1.0), 0.24))


MAKERS: dict[str, Callable[[Body, Evidence], None]] = {
    "1.1": _foot_up,
    "1.2": _touch_stand,
    "1.4": _arms_waved,
    "1.5": _tipped,
    "2.1": _count_hops,
    "2.2": _touch_hops,
    "2.3": _stopped,
    "2.4": _arms_forward,
    "2.5": _leg_swung,
    "3.1a": _knees_bent,
    "3.swing": _arms_swung,
    "3.3": lambda body, e: _feet_together(body, e, True),
    "3.4": lambda body, e: _feet_together(body, e, False),
    "3.6": _balanced,
    "3.7": _far,
    "3.8": _count_jumps,
}


def evidence(
    task: int, points: np.ndarray, t: np.ndarray, clues: dict | None = None
) -> dict[str, Evidence]:
    """One Evidence per question of the task, in the order of the card. A question that could not be
    measured gets the whole try without heat. clues: those of the saved try (for the jump size on the card)."""
    t = np.asarray(t, np.float64)
    end = float(t[-1])
    out = {}
    try:
        body = Body(points, t)
    except ValueError:  # no torso in the try
        body = None
    for rule in RULES[task]:
        e = Evidence(rule.item, rule.question, 0.0, end)
        if body is not None:
            make = MAKERS[rule.item]
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # points that are missing give NaN
                if rule.item == "3.7" and clues and clues.get("jump_size"):
                    _far(body, e, float(clues["jump_size"]))
                else:
                    make(body, e)
        e.start_s, e.end_s = max(float(e.start_s), 0.0), min(float(e.end_s), end)
        if e.end_s - e.start_s > LONGEST_S:
            e.end_s = e.start_s + LONGEST_S
        if e.end_s <= e.start_s:
            e.start_s, e.end_s = 0.0, end
        out[rule.item] = e
    return out
