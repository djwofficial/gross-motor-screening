"""What each answer on the result card was looking at: which part of the try, which part of the body, and
how strong it was in every frame. app/label_screen.py plays this as one small video per question.

    evidence(task, points, t, clues) -> list[Evidence]    one per question, in the order of the card

Nothing here answers a question. The answers come from app.observe; this module only repeats the measures
behind them frame by frame (the same functions, windows and units: seconds and torso lengths), so that
somebody can look and disagree. A question the app could not measure gets the whole try without heat.
Positions are camera pixels, like the points.

Heat goes from 0 (nothing) to 1 (hot). What it stands for is in Evidence.about, and gauge holds the same
number as the bar under the video; tick is where a YES starts, for the questions that have a fixed limit.
Hot is not good and not bad: a bent knee is wanted before a jump, a tipped body is not. How much of something
is hot is a choice, made so that the clips with a YES and the clips with a NO look different:
scripts/experiments/questions/heat_scales.py prints how hot both get on group B.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app import knees, landing, one_leg, stops, swing
from app.observe import MORE_JUMPS, RULES, Observation, observe
from common import body25 as b
from common.geometry import normalize, torso_length
from features.clues import (
    FLOOR_WIN_S,
    ONE_FOOT_GAP,
    _near_median,
    _rolling_min,
    _smooth,
    lifts,
    timeline,
)

LONGEST_S = 6.0  # a longer part of the try is cut to this,
WHOLE_S = 12.0  # but not so soon where the answer is a time or a count
SEEN = 0.1  # lowest point score that counts as found
STEADY_S = 1 / 30  # the middle value of the frames this close removes a single bad frame
SHORT_WAIT_S = 0.3  # a shorter time between two hops belongs to the hopping
FLOOR_GAP = 0.15  # a raised foot lower than this counts as on the floor on the picture
NEAR_FLOOR = 0.45  # from this height down (torso lengths) a raised foot starts to glow

LEG = {
    "R": (b.R_HIP, b.R_KNEE, b.R_ANKLE, b.R_BIG_TOE),
    "L": (b.L_HIP, b.L_KNEE, b.L_ANKLE, b.L_BIG_TOE),
}
FOOT = {"R": (b.R_ANKLE, b.R_HEEL, b.R_BIG_TOE), "L": (b.L_ANKLE, b.L_HEEL, b.L_BIG_TOE)}
LOWER = (b.R_HIP, b.L_HIP, b.R_KNEE, b.L_KNEE, *b.RIGHT_FOOT, *b.LEFT_FOOT)
HANDS = ((b.R_SHOULDER, b.R_ELBOW, b.R_WRIST), (b.L_SHOULDER, b.L_ELBOW, b.L_WRIST))


@dataclass
class Glow:
    """A part of the body that glows. kind: "spot" is a ball on every joint, "limb" runs along the
    joints, "trail" is the way the joint took. heat: one value per frame of the try."""

    kind: str
    joints: tuple[int, ...]
    heat: np.ndarray
    size: float = 0.3  # radius in torso lengths
    last_s: float = 0.8  # a trail shows this much of the way behind the joint


@dataclass
class Place:
    """A spot on the floor that stays hot from at_s on (a landing)."""

    at_s: float
    xy: np.ndarray
    heat: float
    size: float = 0.32


@dataclass
class Ghost:
    """The pose of one moment, drawn faintly from then on, to compare the child with."""

    frame: int
    joints: tuple[int, ...] | None = None  # None: the whole body
    name: str = ""  # a word at its head, such as the number of a jump


@dataclass
class Level:
    """A height to compare with: a dashed line where the joints were at `frame`, a solid one where
    they are now."""

    joints: tuple[int, ...]
    frame: int
    heat: np.ndarray


@dataclass
class Lane:
    """One row of the time strip under a video: the frames in which something was the case."""

    name: str
    on: np.ndarray


@dataclass
class Evidence:
    seen: Observation  # the question and the answer on the card
    start_s: float
    end_s: float
    about: str = ""
    glows: list[Glow] = field(default_factory=list)
    places: list[Place] = field(default_factory=list)
    rings: list[np.ndarray] = field(
        default_factory=list
    )  # places on the floor that stay in the picture, (x, y, radius)
    line: np.ndarray | None = None  # (T, 2, 2) a dashed line to compare with
    ghosts: list[Ghost] = field(default_factory=list)
    levels: list[Level] = field(default_factory=list)
    lanes: list[Lane] = field(default_factory=list)  # instead of the bar: what was the case when
    gap: tuple[float, float] | None = None  # two moments on the lanes, and the time between them
    gauge: np.ndarray | None = None  # (T,) 0..1
    tick: float | None = None
    said: list[str] | None = None  # the number in words, per frame
    focus: tuple[int, ...] | None = None  # the video is cut out around these joints (None: all)
    longest_s: float = LONGEST_S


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
    e.longest_s = WHOLE_S
    if not found:
        e.gauge, e.tick, e.said = np.zeros(len(t)), 3.0 / 4.5, ["0.0 s"] * len(t)
        return
    s0, s1, foot = max(found, key=lambda s: s[1] - s[0])
    up = np.clip(t - s0, 0, s1 - s0)
    full = max(4.5, s1 - s0)
    e.start_s, e.end_s = s0 - 0.4, s1 + 0.4
    e.gauge, e.tick = _clip(up / full), 3.0 / full
    heat = np.where(t <= s1 + 1e-6, e.gauge, 0)
    e.glows = [Glow("limb", LEG[foot][1:], heat, 0.2), Glow("spot", (LEG[foot][2],), heat, 0.16)]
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
    e.gauge = np.where(whole, _clip(1 - height / NEAR_FLOOR), 0)
    e.glows = [
        Glow("limb", FOOT["R"], np.where(right, e.gauge, 0), 0.26),
        Glow("limb", FOOT["L"], np.where(right, 0, e.gauge), 0.26),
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
    limit = next(r.limit for r in RULES[1] if r.item == e.seen.item)
    mean = _smooth(fast.mean(axis=1), body.t, 1.0)
    e.start_s, e.end_s = _busiest(body.t, mean, found[0], found[1], 4.5)
    e.glows = [
        Glow("trail", (arm[2],), _clip(fast[:, k] / (2 * limit)), 0.16)
        for k, arm in enumerate(HANDS)
    ]
    measured = one_leg.arm_travel(body.points, body.t)
    if measured is not None:  # the answer is about the whole stand, so the bar stands still
        e.gauge, e.tick = np.full(len(body.t), _clip(measured / (2 * limit))), 0.5
        e.said = [f"average {measured:.1f} torso lengths/s"] * len(body.t)


def _tipped(body: Body, e: Evidence) -> None:
    e.about = "The upper body gets hotter the further it tips away from its usual line (dashed)."
    t, measured = body.t, one_leg.lean_off(body.points, body.t)
    found = one_leg.stand(normalize(body.points), t, timeline(1, body.points, t))
    if found is None or measured is None:
        return
    up = body.xy[:, b.NECK] - body.xy[:, b.MID_HIP]
    angle = np.degrees(np.arctan2(up[:, 0], -up[:, 1]))  # 0 = upright
    angle = _near_median(angle, t, one_leg.LEAN_NEAR_S)
    counts = (t <= found[1] + one_leg.AFTER_S) & np.isfinite(angle)
    if not counts.any():
        return
    usual = float(np.median(angle[counts]))
    off = np.minimum(np.abs(angle - usual), measured)  # its 98% point: one frame does not count
    top = float(t[counts][int(np.argmax(off[counts]))])
    limit = next(r.limit for r in RULES[1] if r.item == e.seen.item)
    full = 1.75 * limit
    e.start_s, e.end_s = top - 1.1, top + 1.1
    e.gauge, e.tick = _clip(off / full), limit / full
    e.glows = [Glow("limb", (b.MID_HIP, b.NECK), e.gauge, 0.16)]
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
    e.longest_s = WHOLE_S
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
        e.glows.append(Glow("limb", FOOT[foot], np.where(lower == foot, e.gauge, 0), 0.2))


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
    e.gauge = np.where(during, _clip(1 - height / NEAR_FLOOR), 0)
    e.glows = [
        Glow("limb", FOOT["R"], np.where(side, e.gauge, 0), 0.26),
        Glow("limb", FOOT["L"], np.where(side, 0, e.gauge), 0.26),
    ]
    e.said = _height_words(height, during)


def _stopped(body: Body, e: Evidence) -> None:
    e.about = "Both feet get hotter the longer the child waits between two hops."
    t, hops = body.t, _hops(body)
    if len(hops) < 2:
        return
    ends, starts = np.array([h["end_s"] for h in hops]), np.array([h["start_s"] for h in hops])
    last = np.searchsorted(ends, t + 1e-6, side="right") - 1  # the hop that ended before
    wait = np.where((last >= 0) & (last < len(hops) - 1), t - ends[np.maximum(last, 0)], 0.0)
    until = np.append(starts[1:], np.inf)[np.maximum(last, 0)]
    wait = np.where(t <= until + 1e-6, wait, 0.0)  # the next hop has started
    k = int(np.argmax(starts[1:] - ends[:-1]))  # the longest wait, the number of features.clues
    if starts[k + 1] - ends[k] < SHORT_WAIT_S:  # no stop: all the hops show that
        e.start_s, e.end_s = starts[0] - 0.2, ends[-1] + 0.2
    else:
        e.start_s, e.end_s = ends[k] - 0.7, starts[k + 1] + 0.7
    e.gauge = _clip(wait)  # 1 second without a hop is hot
    for foot in "RL":
        e.glows.append(Glow("limb", LEG[foot][1:3], 0.8 * e.gauge, 0.2))
        e.glows.append(Glow("limb", FOOT[foot], e.gauge, 0.28))
    e.said = [f"{v:.1f} s without a hop" if v > 0 else "" for v in wait]


def _hopping(body: Body) -> tuple[float, float] | None:
    """From the first take-off to the last landing, or None without a hop."""
    hops = _hops(body)
    if not hops:
        return None
    first, last = hops[0]["start_s"], hops[-1]["end_s"]
    return (first, last) if last - first >= 1.0 else (first - 0.4, last + 0.4)


def _arms_forward(body: Body, e: Evidence) -> None:
    e.about = "Both arms during the hops. The higher the hands come, the hotter they get."
    when = _hopping(body)
    if when is None:
        return
    high = []
    for shoulder, _elbow, wrist in HANDS:
        below = body.up((wrist,)) - body.up((shoulder,))  # -1.2: hanging, 0: at the shoulder
        high.append(_clip((below + 1.2) / 1.2))
    e.gauge = np.mean(high, axis=0)
    e.start_s, e.end_s = _busiest(body.t, e.gauge, *when, 4.0)
    fast = _hand_speeds(body)
    for k, arm in enumerate(HANDS):
        e.glows.append(Glow("limb", arm, high[k], 0.16))
        moving = _clip(fast[:, k] / 2.5)
        e.glows.append(Glow("trail", (arm[2],), high[k] * (0.35 + 0.65 * moving), 0.13))


def _leg_swung(body: Body, e: Evidence) -> None:
    e.about = "The raised leg gets hotter the further it swings away from its middle place."
    when = _hopping(body)
    height = [np.nanmedian(body.up((LEG[f][2],))) for f in "RL"]
    if when is None or not np.isfinite(height).all():
        return
    hip, knee, ankle, toe = LEG["RL"[int(np.argmax(height))]]
    way = (body.xy[:, ankle] - body.xy[:, hip]) / body.torso
    part = _part(body.t, *when)
    off = np.linalg.norm(way - np.median(way[part], axis=0), axis=1)
    if not np.isfinite(off).all():
        return
    e.start_s, e.end_s = _busiest(body.t, off, *when, 4.0)
    e.gauge = np.where(part, _clip(off), 0)  # one torso length is hot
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


def _knees_bent(body: Body, e: Evidence) -> None:
    e.about = (
        "The legs and knees get hotter the more they fold in the second before the take-off. "
        "The dashed line is where the hips were while standing, the faint legs too."
    )
    when = swing.jump(body.points, body.t)
    if when is None:
        return
    off = when[0]
    e.start_s, e.end_s = off - knees.BEFORE_S, off + 0.15
    legs = knees._steady_legs(body.points, body.t)
    long = np.linalg.norm(legs[:, :, 0] - legs[:, :, 2], axis=2)
    whole = body.t <= off + knees.AFTER_S + 1e-6
    fold = 1 - long / np.nanpercentile(long[whole], 95, axis=0)
    fold = np.where((body.t <= off + 1e-6)[:, None], np.nan_to_num(fold), 0)
    e.gauge = _clip(fold.mean(axis=1) / 0.45)
    for k, leg in enumerate((LEG["R"], LEG["L"])):
        heat = _clip(fold[:, k] / 0.45)
        e.glows += [Glow("limb", leg[:3], heat, 0.16), Glow("spot", (leg[1],), heat, 0.2)]
    before = np.flatnonzero(_part(body.t, e.start_s, off))
    tall = int(before[np.argmax(np.nan_to_num(long[before].mean(axis=1)))])  # standing straight
    hips = (b.R_HIP, b.L_HIP)
    e.ghosts = [Ghost(tall, (*LEG["R"][:3], *LEG["L"][:3]))]
    e.focus = (*LOWER, b.NECK, b.R_SHOULDER, b.L_SHOULDER)  # the arms may leave the picture
    e.levels = [Level(hips, tall, e.gauge)]
    e.said = [f"legs folded {max(v, 0):.0%}" for v in fold.mean(axis=1)]


def _arms_swung(body: Body, e: Evidence) -> None:
    e.about = "The way of both hands up to the landing. The further a hand gets, the hotter it is."
    when = swing.jump(body.points, body.t)
    if when is None:
        return
    t = body.t
    e.start_s, e.end_s = when[0] - swing.BEFORE_S, when[1] + 0.1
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
        e.glows.append(Glow("trail", (wrist,), _clip(now / 1.5), 0.1, 9.0))
        e.glows.append(Glow("limb", (shoulder, elbow, wrist), _clip(now / 1.5), 0.13))
        if k == 0:  # where the arms started
            arms = tuple(j for arm in HANDS for j in arm)
            e.ghosts = [Ghost(first, arms)]
    both = reach.min(axis=1)  # the arm that moves less counts: both have to swing
    e.gauge = _clip(both / 1.5)
    e.said = [f"hands moved {v:.1f} arm lengths" for v in both]


def _feet_together(body: Body, e: Evidence, off: bool) -> None:
    """3.3 (off: the take-off) and 3.4 (the landing): when does each foot leave, or reach, its place?"""
    e.focus = LOWER
    e.about = (
        "A foot gets hot when it leaves its place. Both hot at once: they left together."
        if off
        else "A foot gets hot when it reaches its landing place. Both hot at once: together."
    )
    feet, when = _feet(body)
    if when is None:
        return
    t, moment = body.t, when[0] if off else when[1]
    e.start_s, e.end_s = (moment - 0.35, moment + 0.25) if off else (moment - 0.25, moment + 0.4)
    rest = (moment - 0.7, moment - 0.25) if off else (moment + 0.1, moment + 0.6)
    place = np.nanmedian(feet[_part(t, *rest)], axis=0)
    away = np.nanmean(np.linalg.norm(feet - place, axis=3), axis=2)  # NaN: this foot was not found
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
        e.glows.append(Glow("limb", FOOT[side], heat, 0.24))
        e.rings.append(_ring(body, side, _part(t, *rest)))
    if np.isfinite(times).all():
        gap, late = abs(times[0] - times[1]), max(times)
        e.said = [f"{gap:.2f} s apart" if s >= late - 1e-6 else "" for s in t]
        e.gap = (min(times), late)
        e.lanes = [  # on the floor: before it left its place, or after it reached it
            Lane(name, (t < at) if off else (t >= at))
            for name, at in zip(("Right", "Left"), times, strict=True)
        ]


def _ring(body: Body, side: str, when: np.ndarray) -> np.ndarray:
    """(x, y, radius) in pixels around the place of a foot."""
    size = float(np.median(body.size[when]))
    return np.append(body.at(FOOT[side], when), 0.25 * size)


def _balanced(body: Body, e: Evidence) -> None:
    e.about = "The feet get hotter the further they move away from where the child landed."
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
        e.glows += [
            Glow("limb", FOOT[side], heat, 0.26),
            Glow("trail", (FOOT[side][0],), heat, 0.08, 9.0),
        ]
        e.rings.append(_ring(body, side, rest))
    e.said = [f"feet moved {v:.1f} torso lengths" for v in away.max(axis=1)]


def _count_jumps(body: Body, e: Evidence, more: bool) -> None:
    """more: the card says that there is more than one jump; without it a small second one is not counted."""
    e.about = "Both feet glow while they are in the air together. The number counts the jumps."
    e.longest_s = WHOLE_S
    t, feet = body.t, _feet(body)[0]
    airs = []
    for a in timeline(3, body.points, t):
        if a["state"] != "air":
            continue
        i, j = max(body.frame(a["start_s"]) - 2, 0), min(body.frame(a["end_s"]) + 2, len(t) - 1)
        line = np.linspace(0, 1, j - i + 1)[:, None]
        up = feet[i : j + 1, :, 0, 1]
        rise = float(np.nanmax(np.nanmin(up - (up[:1] * (1 - line) + up[-1:] * line), axis=1)))
        way = float(np.linalg.norm(np.nanmean(feet[j, :, 0] - feet[i, :, 0], axis=0)))
        airs.append((a["start_s"], a["end_s"], rise, way))
    counted = [a for a in airs if a[2] >= landing.RISE] if more else []  # as app.landing counts
    if airs and len(counted) < 2:
        counted = [max(airs, key=lambda a: a[3])]
    count, flying = np.zeros(len(t), int), np.zeros(len(t))
    low = np.nanmin(feet[:, :, 0, 1], axis=1)  # the lower ankle: both feet are at least this high
    for k, (start, end, _rise, _way) in enumerate(counted):
        count += t >= end - 1e-6
        now = (t >= start) & (t <= end)
        flying[now] = np.sin(np.pi * np.clip((t[now] - start) / max(end - start, 1e-3), 0.12, 0.88))
        i, j = np.flatnonzero(now)[[0, -1]]  # highest above the line from take-off to landing
        over = low[i : j + 1] - np.interp(t[i : j + 1], [t[i], t[j]], [low[i], low[j]])
        e.ghosts.append(Ghost(int(i + np.argmax(np.nan_to_num(over))), None, str(k + 1)))
    e.lanes = [Lane("In the air", flying > 0)]
    e.said = [f"{n} jump{'' if n == 1 else 's'}" for n in count]
    e.gauge = _clip(count / 3)
    if not counted:
        return
    first, last = counted[0], counted[-1]
    e.start_s, e.end_s = first[0] - 0.5, max(last[1] + 0.8, first[1] + 2.5)
    e.glows = [Glow("limb", FOOT[s], flying, 0.3) for s in "RL"]
    for k, (_start, end, _rise, _way) in enumerate(counted):
        for side in "RL":
            down = body.at(FOOT[side], _part(t, end + 0.03, end + 0.15))
            if np.isfinite(down).all():
                e.places.append(Place(float(end), down, min((k + 1) / 3, 1.0), 0.24))


MAKERS: dict[str, Callable[..., None]] = {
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
}


def evidence(task: int, points: np.ndarray, t: np.ndarray, clues: dict) -> list[Evidence]:
    """One Evidence per question of the task. clues: what app.observe gets for the card."""
    t = np.asarray(t, np.float64)
    end = float(t[-1])
    try:
        body = Body(points, t)
    except ValueError:  # no torso in the try
        body = None
    out = []
    for seen in observe(task, clues):
        e = Evidence(seen, 0.0, end)
        out.append(e)
        if body is None or seen.answer is None:
            continue
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # points that are missing give NaN
            if seen.item == "3.8":
                _count_jumps(body, e, clues[MORE_JUMPS] >= 0.5)
            else:
                MAKERS[seen.item](body, e)
        e.start_s, e.end_s = max(float(e.start_s), 0.0), min(float(e.end_s), end)
        e.end_s = min(e.end_s, e.start_s + e.longest_s)
        if e.end_s <= e.start_s:
            e.start_s, e.end_s = 0.0, end
    return out
