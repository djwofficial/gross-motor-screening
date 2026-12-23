"""The pictures of one label video: the moment of a saved attempt that one answer is about, with heat on
what was measured (app.label_screen shows them, app.evidence chooses the moment and the heat).

    Clip(evidence, points, t, body, (w, h))    one video, cut out around the child and mirrored;
                                               bare: without the dark bands for the texts
    fill(clips, n_frames, video, stopped)      draws every picture, in one pass over raw.mp4

The camera picture is behind the heat when there is one (consent level 3 and a saved raw.mp4), otherwise a
plain figure made of the points. Only real frames are shown, never one made up in between: several
questions are about timing. Nothing is judged or saved here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from app import screen as s
from app.evidence import FOOT, Evidence, Glow, Place, Strip
from common import body25 as b

MOST_FRAMES = 90  # of one video; a longer part leaves out frames evenly
TOP_H, FOOT_H = 50, 40  # of one video: the question above the child, the answer below
MARGIN = 0.12  # room around the child, share of its height
HEAT_FROM = 48  # where the heat colours start in the colour map: below it is nearly black
SEEN = 0.1
LONGEST_FOOT = 0.5  # torso lengths from the ankle to the heel or the toe; further is a wrong point
NO_PICTURE = 48  # a raw.mp4 with nothing brighter than this was saved without a camera


# ---------------------------------------------------------------------- heat


@lru_cache(maxsize=1)
def heat_colours() -> np.ndarray:
    """(256, 3) BGR from cold to hot. Inferno gets lighter all the way, so it reads without colour vision;
    it is always shown with its scale, because hot is neither good nor bad."""
    import cv2

    steps = np.linspace(HEAT_FROM, 255, 256).round().astype(np.uint8)
    return cv2.applyColorMap(steps[:, None], cv2.COLORMAP_INFERNO)[:, 0]


@lru_cache(maxsize=512)
def _blob(rx: int, ry: int) -> np.ndarray:
    """A soft spot: 1 in the middle, 0 at its edge."""
    y, x = np.mgrid[-ry : ry + 1, -rx : rx + 1].astype(np.float32)
    return np.clip(1 - (x / (rx + 0.5)) ** 2 - (y / (ry + 0.5)) ** 2, 0, 1) ** 1.4


def _put(field: np.ndarray, x: float, y: float, radius: float, heat: float, flat=1.0) -> None:
    """A spot of heat at (x, y); where two spots meet the hotter one counts."""
    if heat <= 0.02 or not (np.isfinite(x) and np.isfinite(y)):
        return
    rx, ry = max(int(round(radius)), 1), max(int(round(radius * flat)), 1)
    x0, y0 = int(round(x)) - rx, int(round(y)) - ry
    h, w = field.shape
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + 2 * rx + 1, w), min(y0 + 2 * ry + 1, h)
    if xa >= xb or ya >= yb:
        return
    spot = _blob(rx, ry)[ya - y0 : yb - y0, xa - x0 : xb - x0] * float(heat)
    np.maximum(field[ya:yb, xa:xb], spot, out=field[ya:yb, xa:xb])


def _along(field, p, q, radius: float, heat_p: float, heat_q: float) -> None:
    """Heat along the line from p to q, fading to its sides like a spot."""
    if max(heat_p, heat_q) <= 0.02 or not (np.isfinite(p).all() and np.isfinite(q).all()):
        return
    h, w = field.shape
    r = max(radius, 1.0)
    xa, ya = (max(int(min(p[k], q[k]) - r), 0) for k in (0, 1))
    xb, yb = min(int(max(p[0], q[0]) + r) + 2, w), min(int(max(p[1], q[1]) + r) + 2, h)
    if xa >= xb or ya >= yb:
        return
    x = np.arange(xa, xb, dtype=np.float32)[None] - p[0]
    y = np.arange(ya, yb, dtype=np.float32)[:, None] - p[1]
    dx, dy = q[0] - p[0], q[1] - p[1]
    long = max(dx * dx + dy * dy, 1e-6)
    u = np.clip((x * dx + y * dy) / long, 0, 1)
    off = ((x - u * dx) ** 2 + (y - u * dy) ** 2) / (r * r)
    spot = np.clip(1 - off, 0, 1) ** 1.4 * (heat_p + (heat_q - heat_p) * u)
    np.maximum(field[ya:yb, xa:xb], spot, out=field[ya:yb, xa:xb], casting="same_kind")


# ---------------------------------------------------------------------- one video


class Clip:
    """The pictures of one question: camera pixels cut out around the child, mirrored like the window."""

    def __init__(self, ev: Evidence, points, t, body, size: tuple[int, int], bare: bool = False):
        self.ev, self.body, self.size = ev, body, size
        self.top, self.foot = (0, 0) if bare else (TOP_H, FOOT_H)
        part = np.flatnonzero((t >= ev.start_s - 1e-6) & (t <= ev.end_s + 1e-6))
        part = part if len(part) else np.array([0])
        if len(part) > MOST_FRAMES:
            part = part[np.linspace(0, len(part) - 1, MOST_FRAMES).round().astype(int)]
        self.index = part
        self.times = t[part] - t[part[0]]
        self.points, self.t = points, t
        self.pictures: list[np.ndarray] = []
        self.x0, self.y0, self.scale = self._cut()

    @property
    def ready(self) -> bool:
        return len(self.pictures) == len(self.index)

    # ------------------------------------------------------------- where to look
    def _cut(self) -> tuple[float, float, float]:
        """(x0, y0, scale) of one cut for the whole video, so that the movement stays visible."""
        w, h = self.size
        use = self.points[self.index, :, 2] > SEEN
        if self.ev.zoom == "legs":
            use[:, NOT_LEGS] = False
        xy = self.points[..., :2] if self.body is None else self.body.xy
        more = [xy[self.index][use]] + [r[None, :2] for r in self.ev.rings]
        for strip in self.ev.strips:
            more += [strip.start, strip.end]
        if self.ev.line is not None:
            more.append(self.ev.line[self.index].reshape(-1, 2))
        xy = np.concatenate(more)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            return 0.0, 0.0, min(w / 1280, h / 720)
        (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
        least = 1.0 if self.body is None else 1.3 * self.body.torso
        bw, bh = max(x1 - x0, least * 0.6, 1.0), max(y1 - y0, least, 1.0)
        room = h - self.top - self.foot
        scale = min(w * (1 - MARGIN) / bw, room * (1 - MARGIN) / bh)
        x = (x0 + x1) / 2 - w / scale / 2
        y = (y0 + y1) / 2 - (self.top + room / 2) / scale
        return float(x), float(y), float(scale)

    def fit(self, width: int) -> None:
        """Move the cut sideways onto a camera picture of this width, so that no side stays empty when
        the child stands near the edge of the picture."""
        room = width - self.size[0] / self.scale
        self.x0 = min(max(self.x0, 0.0), room) if room >= 0 else room / 2

    def place(self, xy: np.ndarray) -> np.ndarray:
        """Camera pixels -> mirrored pixels of this video."""
        out = (np.asarray(xy, np.float64) - (self.x0, self.y0)) * self.scale
        out[..., 0] = self.size[0] - out[..., 0]
        return out

    # ------------------------------------------------------------- one picture
    def draw(self, k: int, frame: np.ndarray | None) -> np.ndarray:
        """Picture k: the child (camera or figure), its heat, and the marks to compare with."""
        import cv2

        i = int(self.index[k])
        img = self._figure(i) if frame is None else self._camera(frame)
        if self.body is not None:
            self._bones(img, i, frame is None)
            _glow(img, self._heat(i))
            self._marks(img, i)
        if self.top:
            least = 0.45 if frame is None else 0.16
            cv2.multiply(img, _shade(*self.size, least), scale=1 / 255, dst=img)
        return img

    def _camera(self, frame: np.ndarray) -> np.ndarray:
        """The camera picture, a little darker and less colourful so that the heat stands out."""
        import cv2

        w, h = self.size
        move = np.array(
            [[-self.scale, 0, w + self.x0 * self.scale], [0, self.scale, -self.y0 * self.scale]]
        )
        img = cv2.warpAffine(frame, move, (w, h), borderValue=s.LETTERBOX)
        return cv2.transform(img, _DULL)

    def _figure(self, i: int) -> np.ndarray:
        """Without a camera picture: a plain body made of the points on a dark ground."""
        import cv2

        w, h = self.size
        img = _ground(w, h).copy()
        if self.body is None:
            return img
        q = self.place(self.body.xy[i])
        thick = self.body.size[i] * self.scale
        ok = np.isfinite(q).all(axis=1) & (self.points[i, :, 2] > SEEN)
        p = [(int(x * 8), int(y * 8)) if good else None for (x, y), good in zip(q, ok, strict=True)]
        trunk = [k for k in (b.R_SHOULDER, b.L_SHOULDER, b.L_HIP, b.R_HIP) if p[k]]
        if len(trunk) == 4:
            shape = np.array([p[k] for k in trunk], np.int32)
            cv2.fillPoly(img, [shape], SKIN, cv2.LINE_AA, 3)
            cv2.polylines(img, [shape], True, SKIN, max(int(thick * 0.2), 2), cv2.LINE_AA, 3)
        for j, k, wide in _LIMBS:
            if p[j] and p[k]:
                cv2.line(img, p[j], p[k], SKIN, max(int(thick * wide), 2), cv2.LINE_AA, 3)
        if p[b.NECK] and p[b.NOSE]:
            cv2.circle(img, p[b.NOSE], int(thick * 0.27 * 8), SKIN, -1, cv2.LINE_AA, 3)
        return img

    def _bones(self, img: np.ndarray, i: int, plain: bool) -> None:
        import cv2

        q = self.place(self.body.xy[i])
        ok = np.isfinite(q).all(axis=1) & (self.points[i, :, 2] > SEEN)
        colour = PLAIN_BONE if plain else BONE
        thick = 3 if min(self.size) > 600 else 2
        for j, k in b.BONES:
            if ok[j] and ok[k] and j not in b.HEAD and k not in b.HEAD:
                a, c = ((int(x * 8), int(y * 8)) for x, y in (q[j], q[k]))
                cv2.line(img, a, c, colour, thick, cv2.LINE_AA, 3)

    def _heat(self, i: int) -> np.ndarray:
        """(h/2, w/2) heat 0..1 of the frame i of the try."""
        w, h = self.size
        field = np.zeros(((h + 1) // 2, (w + 1) // 2), np.float32)
        unit = self.body.size[i] * self.scale / 2  # one torso length in this field
        for strip in self.ev.strips:
            self._strip(field, strip, i)
        now = float(self.t[i])
        for p in self.ev.places:
            if p.at_s <= now + 1e-6:
                self._place_spot(field, p, unit)
        for g in self.ev.glows:
            self._part(field, g, i, unit)
        return field

    def _place_spot(self, field: np.ndarray, p: Place, unit: float) -> None:
        x, y = self.place(p.xy) / 2
        _put(field, x, y, p.size * unit, 0.85 * p.heat, 0.45)

    def _strip(self, field: np.ndarray, strip: Strip, i: int) -> None:
        """The way on the floor from the first to the second place of the feet, as far as it is covered."""
        import cv2

        grow = float(strip.grow[i])
        if grow <= 0:
            return
        # the feet as they stand on the picture, left to right, and half a foot of room on both sides
        a, c = (np.sort(self.place(x) / 2, axis=0) for x in (strip.start, strip.end))
        a, c = (np.column_stack([x[:, 0], np.full(2, x[:, 1].mean())]) for x in (a, c))
        a, c = (x + np.array([[-1, 0], [1, 0]]) * (0.35 * np.ptp(x[:, 0]) + 3) for x in (a, c))
        band = np.zeros_like(field)
        steps = np.linspace(0, grow, max(int(48 * grow), 2) + 1)
        for u, v in zip(steps, steps[1:], strict=False):
            near, far = a + (c - a) * u, a + (c - a) * (v + 0.02)
            shape = np.array([near[0], near[1], far[1], far[0]])
            heat = 0.12 + (strip.heat - 0.12) * v
            cv2.fillConvexPoly(band, np.round(shape).astype(np.int32), float(heat))
        soft = max(float(np.ptp(c[:, 0])) * 0.05, 1.2)
        np.maximum(field, cv2.GaussianBlur(band, (0, 0), soft), out=field)

    def _part(self, field: np.ndarray, g: Glow, i: int, unit: float) -> None:
        radius = g.size * unit
        xy = self.body.xy[:, list(g.joints)]
        if g.kind == "trail":
            t = self.t
            j = max(int(np.searchsorted(t, t[i] - g.last_s)), int(self.index[0]))
            way = self.place(xy[j : i + 1, 0]) / 2
            age = (t[i] - t[j : i + 1]) / max(g.last_s, 1e-3)
            heat = g.heat[j : i + 1] * (1 - 0.8 * np.clip(age, 0, 1) ** 1.5)
            for k in range(len(way) - 1):
                _along(field, way[k], way[k + 1], radius, heat[k], heat[k + 1])
            _put(field, *way[-1], radius * 1.3, heat[-1])
            return
        heat = float(g.heat[i])
        if heat <= 0.02:
            return
        now = self.place(xy[i]) / 2
        if g.kind == "limb":
            _put(field, *now[0], radius, heat)
            foot = g.joints in FOOT.values()
            for p, q in zip(now, now[1:], strict=False):
                if not foot or np.linalg.norm(q - now[0]) <= LONGEST_FOOT * unit:
                    _along(field, p, q, radius, heat, heat)
        else:
            for x, y in now:
                _put(field, x, y, radius, heat)

    def _marks(self, img: np.ndarray, i: int) -> None:
        """Rings on the floor and the dashed line: thin and white, on top of the heat."""
        import cv2

        for x, y, r in self.ev.rings:
            cx, cy = self.place(np.array([x, y]))
            size = (int(r * self.scale * 8), int(r * self.scale * 0.45 * 8))
            for colour, thick in ((s.SHADOW, 4), (s.TEXT, 2)):
                cv2.ellipse(
                    img, (int(cx * 8), int(cy * 8)), size, 0, 0, 360, colour, thick, cv2.LINE_AA, 3
                )
        if self.ev.line is not None and np.isfinite(self.ev.line[i]).all():
            p, q = self.place(self.ev.line[i])
            n = max(int(np.linalg.norm(q - p) / 14), 1)
            for k in range(n):
                a, c = (p + (q - p) * u for u in (k / n, (k + 0.55) / n))
                ends = [(int(x * 8), int(y * 8)) for x, y in (a, c)]
                cv2.line(img, *ends, s.SHADOW, 4, cv2.LINE_AA, 3)
                cv2.line(img, *ends, s.TEXT, 2, cv2.LINE_AA, 3)


NOT_LEGS = [*b.HEAD, b.NECK, *range(b.R_SHOULDER, b.L_WRIST + 1)]
SKIN = s._mix(
    s.RAISED, s.LINE, 0.9
)  # the plain body, and the lines in it and over a camera picture
PLAIN_BONE, BONE = s._mix(s.LINE, s.DIM, 0.75), s._mix(s.DIM, s.TEXT, 0.3)
_LIMBS = (  # (from, to, thickness in torso lengths) of the plain body
    (b.R_SHOULDER, b.R_ELBOW, 0.17),
    (b.R_ELBOW, b.R_WRIST, 0.14),
    (b.L_SHOULDER, b.L_ELBOW, 0.17),
    (b.L_ELBOW, b.L_WRIST, 0.14),
    (b.R_HIP, b.R_KNEE, 0.24),
    (b.R_KNEE, b.R_ANKLE, 0.18),
    (b.L_HIP, b.L_KNEE, 0.24),
    (b.L_KNEE, b.L_ANKLE, 0.18),
    (b.R_HEEL, b.R_BIG_TOE, 0.13),
    (b.L_HEEL, b.L_BIG_TOE, 0.13),
    (b.NECK, b.NOSE, 0.16),
)
_GREY = np.array([[0.114, 0.587, 0.299]] * 3)
_DULL = 0.8 * (0.65 * np.eye(3) + 0.35 * _GREY)  # a third of the way to grey, and darker


@lru_cache(maxsize=8)
def _ground(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    far = np.clip(np.hypot((xx - w / 2) / w, (yy - h / 2) / h) / 0.75, 0, 1)[..., None]
    inner, outer = np.array(s.SURFACE, np.float32), np.array(s.BG, np.float32)
    return (inner * (1 - far) + outer * far + 0.5).astype(np.uint8)


@lru_cache(maxsize=8)
def _shade(w: int, h: int, least: float) -> np.ndarray:
    """How bright every row stays (0..255): down to `least` at the top and the bottom, where the question
    and the answer stand."""
    y = np.arange(h, dtype=np.float32)
    clear = np.clip(np.minimum((y - TOP_H + 10) / 36, (h - 1 - y - FOOT_H + 8) / 34), 0, 1)
    gain = least + (1 - least) * clear * clear * (3 - 2 * clear)
    return np.broadcast_to(np.round(gain * 255).astype(np.uint8)[:, None, None], (h, w, 3)).copy()


def _glow(img: np.ndarray, field: np.ndarray) -> None:
    """Lay the heat over the picture: cold spots thin, hot ones nearly solid."""
    import cv2

    if field.max() <= 0.02:
        return
    h, w = img.shape[:2]
    heat = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
    colour = heat_colours()[np.round(heat * 255).astype(np.uint8)]
    solid = np.clip(heat * 2.2, 0, 0.88)
    img[:] = cv2.blendLinear(img, colour, 1 - solid, solid)


# ---------------------------------------------------------------------- all pictures


def fill(clips: list[Clip], n_frames: int, video: Path | None, stopped) -> None:
    """Draw every picture of the clips: over the saved video if there is one, else as figures.

    n_frames: frames of the try; raw.mp4 holds one picture for each. stopped(): True ends it early."""
    import cv2

    cap = cv2.VideoCapture(str(video)) if video is not None else None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap is not None and cap.isOpened() else 0
    if n >= 2:
        frame, at, first = None, -1, True
        for c in clips:
            c.fit(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        for i in sorted({int(i) for c in clips for i in c.index}):
            want = round(i / max(n_frames - 1, 1) * (n - 1))
            if want > at + 30:
                cap.set(cv2.CAP_PROP_POS_FRAMES, want)
                at = want - 1
            while at < want and not stopped():
                ok, picture = cap.read()
                at += 1
                if not ok:
                    break
                frame = picture
            if stopped() or frame is None or (first and int(frame.max()) < NO_PICTURE):
                break
            first = False
            for c in clips:
                if not c.ready and c.index[len(c.pictures)] == i:
                    c.pictures.append(c.draw(len(c.pictures), frame))
    if cap is not None:
        cap.release()
    for c in clips:
        while not c.ready and not stopped():
            c.pictures.append(c.draw(len(c.pictures), None))
