"""The pictures of one label video: the moment of a saved attempt that one answer is about, with heat on
what was measured (app.label_screen shows them, app.evidence chooses the moment and the heat).

    Clip(evidence, points, t, body, (w, h))    one video, cut out around the child and mirrored;
                                               bare: without the dark bands for the texts
    fill(clips, n_frames, video, stopped)      draws every picture, in one pass over raw.mp4

The look follows video analysis tools for sport (Kinovea, Dartfish StroMotion): the measured part of the
body takes the heat colour, the way of a hand or a foot is a thin line, and an earlier pose stays as a
faint ghost to compare with. Heat only, no rings around joints or feet (Daryn, 2026-12-23).

The camera picture is behind the heat when there is one (consent level 3 and a saved raw.mp4), and then no
stick figure is drawn over the child. Otherwise the child is the stick figure of the main window (the
RTMPose points), a little darker so that the heat stands out. Only real frames are shown, never one made up in between: several questions are about
timing. Nothing is judged or saved here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from app import screen as s
from app.evidence import FOOT, Evidence, Ghost, Glow, Level, Place
from common import body25 as b

MOST_FRAMES = 90  # of one video; a longer part leaves out frames evenly
TOP_H, FOOT_H = 46, 40  # of one video: the question above the child, the answer below
BAND_H = 26  # above the answer: the bar or the time strip
MARGIN = 0.09  # room around the child, share of its height
HEAT_FROM = 56  # where the heat colours start in the colour map: below it is nearly black
SEEN = 0.1
LONGEST_FOOT = 0.5  # torso lengths from the ankle to the heel or the toe; further is a wrong point
NO_PICTURE = 48  # a raw.mp4 with nothing brighter than this was saved without a camera

MARK = s._bgr("#9fb8cc")  # lines to compare with
FIGURE, GHOST = 0.62, 0.2  # how bright the stick figure is, and an earlier pose of it
_GREY = np.array([[0.114, 0.587, 0.299]] * 3)
_DULL = 0.62 * (0.55 * np.eye(3) + 0.45 * _GREY)  # the camera picture: nearly grey, and darker


@lru_cache(maxsize=1)
def heat_colours() -> np.ndarray:
    """(256, 3) BGR from cold to hot. Inferno gets lighter all the way, so it reads without colour vision;
    it is always shown with its scale, because hot is neither good nor bad."""
    import cv2

    steps = np.linspace(HEAT_FROM, 255, 256).round().astype(np.uint8)
    return cv2.applyColorMap(steps[:, None], cv2.COLORMAP_INFERNO)[:, 0]


def _fixed(xy) -> np.ndarray:
    """Pixels -> OpenCV's eighths of a pixel. A point that was not found gives 0: don't draw it."""
    return np.round(np.nan_to_num(np.asarray(xy, np.float64)) * 8).astype(np.int32)


class Heat:
    """What is hot in one picture: shapes with an edge, each with its own heat, and a little light around
    them. Where two shapes meet the hotter one counts. A cold shape is thin like glass, a hot one solid."""

    def __init__(self, w: int, h: int, light: float):
        self.value = np.zeros((h, w), np.uint8)  # the heat of the shape at a pixel
        self.cover = np.zeros((h, w), np.uint8)  # how much of the pixel it covers
        self._value, self._cover = np.zeros_like(self.value), np.zeros_like(self.cover)
        self.light = max(light, 2.0)

    def _keep(self, xy: np.ndarray, reach: float) -> None:
        """Take over what was just drawn around the points xy."""
        h, w = self.value.shape
        x0, y0 = (max(int(v - reach) - 2, 0) for v in xy.min(axis=0))
        x1, y1 = (int(v + reach) + 3 for v in xy.max(axis=0))
        part = (slice(y0, min(y1, h)), slice(x0, min(x1, w)))
        np.maximum(self.value[part], self._value[part], out=self.value[part])
        np.maximum(self.cover[part], self._cover[part], out=self.cover[part])
        self._value[part], self._cover[part] = 0, 0

    @staticmethod
    def _ink(heat: float) -> tuple[int, int]:
        return max(int(round(min(heat, 1.0) * 255)), 1), int(round(min(0.3 + heat, 1.0) * 255))

    def line(self, xy, heat: float, thick: float) -> None:
        """A line through the points xy."""
        import cv2

        xy = np.asarray(xy, np.float64)
        if heat <= 0.02 or len(xy) < 2 or not np.isfinite(xy).all():
            return
        value, cover = self._ink(heat)
        wide = max(int(round(thick)), 2)
        cv2.polylines(self._value, [_fixed(xy)], False, value, wide + 2, cv2.LINE_8, 3)
        cv2.polylines(self._cover, [_fixed(xy)], False, cover, wide, cv2.LINE_AA, 3)
        self._keep(xy, wide)

    def oval(self, xy, rx: float, ry: float, heat: float, thick: float = -1) -> None:
        """An oval around xy: a ring `thick` wide, or filled."""
        import cv2

        xy = np.asarray(xy, np.float64)
        if heat <= 0.02 or not np.isfinite(xy).all():
            return
        value, cover = self._ink(heat)
        at, size = tuple(_fixed(xy)), (int(rx * 8), int(ry * 8))
        wide = -1 if thick < 0 else max(int(round(thick)), 2)
        cv2.ellipse(self._value, at, size, 0, 0, 360, value, wide if wide < 0 else wide + 2, 8, 3)
        cv2.ellipse(self._cover, at, size, 0, 0, 360, cover, wide, cv2.LINE_AA, 3)
        self._keep(xy[None], max(rx, ry) + max(wide, 0))

    def onto(self, img: np.ndarray) -> None:
        """Lay the shapes over the picture."""
        import cv2

        if not self.cover.any():
            return
        colours = heat_colours()
        reach = int(self.light * 2) * 2 + 1
        near = cv2.dilate(self.value, np.ones((reach, reach), np.uint8))
        around = cv2.GaussianBlur(self.cover, (0, 0), self.light).astype(np.float32) * (0.5 / 255)
        solid = self.cover.astype(np.float32) / 255
        out = cv2.blendLinear(img, colours[near], 1 - around, around)
        img[:] = cv2.blendLinear(out, colours[self.value], 1 - solid, solid)


def _word(img: np.ndarray, x: float, y: float, text: str, size: int, colour) -> None:
    """A word with its middle at (x, y)."""
    ink = s._ink(text, size, "bold")
    h, w = ink.shape[:2]
    x0, y0 = int(round(x - w / 2)), int(round(y - h / 2))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, img.shape[1]), min(y0 + h, img.shape[0])
    if xa >= xb or ya >= yb:
        return
    a = ink[ya - y0 : yb - y0, xa - x0 : xb - x0].astype(np.float32) / 255
    part = img[ya:yb, xa:xb]
    part[:] = part * (1 - a) + np.asarray(colour, np.float32) * a


# ---------------------------------------------------------------------- one video


class Clip:
    """The pictures of one question: camera pixels cut out around the child, mirrored like the window."""

    def __init__(self, ev: Evidence, points, t, body, size: tuple[int, int], bare: bool = False):
        self.ev, self.body, self.size = ev, body, size
        self.top, self.foot = (0, 0) if bare else (TOP_H, FOOT_H + BAND_H)
        part = np.flatnonzero((t >= ev.start_s - 1e-6) & (t <= ev.end_s + 1e-6))
        part = part if len(part) else np.array([0])
        if len(part) > MOST_FRAMES:
            part = part[np.linspace(0, len(part) - 1, MOST_FRAMES).round().astype(int)]
        self.index = part
        self.times = t[part] - t[part[0]]
        self.points, self.t = points, t
        self.pictures: list[np.ndarray] = []
        self.thickest = 0.032 * min(
            size
        )  # of a hot line, so that a child close to the camera stays visible
        self.x0, self.y0, self.scale = self._cut()

    @property
    def ready(self) -> bool:
        return len(self.pictures) == len(self.index)

    # ------------------------------------------------------------- where to look
    def _cut(self) -> tuple[float, float, float]:
        """(x0, y0, scale) of one cut for the whole video, so that the movement stays visible."""
        w, h = self.size
        frames = np.unique([*self.index, *(g.frame for g in self.ev.ghosts)])
        use = self.points[frames, :, 2] > SEEN
        if self.ev.focus is not None:
            use[:, [k for k in range(b.N_POINTS) if k not in self.ev.focus]] = False
        xy = self.points[..., :2] if self.body is None else self.body.xy
        more = [xy[frames][use]] + [r[None, :2] for r in self.ev.rings]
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

    def unit(self, i: int) -> float:
        """One torso length in pixels of this video, at frame i of the try."""
        return float(self.body.size[i] * self.scale)

    # ------------------------------------------------------------- one picture
    def draw(self, k: int, frame: np.ndarray | None) -> np.ndarray:
        """Picture k: the child (camera or stick figure), what is hot, and the lines to compare with."""
        import cv2

        i = int(self.index[k])
        plain = frame is None
        img = _ground(*self.size).copy() if plain else self._camera(frame)
        if self.body is not None:
            if plain:  # over a camera picture the child is there already
                for ghost in self.ev.ghosts:
                    if ghost.frame <= i:
                        self._ghost(img, ghost)
                self._figure(img, i, FIGURE)
            heat = Heat(*self.size, 0.07 * self.unit(i))
            for level in self.ev.levels:
                self._level(img, heat, level, i)
            now = float(self.t[i])
            for p in self.ev.places:
                if p.at_s <= now + 1e-6:
                    self._spot(heat, p, i)
            for g in self.ev.glows:
                self._part(heat, g, i)
            heat.onto(img)
            self._marks(img, i)
        if self.top:
            least = 0.5 if plain else 0.2
            cv2.multiply(img, _shade(*self.size, least), scale=1 / 255, dst=img)
        return img

    def _camera(self, frame: np.ndarray) -> np.ndarray:
        """The camera picture, darker and nearly grey, so that the marks stand out."""
        import cv2

        w, h = self.size
        move = np.array(
            [[-self.scale, 0, w + self.x0 * self.scale], [0, self.scale, -self.y0 * self.scale]]
        )
        img = cv2.warpAffine(frame, move, (w, h), borderValue=s.LETTERBOX)
        return cv2.transform(img, _DULL)

    def _figure(self, img: np.ndarray, i: int, bright: float, joints=None) -> None:
        """The stick figure of the main window for frame i (only `joints`, if given)."""
        import cv2

        pts = np.zeros((b.N_POINTS, 3), np.float32)
        pts[:, :2] = np.nan_to_num(self.place(self.body.xy[i]))
        ok = np.isfinite(self.body.xy[i]).all(axis=1) & (self.points[i, :, 2] > SEEN)
        if joints is not None:
            ok[[k for k in range(b.N_POINTS) if k not in joints]] = False
        pts[:, 2] = ok
        layer = img.copy()
        s.draw_skeleton(layer, pts, 1.0, 0.0, 0.0)
        cv2.addWeighted(layer, bright, img, 1 - bright, 0, dst=img)

    def _ghost(self, img: np.ndarray, ghost: Ghost) -> None:
        self._figure(img, ghost.frame, GHOST, ghost.joints)
        head = [k for k in b.HEAD if self.points[ghost.frame, k, 2] > SEEN]
        if ghost.name and head:
            x, y = self.place(self.body.xy[ghost.frame, head]).mean(axis=0)
            _word(img, x, y - 0.5 * self.unit(ghost.frame), ghost.name, 17, MARK)

    def _whole(self, g: Glow, i: int, joint: int) -> bool:
        """False for a heel or a toe that lies far from its ankle: a wrong point."""
        if g.joints not in FOOT.values():
            return True
        far = np.linalg.norm(self.body.xy[i, joint] - self.body.xy[i, g.joints[0]])
        return bool(far <= LONGEST_FOOT * self.body.size[i])

    def _spot(self, heat: Heat, p: Place, i: int) -> None:
        """A mark on the floor where a foot came down."""
        r = p.size * self.unit(i) * 0.55
        heat.oval(self.place(p.xy), r, r * 0.38, 0.35 + 0.65 * p.heat)

    def _part(self, heat: Heat, g: Glow, i: int) -> None:
        unit = self.unit(i)
        xy = self.body.xy[:, list(g.joints)]
        if g.kind == "trail":  # the way of the joint: thinner the longer ago
            t = self.t
            j = max(int(np.searchsorted(t, t[i] - g.last_s)), int(self.index[0]))
            way = self.place(xy[j : i + 1, 0])
            age = np.clip((t[i] - t[j : i + 1]) / max(g.last_s, 1e-3), 0, 1)
            wide = np.maximum(g.size * unit * (1 - 0.6 * age), 2)
            for k in range(len(way) - 1):
                heat.line(way[k : k + 2], max(g.heat[k + j], g.heat[k + j + 1]), wide[k])
            heat.oval(way[-1], wide[-1] * 0.9, wide[-1] * 0.9, g.heat[i])
            return
        now, hot = self.place(xy[i]), float(g.heat[i])
        if g.kind == "limb":
            for k in range(len(now) - 1):
                if self._whole(g, i, g.joints[k + 1]):
                    heat.line(now[k : k + 2], hot, min(0.75 * g.size * unit, self.thickest))
        else:  # the joint itself
            for at in now:
                r = min(0.6 * g.size * unit, 1.1 * self.thickest)
                heat.oval(at, r, r, hot)

    def _level(self, img: np.ndarray, heat: Heat, level: Level, i: int) -> None:
        """A dashed line where the joints were, a hot one where they are, and the way between."""
        import cv2

        joints = list(level.joints)
        was = self.place(self.body.xy[level.frame, joints]).mean(axis=0)
        now = self.place(self.body.xy[i, joints]).mean(axis=0)
        if not (np.isfinite(was).all() and np.isfinite(now).all()):
            return
        half = 0.62 * self.unit(i)
        _dashes(img, (now[0] - half, was[1]), (now[0] + half, was[1]), MARK)
        if now[1] - was[1] > 3:
            x = now[0] + half
            ends = [tuple(_fixed((x, y))) for y in (was[1], now[1])]
            cv2.line(img, *ends, MARK, 1, cv2.LINE_AA, 3)
            heat.line([(now[0] - half, now[1]), (now[0] + half, now[1])], level.heat[i], 3)

    def _marks(self, img: np.ndarray, i: int) -> None:
        """The dashed line to compare with, on top of everything."""

        if self.ev.line is not None and np.isfinite(self.ev.line[i]).all():
            _dashes(img, *self.place(self.ev.line[i]), MARK)


def _dashes(img: np.ndarray, p, q, colour) -> None:
    """A dashed line from p to q, on a dark one so that it reads on any picture."""
    import cv2

    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    n = max(int(np.linalg.norm(q - p) / 13), 1)
    cv2.line(img, *(tuple(_fixed(v)) for v in (p, q)), s.SHADOW, 3, cv2.LINE_AA, 3)
    for k in range(n):
        ends = [tuple(_fixed(p + (q - p) * u)) for u in ((k + 0.1) / n, (k + 0.65) / n)]
        cv2.line(img, *ends, colour, 1, cv2.LINE_AA, 3)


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
    low = FOOT_H + BAND_H
    clear = np.clip(np.minimum((y - TOP_H + 12) / 34, (h - 1 - y - low + 14) / 34), 0, 1)
    gain = least + (1 - least) * clear * clear * (3 - 2 * clear)
    return np.broadcast_to(np.round(gain * 255).astype(np.uint8)[:, None, None], (h, w, 3)).copy()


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
