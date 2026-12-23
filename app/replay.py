"""Replay of the saved attempts inside the live score window (W, or a click on a saved task).

The child's movement plays again as stick figure, with the timeline of moments below it and the
score and answers of that attempt next to it. With consent level 3 and a saved video (raw.mp4 of
the try) the camera picture is shown behind the figure; otherwise only the points are used.
Everything is read from the saved files, so a replay shows exactly what was saved.

Only app.demo (--show-score) opens it: testing mode shows no score and no timeline.
Nothing is recorded or detected while a replay is open (app.demo.DemoRunner.feed).

Keys: Space play / pause, A / D earlier / later attempt, S speed, G the label videos of this attempt
(app.label_screen), W (or Esc, Backspace) close; a click on the timeline jumps there. Every key is also
a button.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.session import load_record

SPEEDS = (1.0, 0.5, 0.25)
DEBOUNCE_S = 0.2
CLOSE_KEYS = ("W", "ESC", "BACKSPACE", "Q")
STATE_WORDS = {
    "both_feet": "Both feet down",
    "steady": "One foot, steady",
    "wobble": "One foot, wobble",
    "hop": "Hop",
    "pause": "Pause",
    "before": "Before the jump",
    "air": "In the air",
    "after": "After landing",
    "unknown": "Not seen",
}


class Replay:
    """The attempts that can be replayed, which one is open, and where it plays."""

    def __init__(self, paths, index: int = -1):
        self.paths = [Path(p) for p in paths]
        self.closed = False
        self.speed = SPEEDS[0]
        self._last_key = ("", -1e9)
        self._cap = None
        self.open(index % len(self.paths))

    def open(self, index: int) -> None:
        from app.demo import _saved_result

        self._close_video()
        self.index, path = index, self.paths[index]
        self.error = None
        self.pos, self.playing, self._drawn = 0.0, True, None
        try:
            rec = load_record(path)
            self.tr, self.events = rec["try"], rec.get("events") or []
            self.result = _saved_result(path, -1, int(rec["meta"]["task"]), rec["meta"].get("leg"))
            self._open_video(path.with_suffix("") / "raw.mp4", rec["meta"].get("consent_level"))
        except (OSError, ValueError, KeyError) as exc:
            self.tr = self.result = None
            self.events, self.playing = [], False
            self.error = f"Cannot open {path.name}: {exc}"

    # ------------------------------------------------------------- time
    @property
    def duration(self) -> float:
        return self.tr.duration if self.tr is not None else 0.0

    def tick(self, now: float) -> None:
        """Move on by the time since the last picture."""
        if self.playing and self._drawn is not None:
            self.pos += max(0.0, now - self._drawn) * self.speed
            if self.pos >= self.duration:
                self.pos, self.playing = self.duration, False
        self._drawn = now

    def seek(self, part: float) -> None:
        self.pos = min(max(part, 0.0), 1.0) * self.duration

    def frame_index(self) -> int:
        """The last frame that had already happened at pos."""
        return max(int(np.searchsorted(self.tr.t, self.pos + 1e-9, side="right")) - 1, 0)

    def state(self) -> str | None:
        for e in self.events:
            if e["start_s"] <= self.pos <= e["end_s"]:
                return e["state"]
        return None

    # ------------------------------------------------------------- keys
    def key(self, k: str, now: float) -> None:
        if k == self._last_key[0] and now - self._last_key[1] < DEBOUNCE_S:
            return
        self._last_key = (k, now)
        if k in CLOSE_KEYS:
            self.close()
        elif k == "SPACE" and self.tr is not None:
            if not self.playing and self.pos >= self.duration:
                self.pos = 0.0
            self.playing = not self.playing
        elif k == "S":
            self.speed = SPEEDS[(SPEEDS.index(self.speed) + 1) % len(SPEEDS)]
        elif k == "A" and self.index > 0:
            self.open(self.index - 1)
        elif k == "D" and self.index < len(self.paths) - 1:
            self.open(self.index + 1)

    def close(self) -> None:
        self.closed = True
        self._close_video()

    # ------------------------------------------------------------- the saved camera picture
    def _open_video(self, path: Path, consent) -> None:
        if consent != 3 or not path.is_file():
            return
        import cv2

        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        if n < 2:  # still being written, or not readable: the points are enough
            cap.release()
            return
        self._cap, self._cap_n, self._cap_at, self._picture = cap, n, -1, None

    def _close_video(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = self._picture = None

    def picture(self) -> np.ndarray | None:
        """The camera picture (unmirrored) at pos, or None without a saved video."""
        if self._cap is None:
            return None
        import cv2

        # raw.mp4 holds the pictures of the try, spread evenly over its length
        last = max(self.tr.n_frames - 1, 1)
        want = round(self.frame_index() / last * (self._cap_n - 1))
        if want < self._cap_at or want > self._cap_at + 30:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            self._cap_at = want - 1
        while self._cap_at < want:
            ok, img = self._cap.read()
            self._cap_at += 1
            if not ok:
                break
            self._picture = img
        return self._picture


# ---------------------------------------------------------------------- drawing


def _geometry() -> tuple[tuple, tuple, tuple]:
    """(x, y, w, h) of the picture, the timeline bar and the card on the right."""
    from app import screen as s

    card_w = min(460, s.VW // 3 + 40)
    x, y = s.VX + s.PAD, s.VY + 60
    w = s.VW - 2 * s.PAD - card_w - 18
    h = s.BAR_Y - 18 - y
    stage = (x, y, w, h - 74)
    bar = (x, y + h - 34, w, 34)
    return stage, bar, (x + w + 18, y, card_w, h)


def timeline_part(x: float, y: float) -> float | None:
    """Where a click at (x, y) is on the timeline bar (0..1), or None when it is outside it."""
    _, (bx, by, bw, bh), _ = _geometry()
    if bx <= x <= bx + bw and by - 8 <= y <= by + bh + 8:
        return float((x - bx) / bw)
    return None


def buttons(replay: Replay) -> list:
    from app import screen as s

    n = len(replay.paths)
    left = [s.Button(None, f"REPLAY · {replay.index + 1} OF {n}", kind="label", colour=s.DIM)]
    right = []
    if replay.index > 0:
        right.append(s.Button("A", "Earlier", "A"))
    if replay.index < n - 1:
        right.append(s.Button("D", "Later", "D"))
    right.append(s.Button("S", f"Speed {replay.speed:g}x", "S", selected=replay.speed != 1.0))
    right.append(s.Button("G", "Label videos", "G"))
    right.append(s.Button("W", "Close replay", "W", "danger"))
    if replay.tr is not None:
        done = replay.pos >= replay.duration
        label = "Pause" if replay.playing else "Play again" if done else "Play"
        right.append(s.Button("SPACE", label, "Space", "primary", s.GREEN))
    s._place(left, right, 12)
    return left + right


def _stage(cv, replay: Replay, x: int, y: int, w: int, h: int) -> None:
    """The figure, mirrored like the main picture, over the camera picture if there is one."""
    import cv2

    from app import screen as s
    from viz.replay import fit_transform

    tr = replay.tr
    img = np.full((h, w, 3), s.BG, dtype=np.uint8)
    picture = replay.picture()
    if picture is None:
        scale, ox, oy = fit_transform(tr.points, (w, h), margin=0.08)
    else:
        ph, pw = picture.shape[:2]
        scale = min(w / pw, h / ph)
        sw, sh = int(pw * scale), int(ph * scale)
        ox, oy = (w - sw) // 2, (h - sh) // 2
        img[oy : oy + sh, ox : ox + sw] = cv2.resize(picture, (sw, sh))
    s.draw_skeleton(img, tr.points[replay.frame_index()], scale, ox, oy)
    cv.img[y : y + h, x : x + w] = img[:, ::-1]


def _timeline(cv, replay: Replay, x: int, y: int, w: int, h: int) -> None:
    from app import screen as s
    from viz.replay import state_colour

    span = max(replay.duration, 1e-6)
    state = replay.state()
    word = STATE_WORDS.get(state, "") if state else ""
    if word:
        cv.rrect(x, y - 25, 12, 12, 0, fill=state_colour(state))
        cv.text(x + 20, y - 19, word, 16, "semibold", s.TEXT, "lm")
    clock = f"{replay.pos:.1f} / {replay.duration:.1f} s"
    cv.text(x + w, y - 19, clock, 16, "semibold", s.TEXT, "rm")
    cv.rrect(x, y, w, h, 0, fill=s.RAISED)
    for e in replay.events:
        a, b = (min(max(e[k] / span, 0.0), 1.0) * w for k in ("start_s", "end_s"))
        cv.rrect(x + a, y, max(b - a, 1), h, 0, fill=state_colour(e["state"]), alpha=0.75)
    at = x + min(replay.pos / span, 1.0) * w
    cv.rrect(at - 2, y - 6, 4, h + 12, 0, fill=s.TEXT)


def _card(cv, replay: Replay, x: int, y: int, w: int, h: int) -> None:
    from app import screen as s

    r = replay.result
    task = int(r["task"])
    cv.frame(x, y, w, h, 14, s.ACCENT, fill=s.SURFACE, fill_alpha=0.95, line_alpha=0.8)
    cv.text(x + 22, y + 32, f"TASK {task}", 24, "display", s.TEXT, "lm")
    cv.text(
        x + w - 22, y + 32, s._task_name(task, r.get("leg")).upper(), 15, "bold", s.ACCENT, "rm"
    )
    word, _small, colour = s._score_words(r)
    size = 46
    while size > 20 and s.measure(word.upper(), size, "display") > w - 44:
        size -= 2
    cv.text(x + w / 2, y + 92, word.upper(), size, "display", colour, "cm", neon=0.5)
    s._result_confidence(
        cv, x + w / 2, y + 140, r, anchor="cm", size=17, caption="Confidence rate  "
    )
    s._stat_rows(cv, s._result_stats(r), x + 22, y + 172, w - 44, 1.0, 60.0)


def draw(cv, replay: Replay, now: float) -> None:
    """The replay over the (dimmed) main picture; the caller draws the buttons."""
    from app import screen as s

    replay.tick(now)
    cv.dim(s.VX, s.VY, s.VW, s.VH, 0.12)
    cv.text(s.VX + s.PAD, s.VY + 34, "REPLAY", 24, "display", s.TEXT, "lm", neon=0.3)
    stage, bar, card = _geometry()
    if replay.tr is None:
        cv.text(s.VX + s.VW / 2, s.VY + s.VH / 2, replay.error, 18, "semibold", s.AMBER, "cm")
        return
    tries = f"Child {replay.tr.meta.get('child', '')} · try {replay.result['try']}"
    cv.text(s.VX + s.VW - s.PAD, s.VY + 34, tries, 16, "medium", s.DIM, "rm")
    _stage(cv, replay, *stage)
    cv.rrect(*stage, 0, border=s.ACCENT, border_alpha=0.5)
    _timeline(cv, replay, *bar)
    _card(cv, replay, *card)
