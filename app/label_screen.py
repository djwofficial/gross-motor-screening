"""The label videos: one slow-motion video per question of the result card, all on one screen (Daryn,
2026-12-23).

After the result cards and the summary of a recording the window shows a grid. Every question of the task
has its own small video of the saved attempt: only the moment its answer is about, slowly, over and over,
with heat on the part of the body that was measured. Below it stand the answer
of the card and the number behind it. A click on a video, or its number key, shows it alone and big with
an explanation; the same again goes back. app.evidence chooses the moment and the heat, app.label_clips
draws the pictures (in a thread, about a second or two for all of them), and this module is the screen.

Everything is read from the saved files. Only app.demo (--show-score) opens it, never testing mode, and it
is never part of a try's ui.mp4.

Keys: 1 to 6 one video, Space play / pause, S speed, A / D earlier / later attempt (with one video
open: the video before / after), W replay of the whole attempt, G (or Esc, Backspace, Q) close. Every
key is also a button.
"""

from __future__ import annotations

import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from app import screen as s
from app.evidence import Body, Evidence, evidence
from app.label_clips import BAND_H, FOOT_H, MARK, TOP_H, Clip, fill, heat_colours
from app.session import load_record

LOOP_S = 4.5  # a video is slowed down so that it takes about this long,
SLOWEST, FASTEST = 0.25, 1.0  # within these speeds
SPEEDS = (("Slow motion", 1.0), ("Extra slow", 0.5), ("Real speed", None))
HOLD_S = 0.8  # the last picture stays this long before the video starts again
VIDEO_WAIT_S = 20.0  # raw.mp4 is written after the card has landed: wait this long for it
DEBOUNCE_S = 0.2
CLOSE_KEYS = ("G", "ESC", "BACKSPACE", "Q")
MOST_COLUMNS = 5
GAP = 12
FLOOR = MARK  # a foot on the floor, in the time strip


def _saved_video(path: Path, consent, stopped, wait_s: float) -> Path | None:
    """raw.mp4 of a saved try with consent level 3 as soon as it is written, or None without one."""
    folder = path.with_suffix("")
    raw, end = folder / "raw.mp4", time.monotonic() + wait_s
    while consent == 3 and not stopped():
        done = (folder / "summary.txt").exists()  # the last file that is written
        if raw.is_file() and (done or (folder / "ui.mp4").exists()):
            return raw
        if done or time.monotonic() > end:
            break
        time.sleep(0.05)
    return None


class Attempt:
    """One saved attempt with its answers and the videos of its questions, made in a thread."""

    def __init__(self, path: Path, wait_s: float = VIDEO_WAIT_S):
        self.path, self.wait_s = path, wait_s
        self.error: str | None = None
        self.result: dict | None = None  # set when the questions and answers can be shown
        self.clips: list[Clip] = []
        self.large: tuple[int, Clip] | None = None  # the big video that is open now
        self._stop = False
        self._video: Path | None = None
        self._video_known = threading.Event()
        self._threads: list[threading.Thread] = []
        self._run(self._read)

    def _run(self, work, *args) -> None:
        def safely():
            try:
                work(*args)
            except Exception as exc:  # a broken file must not stop the window
                if not self._stop:
                    self.error = f"Cannot show {self.path.name}: {exc}"

        thread = threading.Thread(target=safely, name="label-videos", daemon=True)
        self._threads.append(thread)
        thread.start()

    def stopped(self) -> bool:
        return self._stop

    def _read(self) -> None:
        from app.demo import _saved_result

        rec = load_record(self.path)
        meta, self.tr = rec["meta"], rec["try"]
        result = _saved_result(self.path, -1, int(meta["task"]), meta.get("leg"))
        try:
            self.body = Body(self.tr.points, self.tr.t)
        except ValueError:  # no torso in any frame
            self.body = None
        seen = evidence(int(meta["task"]), self.tr.points, self.tr.t, {**result["clues"], **result})
        self.clips = [
            Clip(e, self.tr.points, self.tr.t, self.body, (w, h))
            for e, (_x, _y, w, h) in zip(seen, grid(len(seen)), strict=True)
        ]
        self.result = result
        self._video = _saved_video(self.path, meta.get("consent_level"), self.stopped, self.wait_s)
        self._video_known.set()
        fill(self.clips, self.tr.n_frames, self._video, self.stopped)

    def enlarge(self, i: int | None) -> None:
        """Make the big pictures of video i; until they are there the small ones are shown."""
        if i is None:
            self.large = None
            return
        size = stage()[2:]
        clip = Clip(self.clips[i].ev, self.tr.points, self.tr.t, self.body, size, bare=True)
        self.large = (i, clip)
        self._run(self._fill_large, clip)

    def _fill_large(self, clip: Clip) -> None:
        def stopped() -> bool:
            return self._stop or self.large is None or self.large[1] is not clip

        while not self._video_known.wait(0.05):
            if stopped():
                return
        fill([clip], self.tr.n_frames, self._video, stopped)

    def wait(self, timeout: float = 30.0) -> None:
        """Until every picture is made (tests)."""
        for thread in list(self._threads):
            thread.join(timeout)

    def stop(self) -> None:
        self._stop = True


class LabelVideos:
    """The saved attempts whose label videos can be shown, which one is open, and where they play."""

    def __init__(self, paths, index: int = -1, wait_s: float = VIDEO_WAIT_S):
        self.paths = [Path(p) for p in paths]
        self.wait_s = wait_s
        self.closed = False
        self.speed = 0
        self.playing = True
        self.attempt: Attempt | None = None
        self._last_key = ("", -1e9)
        self.open(index % len(self.paths))

    @property
    def path(self) -> Path:
        return self.paths[self.index]

    def open(self, index: int) -> None:
        if self.attempt is not None:
            self.attempt.stop()
        self.index, self.big = index, None
        self.clock, self._drawn = 0.0, None  # seconds the videos have played
        self._since: dict[int, float] = {}
        self.made_for = _canvas()
        self.attempt = Attempt(self.path, self.wait_s)

    def show(self, i: int | None) -> None:
        """One video big; None, or the same one again: back to all of them."""
        if i is not None and not 0 <= i < len(self.attempt.clips):
            return
        self.big = None if i == self.big else i
        self.attempt.enlarge(self.big)

    # ------------------------------------------------------------- time
    def tick(self, now: float) -> None:
        """Move on by the time since the last picture."""
        if self.made_for != _canvas():  # the window has another shape now: make them again
            self.open(self.index)
        if self.playing and self._drawn is not None:
            self.clock += max(0.0, now - self._drawn)
        self._drawn = now

    def speed_of(self, clip: Clip) -> float:
        factor = SPEEDS[self.speed][1]
        if factor is None:
            return 1.0
        return factor * min(max(float(clip.times[-1]) / LOOP_S, SLOWEST), FASTEST)

    def picture_of(self, clip: Clip) -> int:
        """Which picture of the clip shows now: the last one that had already happened."""
        if not clip.ready:
            return 0
        speed = self.speed_of(clip)
        since = self._since.setdefault(id(clip), self.clock)  # it starts when it is made
        at = (self.clock - since) % (float(clip.times[-1]) / speed + HOLD_S) * speed
        return max(int(np.searchsorted(clip.times, at + 1e-9, side="right")) - 1, 0)

    # ------------------------------------------------------------- keys
    def key(self, k: str, now: float) -> bool:
        """True when the key belongs to this view."""
        if k == self._last_key[0] and now - self._last_key[1] < DEBOUNCE_S:
            return True
        self._last_key = (k, now)
        if self.big is not None and k in ("ESC", "BACKSPACE"):
            self.show(None)
        elif k in CLOSE_KEYS:
            self.close()
        elif k == "SPACE":
            self.playing = not self.playing
        elif k == "S":
            self.speed = (self.speed + 1) % len(SPEEDS)
        elif k in ("A", "D"):
            self._step(-1 if k == "A" else 1)
        elif len(k) == 1 and k.isdigit():
            self.show(int(k) - 1)
        else:
            return False
        return True

    def _step(self, by: int) -> None:
        if self.big is not None:
            self.show((self.big + by) % len(self.attempt.clips))
        elif 0 <= self.index + by < len(self.paths):
            self.open(self.index + by)

    def close(self) -> None:
        self.closed = True
        self.attempt.stop()


# ---------------------------------------------------------------------- where everything is


def _canvas() -> tuple[int, int]:
    return s.VW, s.VH


def _area() -> tuple[int, int, int, int]:
    """(x, y, w, h) of the window below the title and above the buttons."""
    x, y = s.VX + s.PAD, s.VY + 66
    return x, y, s.VW - 2 * s.PAD, s.BAR_Y - 12 - y


def _rows(n: int, w: float, h: float) -> list[int]:
    """How many videos stand in each row, so that a standing child (about 0.6 as wide as high) gets
    as big as possible."""
    best, rows = 0.0, [n]
    for r in range(1, 4):
        most = -(-n // r)
        if most > MOST_COLUMNS or r > n:
            continue
        wide = (w - GAP * (most - 1)) / most
        high = (h - GAP * (r - 1)) / r - TOP_H - FOOT_H
        size = min(high, wide / 0.6)
        if size > best * 1.05:
            best, rows = size, [n // r + (k < n % r) for k in range(r)]
    return rows


def grid(n: int) -> list[tuple[int, int, int, int]]:
    """(x, y, w, h) of every video; the videos of a row share its whole width."""
    x0, y0, w, h = _area()
    rows = _rows(n, w, h)
    high = (h - GAP * (len(rows) - 1)) // len(rows)
    out = []
    for r, count in enumerate(rows):
        edges = np.linspace(0, w + GAP, count + 1).round().astype(int)
        for a, c in zip(edges, edges[1:], strict=False):
            out.append((x0 + int(a), y0 + r * (high + GAP), int(c - a) - GAP, high))
    return out


def _card_w() -> int:
    return min(430, s.VW // 3 + 20)


def stage() -> tuple[int, int, int, int]:
    """(x, y, w, h) of the one big video."""
    x, y, w, h = _area()
    return x, y, w - _card_w() - GAP, h


def video_at(view: LabelVideos, x: float, y: float) -> int | None:
    """The video under the pointer, or None."""
    if view.attempt.result is None:
        return None
    n = len(view.attempt.clips)
    boxes = grid(n)
    if view.big is not None:  # the big video closes itself, the rows of the list open another one
        if _inside(stage(), x, y):
            return view.big
        boxes = _list_rows(n)
    return next((i for i, box in enumerate(boxes) if _inside(box, x, y)), None)


def _inside(box, x: float, y: float) -> bool:
    bx, by, bw, bh = box
    return bx <= x < bx + bw and by <= y < by + bh


def _list_rows(n: int) -> list[tuple[int, int, int, int]]:
    """(x, y, w, h) of the rows next to the big video, one per question, at the end of the card."""
    x, y, w, h = stage()
    high = 32
    top = y + h - 14 - n * high
    return [(x + w + GAP + 12, top + i * high, _card_w() - 24, high) for i in range(n)]


def buttons(view: LabelVideos) -> list:
    right = []
    if view.big is None:
        n = len(view.paths)
        where = f"LABEL VIDEOS · {view.index + 1} OF {n}"
        if view.index > 0:
            right.append(s.Button("A", "Earlier", "A"))
        if view.index < n - 1:
            right.append(s.Button("D", "Later", "D"))
    else:
        where = f"VIDEO {view.big + 1} OF {len(view.attempt.clips)}"
        right += [s.Button("A", "Previous", "A"), s.Button("D", "Next", "D")]
    right.append(s.Button("S", SPEEDS[view.speed][0], "S", selected=view.speed != 0))
    if view.big is None:
        right.append(s.Button("W", "Replay", "W"))
        right.append(s.Button("G", "Close", "G", "danger"))
    else:
        right.append(s.Button("ESC", "All videos", "Esc"))
    play = "Pause" if view.playing else "Play"
    right.append(s.Button("SPACE", play, "Space", "primary", s.GREEN))
    left = [s.Button(None, where, kind="label", colour=s.DIM)]
    s._place(left, right, 12)
    return left + right


# ---------------------------------------------------------------------- drawing


@lru_cache(maxsize=1)
def _sky(w: int, h: int) -> np.ndarray:
    return (s._backdrop() * 0.55).astype(np.uint8)


def draw(cv, view: LabelVideos, now: float, pointer=None) -> None:
    """The whole window; the caller draws the buttons."""
    view.tick(now)
    np.copyto(cv.img, _sky(s.VW, s.VH))
    a = view.attempt
    if a.error is not None or a.result is None:
        what = a.error or "Making the label videos…"
        cv.text(s.VX + s.VW / 2, s.VY + s.VH / 2, what, 20, "semibold", s.DIM, "cm")
        return
    _title(cv, a)
    over = video_at(view, *pointer) if pointer else None
    if view.big is not None:
        _one(cv, view, view.big, over)
        return
    boxes = grid(len(a.clips))
    narrow = min(w for _x, _y, w, _h in boxes)
    size = 16 if narrow < 330 else 18 if narrow < 440 else 20
    for i, box in enumerate(boxes):
        _tile(cv, view, i, box, size, over == i)


def _title(cv, a: Attempt) -> None:
    r, y, x = a.result, s.VY + 36, s.VX + s.PAD
    x += cv.text(x, y, f"TASK {r['task']}", 24, "display", s.TEXT, "lm", neon=0.3) + 16
    name = s._task_name(int(r["task"]), r.get("leg")).upper()
    x += cv.text(x, y, name, 18, "bold", s.ACCENT, "lm", tracking=0.8) + 30
    word, _small, colour = s._score_words(r)
    x += cv.text(x, y, word.upper(), 24, "display", colour, "lm", neon=0.4) + 14
    s._result_confidence(cv, x, y, r, size=17)
    x = s.VX + s.VW - s.PAD  # what the colours mean
    x -= cv.text(x, y, "more", 15, "semibold", s.TEXT, "rm") + 10 + 130
    _bar(cv, x, y - 5, 130, 10, 1.0)
    cv.text(x - 10, y, "less", 15, "semibold", s.DIM, "rm")


def _bar(cv, x, y, w: int, h: int, value: float) -> None:
    """A bar filled up to value (0..1) with the heat colours."""
    x, y, w, h = int(round(x)), int(round(y)), int(w), int(h)
    cv.img[y : y + h, x : x + w] = s.RAISED
    n = int(round(w * min(max(value, 0.0), 1.0)))
    steps = np.linspace(0, 255, w).round().astype(int)[:n]
    cv.img[y : y + h, x : x + n] = heat_colours()[steps][None]


def _columns(clip: Clip, w: int) -> np.ndarray:
    """The frame of the try that belongs to every pixel column of a time strip w wide."""
    first, last = clip.t[clip.index[0]], clip.t[clip.index[-1]]
    at = np.searchsorted(clip.t, np.linspace(first, last, w))
    return np.clip(at, 0, len(clip.t) - 1)


def _chart(cv, clip: Clip, frame: int, x: int, y: int, w: int, h: int, names: bool = False):
    """The strip between a video and its answer: who stood on the floor when (with the time between
    the two feet), a height over time, or how hot it is now with the mark from which on it is a YES."""
    e = clip.ev
    x, y, w, h = int(x), int(y), int(w), int(h)
    if e.lanes:
        side = 0
        if names:
            side = max(int(s.measure(lane.name, 13, "semibold")) for lane in e.lanes) + 10
        elif len(e.lanes) > 1:
            side = 16
        x, w = x + side, w - side
        columns, n = _columns(clip, w), len(e.lanes)
        high = min((h - 4 * (n - 1)) // n, 10)
        y += (h - n * high - 4 * (n - 1)) // 2
        t = clip.t[columns]
        alone = np.zeros(
            w, bool
        )  # between the two moments one foot is on the floor without the other
        if e.gap is not None:
            alone = (t >= e.gap[0] - 1e-6) & (t < e.gap[1] - 1e-6)
            alone[min(int(np.searchsorted(t, e.gap[0])), w - 1)] = True
        for row, lane in enumerate(e.lanes):
            top = y + row * (high + 4)
            on = lane.on[columns]
            colours = np.where(on[:, None], FLOOR, s.RAISED)
            colours[on & alone] = heat_colours()[205]
            cv.img[top : top + high, x : x + w] = colours[None]
            if side:
                name = lane.name if names else lane.name[0]
                cv.text(x - side, top + high / 2, name, 13, "semibold", s.DIM, "lm")
        h = n * high + 4 * (n - 1)
    elif e.gauge is not None:
        thick = max(h // 3, 5)
        _bar(cv, x, y + h - thick, w, thick, float(e.gauge[frame]))
        if e.tick is not None:
            at = int(round(x + w * e.tick))
            cv.rrect(at - 1, y + h - thick - 4, 2, thick + 4, 0, fill=s.TEXT)
            size = 11 if h < 30 else 14
            cv.text(at + 5, y + (h - thick) / 2, "YES", size, "bold", s.DIM, "lm", shadow=True)
        return
    else:
        return
    now = np.searchsorted(clip.t[_columns(clip, w)], clip.t[frame])  # the moment that shows
    cv.rrect(x + min(int(now), w - 2), y - 2, 2, h + 4, 0, fill=s.TEXT)


def _seen(cv, e: Evidence, frame: int, left: float, right: float, mid: float, size: int) -> None:
    """The answer of the card on the left, the number of this moment on the right."""
    if e.seen.answer is None:
        cv.text(left, mid, "Not measured", size, "medium", s.FAINT, "lm")
        return
    stat = s._Stat(e.seen.question, None, answer=e.seen.answer, sure=e.seen.sure)
    s._answer(cv, stat, left, int(mid), 34, 1.0)
    said = e.said[frame] if e.said is not None else ""
    if said:
        while size > 12 and s.measure(said, size, "semibold") > right - left - 68:
            size -= 1
        cv.text(right, mid, said, size, "semibold", s.TEXT, "rm")


def _tile(cv, view: LabelVideos, i: int, box, size: int, hovered: bool) -> None:
    """One video of the grid: the question on top, the strip, the answer and its number below."""
    x, y, w, h = box
    clip = view.attempt.clips[i]
    e, k = clip.ev, view.picture_of(clip)
    if clip.pictures:
        cv.img[y : y + h, x : x + w] = clip.pictures[k]
    else:
        cv.img[y : y + h, x : x + w] = s.SURFACE
    if not clip.ready:
        cv.text(x + w / 2, y + h / 2, "Making the video…", 15, "medium", s.DIM, "cm", shadow=True)
    line = s.ACCENT if hovered else s.LINE
    cv.rrect(x, y, w, h, 0, border=line, border_alpha=0.9, bw=1 + hovered)
    speed = f"{view.speed_of(clip):.2g}×"
    lines = s.wrap(e.seen.question, size, "semibold", w - 80, 2)
    first = y + (TOP_H / 2 if len(lines) == 1 else TOP_H / 2 - (size + 1) / 2 + 2)
    cv.text(x + 14, first, str(i + 1), size - 2, "bold", s.ACCENT, "lm", 0.85)
    cv.text(x + w - 12, first, speed, 13, "semibold", s.FAINT, "rm")
    for row, words in enumerate(lines):
        cv.text(x + 34, first + row * (size + 1), words, size, "semibold", s.TEXT, "lm")
    foot, frame = y + h - FOOT_H, int(clip.index[k])
    _chart(cv, clip, frame, x + 12, foot - BAND_H + 6, w - 24, BAND_H - 8)
    _seen(cv, e, frame, x + 12, x + w - 12, foot + FOOT_H / 2 - 1, max(16, size - 1))


def _one(cv, view: LabelVideos, i: int, over: int | None) -> None:
    """One video big, with what the colours mean next to it."""
    import cv2

    a = view.attempt
    x, y, w, h = stage()
    clip = a.clips[i]
    if a.large is not None and a.large[0] == i and a.large[1].ready:
        clip = a.large[1]
    k = view.picture_of(clip)
    cv.img[y : y + h, x : x + w] = s.BG
    if clip.pictures:
        picture = clip.pictures[k]
        if clip.size != (w, h):  # the small one, until the big one is made
            part = min(w / picture.shape[1], h / picture.shape[0])
            picture = cv2.resize(picture, None, fx=part, fy=part)[:h, :w]
        ph, pw = picture.shape[:2]
        px, py = x + (w - pw) // 2, y + (h - ph) // 2
        cv.img[py : py + ph, px : px + pw] = picture
    cv.rrect(x, y, w, h, 0, border=s.ACCENT, border_alpha=0.5)
    cv.text(x + w - 14, y + h - 22, f"{view.speed_of(clip):.2g}×", 16, "bold", s.DIM, "rm")
    _explain(cv, clip, int(clip.index[k]), x + w + GAP, y, _card_w(), h)
    for row, (other, box) in enumerate(zip(a.clips, _list_rows(len(a.clips)), strict=True)):
        _list_row(cv, other.ev, row, box, row == i, row == over)


def _explain(cv, clip: Clip, frame: int, x: int, y: int, w: int, h: int) -> None:
    e = clip.ev
    cv.frame(x, y, w, h, 14, s.ACCENT, fill=s.SURFACE, fill_alpha=0.95, line_alpha=0.8)
    left, wide = x + 24, w - 48
    y += 44
    for words in s.wrap(e.seen.question, 26, "bold", wide, 3):
        cv.text(left, y, words, 26, "bold", s.TEXT, "lm")
        y += 32
    y += 20
    _seen(cv, e, frame, left, left + wide, y, 22)
    if e.lanes or e.gauge is not None:
        y += 34
        _chart(cv, clip, frame, left, y, wide, 40, names=True)
        y += 40
    y += 46
    about = e.about if e.seen.answer is not None else "The app could not measure this one."
    for words in s.wrap(about, 18, "medium", wide, 6):
        cv.text(left, y, words, 18, "medium", s.TEXT, "lm")
        y += 25
    y += 10
    notes = ["More heat is not better or worse, only more."]
    if e.seen.answer is not None and not e.seen.sure:
        notes.append(s.UNSURE_NOTE)
    for note in notes:
        cv.text(left, y, note, 15, "medium", s.DIM, "lm")
        y += 23


def _list_row(cv, e: Evidence, i: int, box, here: bool, hovered: bool) -> None:
    """A row of the list next to the big video: its number, the question and the answer."""
    x, y, w, h = box
    if here or hovered:
        fill, alpha = (s.ACCENT, 0.16) if here else (s.LINE, 0.5)
        cv.rrect(x, y + 1, w, h - 2, 4, fill=fill, alpha=alpha)
    mid, colour = y + h / 2, s.TEXT if here or hovered else s.DIM
    cv.text(x + 12, mid, str(i + 1), 14, "bold", s.ACCENT if here else s.DIM, "lm")
    answer = {True: "YES", False: "NO", None: "–"}[e.seen.answer]
    if e.seen.answer is not None and not e.seen.sure:
        answer += " ?"
    size = 16
    while size > 12 and s.measure(e.seen.question, size, "semibold") > w - 104:
        size -= 1
    cv.text(x + 34, mid, e.seen.question, size, "semibold", colour, "lm")
    cv.text(x + w - 10, mid, answer, 15, "bold", colour, "rm")
