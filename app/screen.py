"""The one fullscreen window of the live laptop. Owner: Daryn (cyber HUD look: Marty, 2026-11-26).

Both entry points draw with this module:
    python -m app.ui ...                 testing mode: never a score on screen (show_score=False)
    python -m app.ui ... --show-score    and python -m app.demo: live score + last saved try

Look: a space-cyber game HUD over the edge-to-edge camera (or stick figure): dark space colours,
neon cyan accent with a soft glow, thin cut-corner (chamfered) frames, faint scan lines and a tech
font (Orbitron for big text, Rajdhani for the rest, both SIL OFL 1.1, in app/fonts/; the system
font is used if the files are missing). Every keyboard shortcut is also clickable; F toggles
fullscreen. Setup and confirm states use centred frames for typing or checking a try.

Phases of one try:
    floor plate   a fake-3D plate lying on the floor at the start area (no floor detection: the
                  tilt constants PLATE_* are guesses); it fills with blinking green ("READY") when
                  both ankles stand on it (visual only, it is not a start gate)
    countdown     gesture mode: glitching neon 3-2-1 in a segmented ring, then "GO"
    detection     top right: the task panel (TASK n, task name); show_score: on the left edge an
                  evaluation bar with the live Bad / Good / Perfect probabilities
    result        a big centred box when an attempt ends, which then flies into the right sidebar
    sidebar       show_score: one row per attempt of this recording, newest on top
    label videos  show_score: after the summary of a recording, one slow-motion video per question
                  over the whole window (app.label_screen); an open hand still starts the next one

Scores: Bad red, Good yellow-green, Perfect green. Every animation runs on time (_clock, which is
time.monotonic, or the Runner's stream seconds for windows the Runner defines), never on frame
counts: pose runs at ~8 fps on a CPU.

Size: run_window draws in the shape of the area the fullscreen window really has (window_area),
so no grey bar is left: OpenCV keeps the picture's shape and fills the rest with grey. On a Mac
laptop that area is the screen without the notch strip (14 inch: 1512x949 points, not 1512x982);
on a Full HD monitor the pictures are 1920x1080. The camera picture fills the height; pose
detection always used the whole picture (MAX_SIDE_CROP cuts a little of the sides on screen only
when the shapes differ).

render() only reads the Runner, never changes it (animation state lives here, in _ANIM). With
show_score=False it never reads runner.live or runner.result, so no score can reach the screen in
testing mode. Pose detection always ran on the unmirrored picture; only this picture is mirrored.
Screening aid only, never a diagnosis.
"""

from __future__ import annotations

import math
import os
import sys
import time
import weakref
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import local

import numpy as np

from app.observe import EXTRA, FOOT_UP, observe
from app.session import AGE_RANGE_MONTHS, age_in_range, prediction_confidence_text
from common import body25 as b
from model.predict import CHECK_BY_TEACHER_BELOW

W, H = 1280, 720  # changed by set_size() when the window opens
PAD = 24
VX, VY, VW, VH = 0, 0, W, H
BAR_H = 36
BAR_Y = H - BAR_H - 6
RADIUS = 0
CARD_W = 320
MAX_CANVAS_H = 1080  # bigger screens are drawn at this height and scaled up by the window
MIN_CANVAS_H = 720
MAX_SIDE_CROP = 0.08  # on screen only: cut at most this much of each side of the camera picture

# Floor plate: a trapezoid lying on the floor at the start area. GUESSES (a webcam has no depth and
# nothing here detects the floor): tune them by eye on the real room.
PLATE_DEPTH = 1.0  # far edge above the near edge by this fraction of the start-area height
PLATE_TOP_INSET = 0.16  # far edge narrower by this fraction of the plate width, on each side
PLATE_BRACKET = 0.2  # corner bracket arm, as a fraction of the plate side (floor units)
PLATE_GRID = 4  # grid cells per side on the plate
READY_MIN_SCORE = 0.3  # an ankle with a lower score is not counted (as live.start_area.MIN_SCORE)

# Animation lengths in seconds (presentation choices, not movement thresholds).
TASK_SWAP_S = 0.4  # task panel: glitch out the old task, flicker in the new one
GO_S = 0.5  # "GO" after the countdown
BOX_IN_S = 0.6  # result box opens
BOX_OUT_S = 0.5  # result box closes and flies into the sidebar
VERDICT_S = 1.0
STATS_FADE_S = 0.2
STATS_HOLD_S = 4.5  # time to read up to 10 rows (a presentation choice; was 2.2 for 2 rows)
STAT_ROW_GAP_S = 0.09  # the rows of the result card come in one after another, top first
STAT_ROW_IN_S = 0.16
STATS_START_S = BOX_IN_S + VERDICT_S
BOX_SHOW_S = STATS_START_S + STATS_FADE_S + STATS_HOLD_S + BOX_OUT_S
SPLASH_S = 2.0
ROW_FLASH_S = 0.6  # a sidebar row flashes when its result lands
BAR_TAU_S = 0.25  # evaluation bar easing time constant
SCANLINE_GAIN = 0.86  # every 3rd row of the picture this bright: faint scan lines

_clock = time.monotonic  # replaced by scripts/preview_cyber_ui.py to render chosen moments


def set_size(w: int, h: int) -> None:
    """Draw every picture at w x h from now on (run_window: the screen's own size)."""
    global W, H, VW, VH, BAR_Y
    W, H = int(w), int(h)
    VW, VH = W, H
    BAR_Y = H - BAR_H - 6
    _CANVAS_WORKSPACE.images.clear()
    _backdrop.cache_clear()
    _vignette.cache_clear()
    _fade_ramp.cache_clear()
    _fade_x_mask.cache_clear()


def screen_size() -> tuple[int, int] | None:
    """Size of the main display in points (Mac: CoreGraphics; Windows: user32), or None."""
    import ctypes

    try:
        if sys.platform == "darwin":
            import ctypes.util

            cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
            cg.CGMainDisplayID.restype = ctypes.c_uint32
            for name in ("CGDisplayPixelsWide", "CGDisplayPixelsHigh"):
                getattr(cg, name).restype = ctypes.c_size_t
                getattr(cg, name).argtypes = [ctypes.c_uint32]
            d = cg.CGMainDisplayID()
            w, h = int(cg.CGDisplayPixelsWide(d)), int(cg.CGDisplayPixelsHigh(d))
        elif sys.platform == "win32":
            user32 = ctypes.windll.user32
            w, h = int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        else:
            return None
    except (OSError, AttributeError, TypeError):
        return None
    return (w, h) if w > 0 and h > 0 else None


def canvas_size(screen: tuple[int, int]) -> tuple[int, int]:
    """The drawing size for a screen or window area: its shape, MIN..MAX_CANVAS_H tall.

    Both numbers are even (ui.mp4 needs that). An area like 1512x949 has no even size of exactly
    its shape, so a slightly smaller one that matches best is used (1504x944), not a grey line."""
    w, h = screen
    top = int(round(min(max(h, MIN_CANVAS_H), MAX_CANVAS_H) / 2)) * 2
    best, best_err = (0, 0), math.inf
    for ch in range(top, max(top - 40, MIN_CANVAS_H - 1), -2):
        cw = int(round(w * ch / h / 2)) * 2
        err = abs(cw * h - w * ch) / (w * ch)
        if err < best_err - 1e-9:
            best, best_err = (cw, ch), err
    return best


@lru_cache(maxsize=1)
def _mac_window_api():
    """CoreGraphics and CoreFoundation with the few signatures window_area needs."""
    import ctypes
    import ctypes.util

    ptr = ctypes.c_void_p
    cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    for fn, res, args in (
        (cg.CGWindowListCopyWindowInfo, ptr, [ctypes.c_uint32, ctypes.c_uint32]),
        (
            cf.CFPropertyListCreateData,
            ptr,
            [ptr, ptr, ctypes.c_long, ctypes.c_ulong, ptr],
        ),
        (cf.CFDataGetLength, ctypes.c_long, [ptr]),
        (cf.CFDataGetBytePtr, ptr, [ptr]),
        (cf.CFRelease, None, [ptr]),
    ):
        fn.restype, fn.argtypes = res, args
    return cg, cf


def window_area() -> tuple[int, int] | None:
    """Size in points of this program's biggest window on screen now (Mac only), or None.

    cv2.getWindowImageRect gives the picture's size there, not the window's, and the fullscreen
    window is smaller than the screen on a laptop with a notch, so macOS itself is asked."""
    if sys.platform != "darwin":
        return None
    import ctypes
    import plistlib

    try:
        cg, cf = _mac_window_api()
        wins = cg.CGWindowListCopyWindowInfo(1, 0)  # 1 = kCGWindowListOptionOnScreenOnly
        if not wins:
            return None
        data = cf.CFPropertyListCreateData(None, wins, 200, 0, None)  # 200 = binary plist
        cf.CFRelease(wins)
        if not data:
            return None
        raw = ctypes.string_at(cf.CFDataGetBytePtr(data), cf.CFDataGetLength(data))
        cf.CFRelease(data)
        sizes = [
            (int(w["kCGWindowBounds"]["Width"]), int(w["kCGWindowBounds"]["Height"]))
            for w in plistlib.loads(raw)
            if w.get("kCGWindowOwnerPID") == os.getpid()
        ]
    except (OSError, AttributeError, TypeError, KeyError, ValueError):
        return None
    w, h = max(sizes, key=lambda s: s[0] * s[1], default=(0, 0))
    return (w, h) if w >= 640 and h >= 360 else None


def _hide_mac_title_bar() -> None:
    """Hide the title bar macOS lays over the top 28 points of a fullscreen window (Mac only).

    It is a separate window (NSToolbarFullScreenWindow) that can stay there the whole time, over
    the close button and the status line; a click there now goes to the GUI. The title bar of the
    normal window (F) is not touched."""
    if sys.platform != "darwin":
        return
    import ctypes
    import ctypes.util

    ptr = ctypes.c_void_p
    try:
        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        for fn in (objc.objc_getClass, objc.sel_registerName):
            fn.restype, fn.argtypes = ptr, [ctypes.c_char_p]
        objc.object_getClassName.restype = ctypes.c_char_p
        objc.object_getClassName.argtypes = [ptr]

        def send(obj, name: bytes, *args, res=ptr, types=()):
            call = ctypes.CFUNCTYPE(res, ptr, ptr, *types)(("objc_msgSend", objc))
            return call(obj, objc.sel_registerName(name), *args)

        cls = objc.objc_getClass(b"NSApplication")
        if not cls:
            return  # no window toolkit loaded (tests)
        windows = send(send(cls, b"sharedApplication"), b"windows")
        for i in range(send(windows, b"count", res=ctypes.c_ulong)):
            win = send(windows, b"objectAtIndex:", i, types=(ctypes.c_ulong,))
            if b"ToolbarFullScreen" in objc.object_getClassName(win):
                send(win, b"setAlphaValue:", 0.0, res=None, types=(ctypes.c_double,))
                send(win, b"setIgnoresMouseEvents:", True, res=None, types=(ctypes.c_bool,))
    except (OSError, AttributeError, TypeError):
        return


class _WindowFit:
    """Keeps the canvas in the shape of the window (no grey bars): fullscreen, after F, and on
    another display. Two equal readings are needed: macOS animates fullscreen."""

    EVERY_S = 0.5
    TITLE_BAR_H = 28  # points, of a normal Mac window (measured on macOS 27, 2026-12-22)

    def __init__(self):
        self.last: tuple[int, int] | None = None
        self.t_next = 0.0

    def update(self, state: str, now: float, fullscreen: bool = True) -> bool:
        """True when the canvas size changed. Never during a recording: ui.mp4 has one size."""
        if now < self.t_next:
            return False
        self.t_next = now + self.EVERY_S
        if fullscreen:
            _hide_mac_title_bar()
        if state in ("countdown", "recording", "confirm"):
            return False
        area = window_area()
        if area is not None and not fullscreen:
            area = (area[0], area[1] - self.TITLE_BAR_H)
        settled, self.last = area is not None and area == self.last, area
        if not settled or canvas_size(area) == (W, H):
            return False
        set_size(*canvas_size(area))
        return True


WINDOW_TITLE = "Gross motor screening"


def _bgr(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


BG = _bgr("#05070f")  # deep space
SURFACE = _bgr("#0a1124")
RAISED = _bgr("#101b34")
LINE = _bgr("#1f3654")
TEXT = _bgr("#e8f8ff")
DIM = _bgr("#a3bdd1")
FAINT = _bgr("#6d87a0")
ACCENT = _bgr("#00e5ff")  # neon cyan
GREEN = _bgr("#00ff6a")  # Perfect, ready, ok
LIME = _bgr("#c6ff3d")  # Good
RED = _bgr("#ff3355")  # Bad, recording, stop
AMBER = _bgr("#ffb547")  # warnings only (paused, locked, outside the age range)
LETTERBOX = _bgr("#020308")
NEUTRAL = _bgr("#0a0f1a")
SHADOW = _bgr("#000207")

STATE_COLOURS = {
    "setup": FAINT,
    "readiness": ACCENT,
    "idle": DIM,
    "ready": GREEN,
    "countdown": ACCENT,
    "recording": RED,
    "confirm": AMBER,
}
STATE_NAMES = {
    "setup": "New child",
    "readiness": "Readiness check",
    "idle": "Waiting",
    "ready": "Ready",
    "countdown": "Get ready",
    "recording": "Recording",
    "confirm": "Check the try",
}
SCORE_NAMES = dict(b.LABELS)
SCORE_COLOURS = {0: RED, 1: LIME, 2: GREEN}
SCORE_WORDS = {
    0: "did not complete the task this time",
    1: "completed the task with some difficulty",
    2: "completed the task smoothly",
}
TASK_SHORT = {1: "Stand", 2: "Hop", 3: "Jump"}
MODE_NAMES = {"auto": "Auto", "manual": "Manual", "gesture": "Gesture"}

_RIGHT_PTS = {b.R_SHOULDER, b.R_ELBOW, b.R_WRIST, b.R_HIP, b.R_KNEE, b.R_ANKLE, b.R_EYE, b.R_EAR}
_RIGHT_PTS |= set(b.RIGHT_FOOT)
_LEFT_PTS = {b.L_SHOULDER, b.L_ELBOW, b.L_WRIST, b.L_HIP, b.L_KNEE, b.L_ANKLE, b.L_EYE, b.L_EAR}
_LEFT_PTS |= set(b.LEFT_FOOT)
FIG_RIGHT, FIG_LEFT, FIG_MID = _bgr("#ff9f43"), _bgr("#2fa8ff"), _bgr("#eafcff")
MIN_SCORE = 0.05

# ---------------------------------------------------------------------- fonts and text

FONT_DIR = Path(__file__).resolve().parent / "fonts"
_WEIGHTS = ("regular", "medium", "semibold", "bold")
_RAJDHANI = {"regular": "Regular", "medium": "Medium", "semibold": "SemiBold", "bold": "Bold"}
_ORBITRON = FONT_DIR / "Orbitron-Variable.ttf"


def _system_font_sources() -> dict[str, tuple[str, int, str | None]]:
    """The system font (SF Pro on Mac, Segoe UI on Windows, DejaVu Sans from matplotlib)."""
    if sys.platform == "darwin":
        sf = "/System/Library/Fonts/SFNS.ttf"  # SF Pro, variable
        if os.path.exists(sf):
            return {w: (sf, 0, w.capitalize()) for w in _WEIGHTS}
        hn = "/System/Library/Fonts/HelveticaNeue.ttc"  # 0 Regular, 1 Bold, 10 Medium
        if os.path.exists(hn):
            index = {"regular": 0, "medium": 10, "semibold": 10, "bold": 1}
            return {w: (hn, index[w], None) for w in _WEIGHTS}
    if sys.platform == "win32":
        d = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        files = {
            "regular": "segoeui.ttf",
            "medium": "seguisb.ttf",
            "semibold": "seguisb.ttf",
            "bold": "segoeuib.ttf",
        }
        if all((d / f).exists() for f in files.values()):
            return {w: (str(d / f), 0, None) for w, f in files.items()}
    try:
        import matplotlib

        d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        reg, bold = str(d / "DejaVuSans.ttf"), str(d / "DejaVuSans-Bold.ttf")
        if os.path.exists(reg) and os.path.exists(bold):
            return {
                "regular": (reg, 0, None),
                "medium": (reg, 0, None),
                "semibold": (bold, 0, None),
                "bold": (bold, 0, None),
            }
    except ImportError:
        pass
    return {}


@lru_cache(maxsize=1)
def _font_sources() -> dict[str, tuple[str, int, str | None]]:
    """weight -> (font file, index in a .ttc, variation name of a variable font).

    regular..bold: Rajdhani from app/fonts (else the system font); display: Orbitron Bold for big
    text (else the bold weight). Orbitron has no middle dot: never give it a string with one.
    """
    raj = {w: FONT_DIR / f"Rajdhani-{n}.ttf" for w, n in _RAJDHANI.items()}
    if all(p.exists() for p in raj.values()):
        src = {w: (str(p), 0, None) for w, p in raj.items()}
    else:
        src = _system_font_sources()
    if _ORBITRON.exists():
        src["display"] = (str(_ORBITRON), 0, "Bold")
    elif "bold" in src:
        src["display"] = src["bold"]
    return src


@lru_cache(maxsize=96)
def _font(size: int, weight: str = "regular"):
    from PIL import ImageFont

    src = _font_sources().get(weight)
    if src is not None:
        path, index, variation = src
        try:
            font = ImageFont.truetype(path, size, index=index)
            if variation:
                try:
                    font.set_variation_by_name(variation)
                except (OSError, ValueError):
                    pass
            return font
        except OSError:
            pass
    return ImageFont.load_default(size)


@lru_cache(maxsize=96)
def _metrics(size: int, weight: str) -> tuple[int, int, float]:
    """(ascent, descent, middle of the capital letters measured from the top of the line)."""
    f = _font(size, weight)
    asc, desc = f.getmetrics()
    _, y0, _, y1 = f.getbbox("H")
    return asc, desc, (y0 + y1) / 2


@lru_cache(maxsize=4096)
def measure(s: str, size: int = 16, weight: str = "regular", tracking: float = 0.0) -> float:
    """Width of one line of text in pixels; tracking = extra pixels between letters."""
    f = _font(size, weight)
    if tracking:
        return float(sum(f.getlength(ch) for ch in s) + tracking * max(len(s) - 1, 0))
    return float(f.getlength(s))


@lru_cache(maxsize=256)
def _ink(s: str, size: int, weight: str, tracking: float = 0.0) -> np.ndarray:
    """Alpha uint8 (h, w, 1) of one line of text, drawn 2 px in from the left of the line box."""
    from PIL import Image, ImageDraw

    f = _font(size, weight)
    asc, desc = f.getmetrics()
    im = Image.new("L", (max(1, math.ceil(measure(s, size, weight, tracking)) + 4), asc + desc), 0)
    draw = ImageDraw.Draw(im)
    if tracking:
        pen = 2.0
        for ch in s:
            draw.text((pen, 0), ch, font=f, fill=255)
            pen += f.getlength(ch) + tracking
    else:
        draw.text((2, 0), s, font=f, fill=255)
    return np.asarray(im, dtype=np.uint8)[..., None]


@lru_cache(maxsize=128)
def _halo(
    s: str, size: int, weight: str, spread: float = 2.2, tracking: float = 0.0
) -> tuple[np.ndarray, int]:
    """A soft halo that follows the letters (blurred ink), and its padding in pixels."""
    import cv2

    ink = _ink(s, size, weight, tracking)[..., 0]
    pad = max(3, size // 6)
    big = np.pad(ink, pad)
    halo = cv2.GaussianBlur(big, (0, 0), sigmaX=pad / spread)
    return cv2.convertScaleAbs(halo, alpha=2.2)[..., None], pad


def wrap(s: str, size: int, weight: str, max_w: float, max_lines: int | None = None) -> list[str]:
    """Greedy word wrap; the last kept line ends with an ellipsis if text was cut."""
    lines, cur = [], ""
    for word in str(s).split():
        t = f"{cur} {word}" if cur else word
        if not cur or measure(t, size, weight) <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and measure(last + "…", size, weight) > max_w:
            last = last[:-1]
        lines[-1] = last.rstrip() + "…"
    return lines


# ---------------------------------------------------------------------- masks and backdrops


@lru_cache(maxsize=256)
def _rr_mask(w: int, h: int, r: int) -> np.ndarray:
    """Anti-aliased rounded-rectangle alpha uint8 (h, w, 1), drawn 4x larger and scaled down."""
    import cv2

    k = 4
    big = np.zeros((h * k, w * k), np.uint8)
    rk = r * k
    if rk <= 0:
        big[:] = 255
    else:
        cv2.rectangle(big, (rk, 0), (w * k - 1 - rk, h * k - 1), 255, -1)
        cv2.rectangle(big, (0, rk), (w * k - 1, h * k - 1 - rk), 255, -1)
        for cx, cy in ((rk, rk), (w * k - 1 - rk, rk), (rk, h * k - 1 - rk)):
            cv2.circle(big, (cx, cy), rk, 255, -1, cv2.LINE_AA)
        cv2.circle(big, (w * k - 1 - rk, h * k - 1 - rk), rk, 255, -1, cv2.LINE_AA)
    small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    return small[..., None]


@lru_cache(maxsize=64)
def _ring_mask(w: int, h: int, r: int, bw: int) -> np.ndarray:
    outer = _rr_mask(w, h, r)
    inner = np.zeros_like(outer)
    if w > 2 * bw and h > 2 * bw:
        inner[bw : h - bw, bw : w - bw] = _rr_mask(w - 2 * bw, h - 2 * bw, max(r - bw, 0))
    return outer - inner


def _chamfer_points(w: float, h: float, cut: float) -> np.ndarray:
    """Outline of a box with the top-left and bottom-right corners cut at 45 degrees."""
    return np.array(
        [[cut, 0], [w, 0], [w, h - cut], [w - cut, h], [0, h], [0, cut]], dtype=np.float64
    )


@lru_cache(maxsize=128)
def _chamfer_mask(w: int, h: int, cut: int) -> np.ndarray:
    """Anti-aliased alpha uint8 (h, w, 1) of a chamfered box (fill)."""
    import cv2

    k = 4
    big = np.zeros((h * k, w * k), np.uint8)
    pts = np.round(_chamfer_points(w * k - 1, h * k - 1, cut * k)).astype(np.int32)
    cv2.fillPoly(big, [pts], 255, cv2.LINE_AA)
    small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    return small[..., None]


@lru_cache(maxsize=128)
def _chamfer_line(w: int, h: int, cut: int, bw: int = 1) -> np.ndarray:
    """Anti-aliased alpha uint8 (h, w, 1) of the chamfered outline only."""
    import cv2

    k = 4
    big = np.zeros((h * k, w * k), np.uint8)
    inset = bw * k / 2
    pts = _chamfer_points(w * k - 1 - 2 * inset, h * k - 1 - 2 * inset, cut * k) + inset
    cv2.polylines(big, [np.round(pts).astype(np.int32)], True, 255, bw * k, cv2.LINE_AA)
    small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    return small[..., None]


@lru_cache(maxsize=64)
def _chamfer_glow(w: int, h: int, cut: int, spread: int = 8) -> tuple[np.ndarray, int]:
    """Soft neon glow (blurred outline) around a chamfered box, and its padding."""
    import cv2

    line = np.pad(_chamfer_line(w, h, cut, 2)[..., 0], spread * 2)
    glow = cv2.GaussianBlur(line, (0, 0), sigmaX=spread / 2)
    return cv2.convertScaleAbs(glow, alpha=2.0)[..., None], spread * 2


_ALPHA_Q = 24  # frame alphas are cached in steps of 1/24 (invisible, keeps the cache finite)
_SPRITE_AREA = 160_000  # px incl. glow padding: small frames composite once, big ones layer


@lru_cache(maxsize=64)
def _frame_sprite(
    w: int, h: int, cut: int, colour, fill, fq: int, lq: int, gq: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """frame()'s fill+glow+line composited once: (premultiplied colour + 0.5, 1 - alpha, pad).

    Blending the sprite is one multiply-add over the box instead of three alpha paints."""
    pad = 16 if gq > 0 else 0
    alpha = np.zeros((h + 2 * pad, w + 2 * pad, 1), np.float32)
    pre = np.zeros((h + 2 * pad, w + 2 * pad, 3), np.float32)

    def over(mask: np.ndarray, col, strength: float, off: int) -> None:
        mh, mw = mask.shape[:2]
        sl = (slice(off, off + mh), slice(off, off + mw))
        la = mask.astype(np.float32) * (strength / 255.0)
        c = np.asarray(col, np.float32)
        pre[sl] *= 1.0 - la
        pre[sl] += c * la
        alpha[sl] *= 1.0 - la
        alpha[sl] += la

    if fill is not None and fq > 0:
        over(_chamfer_mask(w, h, cut), fill, fq / _ALPHA_Q, pad)
    if gq > 0:
        over(_chamfer_glow(w, h, cut)[0], colour, gq / _ALPHA_Q, 0)
    if lq > 0:
        over(_chamfer_line(w, h, cut), colour, lq / _ALPHA_Q, pad)
    return np.ascontiguousarray(pre + 0.5), np.ascontiguousarray(1.0 - alpha), pad


@lru_cache(maxsize=24)
def _scrim_parts(
    w: int, h: int, a_left: float, a_right: float, v_feather: int, colour
) -> tuple[np.ndarray, np.ndarray]:
    """fade_x as two cached uint8 layers: gain (255 - alpha) and premultiplied colour."""
    m3 = np.repeat(_fade_x_mask(w, h, a_left, a_right, v_feather), 3, axis=2)
    gain = np.ascontiguousarray(255 - m3)
    pre = np.round(np.asarray(colour, np.float32) * (m3.astype(np.float32) / 255.0))
    return gain, pre.astype(np.uint8)


@lru_cache(maxsize=16)
def _fade_parts(
    w: int, h: int, a_top: float, a_bottom: float, colour
) -> tuple[np.ndarray, np.ndarray]:
    """fade as two cached uint8 layers: gain (255 - alpha) and premultiplied colour."""
    a = np.round(_fade_ramp(h, a_top, a_bottom) * 255.0).astype(np.uint16)
    a3 = np.broadcast_to(a, (h, w, 3))
    gain = np.ascontiguousarray(255 - a3).astype(np.uint8)
    pre = np.round(np.asarray(colour, np.float32) * (a3.astype(np.float32) / 255.0))
    return gain, pre.astype(np.uint8)


def _apply_scrim(reg: np.ndarray, gain: np.ndarray, pre: np.ndarray) -> None:
    """reg = reg * gain/255 + pre, in uint8 with cv2 (SIMD): much faster than a float blend."""
    import cv2

    src = np.ascontiguousarray(reg)
    cv2.multiply(src, np.ascontiguousarray(gain), dst=src, scale=1 / 255)
    cv2.add(src, np.ascontiguousarray(pre), dst=src)
    reg[:] = src


@lru_cache(maxsize=16)
def _fade_ramp(h: int, a_top: float, a_bottom: float) -> np.ndarray:
    t = np.linspace(0, 1, h, dtype=np.float32)
    t = t * t * (3 - 2 * t)
    return (a_top + (a_bottom - a_top) * t)[:, None, None]


@lru_cache(maxsize=16)
def _fade_x_mask(w: int, h: int, a_left: float, a_right: float, v_feather: int) -> np.ndarray:
    tx = np.linspace(0, 1, w, dtype=np.float32)
    tx = tx * tx * (3 - 2 * tx)
    ax = (a_left + (a_right - a_left) * tx)[None, :]
    ay = np.ones((h, 1), dtype=np.float32)
    vf = min(v_feather, h // 2)
    if vf > 1:
        ramp = np.linspace(0, 1, vf, dtype=np.float32)
        ramp = ramp * ramp * (3 - 2 * ramp)
        ay[:vf, 0] = ramp
        ay[-vf:, 0] = ramp[::-1]
    return np.round((ay * ax)[..., None] * 255.0).astype(np.uint8)


@lru_cache(maxsize=1)
def _backdrop() -> np.ndarray:
    """Deep-space backdrop for the stick figure: a cold glow in the middle and a few stars."""
    import cv2

    yy, xx = np.mgrid[0:VH, 0:VW].astype(np.float32)
    d = np.sqrt(((xx - VW / 2) / (VW / 2)) ** 2 + ((yy - VH * 0.45) / (VH / 2)) ** 2)
    t = np.clip(d / 1.3, 0, 1)[..., None]
    inner, outer = np.array(_bgr("#0d1830"), np.float32), np.array(BG, np.float32)
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, (VH, VW, 1)).astype(np.float32)
    img = np.clip(inner * (1 - t) + outer * t + 0.5 + noise, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(7)
    for _ in range(int(VW * VH / 9000)):
        x, y = int(rng.integers(0, VW)), int(rng.integers(0, VH))
        v = int(rng.integers(70, 200))
        r = 1 if rng.random() < 0.85 else 2
        cv2.circle(img, (x, y), r, (v, v, int(v * 0.85)), -1, cv2.LINE_AA)
    img[::3] = (img[::3] * SCANLINE_GAIN).astype(np.uint8)  # scan lines
    return img


@lru_cache(maxsize=1)
def _vignette() -> np.ndarray:
    """uint8 gain (VH, VW, 3), 255 = unchanged: darkens the corners a little (screen glass).

    Applied with one cv2.multiply (fast at 1080p; a float blend of the whole frame is not)."""
    yy, xx = np.mgrid[0:VH, 0:VW].astype(np.float32)
    d = np.sqrt(((xx - VW / 2) / (VW / 2)) ** 2 + ((yy - VH / 2) / (VH / 2)) ** 2)
    gain = 1.0 - np.clip((d - 0.75) / 0.7, 0, 1) ** 1.6 * 0.55
    gain[::3] *= SCANLINE_GAIN  # the scan lines are baked in (no extra pass per frame)
    g = np.round(gain * 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def _lighten(c, f: float = 0.14):
    return tuple(int(v + (255 - v) * f) for v in c)


def _mix(c1, c2, f: float):
    return tuple(int(round(a + (b2 - a) * f)) for a, b2 in zip(c1, c2, strict=True))


# ---------------------------------------------------------------------- small animation maths


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


def _ease(x: float) -> float:
    """Smoothstep 0..1."""
    x = _clip01(x)
    return x * x * (3 - 2 * x)


def _ease_out(x: float) -> float:
    x = _clip01(x)
    return 1 - (1 - x) ** 3


def _seg(p: float, a: float, b2: float) -> float:
    """Progress 0..1 of p inside the window a..b2."""
    return _clip01((p - a) / (b2 - a)) if b2 > a else float(p >= a)


def _blink(t: float, hz: float = 1.5) -> float:
    """0..1 pulse."""
    return 0.5 + 0.5 * math.sin(2 * math.pi * hz * t)


_FLICKER = (0.0, 0.85, 0.05, 1.0, 0.25, 0.9, 0.55, 1.0)


def _flicker(p: float) -> float:
    """Alpha while something 'flickers in' (p 0..1): a few hard on/off steps, then on."""
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    return _FLICKER[min(len(_FLICKER) - 1, int(p * len(_FLICKER)))]


def _approach(old: np.ndarray, new: np.ndarray, dt: float, tau: float = BAR_TAU_S) -> np.ndarray:
    """Exponential easing from old toward new over dt seconds."""
    k = 1.0 - math.exp(-max(dt, 0.0) / tau)
    return old + (new - old) * k


# ---------------------------------------------------------------------- canvas


@lru_cache(maxsize=256)
def _blend_table(colour, alpha: int, scale: float) -> np.ndarray:
    """What Canvas.paint makes of every pixel value 0..255 under one alpha, for cv2.LUT."""
    strip = Canvas(256, 1, bg=None)
    strip.img[:] = np.arange(256, dtype=np.uint8)[None, :, None]
    strip.paint(0, 0, np.full((1, 256, 1), alpha, np.uint8), colour, scale)
    return strip.img


class _CanvasWorkspace(local):
    """Reusable pixel buffers owned by the live window or the replay thread."""

    def __init__(self):
        self.images: list[np.ndarray] = []
        self.image_index = 0
        self.paint = np.empty((262144, 3), dtype=np.float32)
        self.alpha = np.empty((262144, 1), dtype=np.float32)

    def blend_buffer(self, h: int, w: int) -> np.ndarray:
        n = h * w
        if self.paint.shape[0] < n:
            self.paint = np.empty((n, 3), dtype=np.float32)
            self.alpha = np.empty((n, 1), dtype=np.float32)
        return self.paint[:n].reshape(h, w, 3)


_CANVAS_WORKSPACE = _CanvasWorkspace()


class Canvas:
    """The window picture plus every string drawn on it (tests read .texts)."""

    def __init__(self, w: int | None = None, h: int | None = None, bg=BG):
        w, h = W if w is None else w, H if h is None else h
        if bg is None and w == W and h == H:
            workspace = _CANVAS_WORKSPACE
            if len(workspace.images) != 2 or workspace.images[0].shape != (h, w, 3):
                workspace.images = [np.empty((h, w, 3), np.uint8), np.empty((h, w, 3), np.uint8)]
            self.img = workspace.images[workspace.image_index]
            workspace.image_index ^= 1
        else:
            self.img = np.empty((h, w, 3), np.uint8)
            if bg is not None:  # None: the caller paints every pixel (render: _video)
                self.img[:] = bg
        self.texts: list[str] = []

    def paint(self, x: int, y: int, alpha: np.ndarray, colour, scale: float = 1.0) -> None:
        """Blend colour into img at (x, y) with alpha (h, w, 1); clipped to the picture."""
        if scale <= 0:
            return
        h, w = alpha.shape[:2]
        ih, iw = self.img.shape[:2]
        xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, iw), min(y + h, ih)
        if xa >= xb or ya >= yb:
            return
        rh, rw = yb - ya, xb - xa
        a = alpha[ya - y : yb - y, (xa - x) : (xa - x + 1) if alpha.shape[1] == 1 else (xb - x)]
        reg = self.img[ya:yb, xa:xb]
        workspace = _CANVAS_WORKSPACE
        buf = workspace.blend_buffer(rh, rw)
        c = np.asarray(colour, np.float32)
        np.subtract(c, reg, out=buf)
        if a.dtype == np.uint8:
            na = a.shape[0] * a.shape[1]
            ab = workspace.alpha[:na].reshape(a.shape[0], a.shape[1], 1)
            np.multiply(a, scale / 255.0, out=ab, casting="unsafe")
            buf *= ab
        elif scale != 1.0:
            na = a.shape[0] * a.shape[1]
            ab = workspace.alpha[:na].reshape(a.shape[0], a.shape[1], 1)
            np.multiply(a, scale, out=ab)
            buf *= ab
        else:
            buf *= a
        buf += reg
        buf += 0.5
        np.copyto(reg, buf, casting="unsafe")

    def paint_panel(self, x: int, y: int, alpha: np.ndarray, colour, scale: float, edge: int):
        """paint() for a large mask that has one value further than edge pixels from its border
        (a panel's fill, shadow, glow or outline): blends the border and sends the inside through
        a table. The pixels are the same as paint()'s, for a fraction of the work."""
        import cv2

        h, w = alpha.shape[:2]
        if scale <= 0 or min(w, h) <= 2 * edge:
            self.paint(x, y, alpha, colour, scale)
            return
        low, right = h - edge, w - edge
        self.paint(x, y, alpha[:edge], colour, scale)
        self.paint(x, y + low, alpha[low:], colour, scale)
        self.paint(x, y + edge, alpha[edge:low, :edge], colour, scale)
        self.paint(x + right, y + edge, alpha[edge:low, right:], colour, scale)
        inside = int(alpha[h // 2, w // 2, 0])
        reg = self.img[max(y + edge, 0) : max(y + low, 0), max(x + edge, 0) : max(x + right, 0)]
        if inside and reg.size:
            reg[:] = cv2.LUT(reg, _blend_table(tuple(colour), inside, scale))

    def text(
        self,
        x,
        y,
        s,
        size=16,
        weight="regular",
        colour=TEXT,
        anchor="lt",
        alpha=1.0,
        shadow: bool = False,
        glow: float = 0.0,
        neon: float = 0.0,
        record: bool = True,
        tracking: float = 0.0,
    ):
        """anchor: l/c/r then t (top of the line box), m (middle of capitals) or b (baseline).

        glow (0..1): a soft dark halo around the letters, so text reads on any picture.
        neon (0..1): a soft halo in the text's own colour (the HUD glow).
        tracking: extra pixels between letters (uppercase HUD labels read better spaced out).
        alpha 0 draws nothing but still records the string (record=False: never recorded)."""
        s = str(s)
        if not s:
            return 0.0
        if record:
            self.texts.append(s)
        w = measure(s, size, weight, tracking)
        if alpha <= 0:
            return w
        asc, _desc, mid = _metrics(size, weight)
        if anchor[0] == "c":
            x -= w / 2
        elif anchor[0] == "r":
            x -= w
        if anchor[1] == "m":
            y -= mid
        elif anchor[1] == "b":
            y -= asc
        ink = _ink(s, size, weight, tracking)
        px, py = int(round(x)) - 2, int(round(y))
        if glow > 0:
            halo, pad = _halo(s, size, weight, tracking=tracking)
            self.paint(px - pad, py - pad + max(1, size // 24), halo, SHADOW, glow * alpha)
        if shadow:
            self.paint(px + 1, py + 1, ink, SHADOW, 0.75 * alpha)
        if neon > 0:
            halo, pad = _halo(s, size, weight, 1.2, tracking)
            self.paint(px - pad, py - pad, halo, colour, 0.55 * neon * alpha)
        self.paint(px, py, ink, colour, min(alpha, 1.0))
        return w

    def rrect(self, x, y, w, h, r, fill=None, alpha=1.0, border=None, bw=1, border_alpha=1.0):
        x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
        if w <= 0 or h <= 0:
            return
        r = int(min(r, w // 2, h // 2))
        if fill is not None:
            m = _rr_mask(w, h, r)
            self.paint(x, y, m, fill, min(alpha, 1.0))
        if border is not None and bw > 0:
            self.ring(x, y, w, h, r, bw, border, border_alpha)

    def ring(self, x, y, w, h, r, bw, colour, alpha=1.0):
        """Border only; paints the four edge bands, not the (large) inside."""
        m = _ring_mask(w, h, r, bw)
        s = min(alpha, 1.0)
        band = max(r, bw) + 1
        self.paint(x, y, m[:band], colour, s)
        self.paint(x, y + h - band, m[h - band :], colour, s)
        self.paint(x, y + band, m[band : h - band, :band], colour, s)
        self.paint(x + w - band, y + band, m[band : h - band, w - band :], colour, s)

    def frame(
        self,
        x,
        y,
        w,
        h,
        cut: int = 12,
        colour=ACCENT,
        fill=SURFACE,
        fill_alpha: float = 0.78,
        line_alpha: float = 0.9,
        glow: float = 0.45,
    ):
        """A chamfered HUD frame: dark fill, thin neon outline and a soft glow."""
        x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
        if w < 4 or h < 4:
            return
        cut = int(max(0, min(cut, w // 3, h // 3)))
        glow_ok = glow > 0 and w * h < 2_000_000
        gq = int(round(_clip01(glow) * _ALPHA_Q)) if glow_ok else 0
        pad = 16 if gq > 0 else 0
        if (w + 2 * pad) * (h + 2 * pad) <= _SPRITE_AREA:
            fq = 0 if fill is None else int(round(_clip01(fill_alpha) * _ALPHA_Q))
            lq = int(round(_clip01(line_alpha) * _ALPHA_Q))
            pre, inv_a, pad = _frame_sprite(
                w, h, cut, tuple(colour), None if fill is None else tuple(fill), fq, lq, gq
            )
            self.sprite(x - pad, y - pad, pre, inv_a)
            return
        if fill is not None and fill_alpha > 0:  # big frames: layered (the sprite would be MBs)
            self.paint_panel(x, y, _chamfer_mask(w, h, cut), fill, fill_alpha, cut + 2)
        if glow_ok:
            g, pad = _chamfer_glow(w, h, cut)
            self.paint_panel(x - pad, y - pad, g, colour, glow, cut + 2 * pad)
        if line_alpha > 0:
            self.paint_panel(x, y, _chamfer_line(w, h, cut), colour, line_alpha, cut + 2)

    def sprite(self, x: int, y: int, pre: np.ndarray, inv_a: np.ndarray) -> None:
        """Blend a premultiplied overlay in one pass: img = img * inv_a + pre."""
        h, w = pre.shape[:2]
        ih, iw = self.img.shape[:2]
        xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, iw), min(y + h, ih)
        if xa >= xb or ya >= yb:
            return
        reg = self.img[ya:yb, xa:xb]
        buf = _CANVAS_WORKSPACE.blend_buffer(yb - ya, xb - xa)
        np.multiply(reg, inv_a[ya - y : yb - y, xa - x : xb - x], out=buf)
        buf += pre[ya - y : yb - y, xa - x : xb - x]
        np.copyto(reg, buf, casting="unsafe")

    def round_corners(self, x, y, w, h, r, bg=BG):
        """Cut the corners of a picture already drawn at (x, y, w, h) back to bg."""
        if r <= 0:
            return
        m = 255 - _rr_mask(2 * r, 2 * r, r)
        self.paint(x, y, m[:r, :r], bg)
        self.paint(x + w - r, y, m[:r, r:], bg)
        self.paint(x, y + h - r, m[r:, :r], bg)
        self.paint(x + w - r, y + h - r, m[r:, r:], bg)

    def dim(self, x, y, w, h, factor: float):
        import cv2

        reg = self.img[y : y + h, x : x + w]
        reg[:] = cv2.convertScaleAbs(reg, alpha=factor)

    def fade(self, x, y, w, h, colour, a_top: float, a_bottom: float):
        """Vertical eased fade of colour over the picture."""
        x, y, w, h = int(x), int(y), int(w), int(h)
        ih, iw = self.img.shape[:2]
        xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, iw), min(y + h, ih)
        if xa >= xb or ya >= yb:
            return
        gain, pre = _fade_parts(w, h, a_top, a_bottom, tuple(colour))
        sub = (slice(ya - y, yb - y), slice(xa - x, xb - x))
        _apply_scrim(self.img[ya:yb, xa:xb], gain[sub], pre[sub])

    def fade_x(self, x, y, w, h, colour, a_left: float, a_right: float, v_feather: int = 56):
        """Soft 2D feathered horizontal scrim (smooth on top/bottom too, zero hard edges)."""
        x, y, w, h = int(x), int(y), int(w), int(h)
        ih, iw = self.img.shape[:2]
        xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, iw), min(y + h, ih)
        if xa >= xb or ya >= yb:
            return
        gain, pre = _scrim_parts(w, h, a_left, a_right, v_feather, tuple(colour))
        sub = (slice(ya - y, yb - y), slice(xa - x, xb - x))
        _apply_scrim(self.img[ya:yb, xa:xb], gain[sub], pre[sub])

    def dot(self, cx, cy, r, colour):
        import cv2

        cv2.circle(self.img, (int(cx * 4), int(cy * 4)), int(r * 4), colour, -1, cv2.LINE_AA, 2)

    def poly(self, pts, colour, alpha: float = 1.0, closed: bool = True, thickness: int = 1):
        """Anti-aliased polyline (window pixels) with alpha; thickness -1 fills it."""
        import cv2

        pts = np.asarray(pts, np.float64)
        if alpha <= 0 or len(pts) < 2:
            return
        ih, iw = self.img.shape[:2]
        x0 = int(max(0, math.floor(pts[:, 0].min()) - abs(thickness) - 2))
        y0 = int(max(0, math.floor(pts[:, 1].min()) - abs(thickness) - 2))
        x1 = int(min(iw, math.ceil(pts[:, 0].max()) + abs(thickness) + 3))
        y1 = int(min(ih, math.ceil(pts[:, 1].max()) + abs(thickness) + 3))
        if x0 >= x1 or y0 >= y1:
            return
        q = np.round((pts - (x0, y0)) * 4).astype(np.int32)
        if alpha >= 1:
            reg = self.img[y0:y1, x0:x1]
            if thickness < 0:
                cv2.fillPoly(reg, [q], colour, cv2.LINE_AA, 2)
            else:
                cv2.polylines(reg, [q], closed, colour, thickness, cv2.LINE_AA, 2)
            return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        if thickness < 0:
            cv2.fillPoly(m, [q], 255, cv2.LINE_AA, 2)
        else:
            cv2.polylines(m, [q], closed, 255, thickness, cv2.LINE_AA, 2)
        self.paint(x0, y0, m[..., None], colour, alpha)


def _brackets(
    cv: Canvas, x, y, w, h, arm, colour, corners=("tl", "tr", "bl", "br"), th=2, alpha=1.0
):
    """Right-angle corner brackets of a box."""
    spots = {
        "tl": (x, y, 1, 1),
        "tr": (x + w, y, -1, 1),
        "bl": (x, y + h, 1, -1),
        "br": (x + w, y + h, -1, -1),
    }
    for c in corners:
        px, py, sx, sy = spots[c]
        cv.poly(
            [(px + sx * arm, py), (px, py), (px, py + sy * arm)],
            colour,
            alpha,
            closed=False,
            thickness=th,
        )


def _glitch(cv: Canvas, x, y, w, h, amount: float, seed: int) -> None:
    """Slice jitter (bands shifted sideways) and a colour split (red and blue pulled apart)."""
    if amount <= 0:
        return
    ih, iw = cv.img.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(iw, int(x + w)), min(ih, int(y + h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    reg = cv.img[y0:y1, x0:x1]
    src = reg.copy()
    rng = np.random.default_rng(seed)
    hh = y1 - y0
    for _ in range(int(rng.integers(3, 7))):
        a = int(rng.integers(0, hh))
        bh = int(rng.integers(2, max(3, hh // 5)))
        dx = int(round(rng.choice((-1, 1)) * amount * rng.uniform(6, 26)))
        reg[a : a + bh] = np.roll(src[a : a + bh], dx, axis=1)
    s = max(1, int(round(amount * 7)))
    reg[:, :, 2] = np.roll(reg[:, :, 2], s, axis=1)
    reg[:, :, 0] = np.roll(reg[:, :, 0], -s, axis=1)


# ---------------------------------------------------------------------- per-runner animation state


@dataclass
class _Anim:
    """What the screen remembers between pictures of one Runner (never stored on the Runner)."""

    t_last: float | None = None
    bar: np.ndarray | None = None
    task_key: tuple | None = None
    task_old: tuple | None = None
    task_content: tuple | None = None
    task_since: float = -1e9
    prev_state: str | None = None
    go_since: float = -1e9
    result_since: float = -1e9
    history: list = field(default_factory=list)
    child: str | None = None
    tries_saved: int | None = None
    saved_task: int | None = None
    saved_since: float = -1e9
    presentation_id: int | None = None
    pending: list[tuple[dict, float]] = field(default_factory=list)
    seen: set = field(default_factory=set)
    active_result: dict | None = None
    landed_since: float = -1e9
    landed: list[int] = field(default_factory=list)
    visible_card: int | None = None
    visible_landing: int | None = None
    summary_key: object = None
    summary_since: float = -1e9
    cam_key: tuple | None = None
    cam_stage: np.ndarray | None = None
    row_rects: list = field(default_factory=list)  # (x, y, w, h, result) of the sidebar
    hold: bool = False  # a click on the visible result card freezes it until the next click
    hold_since: float = -1e9
    card_rect: tuple | None = None  # the visible result card, for the hold click
    popup: dict | None = None  # a landed result reopened from the sidebar
    popup_since: float = -1e9
    popup_rect: tuple | None = None
    popup_buttons: list = field(default_factory=list)  # (x, y, w, h, click key) on the popup
    labels_key: object = None  # the summary whose label videos have opened (or need not open)


_ANIM: weakref.WeakKeyDictionary[object, _Anim] = weakref.WeakKeyDictionary()


def _anim(runner) -> _Anim:
    a = _ANIM.get(runner)
    if a is None:
        a = _ANIM[runner] = _Anim()
    return a


# ---------------------------------------------------------------------- stick figure


def _side(i: int):
    if i in _RIGHT_PTS:
        return FIG_RIGHT
    if i in _LEFT_PTS:
        return FIG_LEFT
    return FIG_MID


def draw_skeleton(img, pts: np.ndarray, scale: float, ox: float, oy: float) -> None:
    """One (25, 3) frame of points onto img (BGR, changed in place), with a dark outline."""
    import cv2

    ok = pts[:, 2] > MIN_SCORE
    q = np.round((pts[:, :2] * scale + (ox, oy)) * 4).astype(int)
    p = [(int(u), int(v)) for u, v in q]
    bones = [(i, j) for i, j in b.BONES if ok[i] and ok[j]]
    for i, j in bones:
        cv2.line(img, p[i], p[j], SHADOW, 9, cv2.LINE_AA, 2)
    for i, j in bones:
        colour = _side(j) if _side(j) != FIG_MID else _side(i)
        cv2.line(img, p[i], p[j], colour, 4, cv2.LINE_AA, 2)
    head = set(b.HEAD)
    for i in np.nonzero(ok)[0]:
        r = 3 if i in head else 5
        cv2.circle(img, p[i], (r + 2) * 4, SHADOW, -1, cv2.LINE_AA, 2)
        cv2.circle(img, p[i], r * 4, _side(int(i)), -1, cv2.LINE_AA, 2)


# ---------------------------------------------------------------------- bottom strip (buttons)


@dataclass
class Button:
    """A clickable keyboard shortcut or plain HUD label in the bottom strip."""

    key: str | None
    label: str
    cap: str = ""
    kind: str = "ghost"  # primary, ghost, danger, seg, label, gap
    colour: tuple = ACCENT
    selected: bool = False
    dot: tuple | None = None
    group: str = ""
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0
    pad: int = 12

    def contains(self, px, py) -> bool:
        return (
            self.key is not None
            and self.x <= px < self.x + self.w
            and self.y <= py < self.y + self.h
        )


_LABEL = (15, "semibold")
_CAP = (12, "bold")
_GROUP_GAP = 20


def _width(btn: Button) -> int:
    if btn.kind == "label":
        return math.ceil(measure(btn.label, 14, "semibold"))
    p = btn.pad if btn.kind != "seg" else max(8, btn.pad - 2)
    w = p + measure(btn.label, *_LABEL) + p
    if btn.dot:
        w += 12
    if btn.cap:
        cap_w = max(18.0, measure(btn.cap, *_CAP) + 10)
        w += cap_w + 7
    return math.ceil(w)


def _place(left: list[Button], right: list[Button], pad: int) -> bool:
    """Lay out the left and right groups inside [VX + PAD, VX + VW - PAD]."""
    x = VX + PAD
    for btn in left:
        if btn.kind == "gap":
            x += 16
            continue
        btn.pad = pad if btn.kind != "seg" else max(8, pad - 2)
        btn.x, btn.y, btn.w, btn.h = x, BAR_Y, _width(btn), BAR_H
        x += btn.w + (10 if btn.kind == "label" else 6)
    x = VX + VW - PAD
    for i, btn in enumerate(reversed(right)):
        btn.pad = pad
        btn.w, btn.y, btn.h = _width(btn), BAR_Y, BAR_H
        btn.x = x - btn.w
        next_idx = len(right) - 2 - i
        extra = 12 if btn.kind == "primary" and next_idx >= 0 else 6
        x = btn.x - extra
    shown = [b for b in left if b.kind != "gap"]
    left_end = max((b.x + b.w for b in shown), default=VX + PAD)
    right_start = min((b.x for b in right), default=VX + VW - PAD)
    gap = _GROUP_GAP if shown and right else 0
    return left_end + gap <= right_start


def _ui_hidden(c) -> bool:
    return (
        bool(getattr(c, "hide_ui", False))
        and c.state in ("idle", "ready", "countdown", "recording")
        and not getattr(c, "stop_requested", False)
    )


def buttons(runner) -> list[Button]:
    """Bottom keyboard strip for the current state. Pure: the same Runner gives the same items."""
    c = runner.ctrl
    if getattr(runner, "label_view", None) is not None:
        from app import label_screen

        return label_screen.buttons(runner.label_view)
    if getattr(runner, "replay", None) is not None:
        from app import replay

        return replay.buttons(runner.replay)
    if c.stop_requested:
        return _stop_buttons(bool(getattr(runner, "whole_video", False)))
    if _ui_hidden(c):
        right = [Button("H", "Show UI", "H", "ghost")]
        _place([], right, 12)
        return right
    st = c.state
    left: list[Button] = []
    right: list[Button] = []
    can_load = bool(getattr(runner, "can_load_video", False))
    done = getattr(runner, "video_done", None) if st == "idle" else None
    if done:  # the loaded video is over: only another video or quit make sense
        n = int(getattr(runner, "video_saved", 0))
        saved = f"{n} ATTEMPT{'' if n == 1 else 'S'} SAVED" if n else "NOTHING SAVED"
        left.append(Button(None, f"VIDEO {done.upper()} · {saved}", kind="label", colour=DIM))
        right.append(Button("H", "Hide UI", "H"))
        if _can_replay(runner):
            right.append(Button("G", "Label videos", "G"))
            right.append(Button("W", "Replay", "W"))
        if can_load:
            right.append(Button("Q", "Quit", "Q", "danger"))
            right.append(Button("LOAD_VIDEO", "Load video", "O", "primary"))
        else:
            right.append(Button("Q", "Quit", "Q", "primary", RED))
    elif getattr(runner, "video_waiting", False) and st != "setup":
        left.append(Button(None, "VIDEO LOADED · HOLDING ON ITS FIRST FRAME", kind="label"))
        right.append(Button("H", "Hide UI", "H"))
        if can_load:
            right.append(Button("LOAD_VIDEO", "Load video", "O"))
        right += [
            Button("Q", "Quit", "Q", "danger"),
            Button("SPACE", "Play video", "Space", "primary", GREEN),
        ]
    elif st == "setup":
        left.append(Button(None, "Type with keyboard · Tab / Enter next", kind="label"))
        nxt = "Continue" if c.field == 2 else "Next"
        if can_load:
            right.append(Button("LOAD_VIDEO", "Load video"))
        right += [
            Button("ESC", "Quit", "Esc", "danger"),
            Button("ENTER", nxt, "Enter", "primary"),
        ]
    elif st == "readiness":
        left.append(Button(None, "Press F to toggle fullscreen", kind="label"))
        if can_load:
            right.append(Button("LOAD_VIDEO", "Load video", "O"))
        right += [
            Button("B", "Back", "B"),
            Button("N", "Next child", "N"),
            Button("Q", "Quit", "Q", "danger"),
            Button("ENTER", "Start", "Enter", "primary", GREEN),
        ]
    elif getattr(runner, "auto_flow", False) and st != "confirm":
        if c.preset_task is not None:
            leg_s = f" · {c.preset_leg}" if c.preset_leg and c.preset_task != 3 else ""
            left.append(
                Button(
                    None,
                    f"LOCKED · Task {c.preset_task} {TASK_SHORT[c.preset_task]}{leg_s}",
                    kind="label",
                    colour=AMBER,
                )
            )
            left.append(Button("0", "Auto", "0", "ghost"))
        elif c.preset_leg is not None:
            left.append(
                Button(
                    None,
                    f"LEG {c.preset_leg} · 1/2/3 lock task",
                    kind="label",
                    colour=AMBER,
                )
            )
            left.append(Button("0", "Auto", "0", "ghost"))
        elif getattr(runner, "whole_video", False):
            left.append(
                Button(None, "VIDEO · ATTEMPTS SAVED WHEN IT ENDS", kind="label", colour=DIM)
            )
        elif c.mode == "gesture":
            left.append(
                Button(None, "OPEN HAND TO START · ARMS X TO STOP", kind="label", colour=DIM)
            )
        else:
            left.append(
                Button(None, "AUTO DETECT · 1/2/3 lock task · L/R leg", kind="label", colour=DIM)
            )
        right += _idle_or_recording_buttons(c, st, show_pause=True)
    else:
        task = c.choice_task if st == "confirm" else c.preset_task
        leg = c.choice_leg if st == "confirm" else c.preset_leg
        auto = not task and st != "confirm"
        left.append(Button(None, "TASK · AUTO" if auto else "TASK", kind="label"))
        for k in (1, 2, 3):
            left.append(
                Button(str(k), TASK_SHORT[k], str(k), "seg", selected=task == k, group="task")
            )
        left.append(Button(None, "", kind="gap"))
        if task == 3:
            left.append(Button(None, "BOTH FEET", kind="label"))
        else:
            left.append(Button(None, "LEG" if leg else "LEG · AUTO", kind="label"))
            for k, name in (("L", "Left"), ("R", "Right")):
                left.append(Button(k, name, k, "seg", selected=leg == k, group="leg"))
        if st == "confirm":
            right += [
                Button("BACKSPACE", "Cancel", "Backspace", "danger"),
                Button("ENTER", "Save", "Enter", "primary"),
            ]
        else:
            right += _idle_or_recording_buttons(c, st, show_pause=False)
    if st in ("idle", "ready") and not done and _can_replay(runner):
        right.insert(0, Button("W", "Replay", "W"))
        right.insert(0, Button("G", "Label videos", "G"))
    if st in ("idle", "ready") and can_load and not done:
        right.insert(0, Button("LOAD_VIDEO", "Load video", "O"))
    if st in ("idle", "ready") and c.consent == 3 and getattr(runner, "microphone", None):
        enabled = runner.mic_enabled
        right.insert(
            0,
            Button(
                "M",
                "Mic on" if enabled else "Mic off",
                "M",
                selected=enabled,
                colour=RED,
                dot=RED if enabled else FAINT,
            ),
        )
    for pad in (12, 10, 8, 6):
        if _place(left, right, pad):
            break
    else:  # a small window with every button: a shorter hint on the left, or none
        for btn in left:
            btn.label = btn.label.split(" · ")[0]
        if not _place(left, right, 6):
            left = [btn for btn in left if btn.key is not None]
            _place(left, right, 6)
    return [btn for btn in left + right if btn.kind != "gap"]


def cards_waiting(runner) -> bool:
    """True while a result card shows or waits: a replay would cut the card out of ui.mp4."""
    a = _ANIM.get(runner)
    if a is None or a.presentation_id != getattr(runner, "presentation_id", None):
        return False
    return a.active_result is not None or bool(a.pending)


def _can_replay(runner) -> bool:
    paths = getattr(runner, "replay_paths", None)
    return paths is not None and bool(paths()) and not cards_waiting(runner)


def _rows_open(runner) -> bool:
    """True while a click on a sidebar row opens its card again. Not during a recording: the card
    would cover the child."""
    c = runner.ctrl
    return c.state in ("idle", "ready") and not c.stop_requested and not cards_waiting(runner)


def _row_hit(runner, x, y):
    """A click on an attempt in the sidebar, saved or not: ("POPUP", its result), or None."""
    a = _ANIM.get(runner)
    if a is None or not _rows_open(runner):
        return None
    for rx, ry, rw, rh, r in a.row_rects:
        if rx <= x < rx + rw and ry <= y < ry + rh:
            return "POPUP", r
    return None


def _card_hit(runner, x, y):
    """A click on the visible result card (hold) or on the open popup; None lets others try.

    While the popup is open every click lands here, so a click beside it closes it instead of
    picking a person in the video."""
    a = _ANIM.get(runner)
    if a is None:
        return None
    if a.popup is not None:
        for bx, by, bw, bh, key in a.popup_buttons:
            if bx <= x < bx + bw and by <= y < by + bh:
                return key
        r = a.popup_rect
        if r is not None and r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]:
            return ("POPUP_KEEP",)
        return ("POPUP_CLOSE",)
    r = a.card_rect
    if a.active_result is not None and r is not None:
        if r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]:
            return ("CARD_HOLD",)
    return None


def _idle_or_recording_buttons(c, st: str, *, show_pause: bool = False) -> list[Button]:
    """Right group of the bottom strip while waiting (idle/ready) or recording."""
    right: list[Button] = []
    if st in ("idle", "ready"):
        if show_pause and c.mode in ("auto", "gesture"):
            paused = bool(getattr(c, "paused", False))
            what = "gesture" if c.mode == "gesture" else "auto"
            right.append(
                Button(
                    "P",
                    f"Resume {what}" if paused else f"Pause {what}",
                    "P",
                    selected=paused,
                    colour=AMBER,
                    dot=AMBER if paused else None,
                )
            )
        if c.consent == 3:
            on = bool(c.video)
            right.append(
                Button(
                    "V",
                    "Video on" if on else "Video off",
                    "V",
                    selected=on,
                    colour=RED,
                    dot=RED if on else FAINT,
                )
            )
        right += [
            Button("H", "Hide UI", "H"),
            Button("B", "Back", "B"),
            Button("N", "Next child", "N"),
            Button("Q", "Quit", "Q", "danger"),
            Button("SPACE", "Start", "Space", "primary", GREEN),
        ]
    elif st == "countdown":
        right += [
            Button("H", "Hide UI", "H"),
            Button("BACKSPACE", "Cancel", "Backspace", "danger"),
            Button("SPACE", "Start now", "Space", "primary", GREEN),
        ]
    elif st == "recording":
        right += [
            Button("H", "Hide UI", "H"),
            Button("BACKSPACE", "Cancel", "Backspace", "danger"),
            Button("SPACE", "Stop", "Space", "primary", RED),
        ]
    return right


def hit(btns: list[Button], x, y) -> str | None:
    """The key of the button under (x, y), or None."""
    for btn in btns:
        if btn.contains(x, y):
            return btn.key
    return None


def _window_close_button(c) -> Button | None:
    if c.state in ("recording", "confirm") or _ui_hidden(c):
        return None
    return Button(
        "ESC" if c.state == "setup" else "Q",
        "×",
        kind="danger",
        x=VX + PAD,
        y=VY + 9,
        w=34,
        h=34,
    )


def _draw_primary_divider(cv: Canvas, btns: list[Button]) -> None:
    primary = next((b for b in btns if b.kind == "primary"), None)
    if primary is not None:
        left_neighbors = [b for b in btns if b.key is not None and b.x + b.w < primary.x]
        if left_neighbors:
            prev_end = max(b.x + b.w for b in left_neighbors)
            if primary.x - prev_end <= 24:
                sx = (prev_end + primary.x) // 2
                cv.rrect(sx, BAR_Y + 9, 1, BAR_H - 18, 0, fill=ACCENT, alpha=0.35)


def _draw_button(cv: Canvas, btn: Button, hovered: bool) -> None:
    cy = btn.y + btn.h / 2
    if btn.kind == "label":
        col = btn.colour if btn.colour != ACCENT else FAINT
        cv.text(btn.x, cy, btn.label, 14, "semibold", col, "lm", shadow=True)
        return

    is_primary = btn.kind == "primary"
    is_seg = btn.kind == "seg"
    is_danger = btn.kind == "danger"
    bx, by, bw, bh = btn.x, btn.y + 3, btn.w, btn.h - 6

    if is_primary:
        cv.frame(
            bx,
            by,
            bw,
            bh,
            8,
            btn.colour,
            fill=btn.colour,
            fill_alpha=0.30 if hovered else 0.16,
            line_alpha=1.0 if hovered else 0.8,
            glow=0.6 if hovered else 0.35,
        )
        fg = TEXT if hovered else _lighten(btn.colour, 0.3)
    elif is_seg:
        if hovered:
            cv.frame(
                bx, by, bw, bh, 6, ACCENT, fill=ACCENT, fill_alpha=0.10, line_alpha=0.4, glow=0
            )
        if btn.selected:
            cv.rrect(bx + 6, btn.y + btn.h - 5, bw - 12, 2, 0, fill=ACCENT, alpha=1.0)
            cv.rrect(bx + 6, btn.y + btn.h - 7, bw - 12, 6, 0, fill=ACCENT, alpha=0.15)
            fg = ACCENT
        else:
            fg = TEXT if hovered else DIM
    elif is_danger:
        line = 0.8 if hovered else 0.0
        cv.frame(
            bx,
            by,
            bw,
            bh,
            6,
            RED,
            fill=RED,
            fill_alpha=0.16 if hovered else 0.0,
            line_alpha=line,
            glow=0,
        )
        fg = RED if hovered else DIM
    else:
        if btn.selected:
            cv.frame(
                bx,
                by,
                bw,
                bh,
                6,
                btn.colour,
                fill=btn.colour,
                fill_alpha=0.22 if hovered else 0.12,
                line_alpha=0.7,
                glow=0,
            )
            fg = _lighten(btn.colour, 0.2)
        else:
            if hovered:
                cv.frame(
                    bx,
                    by,
                    bw,
                    bh,
                    6,
                    ACCENT,
                    fill=ACCENT,
                    fill_alpha=0.10,
                    line_alpha=0.5,
                    glow=0,
                )
            fg = TEXT if hovered else DIM

    x = btn.x + btn.pad
    if btn.cap:
        kw = max(18.0, measure(btn.cap, *_CAP) + 10)
        kh = 19
        cap_col = btn.colour if (is_primary or btn.selected) else ACCENT
        cv.frame(
            x,
            cy - kh / 2,
            kw,
            kh,
            4,
            cap_col,
            fill=BG,
            fill_alpha=0.6,
            line_alpha=0.75 if (is_primary or btn.selected or hovered) else 0.35,
            glow=0,
        )
        cv.text(
            x + kw / 2,
            cy,
            btn.cap,
            *_CAP,
            colour=fg if (is_primary or btn.selected or hovered) else DIM,
            anchor="cm",
        )
        x += kw + 7
    if btn.dot:
        cv.dot(x + 4, cy, 3.5, btn.dot)
        x += 12
    cv.text(x, cy, btn.label, *_LABEL, colour=fg, anchor="lm", shadow=True)


# ---------------------------------------------------------------------- video and floor plate


def _stage_transform(frame_size: tuple[float, float]) -> tuple[float, int, int, int, int]:
    """Return (scale, draw_w, draw_h, offset_x, offset_y) inside the video stage.

    The picture fits inside the window, except that it fills the height when that cuts at most
    MAX_SIDE_CROP of each side (a 16:9 camera on a 16:10 Mac screen); offset_x is then negative.
    """
    fw, fh = frame_size
    sx, sy = VW / fw, VH / fh
    s = min(sx, sy)
    if sx < sy and (1.0 - sx / sy) / 2 <= MAX_SIDE_CROP:
        s = sy
    dw, dh = int(round(fw * s)), int(round(fh * s))
    return s, dw, dh, (VW - dw) // 2, (VH - dh) // 2


def _to_canvas(runner, x: float, y: float) -> tuple[float, float]:
    """Unmirrored frame pixel -> mirrored window pixel."""
    fw, _fh = runner.frame_size
    s, _dw, _dh, ox, oy = _stage_transform(runner.frame_size)
    return VX + ox + (fw - x) * s, VY + oy + y * s


def _to_frame(runner, x: float, y: float) -> tuple[float, float] | None:
    """Mirrored window pixel -> unmirrored frame pixel (inverse of _to_canvas), or None when the
    point is outside the video stage."""
    if not (VX <= x < VX + VW and VY <= y < VY + VH):
        return None
    fw, _fh = runner.frame_size
    s, _dw, _dh, ox, oy = _stage_transform(runner.frame_size)
    return fw - (x - VX - ox) / s, (y - VY - oy) / s


def _person_box(person: np.ndarray, min_score: float = 0.3):
    """(x0, y0, x1, y1) of the found points of one person (25, 3), unmirrored pixels, or None."""
    ok = person[:, 2] > min_score
    if ok.sum() < 3:
        return None
    (x0, y0), (x1, y1) = person[ok, :2].min(axis=0), person[ok, :2].max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def _person_marks(cv: Canvas, runner) -> None:
    """Click-to-focus aids: the person under the pointer gets a box ("Click to focus"), and a
    person picked by hand gets a FOCUSED tag. Nothing while setup or confirm covers the video."""
    if runner.ctrl.state in ("setup", "confirm"):
        return
    people = getattr(runner, "last_people", None)
    tracker = getattr(runner, "tracker", None)
    if people is None or tracker is None:
        return
    idx = getattr(runner, "last_index", None)
    pointer = getattr(runner, "pointer", None)
    hover = None
    if pointer is not None and (f := _to_frame(runner, *pointer)) is not None:
        hover = tracker.person_at(people, *f)
    for i, person in enumerate(people):
        focused = i == idx and getattr(tracker, "pinned", False)
        if i != hover and not focused:
            continue
        box = _person_box(person)
        if box is None:
            continue
        ax, ay = _to_canvas(runner, box[2], box[1])  # mirrored: right edge becomes left
        bx, by = _to_canvas(runner, box[0], box[3])
        pad = 10
        x, y, w, h = ax - pad, ay - pad, bx - ax + 2 * pad, by - ay + 2 * pad
        if i == hover and i != idx:
            _brackets(cv, x, y, w, h, 14, AMBER, th=2)
            cv.text(x + w / 2, y - 8, "Click to focus", 14, "bold", AMBER, "cb", shadow=True)
        if focused:
            _brackets(cv, x, y, w, h, 14, GREEN, th=2)
            cv.text(
                x + w / 2,
                y - 8,
                "FOCUSED · right-click: auto",
                13,
                "bold",
                GREEN,
                "cb",
                shadow=True,
            )


def _start_box(runner) -> tuple[tuple[float, float, float, float], bool]:
    """The start area in unmirrored frame pixels, and whether it was calibrated."""
    from live.start_area import default_start_area

    custom = getattr(runner, "start_area", None) is not None
    return (runner.start_area if custom else default_start_area(runner.frame_size)), custom


def plate_quad(runner) -> np.ndarray:
    """The floor plate in window pixels: (4, 2) far-left, far-right, near-right, near-left.

    Near (bottom) edge: the bottom of the start area (foot level), full width. Far edge:
    PLATE_DEPTH of the start-area height higher and PLATE_TOP_INSET narrower on each side.
    """
    from live.start_area import mirror_box_x

    raw, _custom = _start_box(runner)
    fw, _fh = runner.frame_size
    mx0, my0, mx1, my1 = mirror_box_x(raw, fw)
    s, _dw, _dh, ox, oy = _stage_transform(runner.frame_size)
    x0, x1 = VX + ox + mx0 * s, VX + ox + mx1 * s
    yb = VY + oy + my1 * s
    yt = yb - PLATE_DEPTH * (my1 - my0) * s
    inset = PLATE_TOP_INSET * (x1 - x0)
    return np.array([[x0 + inset, yt], [x1 - inset, yt], [x1, yb], [x0, yb]], np.float64)


def _floor_map(quad: np.ndarray):
    """Floor (u, v) in 0..1 -> window pixels (a perspective map of the unit square)."""
    import cv2

    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    m = cv2.getPerspectiveTransform(unit, quad.astype(np.float32))

    def project(uv) -> np.ndarray:
        p = np.asarray(uv, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, m).reshape(-1, 2).astype(np.float64)

    return project


def ankles_on_plate(runner, quad: np.ndarray | None = None) -> bool:
    """Both ankles (score >= READY_MIN_SCORE) inside the floor plate (window pixels)."""
    import cv2

    pts = getattr(runner, "last_points", None)
    if pts is None:
        return False
    quad = plate_quad(runner) if quad is None else quad
    contour = quad.astype(np.float32).reshape(-1, 1, 2)
    for i in (b.L_ANKLE, b.R_ANKLE):
        if float(pts[i, 2]) < READY_MIN_SCORE:
            return False
        x, y = _to_canvas(runner, float(pts[i, 0]), float(pts[i, 1]))
        if cv2.pointPolygonTest(contour, (float(x), float(y)), False) < 0:
            return False
    return True


def _floor_plate(cv: Canvas, runner, now: float) -> None:
    """The start area as a fake-3D plate lying on the floor (+ the ~50 % height guide)."""

    quad = plate_quad(runner)
    if quad[2, 0] - quad[3, 0] < 8 or quad[2, 1] - quad[0, 1] < 4:
        return
    raw, custom = _start_box(runner)
    project = _floor_map(quad)
    ready = ankles_on_plate(runner, quad)
    col = GREEN if ready else ACCENT

    # One alpha mask for the fill, grid, outline and bracket glow, painted once (fast at 1080p).
    import cv2

    ih, iw = cv.img.shape[:2]
    pad = 8
    x0 = int(max(0, math.floor(quad[:, 0].min()) - pad))
    y0 = int(max(0, math.floor(quad[:, 1].min()) - pad))
    x1 = int(min(iw, math.ceil(quad[:, 0].max()) + pad))
    y1 = int(min(ih, math.ceil(quad[:, 1].max()) + pad))
    if x0 >= x1 or y0 >= y1:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)

    def draw(pts, a, thickness=1, closed=False):
        q = np.round((np.asarray(pts, np.float64) - (x0, y0)) * 4).astype(np.int32)
        v = int(round(255 * min(a, 1.0)))
        if thickness < 0:
            cv2.fillPoly(m, [q], v, cv2.LINE_AA, 2)
        else:
            cv2.polylines(m, [q], closed, v, thickness, cv2.LINE_AA, 2)

    draw(quad, 0.10 + (0.22 + 0.16 * _blink(now, 1.5) if ready else 0.0), -1)
    for k in range(1, PLATE_GRID):  # grid on the floor (fainter toward the far edge)
        f = k / PLATE_GRID
        draw(project([(0, f), (1, f)]), 0.25 + 0.25 * f)
        draw(project([(f, 0), (f, 1)]), 0.35)
    draw(quad, 0.6, 1, closed=True)
    draw(quad[2:4], 0.95, 2)  # near edge brighter
    arm = PLATE_BRACKET  # four corner brackets: right angles on the floor, projected
    brackets = []
    for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
        su, sv = (1 if u == 0 else -1), (1 if v == 0 else -1)
        br = project([(u + su * arm, v), (u, v), (u, v + sv * arm)])
        brackets.append(br)
        draw(br, 0.45, 7)
    cv.paint(x0, y0, m[..., None], col)
    for br in brackets:
        cv.poly(br, _lighten(col, 0.25), 1.0, closed=False, thickness=3)

    label = "Start area" if custom else "Start area (guide)"
    cv.text(quad[0, 0], quad[0, 1] - 8, label, 14, "semibold", col, "lb", shadow=True)
    if ready:
        # a narrow plate (a portrait clip) has no room for both on one line: READY goes above
        room = float(quad[1, 0] - quad[0, 0])
        stacked = measure(label, 14, "semibold") + measure("READY", 24, "display") + 14 > room
        cv.text(
            float(quad[1, 0]),
            float(quad[1, 1]) - (30 if stacked else 8),
            "READY",
            24,
            "display",
            GREEN,
            "rb",
            alpha=0.65 + 0.35 * _blink(now, 1.5),
            glow=0.6,
            neon=0.8,
        )


def _height_guide(cv: Canvas, runner) -> None:
    """The ~50 % height line of the start area; drawn after the stick figure so its label stays
    readable where the two cross."""
    from live.start_area import standing_guide_lines

    quad = plate_quad(runner)
    if quad[2, 0] - quad[3, 0] < 8 or quad[2, 1] - quad[0, 1] < 4:
        return
    raw, _custom = _start_box(runner)
    fw, fh = runner.frame_size
    y_head, _ = standing_guide_lines((fw, fh), raw)
    _s, _dw, _dh, _ox, oy = _stage_transform(runner.frame_size)
    yh = VY + oy + y_head * _s
    if VY <= yh < VY + VH:
        x0, x1 = float(quad[3, 0]), float(quad[2, 0])
        for sx in np.arange(x0, x1, 18):
            cv.poly([(sx, yh), (min(sx + 10, x1), yh)], ACCENT, 0.6, closed=False)
        cv.text(
            0.5 * (x0 + x1),
            max(VY + 86, yh - 8),
            "Target ~50% height",
            14,
            "semibold",
            ACCENT,
            "cb",
            shadow=True,
        )


def _video(cv: Canvas, runner, view: str, now: float, a: _Anim | None = None) -> None:
    import cv2

    area = cv.img[VY : VY + VH, VX : VX + VW]
    fw, _fh = runner.frame_size
    s, dw, dh, ox, oy = _stage_transform(runner.frame_size)
    if view == "neutral":
        area[:] = NEUTRAL
        return
    if view == "camera" and runner.last_frame is not None:
        frame = runner.last_frame
        key = (id(frame), VW, VH, runner.frame_size, id(cv2.flip))
        if a is not None and a.cam_key == key and a.cam_stage is not None:
            np.copyto(area, a.cam_stage)
        else:
            if ox > 0 or oy > 0:  # bars around the picture
                area[:] = LETTERBOX
            pic = cv2.resize(cv2.flip(frame, 1), (dw, dh), interpolation=cv2.INTER_LINEAR)
            x0, y0 = max(0, ox), max(0, oy)  # paste, cutting what falls outside the window
            w, h = min(dw - (x0 - ox), VW - x0), min(dh - (y0 - oy), VH - y0)
            area[y0 : y0 + h, x0 : x0 + w] = pic[y0 - oy : y0 - oy + h, x0 - ox : x0 - ox + w]
            cv2.multiply(area, _vignette(), scale=1 / 255, dst=area)
            if a is not None:
                if a.cam_stage is None or a.cam_stage.shape != area.shape:
                    a.cam_stage = area.copy()
                else:
                    np.copyto(a.cam_stage, area)
                a.cam_key = key
    else:
        np.copyto(area, _backdrop())
    plate = _show_floor_plate(runner)
    if plate:
        _floor_plate(cv, runner, now)
    if runner.last_points is not None:
        pts = runner.last_points.copy()
        pts[:, 0] = np.where(pts[:, 2] > 0, fw - pts[:, 0], 0)
        draw_skeleton(area, pts, s, ox, oy)
    if plate:
        _height_guide(cv, runner)


# ---------------------------------------------------------------------- top bar and window frame


def _hud_item(
    cv: Canvas,
    x_right: float,
    cy: float,
    label: str,
    colour=TEXT,
    dot=None,
    size: int = 15,
    weight: str = "semibold",
) -> float:
    w = measure(label, size, weight) + (13 if dot else 0)
    x = x_right - w
    tx = x
    if dot:
        cv.dot(tx + 4, cy, 4, dot)
        tx += 13
    cv.text(tx, cy, label, size, weight, colour, "lm", shadow=True)
    return x


def _fps_colour(fps: float) -> tuple[int, int, int]:
    if fps >= 20.0:
        return GREEN
    if fps >= 15.0:
        return AMBER
    return RED


def _recording_seconds(runner) -> float:
    buf = getattr(runner, "buf", None)
    if not buf or len(buf) < 2:
        return 0.0
    return float(buf[-1][0] - buf[0][0])


def _state_colour(runner) -> tuple[int, int, int]:
    """The state's colour; a video being played is not a recording, so it is not red."""
    c = runner.ctrl
    if c.state == "recording" and getattr(runner, "whole_video", False):
        return ACCENT
    return STATE_COLOURS.get(c.state, DIM)


def _top_bar(cv: Canvas, runner, now: float) -> None:
    c = runner.ctrl
    cv.fade(VX, VY, VW, 110, BG, 0.9, 0.0)
    x0, cy = VX + PAD, VY + 26
    if close := _window_close_button(c):
        pointer = getattr(runner, "pointer", None)
        hovered = bool(pointer and close.contains(*pointer))
        cv.frame(
            close.x,
            close.y,
            close.w,
            close.h,
            6,
            RED,
            fill=RED,
            fill_alpha=0.24 if hovered else 0.1,
            line_alpha=0.9 if hovered else 0.45,
            glow=0,
        )
        cv.text(close.x + close.w / 2, cy, close.label, 23, "bold", TEXT, "cm")
        x0 += close.w + 10
    cv.poly([(x0, cy - 9), (x0 + 9, cy - 9), (x0, cy)], ACCENT, 1.0, thickness=-1)
    title = "GROSS MOTOR SCREENING"
    w_title = cv.text(
        x0 + 16, cy, title, 15, "display", TEXT, "lm", shadow=True, neon=0.3, tracking=2.5
    )
    limit = x0 + 16 + w_title + 24

    paused = c.state == "idle" and bool(getattr(c, "paused", False))
    if paused:
        colour, name = AMBER, "Gesture paused" if c.mode == "gesture" else "Auto paused"
        dot_col = AMBER
    else:
        colour = _state_colour(runner)
        name = STATE_NAMES.get(c.state, c.state)
        if done := getattr(runner, "video_done", None):
            name = f"Video {done}"
        elif c.state == "recording" and getattr(runner, "whole_video", False):
            length = getattr(runner, "video_length_s", None)  # a video plays, nothing records
            total = f" / {length:.1f}" if length else ""
            name = f"Playing  {_recording_seconds(runner):4.1f}{total} s"
        elif c.state == "recording":
            name = f"{name}  {_recording_seconds(runner):4.1f} s"
        pulse = c.state != "recording" or (now % 1.0) < 0.6
        dot_col = colour if pulse else TEXT

    chip_w = measure(name, 16, "bold") + 13 + 24
    chip_x = VX + VW - PAD - chip_w
    cv.frame(chip_x, cy - 14, chip_w, 28, 7, colour, fill=SURFACE, fill_alpha=0.7, glow=0.35)
    _hud_item(cv, VX + VW - PAD - 12, cy, name, colour, dot=dot_col, size=16, weight="bold")
    x = chip_x - 6

    items: list[tuple[str, tuple[int, int, int], tuple[int, int, int] | None, str]] = []
    microphone = getattr(runner, "microphone", None)
    if microphone is not None and runner.mic_enabled:
        if runner.mic_error:
            items.append(("Mic unavailable", AMBER, AMBER, "semibold"))
        elif microphone.active:
            items.append(("Mic recording", RED, RED, "semibold"))
    if c.state != "recording" and not getattr(runner, "video_done", None):
        fps = runner.fps() if hasattr(runner, "fps") else 0.0
        mode = MODE_NAMES.get(c.mode, c.mode)
        if fps > 0:
            items.append((f"{fps:.0f} fps", _fps_colour(fps), None, "semibold"))
        items.append((mode, DIM if c.mode == "manual" else ACCENT, None, "medium"))
    if c.state != "setup":
        from live.quality import feet_visible

        feet_ok = feet_visible(getattr(runner, "last_points", None), runner.frame_size)
        if feet_ok:
            items.append(("Both feet visible", GREEN, GREEN, "semibold"))
        else:
            items.append(("Feet not visible", RED, RED, "semibold"))
    if c.child:
        if c.video:
            items.append(("Video on", RED, RED, "semibold"))
        if not age_in_range(c.age):
            lo, hi = AGE_RANGE_MONTHS
            items.append((f"Outside {lo}–{hi} months", AMBER, AMBER, "semibold"))
        items.append((f"{c.child} · {c.age} months · consent {c.consent}", TEXT, None, "medium"))

    for label, fg, dot, weight in items:
        w = measure(label, 15, weight) + (13 if dot else 0)
        if x - 20 - w < limit:
            break
        cv.text(x - 10, cy, "/", 15, "semibold", LINE, "cm", shadow=True)
        x = _hud_item(cv, x - 20, cy, label, fg, dot=dot, size=15, weight=weight)


def _window_frame(cv: Canvas, colour, alpha: float = 1.0) -> None:
    """The state colour as HUD brackets in the window corners plus a faint edge line."""
    cv.ring(VX, VY, VW, VH, 0, 2, colour, alpha * 0.35)
    arm = min(64, VW // 12)
    _brackets(cv, VX + 6, VY + 6, VW - 13, VH - 13, arm, colour, th=3, alpha=alpha)


# ---------------------------------------------------------------------- setup / readiness / confirm


def _panel(cv: Canvas, x, y, w, h, alpha=0.90, colour=ACCENT):
    cv.paint_panel(int(x) + 4, int(y) + 8, _chamfer_mask(int(w), int(h), 18), SHADOW, 0.5, 20)
    cv.frame(x, y, w, h, 18, colour, fill=SURFACE, fill_alpha=alpha, line_alpha=0.85, glow=0.5)
    _brackets(cv, x - 6, y - 6, w + 12, h + 12, 22, colour, corners=("tr", "bl"), th=2)


def _stop_rect() -> tuple[int, int, int, int]:
    w, h = 520, 220
    return VX + (VW - w) // 2, VY + (VH - h) // 2, w, h


def _stop_buttons(video: bool = False) -> list[Button]:
    x, y, w, _h = _stop_rect()
    btns = [
        Button("Y", "Stop", "Y", "danger", RED),
        Button("N", "Keep playing" if video else "Keep recording", "N", "primary", GREEN),
    ]
    gap = 16
    widths = [_width(btn) + 16 for btn in btns]
    bx = x + (w - sum(widths) - gap) // 2
    for btn, bw in zip(btns, widths, strict=True):
        btn.x, btn.y, btn.w, btn.h = bx, y + 142, bw, 46
        bx += bw + gap
    return btns


def _stop_confirmation(cv: Canvas, video: bool = False) -> None:
    cv.dim(VX, VY, VW, VH, 0.35)
    x, y, w, h = _stop_rect()
    _panel(cv, x, y, w, h, 0.96, AMBER)
    head = "Stop the video?" if video else "Stop recording?"
    sub = "The video keeps playing" if video else "Recording continues"
    cv.text(x + w / 2, y + 42, head, 32, "bold", TEXT, "cm")
    cv.text(x + w / 2, y + 88, f"{sub} until you confirm.", 18, "medium", DIM, "cm")


def _setup_field_boxes(c) -> tuple[int, int, int, int, list[tuple[int, int, int, int]], list[str]]:
    w = 500
    msg_lines = wrap(c.message, 15, "regular", w - 56, 2)
    h = 28 + 34 + 26 + 18 + 3 * 82 + len(msg_lines) * 20 + 24
    x, y = VX + (VW - w) // 2, VY + (VH - h) // 2
    cx = x + 28
    yy = y + 28 + 38 + 36
    bw = w - 56
    boxes: list[tuple[int, int, int, int]] = []
    for _ in range(3):
        yy += 22
        boxes.append((cx, yy, bw, 46))
        yy += 46 + 14
    return x, y, w, h, boxes, msg_lines


def _setup_field_hit(c, mx: int, my: int) -> str | None:
    if c.state != "setup":
        return None
    _, _, _, _, boxes, _ = _setup_field_boxes(c)
    for level, (bx, by, bw, bh) in enumerate(_consent_boxes(c), 1):
        if bx <= mx < bx + bw and by <= my < by + bh:
            return f"CONSENT_{level}"
    for i, (bx, by, bw, bh) in enumerate(boxes):
        if bx <= mx <= bx + bw and by <= my <= by + bh:
            return f"FIELD_{i}"
    return None


def _consent_boxes(c) -> list[tuple[int, int, int, int]]:
    _, _, _, _, boxes, _ = _setup_field_boxes(c)
    x, y, w, h = boxes[2]
    gap = 8
    cw = (w - 2 * gap) // 3
    return [(x + i * (cw + gap), y, cw, h) for i in range(3)]


def _setup_card(cv: Canvas, c, now: float) -> None:
    names = ("Child code", "Age in months", "Consent level")
    lo, hi = AGE_RANGE_MONTHS
    hints = ("e.g. K03", f"{lo}–{hi}", "1 points only · 2 stick figure · 3 + video")
    x, y, w, h, boxes, msg_lines = _setup_field_boxes(c)
    _panel(cv, x, y, w, h, 0.94)
    cx = x + 28
    yy = y + 28
    cv.text(cx, yy, "Edit child" if c.editing else "New child", 28, "bold", TEXT, neon=0.2)
    yy += 38
    cv.text(
        cx,
        yy,
        "Enter moves forward · Click a field or choose consent below.",
        15,
        "regular",
        DIM,
    )
    yy += 36
    caret_on = (now % 1.0) < 0.6
    for i, name in enumerate(names):
        focused = i == c.field
        cv.text(cx, yy, name.upper(), 13, "bold", ACCENT if focused else DIM)
        if i == 2:
            cv.text(x + w - 28, yy, "FROM THE SIGNED FORM", 12, "semibold", FAINT, "rt")
        bx, by, bw, bh = boxes[i]
        yy = by
        if i == 2:
            for level, (bx, by, bw, bh) in enumerate(_consent_boxes(c), 1):
                selected = c.form[2] == str(level)
                cv.frame(
                    bx,
                    by,
                    bw,
                    bh,
                    9,
                    ACCENT if selected else LINE,
                    fill=RAISED,
                    fill_alpha=0.95,
                    glow=0.4 if selected else 0.0,
                )
                cv.text(
                    bx + 14,
                    by + bh / 2,
                    str(level),
                    25,
                    "display",
                    ACCENT if selected else TEXT,
                    "lm",
                )
                label = ("Points only", "Stick figure", "+ Video")[level - 1]
                cv.text(bx + 40, by + bh / 2, label, 15, "semibold", TEXT, "lm")
            yy = by + bh + 14
            continue
        cv.frame(
            bx,
            by,
            bw,
            bh,
            9,
            ACCENT if focused else LINE,
            fill=RAISED,
            fill_alpha=0.95,
            line_alpha=1.0,
            glow=0.4 if focused else 0.0,
        )
        value = c.form[i]
        tx = bx + 14
        if value:
            tx += cv.text(tx, by + 23, value, 21, "semibold", TEXT, "lm")
        elif not focused:
            cv.text(tx, by + 23, hints[i], 17, "regular", FAINT, "lm")
        if focused:
            if caret_on:
                cv.rrect(tx + 2, by + 12, 2, 22, 0, fill=ACCENT)
            if not value:
                cv.text(tx + 10, by + 23, hints[i], 17, "regular", FAINT, "lm")
        yy = by + bh + 14
    error = c.message and not c.message.startswith(
        ("Type", "Next child", "Consent selected", "Edit the child")
    )
    for line in msg_lines:
        cv.text(cx, yy, line, 15, "regular", AMBER if error else DIM)
        yy += 20


def _icon_ok(cv: Canvas, cx, cy):
    import cv2

    cv.dot(cx, cy, 9, GREEN)
    pts = np.array([[cx - 4.5, cy], [cx - 1.2, cy + 3.5], [cx + 4.5, cy - 3.5]]) * 4
    cv2.polylines(cv.img, [pts.astype(np.int32)], False, BG, 2, cv2.LINE_AA, 2)


def _icon_warn(cv: Canvas, cx, cy):
    cv.poly([(cx, cy - 9), (cx + 9, cy + 7), (cx - 9, cy + 7)], AMBER, 1.0, thickness=-1)
    cv.text(cx, cy + 1, "!", 13, "bold", BG, "cm")


def _readiness_overlay(cv: Canvas, runner) -> None:
    c = runner.ctrl
    custom = getattr(runner, "start_area", None) is not None
    w = 460
    rows = [wrap(p, 16, "regular", w - 40, 3) for p in c.problems]
    if c.mode == "gesture":
        foot = "Show an open hand to the camera (or press Start, Enter) to start."
    elif not c.problems:
        foot = "Press Start (Enter) when the child is at the start line."
    else:
        foot = "You can start anyway with Start (Enter)."
    foot_lines = wrap(foot, 15, "medium", w)
    tip_lines = (
        []
        if custom
        else wrap(
            "Tip: run 'python -m live.start_area' to calibrate the taped floor box.",
            13,
            "regular",
            w,
        )
    )
    body_h = 28 if not rows else sum(len(r) * 21 + 10 for r in rows)
    total_h = 34 + 14 + body_h + 12 + len(foot_lines) * 20 + (len(tip_lines) * 18 + 8)
    cv.fade_x(0, 48, w + 160, min(H - 96, total_h + 112), BG, 0.86, 0.0, v_feather=64)

    cx, yy = VX + PAD, VY + 92
    cv.rrect(cx, yy + 2, 3, 22, 0, fill=ACCENT)
    cv.text(cx + 12, yy, "Readiness check", 24, "bold", TEXT, shadow=True, neon=0.2)
    yy += 40
    if not rows:
        _icon_ok(cv, cx + 9, yy + 9)
        cv.text(
            cx + 28,
            yy + 9,
            "Camera and child look ready.",
            16,
            "semibold",
            GREEN,
            "lm",
            shadow=True,
        )
        yy += 30
    for lines in rows:
        _icon_warn(cv, cx + 9, yy + 9)
        for line in lines:
            cv.text(cx + 28, yy + 9, line, 16, "regular", TEXT, "lm", shadow=True)
            yy += 21
        yy += 10
    yy += 6
    for line in foot_lines:
        cv.text(cx, yy, line, 15, "medium", DIM, shadow=True)
        yy += 20
    if tip_lines:
        yy += 6
        for line in tip_lines:
            cv.text(cx, yy, line, 13, "regular", FAINT, shadow=True)
            yy += 18


def _task_leg(task: int, leg) -> str:
    """'Task 1 · stand on one leg · leg L'; task 3 (jump with both feet) has no leg."""
    text = f"Task {task} · {b.TASKS[task]}"
    return text if task == 3 else f"{text} · leg {leg}"


def _confirm_card(cv: Canvas, c) -> None:
    if not c.guess:
        return
    gt, gl, gc = c.guess
    ct, cl = c.choice_task, c.choice_leg
    corrected = ct != gt or (ct != 3 and cl != gl)
    w, h = 520, 268
    x, y = VX + (VW - w) // 2, VY + (VH - h) // 2
    _panel(cv, x, y, w, h, 0.94, AMBER)
    cx, yy = x + 28, y + 28
    cv.text(cx, yy, "Check this try", 26, "bold", TEXT)
    yy += 36
    cv.text(cx, yy, "Correct the task or leg if the guess is wrong, then save.", 15, "regular", DIM)
    yy += 38
    cv.text(cx, yy, "GUESS", 13, "bold", DIM)
    cv.text(x + w - 28, yy, f"{gc:.0%} sure", 14, "semibold", DIM, "rt")
    yy += 22
    cv.text(cx, yy, _task_leg(gt, gl), 18, "medium", TEXT)
    yy += 40
    cv.text(cx, yy, "WILL BE SAVED AS", 13, "bold", ACCENT)
    if corrected:
        cv.text(x + w - 28, yy, "Corrected", 14, "bold", AMBER, "rt")
    yy += 22
    cv.text(cx, yy, _task_leg(ct, cl), 22, "bold", TEXT)
    yy += 44
    keys = "1/2/3 task · " + ("" if ct == 3 else "L/R leg · ") + "Enter save · Backspace cancel"
    cv.text(cx, yy, keys, 14, "regular", FAINT)


def _toast(cv: Canvas, message: str) -> None:
    if not message:
        return
    lines = wrap(message, 16, "semibold", 820, 2)
    yy = BAR_Y - 12 - (len(lines) - 1) * 20
    for line in lines:
        cv.text(VX + VW / 2, yy, line, 16, "semibold", TEXT, "cb", shadow=True, glow=0.6)
        yy += 20


# ---------------------------------------------------------------------- gesture ring and countdown


def _arc(cv: Canvas, cx, cy, r, frac: float, colour, thickness: int = 4, start=-90.0) -> None:
    """Clockwise arc from 12 o'clock covering frac (0..1) of a circle."""
    import cv2

    if frac <= 0:
        return
    c = (int(round(cx * 4)), int(round(cy * 4)))
    ax = (int(round(r * 4)), int(round(r * 4)))
    cv2.ellipse(cv.img, c, ax, start, 0, 360 * min(frac, 1.0), colour, thickness, cv2.LINE_AA, 2)


def _gesture_ring(cv: Canvas, runner) -> None:
    """A ring on the raised hand (palm) or the crossed arms (X) that fills while it is held."""
    import cv2

    g = getattr(runner, "gesture", None)
    if g is None or g.kind is None or g.anchor is None:
        return
    if runner.ctrl.state not in ("readiness", "idle", "ready", "recording"):
        return
    x, y = _to_canvas(runner, *g.anchor)
    col = GREEN if g.kind == "palm" else RED
    c4 = (int(round(x * 4)), int(round(y * 4)))
    cv2.circle(cv.img, c4, 30 * 4, SHADOW, 6, cv2.LINE_AA, 2)
    cv2.circle(cv.img, c4, 30 * 4, ACCENT if not g.waiting_for_open else AMBER, 1, cv2.LINE_AA, 2)
    _arc(cv, x, y, 30, g.progress, col, 5)
    label = g.hint
    cv.text(x, y + 46, label, 15, "bold", AMBER if g.waiting_for_open else TEXT, "ct", shadow=True)


def _segment_ring(cv: Canvas, cx, cy, r, frac: float, colour, n: int = 36) -> None:
    """A HUD ring of n segments; the first frac of them (clockwise from 12) are lit."""
    lit = math.ceil(frac * n - 1e-6)
    step = 360.0 / n
    for i in range(n):
        start = -90.0 + i * step
        on = i < lit
        _arc(cv, cx, cy, r, (step - 3.5) / 360.0, colour if on else LINE, 9 if on else 5, start)


def _countdown_overlay(cv: Canvas, runner, now: float) -> None:
    """Glitching neon 3-2-1 in the middle of the window, in a segmented ring."""
    left = runner.countdown_left() if hasattr(runner, "countdown_left") else None
    if left is None:
        return
    n = max(1, min(3, math.ceil(left - 1e-6))) if left > 0 else 1
    frac = _clip01(left - (n - 1))  # 1 -> 0 during each digit
    p = 1.0 - frac  # time into this digit
    cx, cy, r = VX + VW / 2, VY + VH / 2 - 20, 132
    disc = _rr_mask(2 * r + 40, 2 * r + 40, r + 20)
    cv.paint(int(cx - r - 20), int(cy - r - 20), disc, BG, 0.62)
    _arc(cv, cx, cy, r + 16, 1.0, ACCENT, 1)
    for k in range(12):  # outer ticks
        a = math.radians(k * 30 - 90 + (now * 40) % 30)
        x0, y0 = cx + (r + 22) * math.cos(a), cy + (r + 22) * math.sin(a)
        x1, y1 = cx + (r + 30) * math.cos(a), cy + (r + 30) * math.sin(a)
        cv.poly([(x0, y0), (x1, y1)], ACCENT, 0.8, closed=False, thickness=2)
    _segment_ring(cv, cx, cy, r, frac, ACCENT)
    _arc(cv, cx, cy, r - 16, 1.0, LINE, 1)

    glitch = 1.0 - _seg(p, 0.0, 0.15)  # glitch in at the start of each digit
    alpha = 0.35 + 0.65 * _seg(p, 0.0, 0.12)
    digit = str(n)
    size = 170
    cv.text(cx, cy, digit, size, "display", ACCENT, "cm", alpha=alpha, neon=1.0, glow=0.5)
    cv.text(cx, cy, digit, size, "display", TEXT, "cm", alpha=alpha * 0.85, record=False)
    if glitch > 0:
        gw = measure(digit, size, "display") + 60
        _glitch(cv, cx - gw / 2, cy - size * 0.6, gw, size * 1.2, glitch, int(now * 30) + n)
    cv.text(cx, cy + r + 40, "Get ready", 26, "bold", ACCENT, "ct", shadow=True, neon=0.5)
    # on the message line: right under the ring it crossed the edge of the floor plate
    _toast(cv, "Recording starts at 0 · Backspace cancels")


def _go_overlay(cv: Canvas, a: _Anim, now: float) -> None:
    p = (now - a.go_since) / GO_S
    if not 0 <= p < 1:
        return
    size = int(120 + 70 * _ease_out(p))
    alpha = 1.0 - _seg(p, 0.55, 1.0)
    cx, cy = VX + VW / 2, VY + VH / 2 - 20
    cv.text(cx, cy, "GO", size, "display", GREEN, "cm", alpha=alpha, neon=1.0, glow=0.5)
    if p < 0.2:
        gw = measure("GO", size, "display") + 60
        _glitch(cv, cx - gw / 2, cy - size * 0.6, gw, size * 1.2, 1 - p / 0.2, int(now * 30))


# ---------------------------------------------------------------------- task panel (detection)


def _task_name(task: int, leg: str | None = None) -> str:
    if task in (1, 2) and leg in ("L", "R"):
        action = "STAND" if task == 1 else "HOP"
        side = "LEFT" if leg == "L" else "RIGHT"
        return f"{action} ON {side} LEG"
    return b.TASKS[task].upper()


def _task_content(runner, show_score: bool) -> tuple | None:
    """(task, idle, lost, or None; support leg; sub line; colour) for the activity panel.

    Testing mode (show_score False) uses only the Controller: the task set by key, else
    'TASK ?'. It never reads runner.detect or runner.live."""
    c = runner.ctrl
    if done := getattr(runner, "video_done", None):
        n = int(getattr(runner, "video_saved", 0))
        saved = f"{n} ATTEMPT{'' if n == 1 else 'S'} SAVED" if n else "NOTHING SAVED"
        return "done", done, saved, DIM
    if runner.last_points is None:
        return "lost", None, "Waiting for pose", AMBER
    if not _in_attempt(runner):
        selected = f"Selected task {c.preset_task}" if c.preset_task is not None else ""
        return "idle", None, selected, DIM
    if c.preset_task is not None:
        leg = c.preset_leg
        if show_score and leg is None:
            leg = (getattr(runner, "live", None) or {}).get("leg")
        return c.preset_task, leg, "Set by key", AMBER
    if not show_score:
        return None, None, "AUTO", ACCENT
    detect = getattr(runner, "detect", None)
    if detect:
        return (
            int(detect["task"]),
            c.preset_leg or detect.get("leg"),
            f"Detected · {float(detect['confidence']):.0%}",
            ACCENT,
        )
    live = getattr(runner, "live", None)
    if live and live.get("task") and "score" in live:
        return int(live["task"]), c.preset_leg or live.get("leg"), "Detected", ACCENT
    return None, None, "Detecting…", ACCENT


def _show_floor_plate(runner) -> bool:
    """The start-area plate shows while waiting for an attempt. A video is one long recording,
    so there it shows between attempts (no attempt in progress), like live between recordings."""
    c = runner.ctrl
    if _ui_hidden(c) or getattr(runner, "video_done", None):
        return False
    if c.state in ("readiness", "idle", "ready", "countdown"):
        return True
    return (
        c.state == "recording" and getattr(runner, "whole_video", False) and not _in_attempt(runner)
    )


def _in_attempt(runner) -> bool:
    splitter = getattr(runner, "splitter", None)
    if splitter is not None:
        return bool(splitter.current())
    return runner.ctrl.state == "recording"


TASK_PANEL_W, TASK_PANEL_H = 300, 104


def _task_panel_rect() -> tuple[int, int, int, int]:
    return VX + VW - PAD - TASK_PANEL_W, VY + 66, TASK_PANEL_W, TASK_PANEL_H


def _task_panel_text(cv: Canvas, content: tuple, x, y, w, alpha: float, record: bool) -> None:
    task, leg, sub, col = content
    if task == "done":  # (done, how it ended, what was saved, colour)
        head, name, sub = f"VIDEO {leg.upper()}", sub, ""
    elif task == "idle":
        head, name = "IDLE", "WAITING FOR MOVEMENT"
    elif task == "lost":
        head, name = "TRACKING LOST", "MOVE INTO VIEW"
    else:
        head = f"TASK {task}" if task else "TASK ?"
        name = _task_name(task, leg) if task else "ANALYZING MOVEMENT"
    size = min(34, int(34 * (w - 40) / max(measure(head, 34, "display", 1.5), 1)))
    cv.text(
        x + 20,
        y + 16,
        head,
        size,
        "display",
        TEXT,
        "lt",
        alpha,
        neon=0.6,
        record=record,
        tracking=1.5,
    )
    cv.text(x + 20, y + 60, name, 17, "bold", ACCENT, "lt", alpha, record=record, tracking=1.0)
    cv.text(x + w - 16, y + 84, sub, 14, "semibold", col, "rt", alpha, record=record)


def _task_panel(cv: Canvas, runner, show_score: bool, a: _Anim, now: float) -> int | None:
    """Top right: TASK n big and its name; glitch swap when the task changes. Returns its bottom."""
    content = _task_content(runner, show_score)
    key = (
        None
        if content is None
        else (content[0], content[1] if content[0] in (1, 2) else None, content[2].split(" ·")[0])
    )
    if key != a.task_key:
        a.task_old = a.task_content if a.task_key is not None else None
        a.task_key, a.task_since = key, now
    a.task_content = content
    if content is None:
        return None
    x, y, w, h = _task_panel_rect()
    cv.frame(x, y, w, h, 14, ACCENT, fill=SURFACE, fill_alpha=0.72, glow=0.5)
    _brackets(cv, x - 5, y - 5, w + 10, h + 10, 16, ACCENT, corners=("tr", "bl"), th=2)
    cv.rrect(x + 9, y + 20, 3, 32, 0, fill=ACCENT, alpha=0.9)
    p = (now - a.task_since) / TASK_SWAP_S
    if p < 0.5 and a.task_old is not None:
        _task_panel_text(cv, a.task_old, x, y, w, 1.0 - _seg(p, 0.0, 0.5), record=False)
        _glitch(cv, x + 4, y + 4, w - 8, h - 8, 1.0 - p, int(now * 30))
        _task_panel_text(cv, content, x, y, w, 0.0, record=True)
    else:
        _task_panel_text(cv, content, x, y, w, _flicker(_seg(p, 0.5, 1.0)), record=True)
    return y + h


# ---------------------------------------------------------------------- evaluation bar


def _eval_meter_geometry(consent):
    bw, bh = 16, int(VH * 0.45)
    x, y = VX + PAD + 4, VY + (VH - bh) // 2
    if consent in (1, 2):
        bottom = _saved_preview_rect()[1] - 42
        top = VY + 100
        bh = min(bh, bottom - top)
        y = top + (bottom - top - bh) // 2
    return x, y, bw, bh


def _eval_bar(cv: Canvas, runner, a: _Anim, now: float) -> None:
    """Left edge: stacked Perfect / Good / Bad heights = live probabilities (show_score only)."""
    live = getattr(runner, "live", None) or {}
    proba = live.get("proba")
    target = None if proba is None else np.asarray(proba, np.float64)
    dt = 0.0 if a.t_last is None else now - a.t_last
    if target is not None:
        a.bar = target.copy() if a.bar is None else _approach(a.bar, target, dt)
    x, y, bw, bh = _eval_meter_geometry(runner.ctrl.consent)
    cv.frame(x - 5, y - 5, bw + 10, bh + 10, 6, ACCENT, fill=BG, fill_alpha=0.75, glow=0.4)
    cv.text(x + bw / 2, y - 14, "EVAL", 12, "bold", ACCENT, "cb", shadow=True, tracking=2.0)
    if a.bar is None or target is None or float(np.sum(a.bar)) <= 1e-6:
        msg = live.get("error") if live else None
        cv.text(
            x + bw + 14,
            y + bh / 2,
            "WAITING FOR A CLEAR VIEW",
            13,
            "bold",
            DIM,
            "lm",
            shadow=True,
            tracking=1.2,
        )
        if msg:
            cv.text(x + bw + 14, y + bh / 2 + 18, msg, 12, "regular", FAINT, "lm", shadow=True)
        return
    p = np.clip(a.bar, 0, None)
    p = p / max(float(p.sum()), 1e-6)
    hb, hg = bh * p[0], bh * p[1]
    hp = bh - hb - hg
    cv.rrect(x, y, bw, hp, 0, fill=GREEN, alpha=0.95)
    cv.rrect(x, y + hp, bw, hg, 0, fill=LIME, alpha=0.95)
    cv.rrect(x, y + hp + hg, bw, hb, 0, fill=RED, alpha=0.95)
    for yy in (y + hp, y + hp + hg):
        cv.rrect(x, yy - 1, bw, 2, 0, fill=BG, alpha=0.9)
    for k in range(1, 4):  # quarter ticks
        cv.rrect(x + bw + 2, y + bh * k / 4, 5, 1, 0, fill=ACCENT, alpha=0.6)
    lead = int(np.argmax(target))
    col = SCORE_COLOURS[lead]
    centres = (y + hp + hg + hb / 2, y + hp + hg / 2, y + hp / 2)
    ly = float(min(max(centres[lead], y + 22), y + bh - 42))
    cv.poly(
        [(x + bw + 8, ly), (x + bw + 15, ly - 6), (x + bw + 15, ly + 6)], col, 1.0, thickness=-1
    )
    cv.text(x + bw + 20, ly, f"{target[lead]:.0%}", 34, "bold", col, "lm", glow=0.8, neon=0.5)
    cv.text(
        x + bw + 20,
        ly + 28,
        SCORE_NAMES[lead].upper(),
        20,
        "bold",
        col,
        "lm",
        glow=0.8,
        tracking=1.2,
    )


# ---------------------------------------------------------------------- result box and sidebar


def _result_review(confidence: float | None) -> bool:
    return confidence is not None and 0 < confidence < CHECK_BY_TEACHER_BELOW


def _percentage(value: float) -> str:
    return f"{value:.2%}".replace(".", ",")


def _score_words(r: dict) -> tuple[str, str, tuple[int, int, int]]:
    """The winning class and its confidence for a completed attempt."""
    confidence = r.get("confidence")
    if r.get("score") not in (0, 1, 2) or confidence is None or confidence <= 0:
        return "Model unavailable", "", DIM
    sc = int(r["score"])
    return SCORE_NAMES[sc], prediction_confidence_text(confidence), SCORE_COLOURS[sc]


def _result_confidence(cv: Canvas, x, y, r, *, anchor="lm", size=16, alpha=1.0, caption=""):
    _, confidence, _ = _score_words(r)
    if not confidence:
        return
    review = _result_review(r.get("confidence"))
    text = caption + confidence + ("  !" if review else "")
    cv.text(x, y, text, size, "semibold", RED if review else TEXT, anchor, alpha)


@dataclass
class _Stat:
    """One measured row of the result card; answer: YES / NO to the question in the label."""

    label: str
    value: float | None
    unit: str = ""
    decimals: int = 1
    answer: bool | None = None
    sure: bool = True  # False: the answer is drawn as an outline with a "?"
    number: bool = True  # False: the row shows only its answer

    def text(self) -> str:
        if not self.number:
            return ""
        if self.value is None:
            return "Not available"
        counted = self.decimals == 0 and self.value == 1
        unit = self.unit.removesuffix("s") if counted else self.unit  # 1 hop, 2 hops
        return f"{self.value:.{self.decimals}f}{unit}"


def _result_time(r: dict) -> str:
    """The one time of an attempt for the sidebar and the list: on one leg, else the movement."""
    clues = r.get("clues") or {}
    one_leg = int(r["task"]) == 1
    value = clues.get("duration_s", r.get("duration_s"))
    if one_leg:  # the same time as on the card
        value = r.get(FOOT_UP) if r.get(FOOT_UP) is not None else clues.get("one_foot_s")
    return _Stat("", value, " s").text()


def _result_stats(r: dict) -> list[_Stat]:
    """The rows of the result card: every question of the observation sheet for the task, in the
    order of the sheet, answered YES / NO by app.observe from the clues. An answer that matched
    the sheet's labels in fewer than 70% of the clips is an outline with a "?"; a question the app
    has no measure for says "Not measured". The jump keeps its two numbers below the questions.
    """
    clues = r.get("clues") or {}
    task = int(r["task"])
    rows = [
        _Stat(o.question, o.value, o.unit, o.decimals, o.answer, o.sure, bool(o.unit))
        for o in observe(task, {**clues, **{k: r.get(k) for k in EXTRA[task]}})
    ]
    if task == 3:
        rows += [
            _Stat("Time in the air", clues.get("air_s"), " s", 2),
            _Stat("Jump size", clues.get("jump_size"), " torso lengths", 2),
        ]
    return rows


@dataclass
class _Box:
    """One result for the centred box (and its sidebar row)."""

    task: int
    word: str = ""
    word_col: tuple = ACCENT
    tag: tuple | None = None  # (text, colour)
    stats: list[_Stat] = field(default_factory=list)
    leg: str | None = None
    result: dict | None = None


def _box_from_result(r: dict, show_score: bool) -> _Box:
    task = int(r["task"])
    if not show_score:
        return _Box(task, "SAVED", ACCENT, leg=r.get("leg"))
    word, _small, col = _score_words(r)
    tag = None
    if r.get("saved_path"):
        tag = ("Saved", GREEN)
    elif "recorded" in r:
        tag = ("Recorded", RED) if r.get("recorded") else ("Not recorded", DIM)
    return _Box(task, word.upper(), col, tag, _result_stats(r), r.get("leg"), r)


BOX_W = 560


def _box_size(box: _Box) -> tuple[int, int]:
    if box.result is None:
        return min(BOX_W, VW - 2 * PAD), 250
    return min(BOX_W, VW - 2 * PAD), 296 + _stat_rows_h(box.stats) + 42


def _result_bars(cv: Canvas, box: _Box, x, y, w, progress, alpha, meter=None) -> None:
    probabilities = box.result.get("proba") if box.result else None
    if probabilities is None or sum(probabilities) <= 0:
        return
    bx, bw = x + 112, w - 218
    offset = 0.0
    for row, index in enumerate((2, 1, 0)):
        value = probabilities[index]
        ry = y + 211 + row * 25
        col = SCORE_COLOURS[index]
        if meter is None:
            cv.text(x + 28, ry, SCORE_NAMES[index], 15, "semibold", TEXT, "lm", alpha)
            cv.rrect(bx, ry - 4, bw, 8, 4, fill=RAISED, alpha=alpha)
            if value > 0:
                cv.rrect(bx, ry - 4, bw * value, 8, 4, fill=col, alpha=alpha)
                cv.rrect(bx + 2, ry - 1, max(bw * value - 4, 0), 1, 0, fill=TEXT, alpha=0.3 * alpha)
            for tick in (0.25, 0.5, 0.75):  # quarter ticks segment the track
                cv.rrect(bx + bw * tick, ry - 4, 1, 8, 0, fill=BG, alpha=0.65 * alpha)
            cv.text(x + w - 28, ry, _percentage(value), 15, "semibold", TEXT, "rm", alpha)
        elif value > 0:
            mx, my, mw, mh = meter
            sx = mx + (bx - mx) * progress
            unfold = _ease(_seg(progress, 0.45, 1.0))
            sy = my + mh * offset
            sy += (ry - 4 - sy) * unfold
            sw = mw + (bw * value - mw) * unfold
            sh = mh * value + (8 - mh * value) * unfold
            cv.rrect(sx, sy, sw, sh, 3, fill=col, alpha=alpha)
        offset += value


STAT_ROW_H = 38  # a row of the result card; more than 7 rows share STAT_ROWS_H and get smaller
STAT_ROWS_H = (243, 270)  # all rows together: in a 720 px window, and from 776 px on
STAT_NOTE_H = 24
STAT_SIDE = 10  # the rows reach this far past the text of the card, on both sides
UNSURE_NOTE = "? = the app is not sure of this answer"


def _stat_row_h(stats: list[_Stat]) -> int:
    least, most = STAT_ROWS_H
    room = min(most, max(least, VH - 506))  # 506: the rest of the card, popup buttons and the bar
    return min(STAT_ROW_H, room // max(len(stats), 1))


def _unsure(stats: list[_Stat]) -> bool:
    return any(s.answer is not None and not s.sure for s in stats)


def _stat_rows_h(stats: list[_Stat]) -> int:
    return len(stats) * _stat_row_h(stats) + (STAT_NOTE_H if _unsure(stats) else 0)


def _answer_size(row_h: int) -> tuple[int, int]:
    """Width and height of the YES or NO in a row of this height."""
    h = min(28, (row_h - 6) // 2 * 2)
    return 2 * h, h


def _stat_text_size(stats: list[_Stat], w: float) -> int:
    """The biggest text at which every question fits beside its number and its answer, in rows for
    a text column of width w (the replay card is narrower than the result card)."""
    row_h = _stat_row_h(stats)
    answer = _answer_size(row_h)[0] + 24
    size = min(20, (row_h + 5) // 2)
    while size > 12 and any(
        measure(s.label, size, "semibold")
        + (measure(s.text(), size, "semibold") + 14 if s.number else 0)
        + (answer if s.answer is not None else 0)
        > w
        for s in stats
    ):
        size -= 1
    return size


def _answer(cv: Canvas, stat: _Stat, x, mid, row_h: int, alpha: float) -> None:
    """The answer of a row alone, YES or NO (Daryn, 2026-12-23): filled when the app is sure, else an
    outline with a "?". Cyan and white, never green or red: a YES is good for one question and not
    for another."""
    w, h = _answer_size(row_h)
    y, size, word = mid - h // 2, (h + 6) // 2, "YES" if stat.answer else "NO"
    if stat.sure:
        cv.rrect(x, y + 1, w, h - 2, 5, fill=ACCENT if stat.answer else TEXT, alpha=alpha)
        cv.text(x + w / 2, mid, word, size, "bold", BG, "cm", alpha)
    else:
        cv.rrect(x, y + 1, w, h - 2, 5, border=DIM, border_alpha=alpha)
        cv.text(x + w / 2, mid, word + " ?", size, "bold", DIM, "cm", alpha)


def _stat_rows(cv: Canvas, stats: list[_Stat], x, y, w, alpha: float, since: float) -> None:
    """The rows under the score, since seconds after they start: one row after another from the
    top down, each sliding down into place, its question first and then its number and answer."""
    x, y, w = int(round(x)), int(round(y)), int(round(w))
    row_h, size = _stat_row_h(stats), _stat_text_size(stats, w)
    left, right = x - STAT_SIDE, x + w + STAT_SIDE
    answer_x = right - _answer_size(row_h)[0] - 6
    ground = _rr_mask(right - left + 8, _stat_rows_h(stats) + 4, 8)  # nothing shines through
    shown = _ease_out(_seg(since, 0.0, 0.2))
    cv.paint_panel(left - 4, y - 4, ground, SURFACE, 0.97 * alpha * shown, 10)
    for i, stat in enumerate(stats):
        start = i * STAT_ROW_GAP_S
        p = _ease_out(_seg(since, start, start + STAT_ROW_IN_S))
        if p <= 0:
            continue
        top = y + i * row_h - int(round((1 - p) * 10))
        mid = top + row_h // 2
        if i:
            cv.rrect(left + 6, top, (right - left - 12) * p, 1, 0, fill=LINE, alpha=0.8 * alpha)
        cv.text(x, mid, stat.label, size, "semibold", TEXT, "lm", alpha * p)
        value = alpha * _ease_out(_seg(since, start + 0.07, start + 0.07 + STAT_ROW_IN_S))
        if value <= 0:
            continue
        if stat.answer is not None:
            if stat.number:
                cv.text(answer_x - 14, mid, stat.text(), size, "medium", DIM, "rm", value)
            _answer(cv, stat, answer_x, mid, row_h, value)
        elif stat.number and stat.value is not None:
            cv.text(x + w, mid, stat.text(), size, "semibold", TEXT, "rm", value)
        else:
            why = stat.text() or "Not measured"
            cv.text(x + w, mid, why, size - 3, "medium", FAINT, "rm", value)
    if _unsure(stats):
        end = len(stats) * STAT_ROW_GAP_S
        note = alpha * _ease_out(_seg(since, end, end + 0.2))
        cv.text(x, y + len(stats) * row_h + 12, UNSURE_NOTE, 14, "medium", DIM, "lm", note)


def _box_content(cv: Canvas, box: _Box, x, y, w, alpha: float, elapsed: float) -> None:
    cx = x + w / 2
    _, h = _box_size(box)
    title = f"TASK {box.task}"
    cv.text(x + 28, y + 38, title, 30, "display", TEXT, "lm", alpha, neon=0.4, tracking=2.0)
    name = _task_name(box.task, box.leg)
    available = w - 56 - measure(title, 30, "display", 2.0) - 24
    size = min(22, int(22 * available / max(measure(name, 22, "bold", 1.0), 1)))
    cv.text(x + w - 28, y + 38, name, size, "bold", ACCENT, "rm", alpha, tracking=1.0)
    cv.rrect(x + 28, y + 57, w - 56, 1, 0, fill=LINE, alpha=0.9 * alpha)  # header rule
    cv.rrect(x + 28, y + 56, 46, 3, 0, fill=ACCENT, alpha=alpha)  # with an accent tick
    hero_size = 96 if box.result is not None else 120
    hero_track = hero_size / 24
    size = min(
        hero_size,
        int(hero_size * (w - 56) / max(measure(box.word, hero_size, "display", hero_track), 1)),
    )
    cv.text(
        cx,
        y + (117 if box.result is not None else 150),
        box.word,
        size,
        "display",
        box.word_col,
        "cm",
        alpha,
        neon=0.85,
        glow=0.4,
        tracking=hero_track * size / hero_size,
    )
    if box.result is not None:
        _result_confidence(
            cv,
            cx,
            y + 172,
            box.result,
            anchor="cm",
            size=22,
            alpha=alpha,
            caption="Confidence rate  ",
        )
        _result_bars(cv, box, x, y, w, 1.0, alpha)
        if elapsed > STATS_START_S and alpha > 0:
            _stat_rows(cv, box.stats, x + 28, y + 292, w - 56, alpha, elapsed - STATS_START_S)
    if box.tag:
        text, col = box.tag
        cv.text(cx, y + h - 22, text, 13, "semibold", col, "cm", alpha)


def _result_box(
    cv: Canvas,
    box: _Box,
    p_in: float,
    q_out: float,
    target,
    now: float,
    elapsed: float = 0.0,
    meter=None,
) -> None:
    """The big centred box: opens (p_in 0..1), closes and flies to target (q_out 0..1)."""
    w, h = _box_size(box)
    x, y = VX + (VW - w) / 2, VY + (VH - h) / 2 - 20
    cx, cy = x + w / 2, y + h / 2
    if q_out <= 0:
        o = _ease_out(_seg(p_in, 0.0, 0.42))  # scan-line strip opens from the centre
        k = _ease_out(_seg(p_in, 0.17, 0.58))  # brackets slide out to the corners
        blink = _seg(p_in, 0.5, 0.75)
        line_a = 1.0 if blink in (0.0, 1.0) else (1.0 if int(blink * 4) % 2 else 0.2)
        content = _flicker(_seg(p_in, 0.67, 1.0))
        hh = max(4.0, h * o)
        fx, fy, fw, fh = x, cy - hh / 2, w, hh
        fill_a = 0.60
        alpha_all = 1.0
    else:
        blink = _seg(q_out, 0.0, 0.2)
        line_a = 1.0 if blink in (0.0, 1.0) else (1.0 if int(blink * 4) % 2 else 0.2)
        k = 1.0 - _ease(_seg(q_out, 0.2, 0.5))  # brackets slide toward each other and close
        content = 1.0 - _seg(q_out, 0.1, 0.3)
        f = _ease(_seg(q_out, 0.5, 1.0))  # collapse and fly into the sidebar
        tx, ty, tw, th = target
        hh = h + (th - h) * f
        fw = w + (tw - w) * f
        fx = x + (tx - x) * f
        fy = (cy - hh / 2) + (ty - (cy - th / 2)) * f
        fh = hh
        fill_a = 0.60
        alpha_all = 1.0 - 0.4 * f
    cv.frame(
        fx,
        fy,
        fw,
        fh,
        18,
        ACCENT,
        fill=SURFACE,
        fill_alpha=fill_a * alpha_all,
        line_alpha=line_a * alpha_all,
        glow=0.6 * line_a * alpha_all,
    )
    if q_out <= 0 and p_in < 0.5:  # the opening strip shows bright scan lines
        for yy in np.arange(fy + 2, fy + fh - 2, 4):
            cv.rrect(fx + 6, yy, fw - 12, 1, 0, fill=ACCENT, alpha=0.18)
    # two brackets: top-left and bottom-right, sliding between the centre and the corners
    arm = 34 * max(k, 0.15)
    bl = (cx + (x - 10 - cx) * k, cy + (y - 10 - cy) * k)
    br = (cx + (x + w + 10 - cx) * k, cy + (y + h + 10 - cy) * k)
    if q_out < 0.5 and k > 0.02:
        cv.poly([(bl[0] + arm, bl[1]), bl, (bl[0], bl[1] + arm)], ACCENT, line_a, False, 3)
        cv.poly([(br[0] - arm, br[1]), br, (br[0], br[1] - arm)], ACCENT, line_a, False, 3)
    _box_content(cv, box, x, y, w, content if q_out <= 0 or content > 0 else 0.0, elapsed)
    if meter is not None and p_in < 1 and q_out <= 0:
        _result_bars(cv, box, x, y, w, _ease(p_in), 1.0 - content, meter)


SIDEBAR_ROW_H = 54


def _sidebar_geom(top: int) -> tuple[int, int, int]:
    """(x, y of the first row, width) of the right sidebar."""
    w = CARD_W
    return VX + VW - PAD - w, top + 30, w


def _history_rows(
    cv: Canvas,
    rows: list[dict],
    title: str,
    top: int,
    flash: float,
    extra: list[str],
    reserve: bool = False,
    opens: bool = False,
    pointer: tuple | None = None,
) -> list[tuple]:
    """Right sidebar: one cyber row per attempt, newest on top; the newest flashes on landing.
    Returns (x, y, w, h, result) of every row: a click on one opens its card again.

    reserve: keep the top slot free for the result box that is flying in.
    opens: a click works now, so say so and light up the row under the pointer."""
    rects = []
    x, y, w = _sidebar_geom(top)
    cv.fade_x(x - 140, top - 20, w + PAD + 140, H - top - 60, BG, 0.0, 0.8, v_feather=64)
    cv.rrect(x, top + 4, 3, 14, 0, fill=ACCENT)
    cv.text(x + 10, top + 11, title, 13, "bold", ACCENT, "lm", shadow=True, tracking=1.8)
    if opens and rows:
        cv.text(x + w, top + 11, "CLICK TO OPEN", 12, "semibold", DIM, "rm", shadow=True)
    for line in extra:
        cv.text(x, y + 4, line, 14, "semibold", DIM, "lt", shadow=True)
        y += 22
    if reserve:
        y += SIDEBAR_ROW_H
    for i, r in enumerate(reversed(rows)):
        if y + SIDEBAR_ROW_H > BAR_Y - 40:
            break
        task = int(r["task"])
        word, _small, col = _score_words(r)
        fl = flash if i == 0 else 0.0
        if (
            opens
            and pointer
            and x <= pointer[0] < x + w
            and 0 <= pointer[1] - y < SIDEBAR_ROW_H - 8
        ):
            fl = max(fl, 0.5)
        line_col = _mix(ACCENT, TEXT, fl)
        cv.frame(
            x,
            y,
            w,
            SIDEBAR_ROW_H - 8,
            10,
            line_col,
            fill=_mix(SURFACE, ACCENT, 0.35 * fl),
            fill_alpha=0.78,
            line_alpha=0.5 + 0.5 * fl,
            glow=0.2 + 0.8 * fl,
        )
        cv.rrect(x + 1, y + 10, 3, SIDEBAR_ROW_H - 28, 0, fill=col)
        side = {"L": "LEFT", "R": "RIGHT"}.get(r.get("leg"), "") if task != 3 else ""
        title = f"T{task} {TASK_SHORT[task].upper()}" + (f" {side}" if side else "")
        cv.text(x + 14, y + 15, title, 17, "bold", TEXT, "lm", tracking=0.8)
        cv.text(x + w - 12, y + 15, word.upper(), 17, "bold", col, "rm", neon=0.3, tracking=0.8)
        duration = _result_time(r)
        cv.text(x + 14, y + 34, duration, 13, "medium", DIM, "lm")
        _result_confidence(cv, x + w - 12, y + 34, r, anchor="rm", size=13)
        rects.append((x, y, w, SIDEBAR_ROW_H - 8, r))
        y += SIDEBAR_ROW_H
    return rects


def _summary_moment(cv: Canvas, summary: dict, a: float) -> None:
    """After the X: the saved attempts over the dimmed picture, in a HUD frame."""
    if a <= 0:
        return
    rows = summary.get("rows", [])
    cv.dim(VX, VY, VW, VH, 1.0 - 0.7 * a)
    cx = VX + VW / 2
    n = len(rows)
    total = 92 + max(n, 1) * 64 + 40
    y = VY + (VH - total) / 2
    fw = 640
    cv.frame(
        cx - fw / 2,
        y - 30,
        fw,
        total + 40,
        20,
        ACCENT,
        fill=SURFACE,
        fill_alpha=0.7 * a,
        line_alpha=a,
        glow=0.5 * a,
    )
    if not rows:
        cv.text(cx, y + 20, "No task found in this recording", 30, "bold", TEXT, "cm", alpha=a)
        cv.text(
            cx,
            y + 62,
            "Nothing was saved. Show an open hand to try again.",
            17,
            "regular",
            DIM,
            "cm",
            alpha=a,
        )
        return
    cv.text(cx, y + 20, "Recording saved", 36, "bold", TEXT, "cm", alpha=a, neon=0.4)
    cv.text(
        cx,
        y + 56,
        "TASK RESULTS",
        14,
        "semibold",
        DIM,
        "cm",
        alpha=a,
        shadow=True,
        tracking=3.0,
    )
    y += 104
    for r in rows:
        task = int(r["task"])
        word, _small, col = _score_words(r)
        title = f"Task {task} · {_task_name(task, r.get('leg'))}"
        cv.text(cx - 22, y, title, 21, "bold", TEXT, "rm", alpha=a, glow=0.7)
        cv.text(cx - 22, y + 24, _result_time(r), 15, "regular", DIM, "rm", alpha=a, glow=0.7)
        cv.text(cx + 22, y, word, 26, "bold", col, "lm", alpha=a, glow=0.7, neon=0.4)
        _result_confidence(cv, cx + 22, y + 24, r, alpha=a, caption="Confidence rate  ")
        y += 64


# ---------------------------------------------------------------------- the HUD of one picture


def _result_key(result: dict) -> tuple:
    if "presentation_key" in result:
        return "event", result["presentation_key"]
    if result.get("bout") is not None:
        return "bout", id(result["bout"])
    return "saved", result["saved_path"]


def _advance_results(runner, a: _Anim, now: float) -> None:
    """Copy result references into a presentation queue; capture and saving never wait for it."""
    child = runner.ctrl.child
    generation = runner.presentation_id
    if a.child != child or a.presentation_id != generation:
        if a.child != child or runner.gesture_flow:
            a.history.clear()
        a.child, a.presentation_id = child, generation
        a.pending.clear()
        a.seen.clear()
        a.active_result = None
        a.landed_since = a.summary_since = -1e9
        a.summary_key = None
    for result in runner.presentation_results:
        key = _result_key(result)
        if key not in a.seen:
            a.seen.add(key)
            a.pending.append((result, now))
    if a.active_result is None and a.pending:
        a.active_result, a.result_since = a.pending.pop(0)
    while a.active_result is not None and now - a.result_since >= BOX_SHOW_S:
        if (key := a.active_result.get("presentation_key")) is not None:
            a.landed.append(key)
        a.history.append(a.active_result)
        a.landed_since = a.result_since + BOX_SHOW_S
        if a.pending:
            a.active_result, arrived = a.pending.pop(0)
            a.result_since = max(a.landed_since, arrived)
        else:
            a.active_result = None


def _queued_box(cv: Canvas, a: _Anim, now: float, top: int, consent) -> None:
    if a.active_result is None:
        return
    phase = _box_phase_clock(a.result_since, now)
    if phase is None:
        return
    a.visible_card = a.active_result.get("presentation_key")
    x, y, w = _sidebar_geom(top)
    box = _box_from_result(a.active_result, True)
    _result_box(
        cv,
        box,
        phase[0],
        phase[1],
        (x, y, w, SIDEBAR_ROW_H - 8),
        now,
        elapsed=now - a.result_since,
        meter=_eval_meter_geometry(consent),
    )
    if phase[1] >= 0.5:  # flying into the sidebar: too late to hold
        a.card_rect = None
        return
    bx, by, bw, bh = _box_rect(box)
    a.card_rect = (bx, by, bw, bh)
    if a.hold:
        cv.frame(bx - 7, by - 7, bw + 14, bh + 14, 20, AMBER, fill=None, line_alpha=0.9, glow=0.35)
        cv.text(bx + bw - 20, by + 21, "HELD", 14, "bold", AMBER, "rm", neon=0.4, tracking=2.5)
        hint = "CLICK THE CARD TO CONTINUE"
    else:
        hint = "CLICK THE CARD TO HOLD IT"
    if phase[0] >= 1.0:
        cv.text(
            bx + bw / 2, by + bh + 18, hint, 12, "semibold", FAINT, "cm", shadow=True, tracking=1.6
        )


def _box_rect(box: _Box) -> tuple[float, float, float, float]:
    """Where the big centred result box sits when fully open."""
    w, h = _box_size(box)
    return VX + (VW - w) / 2, VY + (VH - h) / 2 - 20, w, h


def _popup_box(cv: Canvas, a: _Anim, now: float) -> None:
    """A landed result reopened from the sidebar: the full card again, held until a click."""
    r = a.popup
    box = _box_from_result(r, True)
    x, y, w, h = _box_rect(box)
    cv.dim(VX, VY, VW, VH, 0.5)
    p_in = _clip01((now - a.popup_since) / BOX_IN_S)
    _result_box(cv, box, p_in, 0.0, None, now, elapsed=STATS_START_S + (now - a.popup_since))
    a.popup_rect = (x, y, w, h)
    a.popup_buttons = []
    if p_in < 1.0:
        return
    bh, bx, by = 36, x, y + h + 14
    for label, bw, key in (
        ("REPLAY", 102, ("POPUP_REPLAY", r.get("saved_path"))),
        ("LABEL VIDEOS", 158, ("POPUP_LABELS", r.get("saved_path"))),
        ("CLOSE", 92, ("POPUP_CLOSE",)),
    ):
        if key[0] != "POPUP_CLOSE" and not r.get("saved_path"):
            continue  # not recorded: there is no file to play
        cv.frame(bx, by, bw, bh, 9, ACCENT, fill=RAISED, fill_alpha=0.92, line_alpha=0.8, glow=0.3)
        cv.text(bx + bw / 2, by + bh / 2, label, 15, "bold", TEXT, "cm", tracking=2.2)
        a.popup_buttons.append((bx, by, bw, bh, key))
        bx += bw + 12
    cv.text(x + w, by + bh / 2, "CLICK OUTSIDE TO CLOSE", 12, "semibold", FAINT, "rm", tracking=1.6)


def _box_phase_stream(runner, card: dict) -> tuple[float, float]:
    now = float(getattr(runner, "now", 0.0))
    p_in = (now - card["since"]) / BOX_IN_S
    q_out = 1.0 - (card["until"] - now) / BOX_OUT_S
    return _clip01(p_in), _clip01(q_out)


def _box_phase_clock(since: float, now: float) -> tuple[float, float] | None:
    t = now - since
    if t < 0 or t >= BOX_SHOW_S:
        return None
    return _clip01(t / BOX_IN_S), _clip01(1.0 - (BOX_SHOW_S - t) / BOX_OUT_S)


def _flash_amount(dt: float) -> float:
    """Row flash 0..1 for dt seconds after the result landed."""
    if not 0 <= dt < ROW_FLASH_S:
        return 0.0
    return (1.0 - dt / ROW_FLASH_S) * (1.0 if int(dt / 0.1) % 2 == 0 else 0.5)


def _gesture_hud(cv: Canvas, runner, a: _Anim, now: float, top: int) -> None:
    """Show each verdict, then its statistics, then land it before starting the next card."""
    c = runner.ctrl
    _advance_results(runner, a, now)
    summary = runner.summary
    if summary is not None and c.state in ("idle", "ready") and a.active_result is None:
        from app.demo import SUMMARY_S

        if a.summary_key is not summary:
            a.summary_key, a.summary_since = summary, now
        elapsed = now - a.summary_since
        if not a.landed and elapsed < SUMMARY_S:
            alpha = min(_clip01(elapsed / 0.25), _clip01((SUMMARY_S - elapsed) / 0.45))
            _summary_moment(cv, summary, alpha)
            return
    recorded = c.state == "recording" or any(r.get("recorded") for r in a.history)
    if a.active_result is not None:
        recorded = recorded or a.active_result.get("recorded")
    title = (
        ("THIS RECORDING" if c.state == "recording" else "SAVED TASKS")
        if recorded
        else "DETECTED · NOT RECORDED"
    )
    if a.history or a.active_result is not None:
        a.row_rects = _history_rows(
            cv,
            a.history,
            title,
            top,
            _flash_amount(now - a.landed_since),
            [],
            reserve=a.active_result is not None,
            opens=_rows_open(runner),
            pointer=getattr(runner, "pointer", None),
        )
        if a.landed:
            a.visible_landing = a.landed[-1]
    _queued_box(cv, a, now, top, c.consent)


def _classic_hud(cv: Canvas, runner, a: _Anim, now: float, top: int) -> None:
    """show_score in manual/auto mode: hint, result box after a save, saved tries of the child."""
    c = runner.ctrl
    _advance_results(runner, a, now)
    result = getattr(runner, "result", None)
    live = getattr(runner, "live", None)
    hint = live if live and "hint" in live else None
    if c.state not in ("idle", "ready"):
        return
    extra: list[str] = []
    if hint:
        extra.append(hint["hint"])
        extra += wrap(hint.get("detail", ""), 13, "regular", CARD_W, 3)
    if result is not None:
        if result.get("auto"):
            auto = result["auto"]
            extra.append(
                f"Task detected: {b.TASKS[int(auto['task'])]} · {float(auto['confidence']):.0%}"
            )
        elif result.get("pinned"):
            extra.append("Task prioritized by key")
    flying = a.active_result is not None
    if a.history or flying or extra:
        title = "LAST SAVED TRY" if result is not None else "READY TO RECORD"
        a.row_rects = _history_rows(
            cv,
            a.history,
            title,
            top,
            _flash_amount(now - a.landed_since),
            extra,
            reserve=flying,
            opens=_rows_open(runner),
            pointer=getattr(runner, "pointer", None),
        )
        if a.landed:
            a.visible_landing = a.landed[-1]
    _queued_box(cv, a, now, top + 22 * len(extra), c.consent)


def _testing_box(cv: Canvas, runner, a: _Anim, now: float) -> None:
    """Testing mode: a result box with the task only (never a score) after a try is saved."""
    c = runner.ctrl
    card = runner.card() if hasattr(runner, "card") else None
    target = (VX + VW - PAD - CARD_W, VY + VH / 2, CARD_W, SIDEBAR_ROW_H - 8)
    if card is not None:
        p_in, q_out = _box_phase_stream(runner, card)
        box = _Box(int(card["task"]), "DETECTED", ACCENT, leg=card.get("leg"))
        _result_box(cv, box, p_in, q_out, target, now)
        return
    if c.state == "confirm":
        a.saved_task = c.choice_task
    if a.tries_saved is None:
        a.tries_saved = c.tries_saved
    if c.tries_saved > a.tries_saved:
        a.saved_since = now
        a.saved_task = a.saved_task or c.choice_task
    a.tries_saved = c.tries_saved
    phase = _box_phase_clock(a.saved_since, now)
    if phase is None or a.saved_task not in (1, 2, 3) or c.state not in ("idle", "ready"):
        return
    box = _Box(int(a.saved_task), "SAVED", ACCENT, leg=c.choice_leg)
    _result_box(cv, box, phase[0], phase[1], target, now)


def _video_ready_overlay(cv: Canvas, runner) -> None:
    """A loaded clip holds on its first frame: say so in the middle of the stage."""
    cx, cy = VX + VW / 2, VY + VH * 0.42
    w, h = 480, 132
    cv.frame(cx - w / 2, cy - h / 2, w, h, 16, ACCENT, fill=SURFACE, fill_alpha=0.84, glow=0.5)
    _brackets(cv, cx - w / 2 - 6, cy - h / 2 - 6, w + 12, h + 12, 20, ACCENT, corners=("tr", "bl"))
    cv.text(cx, cy - 28, "VIDEO READY", 30, "display", TEXT, "cm", neon=0.5, tracking=2.5)
    name = str(getattr(runner, "video_name", "") or "")
    length = getattr(runner, "video_length_s", None)
    sub = name + (f" · {length:.0f} s" if length else "")
    if sub:
        cv.text(cx, cy + 8, sub, 15, "medium", DIM, "cm")
    cv.text(cx, cy + 38, "SPACE · PLAY FROM THE START", 15, "bold", ACCENT, "cm", tracking=1.8)


def _saved_preview_rect() -> tuple[int, int, int, int]:
    w, h = min(280, VW // 4), 180
    return VX + PAD, BAR_Y - h - 24, w, h


def _saved_as_preview(cv: Canvas, runner) -> None:
    consent = runner.ctrl.consent
    if consent not in (1, 2) or runner.ctrl.state == "setup":
        return
    import cv2

    from viz.replay import MIN_SCORE as POINT_SCORE
    from viz.replay import draw_figure, fit_transform, side_colour

    x, y, w, h = _saved_preview_rect()
    cv.text(x, y - 12, "SAVED AS", 15, "bold", ACCENT, "lb", shadow=True, tracking=2.0)
    cv.text(x + w, y - 12, "LIVE PREVIEW", 11, "semibold", DIM, "rb", shadow=True, tracking=1.5)
    cv.frame(x, y, w, h, 12, ACCENT, fill=BG, fill_alpha=0.98, line_alpha=0.8)
    ih, iw = h - 42, w - 16
    img = np.full((ih, iw, 3), BG, dtype=np.uint8)
    points = runner.last_points
    visible = False
    if points is not None:
        points = points.copy()
        points[~np.isfinite(points).all(axis=1)] = 0
        seen = points[:, 2] > POINT_SCORE
        visible = bool(np.any(seen))
        if visible:
            scale, ox, oy = fit_transform(points[None], (iw, ih), margin=0.08)
            if consent == 2:
                draw_figure(img, points, scale, ox, oy, labels=False, thick=1)
            else:
                xy = np.round(points[:, :2] * scale + (ox, oy)).astype(int)
                for idx in np.flatnonzero(seen):
                    cv2.circle(img, tuple(xy[idx]), 2, side_colour(int(idx)), -1, cv2.LINE_AA)
    cv.img[y + 8 : y + 8 + ih, x + 8 : x + 8 + iw] = img
    if not visible:
        cv.text(
            x + w / 2, y + 8 + ih / 2, "WAITING FOR POSE", 14, "semibold", DIM, "cm", tracking=1.5
        )
    caption = "POINTS ONLY · JSON" if consent == 1 else "STICK FIGURE · MP4"
    cv.text(x + w / 2, y + h - 16, caption, 15, "bold", TEXT, "cm", tracking=1.0)


def _effective_view(view: str, consent: int | None) -> str:
    if consent is None:
        return "neutral"
    return view


def render(runner, view: str = "stick", show_score: bool = False) -> Canvas:
    """The fullscreen window picture for the Runner's current state.

    view: stick (stick figure on a dark backdrop), camera (mirrored camera picture with the
    stick figure on top), neutral (plain main picture). SAVED AS is a separate output preview.
    """
    return _render_at(runner, view, show_score, _clock())


def _render_at(runner, view: str, show_score: bool, now: float) -> Canvas:
    """Shared live/replay drawing without changing the process-wide animation clock."""
    c = runner.ctrl
    view = _effective_view(view, c.consent)
    a = _anim(runner)
    a.landed.clear()
    a.row_rects = []
    a.visible_card = a.visible_landing = None
    a.card_rect = None
    if a.active_result is None:
        a.hold = False
    elif a.hold and a.t_last is not None and now > a.t_last:
        a.result_since += now - a.t_last  # a held card does not age toward the sidebar
    if a.popup is not None and (
        not show_score or c.state not in ("idle", "ready") or _viewing(runner)
    ):
        a.popup = None
    if a.prev_state == "countdown" and c.state == "recording":
        a.go_since = now
    cv = Canvas(bg=None)  # _video paints every pixel
    if show_score and getattr(runner, "label_view", None) is not None:
        from app import label_screen

        pointer = getattr(runner, "pointer", None)
        label_screen.draw(cv, runner.label_view, now, pointer)
        btns = buttons(runner)
        _draw_primary_divider(cv, btns)
        over = hit(btns, *pointer) if pointer else None
        for btn in btns:
            _draw_button(cv, btn, hovered=btn.key is not None and btn.key == over)
        _palm_note(cv, runner)
        a.t_last = now
        return cv
    _video(cv, runner, view, now, a)
    if show_score and getattr(runner, "replay", None) is not None:
        from app import replay

        replay.draw(cv, runner.replay, now)
        btns = buttons(runner)
        _draw_primary_divider(cv, btns)
        pointer = getattr(runner, "pointer", None)
        over = hit(btns, *pointer) if pointer else None
        for btn in btns:
            _draw_button(cv, btn, hovered=btn.key is not None and btn.key == over)
        a.t_last = now
        return cv
    if view != "neutral":
        _person_marks(cv, runner)
    if _ui_hidden(c):
        if show_score and hasattr(runner, "presentation_results"):
            _advance_results(runner, a, now)
        btns = buttons(runner)
        pointer = getattr(runner, "pointer", None)
        over = hit(btns, *pointer) if pointer else None
        for btn in btns:
            _draw_button(cv, btn, hovered=btn.key is not None and btn.key == over)
        a.prev_state = c.state
        a.t_last = now
        return cv
    if c.state in ("setup", "confirm"):
        cv.dim(VX, VY, VW, VH, 0.38)
    _top_bar(cv, runner, now)
    cv.fade(VX, VY + VH - 84, VW, 84, BG, 0.0, 0.9)
    paused = c.state == "idle" and bool(getattr(c, "paused", False))
    if c.state in ("readiness", "ready", "countdown", "recording", "confirm"):
        _window_frame(cv, _state_colour(runner))
    elif paused:
        _window_frame(cv, AMBER, 0.75)
    if c.state == "setup":
        _setup_card(cv, c, now)
    elif c.state == "readiness":
        _readiness_overlay(cv, runner)
    elif c.state == "confirm":
        _confirm_card(cv, c)
    if getattr(runner, "gesture_flow", False):
        _gesture_ring(cv, runner)

    if c.state not in ("setup", "readiness", "confirm", "countdown"):
        bottom = _task_panel(cv, runner, show_score, a, now)
        top = (bottom + 18) if bottom is not None else VY + 80
        if show_score:
            if view != "neutral" and runner.last_points is not None and _in_attempt(runner):
                _eval_bar(cv, runner, a, now)
            else:
                a.bar = None
            if getattr(runner, "gesture_flow", False):
                _gesture_hud(cv, runner, a, now, top)
            else:
                _classic_hud(cv, runner, a, now, top)
        else:
            _testing_box(cv, runner, a, now)
    else:
        a.task_key = None
        a.task_content = None
        if c.state == "confirm" and not show_score:
            a.saved_task = c.choice_task
    if c.state == "countdown":
        _countdown_overlay(cv, runner, now)
    _go_overlay(cv, a, now)
    if getattr(runner, "video_waiting", False) and c.state != "setup":
        _video_ready_overlay(cv, runner)
    _saved_as_preview(cv, runner)
    if a.popup is not None:
        if a.active_result is not None or a.pending:
            a.popup = None  # a new result takes the stage back
        else:
            _popup_box(cv, a, now)
    if c.state not in ("setup", "confirm", "countdown") and not (
        c.state == "recording" and c.message == "Recording. Space stops."
    ):
        _toast(cv, c.message)
    btns = buttons(runner)
    if c.stop_requested:
        _stop_confirmation(cv, bool(getattr(runner, "whole_video", False)))
    else:
        _draw_primary_divider(cv, btns)
    pointer = getattr(runner, "pointer", None)
    over = hit(btns, *pointer) if pointer else None
    for btn in btns:
        _draw_button(cv, btn, hovered=btn.key is not None and btn.key == over)
    a.prev_state = c.state
    a.t_last = now
    return cv


@dataclass
class _Splash:
    since: float
    dismissed: bool = False

    def active(self, now: float) -> bool:
        return not self.dismissed and now - self.since < SPLASH_S

    def consume(self, key: str | None, now: float) -> bool:
        if key == "SPLASH_SKIP":
            self.dismissed = True
            return True
        if not self.active(now) or key in (None, "ESC"):
            return False
        if key in ("ENTER", "SPACE"):
            self.dismissed = True
        return True


def draw_splash(elapsed: float) -> Canvas:
    cv = Canvas(bg=None)
    cv.img[:] = _backdrop()
    alpha = min(_seg(elapsed, 0.0, 0.3), 1 - _seg(elapsed, SPLASH_S - 0.25, SPLASH_S))
    cx, cy = W / 2, H / 2
    cv.text(cx, cy - 95, "GROUP 11", 30, "display", ACCENT, "cm", alpha, neon=0.5, tracking=3.0)
    title = "GROSS MOTOR PERFORMANCE ANALYZER"
    size = min(40, int(40 * (W - 2 * PAD - 48) / max(measure(title, 40, "display", 2.0), 1)))
    cv.text(cx, cy - 10, title, size, "display", TEXT, "cm", alpha, neon=0.4, tracking=2.0)
    line_w = min(W - 4 * PAD, 900) * _ease_out(elapsed / 0.7)
    cv.rrect(cx - line_w / 2, cy + 44, line_w, 2, 0, fill=ACCENT, alpha=alpha)
    cv.text(cx, cy + 94, "EECS X KEE", 22, "display", DIM, "cm", alpha, tracking=4.0)
    cv.text(cx, H - 52, "Click or press Enter to continue", 15, "medium", DIM, "cm", alpha)
    return cv


def _viewing(runner) -> bool:
    """A replay or the label videos cover the window: not part of any try's video."""
    return any(getattr(runner, k, None) is not None for k in ("replay", "label_view"))


def _palm_note(cv: Canvas, runner) -> None:
    """The label videos cover the camera picture: while an open hand is held up to start the next
    recording, its ring fills here."""
    g = getattr(runner, "gesture", None)
    if g is None or runner._labels_block() or g.kind != "palm":
        return
    x, y = VX + VW / 2, VY + VH / 2
    cv.frame(x - 130, y - 88, 260, 176, 16, GREEN, fill=SURFACE, fill_alpha=0.92, line_alpha=0.9)
    _segment_ring(cv, x, y - 18, 40, g.progress, GREEN)
    cv.text(x, y + 56, g.hint, 18, "bold", TEXT, "cm")


def _open_label_videos(runner, now: float) -> None:
    """Open the label videos of a recording once its cards and its summary are over, starting with
    its first attempt. One time per recording, and not when somebody is reading something else."""
    a, summary = _ANIM.get(runner), getattr(runner, "summary", None)
    if a is None or summary is None or not hasattr(runner, "open_labels"):
        return
    if a.labels_key is summary:
        return
    from app.demo import SUMMARY_S

    if a.popup is not None or _viewing(runner):
        a.labels_key = summary
        return
    c = runner.ctrl
    over = a.summary_key is summary and now - a.summary_since >= SUMMARY_S
    if not over or a.hold or cards_waiting(runner) or _ui_hidden(c) or c.stop_requested:
        return
    if c.state not in ("idle", "ready"):
        return
    a.labels_key = summary
    path = next((r["saved_path"] for r in summary["rows"] if r.get("saved_path")), None)
    if path is not None:
        runner.open_labels(path)


def _capture_window_frame(runner, picture, now: float) -> None:
    if _viewing(runner):
        return
    a = _ANIM.get(runner)
    if a is not None and (a.popup is not None or a.hold):
        return  # a reopened or held card is the operator reading, not part of any try's video
    if runner.capture_result_ui:
        a = _anim(runner)
        runner.capture_ui(
            picture, now, card=a.visible_card, sidebar=a.visible_landing, landed=tuple(a.landed)
        )
    else:
        runner.capture_ui(picture, now)


def _camera_unseen(runner, splashing: bool) -> bool:
    """True while neither the camera picture nor the points are used, so pose may rest: the
    splash, a replay, and the setup form until its last field is filled in (pose is then back at
    full speed before the readiness check)."""
    if splashing or getattr(runner, "replay", None) is not None:
        return True
    if getattr(runner, "label_view", None) is not None and runner._labels_block():
        return True
    c = runner.ctrl
    return c.state == "setup" and c.consent is None and not all(c.form)


def run_window(
    runner,
    stream,
    draw,
    paced: bool = False,
    title: str = WINDOW_TITLE,
    fullscreen: bool = True,
    hold_in_setup: bool = False,
    open_video=None,
):
    """Open the fullscreen window and run until Q (or the window is closed). Returns runner.saved.

    The pictures are drawn in the shape of the fullscreen window (_WindowFit, canvas_size): a
    1920x1080 monitor gets 1920x1080, a laptop with a notch the area below the notch.

    draw(runner) -> picture. Pose detection runs in a PoseWorker thread; this loop feeds every
    new frame to the Runner (in order), draws once, then handles keys and clicks. Pressing F
    (outside setup) toggles fullscreen vs normal window.

    hold_in_setup (a recorded video): the clip is not read until the splash and the setup form
    are done, so it starts from its first frame when the operator is ready. When it ends, the
    runner's stream_ended() (if it has one) is called once.

    open_video(path) -> (stream, (width, height)): with it, the Load video button (O) shows the
    system's file dialog and the picked clip replaces the camera or the last video
    (runner.use_video); it then plays like hold_in_setup.
    """
    import cv2

    from app.ui import PoseWorker, key_name

    old_size = (W, H)
    if fullscreen:
        set_size(*canvas_size(screen_size() or (1920, 1080)))  # _WindowFit corrects it below
    fit = _WindowFit()
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    set_prop = getattr(cv2, "setWindowProperty", None)
    prop_fs = getattr(cv2, "WND_PROP_FULLSCREEN", None)
    win_fs = getattr(cv2, "WINDOW_FULLSCREEN", None)
    win_norm = getattr(cv2, "WINDOW_NORMAL", 0)
    is_fs = bool(fullscreen)
    if set_prop is not None and prop_fs is not None and win_fs is not None:
        set_prop(title, prop_fs, win_fs if is_fs else win_norm)

    clicks: list[str] = []
    last_draw, redraw, last_pointer = -1e9, True, None
    fs_reapply = is_fs  # a Mac may ignore fullscreen set before the first picture
    splash = _Splash(_clock())
    set_mouse = getattr(cv2, "setMouseCallback", None)
    if set_mouse is not None:
        set_mouse(title, _mouse_handler(runner, clicks, cv2, splash))
    worker = None if hold_in_setup else PoseWorker(stream, paced=paced)
    ended_seen = False
    if hold_in_setup:
        runner.video_length_s = _clip_length(stream)
        _hold_video_at_start(runner, stream)
    runner.can_load_video = open_video is not None and hasattr(runner, "use_video")
    try:
        while not runner.quit:
            if getattr(runner, "load_video_requested", False):
                runner.load_video_requested = False
                was_fs = is_fs and set_prop is not None and prop_fs is not None
                if was_fs:  # a fullscreen window would hide the dialog
                    set_prop(title, prop_fs, win_norm)
                    cv2.waitKeyEx(1)
                new = _load_video(runner, open_video)
                if was_fs:
                    set_prop(title, prop_fs, win_fs)
                if new is not None:
                    if worker is not None and not worker.stop():
                        worker.stop(timeout=2.0)
                    stream.close()
                    stream, worker, ended_seen = new, None, False
                    hold_in_setup, paced = True, True
            if (
                worker is None
                and not splash.active(_clock())
                and runner.ctrl.state != "setup"
                and not getattr(runner, "video_waiting", False)
            ):
                worker = PoseWorker(stream, paced=paced)
            splashing = splash.active(_clock())
            unseen = not paced and _camera_unseen(runner, splashing)
            if worker is not None:
                worker.resting = unseen
            fed = False
            for item in worker.take(wait_s=0.005) if worker is not None else ():
                if unseen:
                    continue  # read only to notice a lost camera
                runner.feed(item)
                fed = True
            if worker is None:
                pass
            elif worker.error is not None:
                runner.ctrl.message = (
                    f"Camera stopped ({worker.error}). Earlier tries are saved. Backspace if a "
                    "try is open, then Q; check the camera and restart with the same child code."
                )
            elif worker.ended and worker.items.empty() and not ended_seen:
                ended_seen = True
                if not getattr(runner, "video_done", None):  # else it already says what happened
                    runner.ctrl.message = "The video ended. Press Q to quit."
                if hasattr(runner, "stream_ended"):
                    runner.stream_ended()
            now = _clock()
            if fullscreen and fit.update(runner.ctrl.state, now, is_fs):
                redraw = True
            # Redraw at ~30 fps unless a new frame or input arrived: animations stay smooth
            # and the pose thread gets the CPU the extra redraws were burning (lower latency).
            # On the empty setup form only the caret blinks: 10 fps, and at once for the mouse.
            still = unseen and not splashing and runner.ctrl.state == "setup"
            pointer = getattr(runner, "pointer", None)
            if still and pointer != last_pointer:
                redraw = True
            last_pointer = pointer
            if fed or redraw or now - last_draw >= (0.1 if still else 1 / 30):
                picture = (
                    draw_splash(now - splash.since).img if splash.active(now) else draw(runner)
                )
                cv2.imshow(title, picture)
                if (
                    fs_reapply
                    and set_prop is not None
                    and prop_fs is not None
                    and win_fs is not None
                ):
                    cv2.waitKeyEx(1)
                    set_prop(title, prop_fs, win_fs)
                    fs_reapply = False
                if not splash.active(now):
                    _capture_window_frame(runner, picture, _clock())
                last_draw, redraw = now, False
                if not splash.active(now):
                    _open_label_videos(runner, now)
            k = key_name(cv2.waitKeyEx(1))
            if k is not None or clicks:
                redraw = True
            if splash.consume(k, _clock()):
                pass
            elif (
                k == "F"
                and runner.ctrl.state != "setup"
                and set_prop is not None
                and prop_fs is not None
                and win_fs is not None
            ):
                is_fs = not is_fs
                set_prop(title, prop_fs, win_fs if is_fs else win_norm)
            else:
                runner.press(k)
            while clicks and not runner.quit:
                key = clicks.pop(0)
                if isinstance(key, tuple) or not splash.consume(key, _clock()):
                    _dispatch_click(runner, key)
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stopped = worker.stop() if worker is not None else True
        runner.close()
        stream.close()
        if not stopped:
            worker.stop(timeout=2.0)
        cv2.destroyAllWindows()
        set_size(*old_size)
    return runner.saved


def _load_video(runner, open_video):
    """Load video: the file dialog, then the clip opened; the new stream, or None."""
    from app.video_picker import available, pick_video

    if not available():
        runner.ctrl.message = "No file dialog on this computer: start with --video clip.mp4."
        return None
    path = pick_video()
    if path is None:
        runner.ctrl.message = "No video picked."
        return None
    try:
        stream, size = open_video(path)
    except (OSError, RuntimeError) as exc:
        runner.ctrl.message = f"Cannot open {path.name}: {exc}"
        return None
    runner.use_video(path, size)
    runner.video_length_s = _clip_length(stream)
    _hold_video_at_start(runner, stream)
    return stream


def _hold_video_at_start(runner, stream) -> None:
    """Hold a loaded clip on its first frame until Space plays it.

    Without the hold the clip played while the file dialog closed and the window flew back to
    fullscreen, so the operator saw it from second 2 or 3 and the start seemed lost."""
    cap = getattr(stream, "cap", None)
    if cap is None or not hasattr(runner, "video_waiting"):
        return  # a camera or fake stream plays as always
    import cv2

    ok, frame = cap.read()
    if ok and frame is not None:
        runner.last_frame = frame  # the first frame fills the stage while it waits
        runner.last_points = None
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    runner.video_waiting = True


def _clip_length(stream) -> float | None:
    """Seconds of a video file's stream (frame count / fps), or None when it does not say."""
    cap = getattr(stream, "cap", None)
    if cap is None:
        return None
    import cv2

    try:
        frames, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    except (cv2.error, AttributeError, TypeError):
        return None
    return float(frames / fps) if frames > 0 and fps > 0 else None


def _mouse_handler(runner, clicks: list, cv2, splash: _Splash | None = None):
    """A click is a press and release on the same button; it queues that button's key."""
    down = getattr(cv2, "EVENT_LBUTTONDOWN", 1)
    up = getattr(cv2, "EVENT_LBUTTONUP", 4)
    right_up = getattr(cv2, "EVENT_RBUTTONUP", 5)
    pressed: dict = {"key": None, "at": None}

    def target(x, y):
        if getattr(runner, "label_view", None) is not None:
            from app.label_screen import video_at

            video = video_at(runner.label_view, x, y)
            return hit(buttons(runner), x, y) or (None if video is None else ("LABEL", video))
        if getattr(runner, "replay", None) is not None:
            return hit(buttons(runner), x, y)
        close = _window_close_button(runner.ctrl)
        if close is not None and close.contains(x, y):
            return close.key
        key = hit(buttons(runner), x, y) or _setup_field_hit(runner.ctrl, x, y)
        return key or _card_hit(runner, x, y) or _row_hit(runner, x, y)

    def on_mouse(event, x, y, _flags, _param):
        runner.pointer = (x, y)
        if splash is not None and splash.active(_clock()):
            if event == down:
                pressed["key"] = "SPLASH_SKIP"
            elif event == up:
                if pressed["key"] == "SPLASH_SKIP":
                    clicks.append("SPLASH_SKIP")
                pressed["key"] = None
            return
        replay = getattr(runner, "replay", None)
        if replay is not None and event == down:
            from app.replay import timeline_part

            part = timeline_part(x, y)
            if part is not None:
                clicks.append(("SEEK", part))
        if event == right_up:
            if not _viewing(runner) and runner.ctrl.state not in ("setup", "confirm"):
                clicks.append(("UNPICK",))
            return
        if event == down:
            pressed["key"], pressed["at"] = target(x, y), (x, y)
        elif event == up:
            k = target(x, y)
            if k is not None and k == pressed["key"]:
                clicks.append(k)
            elif _viewing(runner):
                pass
            elif k is None and pressed["key"] is None and pressed["at"] is not None:
                # a click on the video, not on a button: focus on the person there
                f = _to_frame(runner, x, y)
                if f is not None and runner.ctrl.state not in ("setup", "confirm"):
                    clicks.append(("PICK", *f))
            pressed["key"], pressed["at"] = None, None

    return on_mouse


def _dispatch_click(runner, key) -> None:
    """A queued click: a button key, or ("PICK", x, y) / ("UNPICK",) for the person focus."""
    if isinstance(key, tuple):
        a = _anim(runner)
        if key[0] == "PICK" and hasattr(runner, "select_person"):
            runner.select_person(key[1], key[2])
        elif key[0] == "UNPICK" and hasattr(runner, "unselect_person"):
            runner.unselect_person()
        elif key[0] == "REPLAY":
            runner.open_replay(key[1])
        elif key[0] == "SEEK" and getattr(runner, "replay", None) is not None:
            runner.replay.seek(key[1])
        elif key[0] == "LABEL" and getattr(runner, "label_view", None) is not None:
            runner.label_view.show(key[1])
        elif key[0] == "CARD_HOLD":
            a.hold = not a.hold
            a.hold_since = _clock()
        elif key[0] == "POPUP":
            a.popup, a.popup_since = key[1], _clock()
            a.popup_rect, a.popup_buttons = None, []
        elif key[0] == "POPUP_CLOSE":
            a.popup = None
        elif key[0] in ("POPUP_REPLAY", "POPUP_LABELS"):
            a.popup = None
            show = getattr(
                runner, "open_replay" if key[0] == "POPUP_REPLAY" else "open_labels", None
            )
            if key[1] is not None and show is not None:
                show(Path(key[1]))
        return
    runner.press(key)
