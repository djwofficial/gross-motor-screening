"""The GUI window for testing day. Owner: Freya (#37 skeleton, #40 testing mode, #41 automatic
mode, #42 crash-safe).

One OpenCV window on the live laptop (no installer, web or phone app). Testing mode only: the
screen NEVER shows a score or the timeline (the screen faces the child; KEE scores on paper).
The picture and the window loop are app.screen (Daryn), shared with app.demo (--show-score):
same look, and every key is also a button you can click.

    python -m app.ui --fake                    # fake tries in a loop (no webcam, no GPU)
    python -m app.ui --fake --mode manual      # Space starts and stops each try
    python -m app.ui --video clip.mp4 --device cpu   # a recorded clip (needs rtmlib)
    python -m app.ui --camera 0 --device cuda        # live webcam (needs rtmlib)
    python -m app.ui --camera 0 --device cpu --pose-mode lightweight   # laptop without NVIDIA
    options: --view stick|camera|neutral  --out runs/2026-11-29

Screens (Controller.state):
    setup      type child code, Tab/Enter, age in months, Tab/Enter, consent level 1/2/3, Enter
    readiness  live.quality.check in plain words; Enter starts (also allowed with problems)
    idle       waiting for the child to stand still at the start line
    ready      (automatic mode) the child stands still: the next movement starts the try
    countdown  (gesture mode, app.demo) an open palm was seen: 3-2-1, then recording starts
    recording  the try is being recorded
    confirm    shows the guessed task and leg: Enter confirms, 1/2/3 and L/R correct,
               Backspace cancels the try

Keys: 1/2/3 task, L/R leg, Space manual start/request Stop (also in automatic mode),
Y confirms Stop; N/Esc keeps recording while the Stop dialog is open.
Enter confirm, Backspace cancel the try, B back/edit child, N next child, V video on/off (consent level 3 only;
the camera picture of each confirmed try is saved by live.video_writer),
Q quit (Esc in the setup screen).

Split: Controller = keys and states only (pure, tested without a window). Runner = the pipeline
for one frame (pose -> pick -> Segmenter -> task guess -> score -> Session.save_try), with no
drawing. draw_screen = the picture. app/main.py (Daryn) can import Runner when the parts are
joined on Nov 22; the scoring itself is app.main.score_try, so rescore.py gives the same scores.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.microphone import MacMicrophone, Recording, TryAudio
from app.session import (
    AGE_RANGE_MONTHS,
    DEFAULT_OUT_DIR,
    UI_VIDEO_FPS,
    Session,
    age_in_range,
    save_try_bundle,
)
from common.body25 import TASKS
from common.format import Try

STATES = ("setup", "readiness", "idle", "ready", "countdown", "recording", "confirm")
DEBOUNCE_S = 0.35  # the same key again within this time is ignored (no double saves)
READINESS_WINDOW_S = 1.5  # points used for the readiness check
FIELDS = ("child code", "age in months", "consent level (1/2/3)")

_UIFrame = tuple[float, bytes]


@dataclass
class _TryUI:
    movement: list[_UIFrame]
    card: list[_UIFrame] = field(default_factory=list)
    landed: bool = False
    bundle: tuple[Path, list[np.ndarray], bool] | None = None
    audio: TryAudio | None = None

    def frames(self) -> list[_UIFrame]:
        if not self.movement or not self.card:
            return self.movement
        # Skip any wait for this card to move to the front of the live queue.
        end = self.movement[-1][0]
        tail = [(t, image) for t, image in self.card if t > end]
        if not tail:
            return self.movement
        offset = tail[0][0] - end - 1.0 / UI_VIDEO_FPS
        return self.movement + [(t - offset, image) for t, image in tail]


def key_name(code: int) -> str | None:
    """cv2.waitKeyEx code -> 'ENTER', 'SPACE', 'BACKSPACE', 'TAB', 'ESC', or one upper-case char."""
    if code is None or code < 0:
        return None
    if code in (13, 10):
        return "ENTER"
    if code == 32:
        return "SPACE"
    if code in (8, 127):
        return "BACKSPACE"
    if code == 9:
        return "TAB"
    if code == 27:
        return "ESC"
    c = code & 0xFF
    if 33 <= c <= 126 and code < 0x100:
        return chr(c).upper()
    return None


class Controller:
    """Keys and states. Methods return a list of actions for the Runner:

    ("child", code, age, consent)   new child entered          ("start", how)  start recording
    ("stop",)                       stop recording, guess      ("cancel",)     drop this try
    ("save", task, leg, corrected)  operator confirmed         ("video", on)   V pressed
    ("ready_ok",)                   readiness accepted         ("quit",)
    ("countdown",)                  open palm seen (gesture)   ("cancel_countdown",)
    ("load_video",)                 Load video (O, or the button) picks a video file
    Space requests Stop without changing state; Y confirms, N/Esc dismisses the request.
    It never holds a score, so nothing it shows can contain one.

    mode: "auto" (Segmenter starts and ends each try), "manual" (Space), or "gesture" (app.demo:
    an open palm starts a 3-2-1 countdown, crossed arms stop; the Runner feeds gesture()).
    """

    def __init__(self, mode: str = "auto", debounce_s: float = DEBOUNCE_S):
        if mode not in ("auto", "manual", "gesture"):
            raise ValueError("mode must be 'auto', 'manual' or 'gesture'")
        self.mode, self.debounce_s = mode, debounce_s
        self.state = "setup"
        self.form = ["", "", ""]
        self.field = 0
        self.editing = False
        self.child: str | None = None
        self.age: int | None = None
        self.consent: int | None = None
        self.video = False
        self.paused = False
        self.preset_task: int | None = None
        self.preset_leg: str | None = None
        self.manual = False  # the current recording was started with Space
        self.stop_requested = False
        self.hide_ui = False
        self.guess: tuple[int, str, float] | None = None
        self.choice_task: int | None = None
        self.choice_leg: str | None = None
        self.problems: list[str] = []
        self.message = "Type the child code (e.g. K03), then Enter."
        self.tries_saved = 0
        self._last = ("", -math.inf)

    # ------------------------------------------------------------------ keys
    def key(self, k: str | None, now: float | None = None) -> list[tuple]:
        if not k:
            return []
        now = time.monotonic() if now is None else now
        if self.state == "setup":
            return self._setup_key(k)
        if k == self._last[0] and now - self._last[1] < self.debounce_s:
            return []  # held or bounced key
        self._last = (k, now)
        if self.stop_requested:
            return self._stop_confirmation_key(k)
        if k in ("O", "LOAD_VIDEO"):
            if self.state in ("readiness", "idle", "ready"):
                return [("load_video",)]
            self.message = "Finish this try first, then load a video."
            return []
        if k == "H":
            if self.state in ("idle", "ready", "countdown", "recording"):
                self.hide_ui = not self.hide_ui
            return []
        if k == "B":
            if self.state in ("readiness", "idle", "ready"):
                values = [self.child or "", str(self.age or ""), str(self.consent or "")]
                self._new_form()
                self.form = values
                self.editing = True
                self.message = "Edit the child details; Backspace erases, Enter continues."
            else:
                self.message = "Finish this try before editing child details."
            return []
        if k == "Q":
            if self.state in ("recording", "confirm"):
                self.message = "Finish this try first: Enter confirms, Backspace cancels."
                return []
            return [("quit",)]
        if k == "V":
            return self._video()
        if k == "N":
            if self.state in ("recording", "confirm"):
                self.message = "Finish this try first: Enter confirms, Backspace cancels."
                return []
            self._new_form()
            return []
        handler = getattr(self, f"_{self.state}_key")
        return handler(k)

    def _new_form(self):
        self.state, self.form, self.field = "setup", ["", "", ""], 0
        self.editing = False
        self.child = self.age = self.consent = None
        self.video, self.paused, self.preset_task, self.preset_leg = False, False, None, None
        self.tries_saved = 0
        self.stop_requested = False
        self.hide_ui = False
        self.message = "Next child: type the child code, then Enter."

    def _setup_key(self, k: str) -> list[tuple]:
        if k == "ESC":
            return [("quit",)]
        if k == "LOAD_VIDEO":  # the button only: typed letters go into the form
            return [("load_video",)]
        if k in ("CONSENT_1", "CONSENT_2", "CONSENT_3"):
            self.form[2], self.field = k[-1], 2
            self.message = "Consent selected from the signed form. Enter continues."
            return []
        if k in ("FIELD_0", "FIELD_1", "FIELD_2"):
            target = int(k[-1])
            if target <= self.field or all(
                self._field_error(i) is None for i in range(self.field, target)
            ):
                self.field = target
                self.message = f"Type the {FIELDS[self.field]}, then Enter."
            else:
                for i in range(self.field, target):
                    err = self._field_error(i)
                    if err:
                        self.field = i
                        self.message = err
                        break
            return []
        if k in ("UP", "SHIFT_TAB"):
            if self.field > 0:
                self.field -= 1
                self.message = f"Type the {FIELDS[self.field]}, then Enter."
            return []
        if k == "BACKSPACE":
            if self.form[self.field]:
                self.form[self.field] = self.form[self.field][:-1]
            elif self.field > 0:
                self.field -= 1
                self.message = f"Type the {FIELDS[self.field]}, then Enter."
            return []
        if k in ("TAB", "ENTER"):
            err = self._field_error(self.field)
            if err:
                self.message = err
                return []
            if self.field < 2:
                self.field += 1
                self.message = f"Type the {FIELDS[self.field]}, then Enter."
                return []
            return self._finish_setup()
        if len(k) == 1:
            if self.field == 0 and k.isalnum() and len(self.form[0]) < 8:
                self.form[0] += k
            elif self.field == 1 and k.isdigit() and len(self.form[1]) < 3:
                self.form[1] += k
            elif self.field == 2 and k in "123":
                self.form[2] = k
        return []

    def _field_error(self, i: int) -> str | None:
        v = self.form[i]
        if i == 0 and not v:
            return "The child code is empty (e.g. K03)."
        if i == 1 and (not v or not 12 <= int(v) <= 120):
            return "Age in months must be a number between 12 and 120."
        if i == 2 and v not in ("1", "2", "3"):
            return "Consent level must be 1, 2 or 3 (from the signed form)."
        return None

    def _finish_setup(self) -> list[tuple]:
        for i in range(len(self.form)):
            if err := self._field_error(i):
                self.field, self.message = i, err
                return []
        self.child, self.age, self.consent = self.form[0], int(self.form[1]), int(self.form[2])
        self.state = "readiness"
        lo, hi = AGE_RANGE_MONTHS
        self.message = (
            ""
            if age_in_range(self.age)
            else f"Age {self.age} months is outside {lo}-{hi}: tries are flagged in the log."
        )
        return [("child", self.child, self.age, self.consent)]

    def _video(self) -> list[tuple]:
        if self.state == "setup":
            return []
        if self.consent != 3:
            self.message = "Video only for consent level 3."
            return []
        self.video = not self.video
        self.message = f"Video saving {'ON' if self.video else 'OFF'} for {self.child}."
        return [("video", self.video)]

    def _readiness_key(self, k: str) -> list[tuple]:
        if k == "ENTER":
            self.state = "idle"
            if self.problems:
                self.message = "Started although the readiness check listed problems."
            elif self.mode == "manual":
                self.message = "Ready. Press Space to start a try."
            elif self.mode == "gesture":
                self.message = "Ready. Show an open hand to the camera to start recording."
            else:
                self.message = "Ready. Stand at the start line to start automatically."
            return [("ready_ok",)]
        return []

    def _preset(self, k: str) -> bool:
        if k == "0":
            self.preset_task = None
            self.preset_leg = None
            self.message = "Task and leg set to auto-detect."
            return True
        if k in ("1", "2", "3"):
            self.preset_task = int(k)
            if self.preset_task == 3:
                self.preset_leg = None
                self.message = f"Task 3 ({TASKS[3]}) prioritized. Press 0 for auto."
            else:
                leg_note = f", leg {self.preset_leg}" if self.preset_leg else ""
                self.message = (
                    f"Task {self.preset_task} ({TASKS[self.preset_task]}{leg_note}) prioritized. "
                    "Press 0 for auto."
                )
            return True
        if k in ("L", "R"):
            if self.preset_task == 3:
                self.message = "Task 3 is a jump with both feet: no leg to choose."
            else:
                self.preset_leg = k
                if self.preset_task is not None:
                    self.message = (
                        f"Task {self.preset_task} ({TASKS[self.preset_task]}, leg {k}) prioritized. "
                        "Press 0 for auto."
                    )
                else:
                    self.message = f"Support leg {k} prioritized. Press 0 for auto."
            return True
        return False

    def _start(self, how: str) -> list[tuple]:
        self.state, self.manual = "recording", how == "manual"
        self.stop_requested = False
        self.message = self._recording_message()
        return [("start", how)]

    def _recording_message(self) -> str:
        if self.mode == "gesture":
            return "Recording. Cross your arms (X) to stop; Space asks before stopping."
        return "Recording. Space asks before stopping."

    def _stop(self) -> list[tuple]:
        self.stop_requested = False
        self.state = "idle"
        return [("stop",)]

    def _stop_confirmation_key(self, k: str) -> list[tuple]:
        if k == "Y":
            return self._stop()
        if k in ("N", "ESC"):
            self.stop_requested = False
            self.message = self._recording_message()
        return []

    def _idle_key(self, k: str) -> list[tuple]:
        if self._preset(k):
            return []
        if k == "P" and self.mode in ("auto", "gesture"):
            self.paused = not self.paused
            what = "Gesture start" if self.mode == "gesture" else "Auto-recording"
            if self.paused:
                self.state = "idle"
                self.message = f"{what} paused. Press P to resume or Space to record manually."
            elif self.mode == "gesture":
                self.message = "Gesture start resumed. Show an open hand to the camera."
            else:
                self.message = "Auto-recording resumed. Stand still at the start line."
            return [("pause", self.paused)]
        if k == "SPACE":
            return self._start("manual")
        return []

    _ready_key = _idle_key

    def _countdown_key(self, k: str) -> list[tuple]:
        if k == "BACKSPACE":
            self.state = "idle"
            self.message = "Countdown cancelled."
            return [("cancel_countdown",)]
        if k == "SPACE":
            return self._start("manual")
        return []

    def _recording_key(self, k: str) -> list[tuple]:
        if self._preset(k):
            return []
        if k == "SPACE":
            self.stop_requested = True
            self.message = "Stop recording? Y stops; N keeps recording."
            return []
        if k == "BACKSPACE":
            self.stop_requested = False
            self.state = "idle"
            self.message = "Try cancelled (not saved)."
            return [("cancel",)]
        return []

    def _confirm_key(self, k: str) -> list[tuple]:
        if k in ("1", "2", "3"):
            self.choice_task = int(k)
        elif k in ("L", "R"):
            if self.choice_task == 3:
                self.message = "Task 3 is a jump with both feet: no leg to choose."
            else:
                self.choice_leg = k
        elif k == "BACKSPACE":
            self.state, self.guess = "idle", None
            self.message = "Try cancelled (not saved)."
            return [("cancel",)]
        elif k == "ENTER":
            gt, gl, _ = self.guess
            task, leg = self.choice_task, self.choice_leg
            corrected = task != gt or (task != 3 and leg != gl)
            self.state, self.guess = "idle", None
            return [("save", task, leg, corrected)]
        return []

    # ------------------------------------------------- events from the Runner
    def segment(self, event: str) -> list[tuple]:
        """Automatic mode: one Segmenter event per frame (idle/ready/start/recording/end)."""
        if self.mode != "auto" or self.state not in ("idle", "ready", "recording"):
            return []
        if self.state == "recording":
            if event == "end" and not self.manual:
                return self._stop()
            return []
        if self.paused:
            return []
        if event == "start":
            return self._start("auto")
        if event in ("ready", "idle"):
            self.state = event
        return []

    def gesture(self, event: str) -> list[tuple]:
        """Gesture mode: "palm" (open hand held) starts the countdown, "cross" (X) stops."""
        if self.mode != "gesture":
            return []
        if event == "palm" and self.state == "readiness":  # the palm also accepts readiness
            actions = self._readiness_key("ENTER")
            self.state = "countdown"
            self.message = "Get ready. Backspace cancels."
            return actions + [("countdown",)]
        if event == "palm" and self.state in ("idle", "ready") and not self.paused:
            self.state = "countdown"
            self.message = "Get ready. Backspace cancels."
            return [("countdown",)]
        if event == "cross" and self.state == "recording":
            return self._stop()
        return []

    def countdown_done(self) -> list[tuple]:
        if self.state != "countdown":
            return []
        return self._start("gesture")

    def set_guess(self, task: int, leg: str, confidence: float):
        """The Runner guessed the task and leg of the try that just stopped."""
        self.stop_requested = False
        self.guess = (task, leg, confidence)
        self.choice_task = self.preset_task or task
        self.choice_leg = self.preset_leg or leg
        self.state = "confirm"
        self.message = "Enter confirms; 1/2/3 and L/R correct; Backspace cancels."

    def saved(self, task: int, n: int):
        self.tries_saved += 1
        self.message = f"Saved: task {task}."


class Runner:
    """One frame at a time: pose -> pick -> Segmenter -> buffers -> guess -> score -> save.

    No drawing here, so tests drive it without a window: feed(item) per stream item and
    press(key) per key.
    """

    show_score = False
    # a loaded video that is over: "ended", "stopped" (Space) or "cancelled" (Backspace); the
    # screen then offers Load video and Quit only (app.demo sets it, app.screen draws it)
    video_done: str | None = None
    video_saved = 0  # attempts saved from that video
    video_length_s: float | None = None  # the clip's length, when the file tells it
    # a loaded clip holds on its first frame until Space, so its start is never missed while
    # the file dialog or the fullscreen switch still hides the window (Daryn, 2026-12-21)
    video_waiting = False
    video_cuts: list[float] | tuple = ()  # a joined video: the seconds its next clips start at

    def __init__(
        self,
        out_dir,
        mode="auto",
        frame_size=(1280, 720),
        source="fake",
        clock=None,
        start_area=None,
    ):
        from app.main import PRE_ROLL_S
        from live.segment import Segmenter

        self.out_dir = Path(out_dir)
        self.ctrl = Controller(mode)
        self.frame_size = frame_size
        self.source = source
        if start_area is None and source != "fake":
            from live.start_area import load as load_start_area

            start_area = load_start_area(
                self.out_dir / "start_area.json", frame_size=frame_size
            ) or load_start_area(frame_size=frame_size)
        self.start_area = start_area
        self.seg = Segmenter(start_area=self.start_area)
        from live.track import ChildTracker

        self.tracker = ChildTracker(frame_size)  # keeps the lock on the child between frames (#33)
        self.pre_roll_s = PRE_ROLL_S
        self.clock = clock or time.monotonic
        self.session: Session | None = None
        self.pre: deque = deque()  # (t, points25, raw26) of the last PRE_ROLL_S
        self.buf: list | None = None  # frames of the try being recorded
        self.pending: dict | None = None  # stopped try waiting for Enter/Backspace
        self.hist: deque = deque()  # (t, points25) for the readiness check and fps
        self.last_points = None
        self.last_people = np.zeros((0, 25, 3), np.float32)  # everyone in the last frame
        self.last_index: int | None = None  # which of them is the tracked child
        self.last_frame = None
        self.saved: list[Path] = []
        self.quit = False
        self.recorder = None  # live.video_writer.TryVideoRecorder of the current try
        self.video_error: str | None = None  # set for the rest of the try after a writer error
        self.microphone: MacMicrophone | None = None
        self.mic_enabled = False
        self.mic_error: str | None = None
        self._recorded_audio: Recording | None = None
        self._frame_log: deque[tuple[float, np.ndarray]] = deque()
        self._ui_frame_log: deque[tuple[float, float, bytes]] = deque()
        self._ui_tries: dict[int, _TryUI] = {}
        self.capture_result_ui = False  # enabled by the demo window loop
        self.can_load_video = False  # app.screen.run_window sets it when it can open a video
        self.load_video_requested = False  # Load video pressed; run_window shows the dialog
        self.bundle_videos: bool = False
        self._bundle_queue: queue.Queue | None = None
        self._bundle_thread: threading.Thread | None = None

    # ------------------------------------------------------------- per frame
    def fps(self) -> float:
        if len(self.hist) < 2:
            return 0.0
        dt = self.hist[-1][0] - self.hist[0][0]
        return (len(self.hist) - 1) / dt if dt > 0 else 0.0

    def feed(self, item) -> None:
        from live.convert import halpe_to_body25
        from live.quality import MAX_BODY_FRAC, check

        t, kp26, sc26, frame = item
        if self.source == "video" and self.ctrl.state == "readiness":
            self._apply(self.ctrl._readiness_key("ENTER"))  # a video plays at once
        last_t = self.hist[-1][0] if self.hist else (self.pre[-1][0] if self.pre else None)
        if last_t is not None and t <= last_t:  # the clock went back (a new clip): start over
            self.hist.clear()
            self.pre.clear()
            self._frame_log.clear()
            self._ui_frame_log.clear()
            self.seg.reset()
            self.tracker.reset()
            if self.buf is not None:
                self.buf = []
        people25 = halpe_to_body25(kp26, sc26)
        i = self.tracker.update(people25, t)  # the locked child; anyone else is ignored
        self.last_people, self.last_index = people25, i
        found = i is not None
        if found:
            child25 = people25[i].astype(np.float32)
            raw = np.concatenate([kp26[i], sc26[i][..., None]], axis=-1).astype(np.float32)
        else:
            child25 = np.zeros((25, 3), np.float32)
            raw = np.zeros((26, 3), np.float32)
        self.last_points = child25 if found else None
        self.last_frame = frame
        if frame is not None and self.ctrl.consent == 3:
            self._frame_log.append((float(t), frame))
        elif self.ctrl.consent != 3:
            self._frame_log.clear()
        keep_s = 90.0 if self.ctrl.state in ("recording", "confirm") else max(self.pre_roll_s, 2.0)
        while self._frame_log and t - self._frame_log[0][0] > keep_s:
            self._frame_log.popleft()

        self.hist.append((t, child25))
        while self.hist and t - self.hist[0][0] > READINESS_WINDOW_S:
            self.hist.popleft()
        self.pre.append((t, child25, raw))
        while self.pre and t - self.pre[0][0] > self.pre_roll_s:
            self.pre.popleft()

        c = self.ctrl
        if c.state == "readiness":
            pts = np.stack([p for _, p in self.hist])
            c.problems = check(
                pts if found else None,
                self.fps(),
                self.frame_size,
                start_area=self.start_area,
                max_body_frac=MAX_BODY_FRAC,
            )
        if self.buf is not None:
            self.buf.append((t,) if getattr(self, "gesture_flow", False) else (t, child25, raw))
            self._offer_video(frame)
        if c.mode == "auto" and c.state in ("idle", "ready", "recording"):
            ev = self.seg.update(child25 if found else None, t)
            self._apply(c.segment(ev))

    # ------------------------------------------------------------- pick the child by hand
    def select_person(self, x: float, y: float) -> bool:
        """Follow the person under (x, y), unmirrored frame pixels (a click in the window).

        Auto-detect can lock on a parent or another child; a click fixes it without clearing
        the room. The pick stays until a right-click (unselect_person) or the next child."""
        if self.ctrl.state in ("setup", "confirm"):
            return False
        i = self.tracker.person_at(self.last_people, x, y)
        if i is None:
            self.ctrl.message = "No person there. Click on the child to focus on them."
            return False
        if i == self.last_index and self.tracker.pinned:
            return True
        t = self.pre[-1][0] if self.pre else None
        if not self.tracker.pin(self.last_people[i], t):
            return False
        self._switched_person()
        self.last_index = i
        self.last_points = self.last_people[i].astype(np.float32)
        self.ctrl.message = "Focused on the selected person. Right-click to go back to auto."
        return True

    def unselect_person(self) -> None:
        """Right-click: back to choosing the child automatically."""
        if not self.tracker.pinned:
            return
        self.tracker.unpin()
        self._switched_person()
        self.ctrl.message = "Auto focus: the child is chosen automatically again."

    def _switched_person(self) -> None:
        """The points now belong to someone else: movement detection starts over."""
        self.seg.reset()
        splitter = getattr(self, "splitter", None)
        if splitter is not None:
            splitter.restart()
            splitter.seg.reset()

    def press(self, k: str | None, now: float | None = None) -> None:
        previous_state = self.ctrl.state
        if k == "M" and previous_state in ("idle", "ready"):
            self._toggle_microphone()
            return
        if (
            self.video_waiting
            and k in ("SPACE", "ENTER")
            and previous_state in ("idle", "ready", "readiness")
        ):
            self.video_waiting = False  # play the held clip; run_window starts reading it
            self.ctrl.message = ""
            return
        self._apply(self.ctrl.key(k, now))
        if previous_state != "setup" and self.ctrl.state == "setup":
            self.mic_enabled = False
            self._flush_ui_tries()
            self._ui_frame_log.clear()

    def capture_ui(
        self,
        picture,
        now: float,
        *,
        card: int | None = None,
        sidebar: int | None = None,
        landed: tuple[int, ...] = (),
    ) -> None:
        """Remember the displayed composite, only for camera-permitted consent.

        JPEG snapshots bound the memory cost of full-size window pictures. Stream time
        selects the task segment; wall time preserves the displayed animation's pace.
        """
        try:
            data = self._record_ui_frame(picture, now, force=sidebar is not None)
            if data is not None:
                for key in {card, sidebar}:
                    clip = self._ui_tries.get(key) if key is not None else None
                    if clip is not None and not clip.landed and clip.movement:
                        clip.card.append((now, data))
        finally:
            for key in landed:
                clip = self._ui_tries.get(key)
                if clip is not None:
                    clip.landed = True
                    if clip.bundle is not None:
                        self._publish_ui_try(key, clip)

    def _record_ui_frame(self, picture, now: float, *, force: bool) -> bytes | None:
        if self.ctrl.consent != 3:
            self._ui_frame_log.clear()
            return None
        if not self.pre or self.ctrl.state == "setup" or not isinstance(picture, np.ndarray):
            return None
        if self._ui_frame_log and now < self._ui_frame_log[-1][1]:
            self._ui_frame_log.clear()
        if self._ui_frame_log:
            delta = now - self._ui_frame_log[-1][1]
            if delta <= 0 or (not force and delta < 1.0 / UI_VIDEO_FPS):
                return None
        import cv2

        try:
            ok, encoded = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
        except cv2.error as exc:
            self.video_error = f"UI video not saved: {exc}"
            return None
        if not ok:
            self.video_error = "UI video not saved: frame encoding failed."
            return None
        data = encoded.tobytes()
        self._ui_frame_log.append((self.pre[-1][0], now, data))
        if self.ctrl.state not in ("recording", "confirm"):
            keep_s = max(self.pre_roll_s, 2.0)
        elif getattr(self, "gesture_flow", False):
            keep_s = self.splitter.max_bout_s + self.pre_roll_s
        else:
            keep_s = 90.0
        while self._ui_frame_log and now - self._ui_frame_log[0][1] > keep_s:
            self._ui_frame_log.popleft()
        return data

    def _extract_ui_frames(self, tr: Try) -> list[_UIFrame]:
        t0 = float(tr.meta.get("t0_stream_s", 0.0))
        return self._ui_between(t0, t0 + float(tr.t[-1]))

    def _ui_between(self, start: float, end: float) -> list[_UIFrame]:
        return [
            (wall, encoded)
            for stream, wall, encoded in self._ui_frame_log
            if start - 1e-6 <= stream <= end + 1e-6
        ]

    def _publish_ui_try(self, key: int, clip: _TryUI) -> None:
        del self._ui_tries[key]
        if clip.bundle is not None:
            self._dispatch_bundle(*clip.bundle, clip.frames(), clip.audio)

    def _flush_ui_tries(self) -> None:
        for key, clip in list(self._ui_tries.items()):
            self._publish_ui_try(key, clip)

    # ------------------------------------------------------------- actions
    def _apply(self, actions: list[tuple]) -> None:
        for a in actions:
            getattr(self, f"_do_{a[0]}")(*a[1:])

    def _do_quit(self):
        self.quit = True

    def _do_load_video(self):
        if self.can_load_video:
            self.load_video_requested = True
        else:
            self.ctrl.message = "Loading a video needs the camera or video window."

    def use_video(self, path, frame_size) -> None:
        """A video picked with Load video replaces the camera (or the last video) and plays at once.

        The child comes from the saved try next to the clip (<name>/raw.mp4 + <name>.json, as
        app.session bundles it), else it is the child already entered. Only when neither is known
        does the setup form open; the clip then plays once the form is done. Tries from a video
        are saved in <out>/<clip name>_new (e.g. K03_task3_try2_L_new), never next to the live
        tries of the same child; loading the same clip again replaces that folder when the new
        tries are saved (so a cancelled run keeps the old ones).
        """
        from live.segment import Segmenter
        from live.start_area import load as load_start_area
        from live.track import ChildTracker

        self._stop_microphone(keep=False)
        if self.microphone is not None:  # the room's microphone does not belong to a video
            self.microphone.close()
        self.microphone, self.mic_enabled, self.mic_error = None, False, None
        self.source = "video"
        self.video_name = video_name(path)
        self.video_done, self.video_saved, self.video_length_s = None, 0, None
        self.video_waiting = False  # app.screen sets it once the clip is open
        self.video_cuts = video_cuts(path)
        self.frame_size = tuple(frame_size)
        self.start_area = load_start_area(
            self.out_dir / "start_area.json", frame_size=self.frame_size
        ) or load_start_area(frame_size=self.frame_size)
        self.seg = Segmenter(start_area=self.start_area)
        self.tracker = ChildTracker(self.frame_size)
        self.hist.clear()
        self.pre.clear()
        self._frame_log.clear()
        self.last_points, self.last_index, self.last_frame = None, None, None
        self.last_people = np.zeros((0, 25, 3), np.float32)
        c = self.ctrl
        child = child_from_video(path)
        if child is None and c.state != "setup" and c.child is not None:
            child = (c.child, c.age, c.consent)
        if c.state != "setup":
            c._new_form()
        name = self.video_name
        if child is not None:
            c.form = [str(v) for v in child]
            self._apply(c._finish_setup())
        if c.state == "setup":
            c.message = f"Video {name} loaded. Enter the child, then it plays."
        else:
            c.message = f"Video {name} · child {c.child}: playing; saved in {name}{NEW_SUFFIX} when it ends."

    def session_dir(self) -> Path:
        """Where tries are saved: <out>, or <out>/<clip name>_new for a video file."""
        if self.source != "video":
            return self.out_dir
        return self.out_dir / f"{getattr(self, 'video_name', None) or 'video'}{NEW_SUFFIX}"

    def _replace_old_video_tries(self) -> None:
        """First save from a video: the earlier result of the same clip (its _new folder) goes,
        so the folder holds only this run. Only a <out>/<name>_new folder is ever removed."""
        self._replace_pending = False
        s = self.session
        folder = s.out_dir
        if folder.parent != self.out_dir or not folder.name.endswith(NEW_SUFFIX):
            return
        self._flush_bundles()  # the last run's videos may still be written into it
        if any(folder.iterdir()):
            shutil.rmtree(folder)
        fresh = Session(
            folder,
            child=s.child,
            age_months=s.age_months,
            video=s.video,
            consent_level=s.consent_level,
        )
        fresh.export_predictions = s.export_predictions
        self.session = fresh

    def _do_child(self, code, age, consent):
        self._flush_ui_tries()
        self.mic_enabled = False
        self.mic_error = None
        self.session = Session(
            self.session_dir(), child=code, age_months=age, video=False, consent_level=consent
        )
        self.session.export_predictions = self.show_score
        self._replace_pending = self.source == "video"
        self.hist.clear()
        self._frame_log.clear()
        self._ui_frame_log.clear()
        self.tracker.reset()  # new child: lock again at the start line

    def _do_video(self, on):
        # V on/off. The recorder gets the current V setting with every frame (_offer_video),
        # so turning V off in the middle of a try stops adding frames from then on.
        if self.session is not None:
            self.session.video = bool(on)

    def _toggle_microphone(self) -> None:
        if self.microphone is None or self.session is None or self.session.consent_level != 3:
            return
        self.mic_enabled = not self.mic_enabled
        self.mic_error = None
        if self.mic_enabled:
            try:
                self.microphone.prepare()
            except OSError as exc:
                self.mic_enabled = False
                self.mic_error = f"Mic unavailable: {exc}"
        self.ctrl.message = self.mic_error or (
            "Mic enabled. Allow microphone access if macOS asks."
            if self.mic_enabled
            else "Mic off."
        )

    def _stop_microphone(self, *, keep: bool) -> None:
        self._recorded_audio = None
        if self.microphone is None:
            return
        try:
            audio = self.microphone.stop()
        except OSError as exc:
            if keep:
                self.mic_error = f"Mic audio unavailable: {exc}"
        else:
            if keep:
                self._recorded_audio = audio

    # ------------------------------------------------------------- video (Revallo's #30)
    def _start_video(self):
        """One recorder per try, only when the parent ticked consent level 3."""
        self._close_video(keep=False)  # a left-over recorder is never kept
        self.video_error = None
        if self.session is None or self.session.consent_level != 3 or self.source == "video":
            return  # a video file is not recorded again
        from live.video_writer import TryVideoRecorder

        fps = self.fps()
        try:
            self.recorder = TryVideoRecorder(
                self.out_dir,
                child=self.session.child,
                consent_level=self.session.consent_level,
                fps=round(fps) if fps >= 1 else 30.0,
                frame_size=tuple(self.frame_size),
            )
        except ValueError as e:  # e.g. odd frame size or a child code the file name can't take
            self.recorder, self.video_error = None, f"Video not recorded: {e}"

    def _offer_video(self, frame):
        """Send the original (unmirrored) BGR frame while the try is being recorded."""
        if self.recorder is None or frame is None:
            return
        try:
            self.recorder.offer(frame, enabled=self.ctrl.video)
        except ValueError as e:  # the frame doesn't match the camera size given at the start
            self._close_video(keep=False)
            self.video_error = f"Video not recorded: {e}"

    def _close_video(self, keep: bool):
        """keep=True on Enter: publish the clip. Returns its path, or None if nothing was saved."""
        rec, self.recorder = self.recorder, None
        if rec is None:
            return None
        try:
            return rec.close(keep=keep)
        except (OSError, TimeoutError) as e:
            if keep:
                self.video_error = f"Video not saved: {e}"
            return None

    def close(self):
        """Window closed or Q: an unconfirmed clip is discarded."""
        self._stop_microphone(keep=False)
        self._close_video(keep=False)
        self._flush_ui_tries()
        self._flush_bundles()
        if self.microphone is not None:
            self.microphone.close()
        self._ui_frame_log.clear()

    def _trim_frame_log(self) -> None:
        if not self._frame_log:
            return
        latest_t = self._frame_log[-1][0]
        keep_s = max(self.pre_roll_s, 2.0)
        while self._frame_log and latest_t - self._frame_log[0][0] > keep_s:
            self._frame_log.popleft()

    def _run_bundle(
        self,
        path: Path,
        try_frames: list[np.ndarray],
        force_videos: bool,
        ui_frames: list[_UIFrame] | None = None,
        audio: TryAudio | None = None,
    ) -> None:
        try:
            save_try_bundle(
                path,
                raw_frames=try_frames,
                force_videos=force_videos,
                ui_frames=ui_frames,
                show_score=self.show_score,
                audio=audio,
            )
        except Exception as e:
            if not self.video_error:
                self.video_error = f"Video not saved: {e}"

    def _bundle_worker(self) -> None:
        assert self._bundle_queue is not None
        jobs = self._bundle_queue
        while True:
            job = jobs.get()
            try:
                if job is None:
                    return
                self._run_bundle(*job)
            finally:
                jobs.task_done()

    def _enqueue_bundle(
        self,
        path: Path,
        try_frames: list[np.ndarray],
        force_videos: bool,
        ui_frames: list[_UIFrame] | None = None,
        audio: TryAudio | None = None,
    ) -> None:
        if self._bundle_queue is None:
            self._bundle_queue = queue.Queue()
        if self._bundle_thread is None or not self._bundle_thread.is_alive():
            self._bundle_thread = threading.Thread(
                target=self._bundle_worker, name="try-bundle-writer", daemon=True
            )
            self._bundle_thread.start()
        self._bundle_queue.put((path, try_frames, force_videos, ui_frames, audio))

    def _dispatch_bundle(
        self,
        path: Path,
        frames: list[np.ndarray],
        force_videos: bool,
        ui_frames: list[_UIFrame],
        audio: TryAudio | None = None,
    ) -> None:
        if self.bundle_videos:
            self._enqueue_bundle(path, frames, force_videos, ui_frames, audio)
        else:
            self._run_bundle(path, frames, force_videos, ui_frames, audio)

    def _flush_bundles(self, timeout: float | None = None) -> None:
        thread = self._bundle_thread
        q = self._bundle_queue
        if thread is None or q is None:
            return
        if thread.is_alive():
            q.put(None)
            thread.join(timeout)
            if thread.is_alive():
                return
        self._bundle_thread = None
        self._bundle_queue = None

    def _do_ready_ok(self):
        self.seg.reset()
        self.tracker.reset(keep_pin=True)  # lock on the child at the start line (a hand pick stays)

    def _do_pause(self, _paused: bool):
        self.seg.reset()

    def _do_start(self, how):
        if getattr(self, "gesture_flow", False):
            self.buf = [(b[0],) for b in self.pre]
        else:
            self.buf = list(self.pre)  # keep the pre-roll before the start (points only, no video)
        self.pending = None
        self._start_video()
        self._recorded_audio = None
        self.mic_error = None
        if self.microphone is not None and self.mic_enabled and self.ctrl.consent == 3:
            try:
                self.microphone.prepare()
                self.microphone.start()
            except OSError as exc:
                self.mic_error = f"Mic audio unavailable: {exc}"

    def _do_cancel(self):
        self.ctrl.stop_requested = False
        self.buf, self.pending = None, None
        self._stop_microphone(keep=False)
        self._close_video(keep=False)
        self._trim_frame_log()
        self.seg.reset()

    def _do_stop(self):
        from model.task_classifier import predict_task

        self._stop_microphone(keep=True)
        self.ctrl.stop_requested = False
        buf, self.buf = self.buf or [], None
        if len(buf) < 2:
            self._recorded_audio = None
            self.ctrl.state = "idle"
            self.ctrl.message = "Try too short (not saved)."
            self._close_video(keep=False)
            self.seg.reset()
            return
        t = np.array([b[0] for b in buf], dtype=np.float64)
        tr = Try(
            points=np.stack([b[1] for b in buf]).astype(np.float32),
            t=t - t[0],
            meta={
                "source": self.source,
                "mode": "manual" if self.ctrl.manual else "auto",
                "fps": 30.0,
                "width": self.frame_size[0],
                "height": self.frame_size[1],
                "t0_stream_s": float(t[0]),
            },
        )
        raw26 = np.stack([b[2] for b in buf])
        try:
            task, leg, conf = predict_task(tr.points, tr.t)
        except ValueError:  # e.g. the child was never found
            task, leg, conf = self.ctrl.preset_task or 1, self.ctrl.preset_leg or "L", 0.0
        self.pending = {"tr": tr, "raw26": raw26, "guess": (task, leg, conf)}
        self.ctrl.set_guess(task, leg, conf)

    def _do_save(self, task, leg, corrected):
        p, self.pending = self.pending, None
        if p is None or self.session is None:
            return
        # The points are saved even if the video fails; the log's video column says whether a
        # clip was really written, and the JSON names the clip.
        video_path = self._close_video(keep=True)
        self._write_try(p, task, leg, corrected, video_path)
        self._recorded_audio = None
        self._trim_frame_log()
        self.seg.reset()

    def _extract_try_frames(self, tr: Try) -> list[np.ndarray]:
        """Align logged raw camera frames 1-to-1 with tr.t using tr.meta['t0_stream_s']."""
        if not self._frame_log:
            return []
        t0 = float(tr.meta.get("t0_stream_s", 0.0))
        target_ts = t0 + tr.t
        lo, hi = float(target_ts[0]) - 0.1, float(target_ts[-1]) + 0.1
        candidates = [(ft, f) for ft, f in self._frame_log if lo <= ft <= hi]
        if not candidates:
            return []
        cand_t = np.array([ft for ft, _ in candidates], dtype=np.float64)
        idx = np.clip(np.searchsorted(cand_t, target_ts), 0, len(candidates) - 1)
        prev = np.maximum(idx - 1, 0)
        use_prev = np.abs(cand_t[prev] - target_ts) <= np.abs(cand_t[idx] - target_ts)
        chosen = np.where(use_prev, prev, idx)
        return [candidates[int(i)][1] for i in chosen]

    def _write_try(self, p: dict, task, leg, corrected, video_path) -> Path | None:
        """Score one try (p = {"tr", "raw26", "guess"}) and save it with Session.save_try.

        video_path: the clip of this try (or of the whole recording in gesture mode), or None.
        """
        from app.main import score_try
        from features.clues import timeline

        if self.session is None:
            return None
        if getattr(self, "_replace_pending", False):
            self._replace_old_video_tries()
        tr = p["tr"]
        gt, gl, gc = p["guess"]
        try:
            clues, score, confidence, reasons = score_try(tr, task)
            events = timeline(task, tr.points, tr.t)
        except ValueError as e:  # e.g. no torso found in any frame
            clues, score, confidence, reasons, events = {}, 1, 0.0, f"not scored: {e}", None
        if video_path is not None:
            tr.meta["video_file"] = video_path.name
        v_flag, self.session.video = self.session.video, video_path is not None
        try:
            path = self.session.save_try(
                tr,
                raw26=p["raw26"],
                task=task,
                leg=leg,
                guessed_task=gt,
                guessed_leg=gl,
                task_confidence=gc,
                corrected=corrected,
                score=score,
                confidence=confidence,
                clues=clues,
                reasons=reasons,
                events=events,
            )
        finally:
            self.session.video = v_flag  # V stays as the operator set it
        try_frames = self._extract_try_frames(tr)
        force_videos = self.bundle_videos or (
            self.session.consent_level == 2 and self.last_frame is not None
        )
        key = p.get("ui_key")
        audio = None
        if self._recorded_audio is not None and self.session.consent_level == 3:
            start = self.microphone.stream_origin + float(tr.meta["t0_stream_s"])
            audio = TryAudio(
                self.microphone.helper, self._recorded_audio, start, start + tr.duration
            )
        if key is not None and self.session.consent_level == 3:
            if key not in self._ui_tries:
                self._ui_tries[key] = _TryUI(self._extract_ui_frames(tr))
            clip = self._ui_tries[key]
            clip.bundle = (path, try_frames, force_videos)
            clip.audio = audio
            if clip.landed or not self.capture_result_ui or not clip.movement:
                self._publish_ui_try(key, clip)
        else:
            self._dispatch_bundle(
                path, try_frames, force_videos, self._extract_ui_frames(tr), audio
            )
        self.saved.append(path)
        self.ctrl.saved(task, self.session._counts[task])  # never the score (testing mode)
        if video_path is not None:
            self.ctrl.message += " Video saved."
        elif self.video_error:
            self.ctrl.message += f" {self.video_error} (points are saved)."
        return path


# ---------------------------------------------------------------------- drawing


def status_lines(c: Controller) -> list[str]:
    """Plain-language lines for the status bar. Built only from Controller, which holds no score."""
    lines = [f"[{c.state.upper()}]  mode {c.mode}"]
    if c.child:
        lo, hi = AGE_RANGE_MONTHS
        flag = "" if age_in_range(c.age) else f" (outside {lo}-{hi})"
        lines.append(
            f"child {c.child}  age {c.age} months{flag}  consent {c.consent}  "
            f"video {'ON' if c.video else 'off'}  tries saved {c.tries_saved}"
        )
    if c.state in ("idle", "ready", "recording"):
        task = f"{c.preset_task} ({TASKS[c.preset_task]})" if c.preset_task else "auto"
        leg = "both feet" if c.preset_task == 3 else f"leg {c.preset_leg or 'auto'}"
        lines.append(f"task {task}  {leg}")
    if c.message:
        lines.append(c.message)
    lines.append(
        "keys: 1/2/3 task  L/R leg  Space start/stop  Enter confirm  Backspace cancel  "
        "B back/edit child  N next child  V video  Q quit"
    )
    return lines


def big_lines(c: Controller) -> list[str]:
    """Text in the middle of the picture (setup form, readiness problems, the guess)."""
    if c.state == "setup":
        out = ["Edit child" if c.editing else "New child"]
        for i, name in enumerate(FIELDS):
            cursor = "_" if i == c.field else ""
            out.append(f"{'>' if i == c.field else ' '} {name}: {c.form[i]}{cursor}")
        return out
    if c.state == "readiness":
        if not c.problems:
            return ["Readiness check: OK", "Press Enter to start."]
        return ["Readiness check:"] + [f"- {p}" for p in c.problems] + ["Enter starts anyway."]
    if c.state == "confirm" and c.guess:
        gt, gl, gc = c.guess
        ct = c.choice_task
        guess_leg = "" if gt == 3 else f", leg {gl}"
        save_leg = "" if ct == 3 else f", leg {c.choice_leg}"
        return [
            f"Guess: task {gt} ({TASKS[gt]}){guess_leg}  (sure {gc:.0%})",
            f"Saving as: task {ct} ({TASKS[ct]}){save_leg}",
            "Enter confirm   "
            + ("1/2/3" if ct == 3 else "1/2/3 L/R")
            + " correct   Backspace cancel",
        ]
    if c.state == "recording":
        return ["RECORDING"]
    if c.state == "ready":
        return ["READY"]
    return []


def draw_screen(runner: Runner, view: str = "stick"):
    """The window picture in testing mode (app.screen.render with show_score=False: no score).

    view: stick (mirrored stick figure), camera (mirrored picture with the stick figure),
    neutral (no person shown). Pose detection always ran on the unmirrored picture."""
    from app.screen import render

    return render(runner, view, show_score=False).img


# ---------------------------------------------------------------------- streams and window


class FakeLoopStream:
    """Fake tries one after another (task 1, 2, 3, legs alternating), with continuous time."""

    def __init__(self, seed: int = 0):
        self.k, self.seed, self.offset, self.cur, self.last_t = 0, seed, 0.0, None, 0.0
        self._next()

    def _next(self):
        from live.pose import FakePoseStream

        task, leg = self.k % 3 + 1, "LR"[(self.k // 3) % 2]
        self.cur = FakePoseStream(task=task, leg=leg, seed=self.seed + self.k)
        self.offset = self.last_t + 1 / 30
        self.k += 1

    def read(self):
        item = self.cur.read()
        if item is None:
            self._next()
            item = self.cur.read()
        t, kp, sc, frame = item
        self.last_t = t + self.offset
        return self.last_t, kp, sc, frame

    def close(self):
        pass


class PoseWorker:
    """Runs stream.read() (camera + pose detection) in its own thread.

    The window then never makes pose wait: drawing, imshow and the key check run while the next
    frame is being detected. Every item is kept, in order (none are dropped), and handed to the
    window with take(). An OSError from the stream (e.g. no camera frame for 5 s) is kept in
    .error; .ended is True once the stream has no more frames. paced=True plays a fake stream
    (which answers instantly) or a video file at the speed of its own time stamps.

    resting = True while nobody uses the camera picture (app.screen: the setup form, a replay):
    one frame every REST_S seconds, enough to notice a lost camera, so the laptop stays cool.
    False wakes it at once. A paced stream never rests: it would fall behind its own clock.
    """

    REST_S = 0.5

    def __init__(self, stream, paced: bool = False, max_items: int = 8):
        self.stream, self.paced = stream, paced
        self.items: queue.Queue = queue.Queue(maxsize=max_items)
        self.error: Exception | None = None
        self.ended = False
        self._stop = threading.Event()
        self._awake = threading.Event()
        self._awake.set()
        self.thread = threading.Thread(target=self._run, name="pose-worker", daemon=True)
        self.thread.start()

    @property
    def resting(self) -> bool:
        return not self._awake.is_set()

    @resting.setter
    def resting(self, on: bool) -> None:
        if on and not self.paced:
            self._awake.clear()
        else:
            self._awake.set()

    def _run(self):
        t_start, t_first = time.monotonic(), None
        try:
            while not self._stop.is_set():
                self._awake.wait(self.REST_S)  # returns at once unless resting
                item = self.stream.read()
                if item is None:
                    break
                if self.paced:  # play fake frames and video files at their own speed
                    if t_first is None:  # the clock starts at the first frame (after model load)
                        t_first, t_start = item[0], time.monotonic()
                    wait = (item[0] - t_first) - (time.monotonic() - t_start)
                    if wait > 0 and self._stop.wait(wait):
                        break
                while not self._stop.is_set():
                    try:
                        self.items.put(item, timeout=0.1)  # the window takes them every loop
                        break
                    except queue.Full:
                        pass
        except OSError as e:
            self.error = e
        finally:
            self.ended = True

    def take(self, wait_s: float = 0.0) -> list:
        """All items that are ready, in order; waits up to wait_s for the first one."""
        out = []
        try:
            out.append(self.items.get(timeout=wait_s) if wait_s > 0 else self.items.get_nowait())
            while True:
                out.append(self.items.get_nowait())
        except queue.Empty:
            pass
        return out

    def stop(self, timeout: float = 6.0) -> bool:
        """Ask the thread to stop; True if it did within timeout (a camera read can take 5 s)."""
        self._stop.set()
        self._awake.set()
        self.thread.join(timeout)
        return not self.thread.is_alive()


NEW_SUFFIX = "_new"  # tries made from a video go to <out>/<clip name>_new, apart from live ones


def video_name(path) -> str:
    """The name of a clip: its saved try (folder of raw.mp4) or the file name without extension."""
    path = Path(path)
    return path.parent.name if path.name == "raw.mp4" and path.parent.name else path.stem


def child_from_video(path) -> tuple[str, int, int] | None:
    """(child, age_months, consent_level) of a saved try's clip (<name>/raw.mp4 next to
    <name>.json, as app.session bundles it), or None."""
    folder = Path(path).parent
    if not folder.name:
        return None
    record = folder.with_suffix(".json")
    if not record.is_file():
        return None
    try:
        meta = json.loads(record.read_text(encoding="utf-8"))["meta"]
        return str(meta["child"]), int(meta["age_months"]), int(meta["consent_level"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def video_cuts(path) -> list[float]:
    """The seconds at which a joined video (scripts.join_child_videos) starts its second and later
    clips, from the <name>.json next to its folder; [] for any other clip."""
    try:
        record = Path(path).parent.with_suffix(".json")
        starts = json.loads(record.read_text(encoding="utf-8"))["meta"]["starts_s"]
        return sorted(float(s) for s in starts)[1:]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def video_times(path) -> list[float]:
    """The real second of every frame of a saved try's raw.mp4, from the <name>.json next to its
    folder; [] when there are none that can be used. The file itself has even steps, the webcam
    had not (live.pose.PoseStream, times)."""
    path = Path(path)
    if path.name != "raw.mp4" or not path.parent.name:
        return []
    try:
        record = path.parent.with_suffix(".json")
        t = np.asarray(json.loads(record.read_text(encoding="utf-8"))["t"], dtype=np.float64)
    except (OSError, ValueError, KeyError, TypeError):
        return []
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        return []
    return t.tolist()


def saved_child(path) -> np.ndarray | None:
    """The points (25, 3) of the child in the first frame of a saved try's raw.mp4, from the
    <name>.json next to its folder, or None (live.pose.PoseStream, person)."""
    path = Path(path)
    if path.name != "raw.mp4" or not path.parent.name:
        return None
    try:
        record = path.parent.with_suffix(".json")
        points = json.loads(record.read_text(encoding="utf-8"))["points25"]
        first = np.asarray(points[0], dtype=np.float32)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    if first.shape != (25, 3) or not np.isfinite(first).all() or not first[:, 2].any():
        return None
    return first


def _stream_size(stream) -> tuple[int, int]:
    import cv2

    w = int(stream.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(stream.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    return w, h


# Recorded clips: the person detector runs on every frame (same points as without focus).
# 3 is about twice as fast but changed a score on 1 of 4 clips checked (2026-12-17): demo only.
VIDEO_DETECT_EVERY = 1


def video_opener(pose_mode: str, device: str, detect_every: int = VIDEO_DETECT_EVERY):
    """open_video(path) -> (PoseStream, (width, height)) for the Load video button."""

    def open_video(path):
        from live.pose import PoseStream

        # focus: pose only for the locked child, so a clip with bystanders plays at its speed
        stream = PoseStream(
            source=str(path),
            mode=pose_mode,
            device=device,
            focus=True,
            detect_every=detect_every,
            cuts=video_cuts(path),
            times=video_times(path),
            person=saved_child(path),
        )
        return stream, _stream_size(stream)

    return open_video


def run_gui(
    stream,
    out_dir,
    mode="auto",
    view="stick",
    frame_size=(1280, 720),
    source="fake",
    open_video=None,
    video_path=None,
):
    """Open the window and run until Q. Every try is saved the moment Enter is pressed.

    The window loop is app.screen.run_window (shared with app.demo): pose detection runs in a
    PoseWorker thread; the loop feeds every new frame to the Runner (in order), draws once, then
    handles the keys and the clicked buttons.
    """
    from app.screen import run_window

    runner = Runner(out_dir, mode=mode, frame_size=frame_size, source=source)
    if video_path is not None:
        runner.use_video(video_path, frame_size)  # the child from its saved try, if any
    runner.bundle_videos = True
    return run_window(
        runner,
        stream,
        lambda r: draw_screen(r, view),
        paced=source in ("fake", "video"),
        hold_in_setup=source == "video",
        open_video=open_video,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Testing-day window")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--fake", action="store_true", help="fake tries in a loop")
    src.add_argument("--video", type=Path, help="a recorded clip (needs rtmlib)")
    src.add_argument("--camera", type=int, help="webcam index (needs rtmlib)")
    ap.add_argument(
        "--mode",
        choices=["auto", "manual", "gesture"],
        default=None,
        help="default: gesture with --show-score (open palm starts, crossed arms stop), else auto",
    )
    ap.add_argument(
        "--view",
        choices=["stick", "camera", "neutral"],
        default=None,
        help="default: stick, or camera with --show-score",
    )
    ap.add_argument("--device", default="cuda", help="cuda or cpu (rtmlib)")
    ap.add_argument(
        "--pose-mode",
        choices=["balanced", "lightweight", "performance"],
        default="balanced",
        help="rtmlib model size; the plan uses balanced, lightweight is faster on a CPU",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--video-detect-every",
        type=int,
        default=VIDEO_DETECT_EVERY,
        help="videos: person detector on every n-th frame; 3 plays faster but can change scores",
    )
    ap.add_argument(
        "--show-score",
        action="store_true",
        help="camera picture with points, live score while recording, summary after Enter "
        "(app.demo); without it the screen shows no score",
    )
    args = ap.parse_args(argv)
    mode = args.mode or ("gesture" if args.show_score else "auto")
    if mode == "gesture" and not args.show_score:
        ap.error("--mode gesture needs --show-score (it is the app.demo flow)")

    open_video = video_opener(args.pose_mode, args.device, max(1, args.video_detect_every))
    if args.fake:
        stream, size, source = FakeLoopStream(), (1280, 720), "fake"
    elif args.video:
        (stream, size), source = open_video(args.video), "video"
    else:
        from live.pose import PoseStream

        stream = PoseStream(source=args.camera, mode=args.pose_mode, device=args.device)
        size, source = _stream_size(stream), "webcam"
    if args.show_score:
        from app.demo import run_demo

        saved = run_demo(
            stream,
            args.out,
            mode=mode,
            frame_size=size,
            source=source,
            view=args.view or "camera",
            device=args.device,
            open_video=open_video,
            video_path=args.video,
        )
    else:
        saved = run_gui(
            stream,
            args.out,
            mode=mode,
            view=args.view or "stick",
            frame_size=size,
            source=source,
            open_video=open_video,
            video_path=args.video,
        )
    where = Path(saved[-1]).parent if saved else args.out
    print(f"{len(saved)} tries saved in {where}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
