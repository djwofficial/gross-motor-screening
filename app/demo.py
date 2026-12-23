"""Demo mode: camera picture with the RTMPose points on top, a live score while the try runs,
and a short summary after Enter. Used on testing day via `python -m app.ui --show-score`
(decided by Daryn, 2026-11-19); without that flag app.ui shows no score.

Same keys, pipeline and window as app.ui (Runner, Controller, Session, app.main.score_try,
app.screen), so saved tries and log.csv are identical; only the score cards are added. Every key
is also a button in the bottom bar.

    python -m app.demo --camera 0 --device cuda            # live webcam, gesture flow
    python -m app.demo --fake                               # fake tries, no webcam or GPU
    python -m app.demo --video clip.mp4 --device cpu
    python -m live.gesture --download                       # once: the open-palm hand model

Flow, gesture mode (the default, also for app.ui --show-score and Open GUI.command; Daryn
2026-11-25): setup -> readiness Enter -> the child (the tracked person) shows an open palm to the
camera and holds it -> big 3-2-1 in the middle -> recording. One recording can hold several tasks in
a row (stand on one leg, hop, jump): live.bouts cuts it into attempts, and after each attempt a card
shows the task, its score and its time ("Task 1 · 2 Perfect · 3.2 s on one leg"); attempts that are
not a task (walking back) are not shown. Crossed arms (an X), held, stop the recording: every
attempt is saved as its own try (same JSON and log.csv as before) and a summary lists them. Without
the palm nothing is recorded, but the attempts are still detected and shown ("not recorded").
Space starts at once and asks before stopping (Y confirms, N/Esc keeps recording).
Backspace cancels, P pauses the gesture start. W replays the saved attempts (app.replay). After the
cards and the summary of a recording the label videos open: one slow-motion video per question of the
card, with heat on what was measured (app.label_screen; G opens them again). An open hand still starts the
next recording from there.

Flow, manual mode: setup (child, age, consent) -> readiness Enter -> press 1/2/3 (task) and L/R
(leg) -> Space starts -> points + live score -> Space, Y stops -> Enter saves -> summary on screen.

Flow, auto mode (--mode auto, the old default): setup -> readiness Enter -> the child starts and ends the try
(Segmenter) -> "Detecting: <task> · NN%" and the live score while it runs -> when it ends, a
task guess with confidence >= AUTO_ACCEPT is saved at once (no Enter), otherwise the confirm card
asks as in manual mode. There are no task/leg buttons; the keys 1/2/3 and L/R still work as a
hidden backup and then win over the guess.

The live score is the same model applied to the frames so far, so it changes as the try goes on.
The official score is the one written at save. Screening aid only, never a diagnosis.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

from app.observe import (
    ARM_SWING,
    ARM_TRAVEL,
    ARMS_FORWARD,
    BALANCED,
    FAR,
    FOOT_DOWNS,
    FOOT_UP,
    KNEE_BEND,
    LANDED,
    LEAN_OFF,
    LEG_SWUNG,
    MORE_JUMPS,
    STOPPED,
    TOOK_OFF,
    TOUCHED,
)
from app.session import DEFAULT_OUT_DIR
from app.ui import Runner, _TryUI, video_times
from live.pose import clip_starts_here

LIVE_EVERY_S = 0.5  # re-score the try so far this often
LIVE_MIN_S = 1.0  # need at least this much of the try before a live score
PREVIEW_WINDOW_S = 3.5
AUTO_ACCEPT = 0.8  # group B out-of-fold: conf >= 0.8 covers 71% of tries at 95.6% accuracy (Marty, 2026-11-25)
GESTURE_TASK_MIN_CONF = (
    0.5  # unpinned gesture bouts need a majority task vote (25/25 right team clips >= 0.51)
)
COUNTDOWN_S = 3.0  # gesture mode: 3-2-1 before the recording starts
INTERMEZZO_S = 2.5  # how long the card of a finished attempt stays
SUMMARY_S = 6.0  # how long the list of saved tries stays after a recording
PREVIEW_KEEP = 3  # attempts listed while not recording
# An attempt counts as the task only if its main clue reached this (auto-detect only; bypassed when
# the operator pins a task with 1/2/3). Cross-checked on Group B (runs/clue_table.csv): 0.4 s for
# task 1 lifts Bad coverage 50.5% -> 81.9% (measured again 2026-12-23 with the hidden foot, that table is
# older); 1 hop for task 2 lifts Bad coverage 22.8% -> 51.9%.
DONE_CLUE = {1: ("one_foot_s", 0.4), 2: ("hops", 1.0), 3: ("air_s", 0.0)}
_LIFTED = {"steady", "wobble", "hop", "pause"}  # features.clues one-foot states (tasks 1 and 2)


def _attempt_seen(task: int, tr, main_clue: float) -> bool:
    """With a pinned task, keep an attempt that scored 0 on its main clue only if it still looks
    like the task: a foot lifted >= LIFT_PEAK (tasks 1, 2) or a take-off (task 3). A bout with
    both feet down the whole time (walking back, standing) is not an attempt."""
    if task == 3:
        return main_clue > 0.0
    from features.clues import timeline

    return any(e["state"] in _LIFTED for e in timeline(task, tr.points, tr.t))


def _result_probabilities(task, clues, confidence):
    if confidence is None or confidence <= 0:
        return None
    from model.predict import predict_proba

    try:
        return predict_proba(task, clues)
    except (KeyError, ValueError):
        return None


def _measured(task: int, points, t, side: int | None = None) -> dict:
    """The clues app.observe needs besides features.clues, for the questions on the result card:
    the time on one foot, the touches, the arms and the lean of a stand (app.one_leg), the arms and the free leg
    of the hops (app.hop), the touches and stops between them (app.stops), the knees and the arms of a jump (app.knees,
    app.swing), its take-off, flight and landing and further jumps (app.landing)."""
    p, s = np.asarray(points, np.float32), np.asarray(t, np.float64)
    if task == 1:
        from app.one_leg import arm_travel, foot_downs, foot_up_s, lean_off

        return {
            FOOT_UP: foot_up_s(p, s),
            FOOT_DOWNS: foot_downs(p, s),
            ARM_TRAVEL: arm_travel(p, s),
            LEAN_OFF: lean_off(p, s),
        }
    if task == 2:
        from app import hop, stops

        seen = stops.chances(p, s) | hop.chances(p, s)
        return {
            TOUCHED: seen["2.2"],
            STOPPED: seen["2.3"],
            ARMS_FORWARD: seen["2.4"],
            LEG_SWUNG: seen["2.5"],
        }
    if task == 3:
        from app import knees, swing
        from app.landing import chances

        seen = chances(p, s, side)
        return {
            KNEE_BEND: knees.chance(p, s),
            ARM_SWING: swing.chance(p, s),
            TOOK_OFF: seen["3.3"],
            LANDED: seen["3.4"],
            BALANCED: seen["3.6"],
            FAR: seen["3.7"],
            MORE_JUMPS: seen["3.8"],
        }
    return {}


def _saved_result(path, key: int, task: int, leg: str) -> dict | None:
    """A saved try as the result card and the summary show it; None if it cannot be read."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    from app.main import picture_side

    return {
        "saved_path": str(path),
        "presentation_key": key,
        "try": int(d["meta"].get("try") or 0),
        "task": task,
        "leg": leg,
        "score": d.get("score"),
        "confidence": float(d.get("confidence") or 0.0),
        "proba": _result_probabilities(task, d.get("clues", {}), d.get("confidence")),
        "check": bool(d.get("check_by_teacher")),
        "reasons": d.get("reasons", ""),
        "clues": d.get("clues", {}),
        **_measured(task, d["points25"], d["t"], picture_side(d["meta"])),
        "duration_s": float(d["t"][-1] - d["t"][0]),
    }


# keys that still work once a loaded video is over (the rest would wait for frames forever)
VIDEO_DONE_KEYS = ("O", "LOAD_VIDEO", "Q", "H", "W", "G")
# keys that close the label videos and then do their own work
LEAVE_LABELS_KEYS = ("N", "B", "P", "V", "M", "H", "O", "LOAD_VIDEO")


class DemoRunner(Runner):
    """Runner plus a live score during recording and the result of the last saved try.

    In auto mode (auto_flow) it also shows the task detected so far and saves a sure try without
    the confirm card. In gesture mode (gesture_flow) a palm starts and an X stops one recording
    that can hold several tasks (module docstring).
    hand: a live.gesture.HandChecker for the open-palm check, or None (a raised hand is enough).
    """

    show_score = True
    _video_ending = False  # stream_ended is stopping the recording (not the operator)
    replay = None  # app.replay.Replay while saved attempts are played again
    label_view = None  # app.label_screen.LabelVideos while the videos of the answers are shown
    # every frame of a saved try's clip, else None. Such a clip is one attempt that was cut on the
    # day, and may start in the middle of the movement: then the splitter, which waits for a still
    # child, misses it (4 of 98 testing-day clips, 2026-12-22) and the whole clip is judged
    _try_frames: list | None = None

    def __init__(self, *args, hand=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.gesture_flow = self.ctrl.mode == "gesture"
        # a recorded video in gesture mode: no palm or X; the whole clip is one recording that
        # starts at its first frame (after setup) and is saved when the clip ends
        self.whole_video = self.gesture_flow and self.source == "video"
        # app.screen hides the task/leg buttons in both
        self.auto_flow = self.ctrl.mode in ("auto", "gesture")
        self.preview: deque = deque()
        self.live: dict | None = None
        self.detect: dict | None = None  # {"task", "leg", "confidence"} of the try so far
        self.result: dict | None = None
        self._last_live = -1e9
        # gesture flow (times are stream seconds, like the frames)
        self.now = 0.0
        self.hand = hand
        self.gesture = self.splitter = None
        if self.gesture_flow:
            from live.bouts import BoutSplitter
            from live.gesture import GestureDetector

            self.gesture = GestureDetector(hand_checker=hand)
            self.splitter = BoutSplitter(pre_roll_s=self.pre_roll_s)
        self.countdown_until: float | None = None
        self.intermezzo: dict | None = None  # card of the attempt that just ended (+ "until")
        self.rec_bouts: list[dict] = []  # attempts of the recording in progress
        self.preview_bouts: deque = deque(maxlen=PREVIEW_KEEP)  # attempts while not recording
        self.summary: dict | None = None  # {"rows", "until"} after a recording
        self._hand_note = False
        self._cut_s: float | None = None  # stream time the X began (cut off the recording)
        self.presentation_id = 0
        self.presentation_results: list[dict] = []

    # ------------------------------------------------------------ replay (app.replay)
    def replay_paths(self) -> list[Path]:
        """Saved attempts of this child that can be replayed now, oldest first."""
        c = self.ctrl
        if c.state not in ("idle", "ready") or c.stop_requested or self.session is None:
            return []
        prefix, folder = f"{c.child}_task", self.session_dir()
        return [
            p for p in self.saved if p.name.startswith(prefix) and p.parent == folder and p.exists()
        ]

    def open_replay(self, path=None) -> None:
        """Play the saved attempts again, starting with path (default: the newest)."""
        from app.replay import Replay
        from app.screen import cards_waiting

        paths = self.replay_paths()
        if not paths:
            self.ctrl.message = "No saved attempt to replay yet."
        elif cards_waiting(self):
            self.ctrl.message = "The replay opens after the result cards: press W then."
        else:
            at = paths.index(Path(path)) if path is not None and Path(path) in paths else -1
            self.replay = Replay(paths, at)

    def _replay_key(self, k: str, now: float | None) -> None:
        if k == "G":  # the label videos of the same attempt
            path = self.replay.paths[self.replay.index]
            self._close_replay()
            self.open_labels(path)
            return
        self.replay.key(k, self.clock() if now is None else now)
        if self.replay.closed:
            self._close_replay()

    def _close_replay(self) -> None:
        self.replay.close()
        self.replay = None
        self._look_again()

    def _look_again(self) -> None:
        """No frames were kept meanwhile: movement detection starts over."""
        self.hist.clear()
        self.pre.clear()
        self.last_points = None
        self.seg.reset()
        self.tracker.reset()
        if self.gesture_flow:
            self.splitter.reset()
            self.gesture.reset()

    # ------------------------------------------------------------ label videos (app.label_screen)
    def open_labels(self, path=None) -> None:
        """Show the videos of the answers of a saved attempt (default: the newest)."""
        from app.label_screen import LabelVideos
        from app.screen import cards_waiting

        paths = self.replay_paths()
        if not paths:
            self.ctrl.message = "No saved attempt to show yet."
        elif cards_waiting(self):
            self.ctrl.message = "The label videos open after the result cards: press G then."
        else:
            at = paths.index(Path(path)) if path is not None and Path(path) in paths else -1
            self.label_view = LabelVideos(paths, at)
            if self.gesture_flow:
                self.splitter.reset()

    def close_labels(self) -> None:
        if self.label_view is None:
            return
        self.label_view.close()
        self.label_view = None
        if self._labels_block():
            self._look_again()
        else:
            self.splitter.reset()

    def _labels_block(self) -> bool:
        """With the gesture flow on a camera an open hand still starts the next recording while the
        label videos are open; in the other modes nothing is detected meanwhile, as in a replay."""
        return not self.gesture_flow or self.whole_video

    def _label_key(self, k: str, now: float | None) -> None:
        view = self.label_view
        if k == "W":  # the replay of the same attempt
            self.close_labels()
            self.open_replay(view.path)
        elif view.key(k, self.clock() if now is None else now):
            if view.closed:
                self.close_labels()
        elif k in LEAVE_LABELS_KEYS:
            self.close_labels()
            self.press(k, now)

    def _reset_presentation(self) -> None:
        self._flush_ui_tries()
        self.presentation_id += 1
        self.presentation_results.clear()

    # ------------------------------------------------------------ gesture flow
    def countdown_left(self) -> float | None:
        if self.ctrl.state != "countdown" or self.countdown_until is None:
            return None
        return max(0.0, self.countdown_until - self.now)

    def card(self) -> dict | None:
        """The attempt card to show now, or None."""
        r = self.intermezzo
        return r if r is not None and self.now < r["until"] else None

    def summary_card(self) -> dict | None:
        r = self.summary
        if r is None or self.now >= r["until"] or self.ctrl.state not in ("idle", "ready"):
            return None
        return r

    def _gesture_feed(self, item) -> None:
        t, frame = item[0], item[3]
        c = self.ctrl
        pts = self.last_points
        want = None
        if c.state in ("readiness", "idle", "ready") and not c.paused:
            want = "palm"
        elif c.state == "recording":
            want = "cross"
        if self.whole_video:
            want = None
        ev = self.gesture.update(pts, t, want, frame) if want is not None else None
        if self.gesture.status == "no hand model" and not self._hand_note:
            self._hand_note = True
            c.message = "Hand model not available: raising one hand is enough to start."
        if ev == "cross":
            self._cut_s = self.gesture.cross_since
        if ev is not None:
            self._apply(c.gesture(ev))
        if (
            c.state == "countdown"
            and self.countdown_until is not None
            and t >= self.countdown_until
        ):
            self._apply(c.countdown_done())
        if c.state in ("idle", "ready", "countdown", "recording"):
            raw = self.pre[-1][2] if self.pre else None
            if self._try_frames is not None and c.state == "recording":
                p, r26 = (np.zeros((n, 3), np.float32) for n in (25, 26))
                self._try_frames.append((t, p if pts is None else pts, r26 if raw is None else raw))
            if self.label_view is None:
                for bout in self.splitter.update(t, pts, raw):
                    self._attempt_done(bout, recorded=c.state == "recording")
        self._live_attempt(t)

    def _picture(self) -> dict:
        """The size of the camera picture, for the score of a jump (features.distance)."""
        return {"width": self.frame_size[0], "height": self.frame_size[1]}

    def _judge(self, bout) -> dict | None:
        """Task, score and time of one attempt; None if it is not one of the three tasks."""
        from app.main import score_try
        from common.format import Try
        from model.predict import CHECK_BY_TEACHER_BELOW
        from model.task_classifier import predict_task

        c = self.ctrl
        t = bout.t
        tr = Try(points=bout.points, t=t - t[0], meta=self._picture())
        try:
            g_task, g_leg, g_conf = predict_task(tr.points, tr.t)
            task = c.preset_task or g_task
            leg = c.preset_leg or g_leg
            clues, score, conf, reasons = score_try(tr, task)
        except ValueError:  # e.g. no torso in the attempt
            return None
        key, least = DONE_CLUE[task]
        value = float(clues.get(key, 0.0))
        if c.preset_task is None:
            if g_conf < GESTURE_TASK_MIN_CONF:
                return None
            if value < least or (least == 0.0 and value <= 0.0):
                return None
        elif not _attempt_seen(task, tr, value):
            return None  # pinned, but nothing task-like happened (e.g. walking back)
        if task == 1:
            headline = f"{value:.1f} s on one leg"
        elif task == 2:
            headline = f"{int(value)} hops · {bout.duration_s:.1f} s"
        else:
            headline = f"Jump · {bout.duration_s:.1f} s"
        return {
            "task": task,
            "leg": leg,
            "guess": (g_task, g_leg, float(g_conf)),
            "pinned": c.preset_task is not None,
            "score": int(score),
            "confidence": float(conf),
            "proba": _result_probabilities(task, clues, conf),
            "check": conf < CHECK_BY_TEACHER_BELOW,
            "reasons": reasons,
            "clues": clues,
            **_measured(task, tr.points, tr.t, max(self.frame_size)),
            "duration_s": bout.duration_s,
            "headline": headline,
            "bout": bout,
        }

    def _attempt_done(self, bout, recorded: bool) -> None:
        r = self._judge(bout)
        if r is None:
            return
        key = len(self.presentation_results)
        r["presentation_key"] = key
        r["recorded"] = recorded
        if recorded:
            self.rec_bouts.append(r)
            if self.ctrl.consent == 3:
                start, end = bout.frames[0][0], bout.frames[-1][0]
                self._ui_tries[key] = _TryUI(self._ui_between(start, end))
        else:
            self.preview_bouts.append(r)
        self.presentation_results.append({k: v for k, v in r.items() if k != "bout"})
        self.intermezzo = {**r, "since": self.now, "until": self.now + INTERMEZZO_S}
        self.summary = None
        self.live = self.detect = None
        self._last_live = -1e9

    def _live_attempt(self, now: float) -> None:
        """Live score and task of the attempt in progress (every LIVE_EVERY_S)."""
        frames = self.splitter.current()
        if not frames or frames[-1][0] - frames[0][0] < LIVE_MIN_S:
            if not frames:
                self.live = self.detect = None
            return
        if now - self._last_live < LIVE_EVERY_S:
            return
        self._last_live = now
        from app.main import score_try
        from common.format import Try
        from common.geometry import normalize
        from model.predict import predict_proba
        from model.task_classifier import predict_task, support_leg_from_norm

        c = self.ctrl
        t = np.array([f[0] for f in frames], dtype=np.float64)
        pts = np.stack([f[1] for f in frames]).astype(np.float32)
        tr = Try(points=pts, t=t - t[0], meta=self._picture())
        try:
            detected = None
            if c.preset_task is not None:
                task = c.preset_task
                leg = c.preset_leg or support_leg_from_norm(normalize(tr.points))
            else:
                g_task, g_leg, g_conf = predict_task(tr.points, tr.t)
                detected = {"task": g_task, "leg": g_leg, "confidence": float(g_conf)}
                task = g_task
                leg = c.preset_leg or g_leg
            clues, score, conf, reasons = score_try(tr, task)
            # The task classifier can guess jump from a crouch. Use the same airborne
            # evidence as the finished attempt before showing a live jump or its score.
            if task == 3 and not clues.get("air_s", 0.0) > 0.0:
                self.live = self.detect = None
                return
            self.detect = detected
            self.live = {
                "score": score,
                "confidence": conf,
                "reasons": reasons,
                "task": task,
                "leg": leg,
                "proba": predict_proba(task, clues),  # the evaluation bar (app.screen)
            }
        except ValueError as e:  # e.g. no torso found yet
            self.detect = None
            self.live = {"error": f"no live score yet: {e}"}

    def _do_countdown(self):
        self.close_labels()
        self._reset_presentation()
        self.countdown_until = self.now + COUNTDOWN_S
        self.summary = self.intermezzo = None

    def _do_cancel_countdown(self):
        self._reset_presentation()
        self.countdown_until = None

    def _recorded_try(self, frames, attempt: int, total: int) -> dict:
        """The part of a recording that _write_try saves: {"tr", "raw26"}."""
        from common.format import Try

        t = np.array([f[0] for f in frames], dtype=np.float64)
        meta = {
            "source": self.source,
            "mode": "gesture",
            "fps": 30.0,
            "width": self.frame_size[0],
            "height": self.frame_size[1],
            "t0_stream_s": float(t[0]),
            "attempt": attempt,
            "attempts_in_recording": total,
        }
        points = np.stack([f[1] for f in frames]).astype(np.float32)
        raw26 = np.stack([f[2] for f in frames]).astype(np.float32)
        return {"tr": Try(points=points, t=t - t[0], meta=meta), "raw26": raw26}

    def _finish_recording(self) -> None:
        """X or Space: every attempt of the recording becomes its own saved try."""
        c = self.ctrl
        cut, self._cut_s = self._cut_s, None
        self._stop_microphone(keep=True)
        c.stop_requested = False
        self.buf = None
        for bout in self.splitter.flush(until_t=cut):
            self._attempt_done(bout, recorded=True)
        if self._video_ending and not self.rec_bouts and len(self._try_frames or ()) >= 2:
            from live.bouts import Bout

            self._attempt_done(Bout(self._try_frames), recorded=True)
        self._try_frames = None
        results, self.rec_bouts = self.rec_bouts, []
        c.state = "idle"
        self.live = self.detect = self.intermezzo = None
        rows, video_path = [], None
        if results and self.session is not None:
            video_path = self._close_video(keep=True)
            for k, r in enumerate(results):
                row = self._save_attempt(r, k + 1, len(results), video_path)
                if row is not None:
                    rows.append(row)
        else:
            self._close_video(keep=False)
        self._recorded_audio = None
        self.summary = {"rows": rows, "since": self.now, "until": self.now + SUMMARY_S}
        if rows:
            c.message = "Recording saved."
            if video_path is not None:
                c.message += " Video saved."
            elif self.video_error:
                c.message += f" {self.video_error} (points are saved)."
        else:
            c.message = "No task found in this recording (nothing saved)."
        self._trim_frame_log()
        self.seg.reset()

    def _next_clip(self) -> None:
        """A joined video (scripts.join_child_videos) starts its next clip: the picture jumps and
        the child stands somewhere else. The attempt in progress ends as at the end of a video,
        then the child and the ready pose are looked for afresh."""
        for bout in self.splitter.flush():
            self._attempt_done(bout, recorded=self.ctrl.state == "recording")
        self.splitter.reset()
        self.splitter.prime()
        self.tracker.reset()

    def _save_attempt(self, r: dict, attempt: int, total: int, video_path) -> dict | None:
        """Save one attempt of the recording; its row for the summary, or None if not saved."""
        key = r["presentation_key"]
        p = self._recorded_try(r["bout"].frames, attempt, total)
        gt, gl, _gc = r["guess"]
        task, leg = r["task"], r["leg"]
        corrected = task != gt or (task != 3 and leg != gl)
        p.update(guess=r["guess"], ui_key=key)
        path = self._write_try(p, task, leg, corrected, video_path)
        if path is None:
            return None
        r["saved_path"] = str(path)
        self.presentation_results[key]["saved_path"] = str(path)
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = {}
        return {
            **{k2: v for k2, v in r.items() if k2 != "bout"},
            "try": int(d.get("try") or 0),
            "score": d.get("score", r["score"]),
            "confidence": float(d.get("confidence") or r["confidence"]),
            "check": bool(d.get("check_by_teacher", r["check"])),
        }

    def feed(self, item) -> None:
        if self.video_done:
            return  # stopped or cancelled: the rest of the clip is not shown
        if self.replay is not None or (self.label_view is not None and self._labels_block()):
            return  # nothing is detected or recorded while a replay is open
        now = item[0]
        if self.whole_video and self.ctrl.state == "readiness":
            self._apply(self.ctrl._readiness_key("ENTER"))
            self._apply(self.ctrl._start("video"))
            self.ctrl.message = (
                "Playing the video: every attempt is detected; all are saved when it ends. "
                "Backspace cancels."
            )
        if self.whole_video and self.video_cuts and clip_starts_here(self.video_cuts, now):
            self._next_clip()
        if self.preview and now <= self.preview[-1][0]:
            self.preview.clear()
            self._last_live = -1e9
            if self.gesture_flow:
                self.splitter.reset()
                self.gesture.reset()
        super().feed(item)
        self.now = now
        if self.gesture_flow:
            self._gesture_feed(item)
            return
        pts25 = (
            self.last_points
            if self.last_points is not None
            else np.zeros((25, 3), dtype=np.float32)
        )
        self.preview.append((now, pts25))
        while self.preview and now - self.preview[0][0] > PREVIEW_WINDOW_S:
            self.preview.popleft()

        c = self.ctrl
        if now - self._last_live < LIVE_EVERY_S:
            return
        recording = c.state == "recording" and self.buf is not None and len(self.buf) >= 2
        if recording:
            frames_src = [(b[0], b[1]) for b in self.buf]
        elif len(self.preview) >= 2:
            frames_src = list(self.preview)
        else:
            return
        if frames_src[-1][0] - frames_src[0][0] < LIVE_MIN_S:
            return
        self._last_live = now
        from app.main import score_try
        from common.format import Try
        from common.geometry import normalize
        from model.predict import predict_proba
        from model.task_classifier import predict_task, support_leg_from_norm

        t = np.array([f[0] for f in frames_src], dtype=np.float64)
        pts = np.stack([f[1] for f in frames_src]).astype(np.float32)
        tr = Try(points=pts, t=t - t[0], meta=self._picture())
        detecting = recording and self.auto_flow
        try:
            if c.preset_task is not None:
                task = c.preset_task
                leg = c.preset_leg or support_leg_from_norm(normalize(tr.points))
                if detecting:
                    self.detect = None
            else:
                g_task, g_leg, g_conf = predict_task(tr.points, tr.t)
                if detecting:
                    self.detect = {"task": g_task, "leg": g_leg, "confidence": float(g_conf)}
                task = g_task
                leg = c.preset_leg or g_leg
            clues, score, conf, reasons = score_try(tr, task)
            if not recording and task == 3 and clues.get("air_s", 0.0) <= 0.0:
                self.live = {
                    "hint": "Press Space to start",
                    "detail": (
                        "Stand at ~50% height (both feet visible), press Space, "
                        "then jump forward once."
                    ),
                    "task": 3,
                }
            else:
                self.live = {
                    "score": score,
                    "confidence": conf,
                    "reasons": reasons,
                    "task": task,
                    "leg": leg,
                    "proba": predict_proba(task, clues),
                }
        except ValueError as e:  # e.g. no torso found yet
            self.live = {"error": f"no live score yet: {e}"}

    def press(self, k: str | None, now: float | None = None) -> None:
        if self.label_view is not None or self.replay is not None:
            if k is not None:
                (self._label_key if self.label_view is not None else self._replay_key)(k, now)
            return
        waiting = self.ctrl.state in ("idle", "ready") and not self.ctrl.stop_requested
        if k in ("W", "G") and waiting:
            self.open_replay() if k == "W" else self.open_labels()
            return
        if self.video_done and k is not None and k not in VIDEO_DONE_KEYS:
            self.ctrl.message = self._video_done_message()  # no Start, Back or Next child here
            return
        previous = self.ctrl.preset_task, self.ctrl.preset_leg
        super().press(k, now)
        if self.whole_video and self.ctrl.stop_requested:
            self.ctrl.message = "Stop the video? Y stops and saves what was found; N keeps playing."
        if (self.ctrl.preset_task, self.ctrl.preset_leg) != previous:
            self._last_live = -1e9
            if self.ctrl.preset_task is not None:
                self.detect = None

    def _do_child(self, code, age, consent):
        self.close_labels()
        super()._do_child(code, age, consent)
        self._reset_presentation()
        self.preview.clear()
        self.live, self.result, self._last_live = None, None, -1e9
        self.detect = None
        if self.gesture_flow:
            self.splitter.reset()
            self.gesture.reset()
            self.rec_bouts, self.summary, self.intermezzo = [], None, None
            self.preview_bouts.clear()
            self.countdown_until = None

    def _do_pause(self, paused: bool):
        super()._do_pause(paused)
        if self.gesture_flow:
            self.gesture.reset()

    def _do_start(self, how):
        self.close_labels()
        super()._do_start(how)
        self._reset_presentation()
        self.live, self.result, self._last_live = None, None, -1e9
        self.detect = None
        if self.gesture_flow:
            self.rec_bouts, self.summary, self.intermezzo = [], None, None
            self.countdown_until = None
            self.splitter.restart()
            if self.whole_video:
                self.splitter.prime()
            self.gesture.reset()

    def _do_cancel(self):
        super()._do_cancel()
        self._reset_presentation()
        if self.gesture_flow:
            self.rec_bouts, self.intermezzo = [], None
            self.live = self.detect = None
            self.splitter.restart()
        if self.whole_video:
            self._video_over("cancelled")

    def _video_over(self, how: str) -> None:
        """The loaded video is over (ended, stopped, cancelled): say what was saved and where."""
        rows = [] if how == "cancelled" else (self.summary or {}).get("rows", [])
        self.video_done, self.video_saved = how, len(rows)
        self.ctrl.message = self._video_done_message()

    def _video_done_message(self) -> str:
        head = {"ended": "The video ended", "stopped": "Video stopped"}.get(
            self.video_done, "Video cancelled"
        )
        n = self.video_saved
        if n:
            what = f"{n} attempt{'' if n == 1 else 's'} saved in {self.session_dir().name}"
        elif self.video_done == "cancelled":
            what = "nothing saved"
        else:
            what = "no attempt found, nothing saved"
        nxt = "O loads another video, Q quits" if self.can_load_video else "Press Q to quit"
        return f"{head}: {what}. {nxt}."

    def use_video(self, path, frame_size) -> None:
        self.close_labels()
        super().use_video(path, frame_size)
        self.whole_video = self.gesture_flow
        self._try_frames = [] if self.gesture_flow and video_times(path) else None
        self._reset_presentation()
        self.preview.clear()
        self.live = self.result = self.detect = None
        if self.gesture_flow:
            self.splitter.reset()
            self.gesture.reset()
            self.rec_bouts, self.summary, self.intermezzo = [], None, None
            self.preview_bouts.clear()
            self.countdown_until = None

    def stream_ended(self) -> None:
        """The recorded video has no more frames: save the attempts of the whole clip."""
        if self.whole_video and self.ctrl.state == "recording":
            self._video_ending = True
            try:
                self._apply(self.ctrl._stop())
            finally:
                self._video_ending = False

    def close(self):
        for view in (self.replay, self.label_view):
            if view is not None:
                view.close()
        super().close()
        if self.hand is not None:
            self.hand.close()

    def _do_stop(self):
        if self.gesture_flow:
            self._finish_recording()
            if self.whole_video:
                self._video_over("ended" if self._video_ending else "stopped")
            return
        super()._do_stop()
        c = self.ctrl
        if not self.auto_flow or c.state != "confirm" or c.guess is None:
            return
        gt, gl, gc = c.guess
        pinned = c.preset_task is not None
        if not pinned and gc < AUTO_ACCEPT:
            return
        task, leg = c.choice_task, c.choice_leg
        corrected = task != gt or (task != 3 and leg != gl)
        c.state, c.guess = "idle", None
        self._do_save(task, leg, corrected)
        if self.result is not None:
            if pinned:
                self.result["pinned"] = True
            else:
                self.result["auto"] = {"task": gt, "confidence": float(gc)}

    def _do_save(self, task, leg, corrected):
        n_before = len(self.saved)
        key = len(self.presentation_results)
        if self.pending is not None and self.capture_result_ui:
            self.pending["ui_key"] = key
        super()._do_save(task, leg, corrected)
        self.live = None
        if len(self.saved) > n_before:
            result = _saved_result(self.saved[-1], key, task, leg)
            if result is not None:
                self.result = result
                self.presentation_results.append(result)


def draw_demo(runner: DemoRunner, view: str = "camera"):
    """Camera picture with the points, live score card and last saved try (app.screen)."""
    from app.screen import render

    return render(runner, view, show_score=True).img


def run_demo(
    stream,
    out_dir,
    mode="manual",
    frame_size=(1280, 720),
    source="fake",
    view="camera",
    device="cpu",
    open_video=None,
    video_path=None,
):
    """Same window loop as app.ui.run_gui (app.screen.run_window), with the live score.

    Gesture mode on a camera also starts the hand model (open-palm check) in its thread. A
    recorded video is played at its own speed once setup is done, recorded as a whole (no palm
    needed) and saved when it ends.
    """
    from app.screen import run_window

    hand = None
    if mode == "gesture" and source == "webcam":
        from live.gesture import HandChecker

        hand = HandChecker(device=device)
    runner = DemoRunner(out_dir, mode=mode, frame_size=frame_size, source=source, hand=hand)
    if video_path is not None:
        runner.use_video(video_path, frame_size)  # the child from its saved try, if any
    if sys.platform == "darwin" and source == "webcam":
        from app.microphone import MacMicrophone

        runner.microphone = MacMicrophone(stream.t0)
    runner.bundle_videos = True
    runner.capture_result_ui = True
    return run_window(
        runner,
        stream,
        lambda r: draw_demo(r, view),
        paced=source in ("fake", "video"),
        hold_in_setup=source == "video",
        open_video=open_video,
    )


def main(argv=None) -> int:
    default_device = "cpu" if sys.platform == "darwin" else "cuda"
    default_pose_mode = "lightweight" if sys.platform == "darwin" else "balanced"
    ap = argparse.ArgumentParser(description="Window with live score and summary")
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--fake", action="store_true")
    src.add_argument("--video", type=Path)
    src.add_argument("--camera", type=int)
    ap.add_argument("--mode", choices=["gesture", "auto", "manual"], default="gesture")
    ap.add_argument("--view", choices=["camera", "stick", "neutral"], default="camera")
    ap.add_argument("--device", default=default_device)
    ap.add_argument(
        "--pose-mode",
        choices=["balanced", "lightweight", "performance"],
        default=default_pose_mode,
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    if not args.fake and args.video is None and args.camera is None:
        from app.main import pick_camera

        args.camera = pick_camera()

    from app.ui import _stream_size, video_opener

    open_video = video_opener(args.pose_mode, args.device)
    if args.fake:
        from app.ui import FakeLoopStream

        stream, size, source = FakeLoopStream(), (1280, 720), "fake"
    elif args.video:
        (stream, size), source = open_video(args.video), "video"
    else:
        from live.pose import PoseStream

        stream = PoseStream(source=args.camera, mode=args.pose_mode, device=args.device)
        size, source = _stream_size(stream), "webcam"
    saved = run_demo(
        stream,
        args.out,
        mode=args.mode,
        frame_size=size,
        source=source,
        view=args.view,
        device=args.device,
        open_video=open_video,
        video_path=args.video,
    )
    where = Path(saved[-1]).parent if saved else args.out
    print(f"{len(saved)} tries saved in {where}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
