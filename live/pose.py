"""Webcam (or video file) -> RTMPose Halpe-26 points per frame. Owner: Revallo.

Shared interface (final, change only through Daryn):

    stream = PoseStream(source=0, mode="balanced", device="cuda")
    item = stream.read()   # None when the video ends
    t, keypoints, scores, frame = item
        t          float, seconds since the stream started (time stamp of the frame)
        keypoints  float32 (P, 26, 2) pixels of the UNMIRRORED picture, P people (P may be 0)
        scores     float32 (P, 26)
        frame      the BGR picture (numpy uint8 H x W x 3), for display and video saving

FakePoseStream gives the same interface from common.format.make_fake_try, so the app and
tests run without a webcam, a GPU or rtmlib.
"""

from __future__ import annotations

import math
import os
import threading
import time

import numpy as np

from common.format import make_fake_try

# Halpe-26 index of every BODY_25 point (inverse use of live.convert.HALPE_TO_BODY25).
from live.convert import HALPE_TO_BODY25

# Operational timeouts, not measured camera performance requirements.
_SHUTDOWN_TIMEOUT_S = 2.0

_MODEL_PARTS = ("det_model", "pose_model")  # the two rtmlib models inside BodyWithFeet


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Overlap (intersection over union) of one x1, y1, x2, y2 box with each of boxes (N, 4)."""
    x1, y1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x2, y2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def rest_between_frames(*tools) -> None:
    """Let the CPU threads of rtmlib models sleep while they wait for the next frame.

    ONNX Runtime keeps its threads spinning after every run. At 30 fps they never slept: the two
    pose models used about 20 W, now about 5 W, with the same points to the last bit. Waking the
    threads costs about 1.5 ms per frame (camera to points: 15.5 to 17 ms on the MacBook camera,
    still 30 fps; M4 Pro, 2026-12-22). rtmlib 0.0.16 builds its sessions without options
    (rtmlib/tools/base.py), so each one is opened again here. CUDA is left alone: not measured.
    """
    for tool in tools:
        kind = getattr(tool, "backend", None), getattr(tool, "device", None)
        if kind != ("onnxruntime", "cpu"):
            continue
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        tool.session = onnxruntime.InferenceSession(
            tool.onnx_model, options, providers=tool.session.get_providers()
        )


def clip_starts_here(cuts: list[float], t: float) -> bool:
    """True when t has reached the next cut of a joined video (scripts.join_child_videos); the
    cuts that are reached are taken off the list."""
    hit = False
    while cuts and t >= cuts[0] - 1e-3:
        cuts.pop(0)
        hit = True
    return hit


class PoseStream:
    """Unmirrored frames, with camera acquisition independent of pose inference.

    Cameras keep one latest frame; recorded files decode every frame in media time.
    The model is initialized lazily, including when a benchmark accesses ``model``.
    Disable OS auto-framing manually before a session; OpenCV has no portable toggle.

    focus=True (recorded clips with bystanders, Daryn 2026-12-17): the pose model runs only on
    the child once the child is locked (live.track.ChildTracker rules), not on everyone the
    detector finds, so a crowded clip costs about as much as one person. read() then returns that
    one person; while there is no lock (first frame, child lost) it returns everyone as before.
    detect_every=n (with focus): the person detector runs on every n-th frame only; in between
    the child's box is the box of the last pose, a little larger. n=1 gives the same points as
    without focus; n=3 moved them by 0.01 torso lengths (median; 0.05 at the 95th percentile)
    on one crowded 1280x720 clip at twice the speed, and changed the score of 1 of 4 clips
    (2026-12-17), so it is for demos, not for re-testing the model.

    times: the real second of every frame of a recorded file, when it is known. raw.mp4 is written
    with even steps, but a webcam drops frames (33 and 67 ms steps on testing day), and the hop
    counter notices: with even steps "3 or more hops" changed on 5 of 25 recordings (2026-12-22).
    Used only when there is exactly one time per frame; otherwise the file's own clock counts.

    person: the points (25, 3) of the child in the first frame of that saved try (with focus, and
    only when its times fit). On the day the child was locked before the recording started; the
    clip alone made the start rule take a bystander on 3 of 98 recordings (2026-12-22).
    """

    FOCUS_MIN_IOU = 0.3  # guess: the child's box in the next frame overlaps the last one this much
    FOCUS_BOX_MARGIN = 0.15  # between detections: the last pose's box, grown by this per side
    FOCUS_MIN_POINT_SCORE = 0.3

    _times: list[float] | tuple = ()  # no known frame times: the file's own clock
    _person: np.ndarray | None = None  # who to lock on in the first frame, when it is known

    def __init__(
        self,
        source=0,
        mode: str = "balanced",
        device: str = "cuda",
        backend: str = "onnxruntime",
        focus: bool = False,
        detect_every: int = 1,
        cuts=(),
        times=(),
        person=None,
    ):
        if isinstance(source, (int, np.integer)) and source < 0:
            raise ValueError("Camera index must be zero or greater")
        import cv2  # imported here so tests and CI don't need OpenCV GUI parts

        self._cv2 = cv2
        self._mode, self._device, self._backend = mode, device, backend
        self._model = None
        self._camera = isinstance(source, (int, np.integer))
        self._condition = threading.Condition()
        self._release_lock = threading.Lock()
        self._stop = threading.Event()
        self._latest = None
        self._capture_error = None
        self._capture_done = False
        self._closed = False
        self._released = False
        self._thread = None
        self._release_thread = None
        self._release_error = None
        self._video_index = 0
        self._media_origin = None
        self._fps_anchor = None
        self._last_video_t = None
        self.used_fps_fallback = False
        self._focus = bool(focus)
        self._detect_every = max(1, int(detect_every))
        self._focus_tracker = None
        self._focus_box = None
        self._focus_pose_box = None
        self._focus_frames = 0
        self._cuts = sorted(float(c) for c in cuts)  # a joined video: its next clips start here
        self.cap = cv2.VideoCapture(int(source) if self._camera else os.fspath(source))
        self.t0 = time.perf_counter()
        try:
            if not self.cap.isOpened():
                raise OSError(f"Cannot open {'camera' if self._camera else 'video'}: {source}")
            if self._camera:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
            reported_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
            self.source_fps = (
                reported_fps if math.isfinite(reported_fps) and reported_fps > 0 else None
            )
            if len(times) and not self._camera:
                if len(times) == int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)):
                    self._times = [float(s) for s in times]
                    self._person = person
            if self._camera:
                self._thread = threading.Thread(
                    target=self._capture_camera, name="pose-camera-capture", daemon=True
                )
                self._thread.start()
        except BaseException as exc:
            self._close_after_error(exc)
            raise

    @property
    def model(self):
        """Expose the BodyWithFeet instance (and its detector/pose sessions) to benchmarks."""
        if self._model is None:
            if self._closed:
                raise RuntimeError("The pose stream is closed")
            try:
                if self._device == "cuda":
                    try:
                        import onnxruntime

                        onnxruntime.preload_dlls()
                    except (ImportError, AttributeError, OSError):
                        pass
                from rtmlib import BodyWithFeet

                self._model = BodyWithFeet(
                    mode=self._mode,
                    to_openpose=False,
                    backend=self._backend,
                    device=self._device,
                )
                rest_between_frames(*(getattr(self._model, n, None) for n in _MODEL_PARTS))
            except BaseException as exc:
                self._close_after_error(exc)
                raise
        return self._model

    def _close_after_error(self, error):
        try:
            self.close()
        except BaseException as cleanup_error:
            error.add_note(f"Stream cleanup also failed: {cleanup_error}")

    def _release_capture(self):
        with self._release_lock:
            if not self._released:
                self.cap.release()
                self._released = True

    def _capture_camera(self):
        previous_t = -math.inf
        try:
            while not self._stop.is_set():
                ok, frame = self.cap.read()
                acquired_t = time.perf_counter() - self.t0
                if self._stop.is_set():
                    break
                if not ok or frame is None:
                    raise OSError("Camera stopped providing frames; check its connection")
                if not math.isfinite(acquired_t) or acquired_t < previous_t:
                    raise OSError("Camera acquisition clock did not increase")
                if acquired_t == previous_t:
                    acquired_t = float(np.nextafter(previous_t, math.inf))
                previous_t = acquired_t
                with self._condition:
                    self._latest = acquired_t, frame
                    self._condition.notify_all()
        except BaseException as exc:
            if not self._stop.is_set():
                with self._condition:
                    self._capture_error = exc
        finally:
            with self._condition:
                self._capture_done = True
                self._condition.notify_all()
            try:
                self._release_capture()
            except BaseException as exc:
                self._release_error = exc
                with self._condition:
                    self._condition.notify_all()

    def _video_timestamp(self):
        if self._times:
            if self._video_index < len(self._times):
                self._last_video_t = self._times[self._video_index] - self._times[0]
            else:  # more frames than the file said it has
                self._last_video_t += 1.0 / (self.source_fps or 30.0)
            self._video_index += 1
            return self._last_video_t
        media_s = float(self.cap.get(self._cv2.CAP_PROP_POS_MSEC)) / 1000.0
        valid_media = math.isfinite(media_s) and media_s >= 0
        if self._video_index == 0:
            if not valid_media and self.source_fps is None:
                raise ValueError(
                    "Video has no usable timestamps or fps; re-encode it with timestamps"
                )
            self._media_origin = media_s if valid_media else 0.0
            candidate = 0.0
            self.used_fps_fallback = not valid_media
            if not valid_media:
                self._fps_anchor = (0, 0.0)
        elif self._fps_anchor is not None:
            index, anchor_t = self._fps_anchor
            candidate = anchor_t + (self._video_index - index) / self.source_fps
        else:
            candidate = media_s - self._media_origin if valid_media else math.nan
            if not math.isfinite(candidate) or candidate <= self._last_video_t:
                if self.source_fps is None:
                    raise ValueError(
                        "Video timestamps repeat or go backwards and fps is unavailable; "
                        "re-encode the clip with timestamps"
                    )
                candidate = self._last_video_t + 1.0 / self.source_fps
                self.used_fps_fallback = True
                self._fps_anchor = (self._video_index - 1, self._last_video_t)
        self._last_video_t = candidate
        self._video_index += 1
        return candidate

    def read(self):
        if self._closed:
            return None
        try:
            model = self.model
            if self._camera:
                with self._condition:
                    available = self._condition.wait_for(
                        lambda: self._latest is not None or self._capture_done or self._closed,
                        timeout=5.0,
                    )
                    if not available:
                        raise OSError("Timed out waiting for a camera frame")
                    if self._closed:
                        return None
                    if self._latest is None:
                        if self._capture_error is not None:
                            raise OSError("Camera capture failed") from self._capture_error
                        return None
                    t, frame = self._latest
                    self._latest = None
            else:
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    self.close()
                    return None
                t = self._video_timestamp()
                if clip_starts_here(self._cuts, t):  # the child may stand somewhere else now
                    self._focus_tracker = self._focus_box = self._focus_pose_box = None
            keypoints, scores = self._focused(model, frame, t) if self._focus else model(frame)
            keypoints = np.asarray(keypoints, dtype=np.float32).reshape(-1, 26, 2)
            scores = np.asarray(scores, dtype=np.float32).reshape(-1, 26)
            if keypoints.shape[:-1] != scores.shape:
                raise ValueError("Pose detector returned mismatched keypoints and scores")
            return t, keypoints, scores, frame
        except BaseException as exc:
            self._close_after_error(exc)
            raise

    def _focused(self, model, frame, t):
        """Pose for the locked child only; for everyone while there is no lock."""
        from live.convert import halpe_to_body25
        from live.track import ChildTracker

        if self._focus_tracker is None:
            self._focus_tracker = ChildTracker((frame.shape[1], frame.shape[0]))
        self._focus_frames += 1
        detect = self._focus_pose_box is None or self._focus_frames % self._detect_every == 0
        if detect:
            boxes = np.asarray(model.det_model(frame), dtype=np.float32).reshape(-1, 4)
            chosen = None
            if self._focus_box is not None and len(boxes):
                overlap = _iou(self._focus_box, boxes)
                best = int(np.argmax(overlap))
                if overlap[best] >= self.FOCUS_MIN_IOU:
                    chosen = best
            use = boxes if chosen is None else boxes[chosen : chosen + 1]
        else:
            use = self._focus_pose_box[None]
        keypoints, scores = model.pose_model(frame, bboxes=use)
        keypoints = np.asarray(keypoints, dtype=np.float32).reshape(-1, 26, 2)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1, 26)
        people25 = halpe_to_body25(keypoints, scores)
        person, self._person = self._person, None
        if person is not None and len(use) and self._focus_tracker.start_on(person, t):
            i = self._focus_tracker.update(people25, t)
            if i is not None:  # only this person, so the window's own tracker takes them too
                self._focus_box = use[i].copy()
                return keypoints[i : i + 1], scores[i : i + 1]
            self._focus_tracker.reset()  # not there: choose as for any other clip
        i = self._focus_tracker.update(people25, t) if len(use) else None
        self._focus_box = None if i is None else use[i].copy()
        self._focus_pose_box = None
        if i is not None and self._detect_every > 1:
            good = keypoints[i][scores[i] >= self.FOCUS_MIN_POINT_SCORE]
            if len(good) >= 8:
                (x1, y1), (x2, y2) = good.min(axis=0), good.max(axis=0)
                mx, my = (x2 - x1) * self.FOCUS_BOX_MARGIN, (y2 - y1) * self.FOCUS_BOX_MARGIN
                h, w = frame.shape[:2]
                self._focus_pose_box = np.array(
                    [max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)],
                    dtype=np.float32,
                )
        return keypoints, scores

    def close(self):
        self._closed = True
        self._stop.set()
        with self._condition:
            self._latest = None
            self._condition.notify_all()
        thread_started = self._thread is not None and self._thread.ident is not None
        if not thread_started:
            self._release_capture()
            return
        if threading.current_thread() is self._thread:
            return
        deadline = time.monotonic() + _SHUTDOWN_TIMEOUT_S
        # The capture worker owns normal release. If read/release blocks, a daemon helper
        # can ask the driver to release without making close() block indefinitely.
        self._thread.join(timeout=min(0.05, _SHUTDOWN_TIMEOUT_S))
        if self._thread.is_alive() and self._release_thread is None:

            def release():
                try:
                    self._release_capture()
                except BaseException as exc:
                    self._release_error = exc

            self._release_thread = threading.Thread(
                target=release, name="pose-camera-release", daemon=True
            )
            self._release_thread.start()
        threads = [self._thread, self._release_thread]
        for thread in threads:
            if thread is not None:
                thread.join(timeout=max(0, deadline - time.monotonic()))
        if any(thread is not None and thread.is_alive() for thread in threads):
            raise OSError(
                "Camera driver did not stop within the shutdown timeout; restart the camera"
            )
        if self._release_error is not None:
            raise OSError("Camera release failed") from self._release_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_value is None:
            self.close()
        else:
            self._close_after_error(exc_value)


class FakePoseStream:
    """Same interface as PoseStream, built from a fake try (one person, no picture)."""

    def __init__(
        self,
        task: int = 1,
        leg: str = "L",
        seconds: float = 4.0,
        idle_before: float = 2.0,
        idle_after: float = 2.5,
        seed: int = 0,
    ):
        self.tr = make_fake_try(
            task=task,
            leg=leg,
            seconds=seconds,
            idle_before=idle_before,
            idle_after=idle_after,
            seed=seed,
        )
        self.i = 0
        idx = np.array(HALPE_TO_BODY25)
        n = self.tr.n_frames
        self.kp26 = np.zeros((n, 26, 2), dtype=np.float32)
        self.sc26 = np.zeros((n, 26), dtype=np.float32)
        self.kp26[:, idx, :] = self.tr.points[:, :, :2]
        self.sc26[:, idx] = self.tr.points[:, :, 2]
        self.kp26[:, 17, :] = self.tr.points[:, 0, :2] + np.array(
            [0, -20], dtype=np.float32
        )  # head
        self.sc26[:, 17] = 0.9

    def read(self):
        if self.i >= self.tr.n_frames:
            return None
        i = self.i
        self.i += 1
        return float(self.tr.t[i]), self.kp26[i : i + 1], self.sc26[i : i + 1], None

    def close(self):
        pass
