"""EXPERIMENT (2026-12-20): did the feet leave the picture during the jump? A rule, no training.
Standalone: needs only numpy. The app does not use it.

An ankle is visible when its score >= s_min and it lies inside the frame, at least 2% of the frame
size from every edge. A frame counts when BOTH ankles are visible. Flag when that is true in under
70% of the jump window's frames.

    ankles = from_rtmpose(keypoints, scores)      # live, see there
    ankles = from_body25_json("x.json", pick)     # group B dataset file
    r = check(ankles, (1280, 720), s_min=..., t=t, window=(takeoff - 0.5, landing + 0.5))
    r.status          "ok" or "feet out of frame"
    r.visible_share   0..1

s_min has no default on purpose. Group B (OpenPose) uses 0.1, but RTMPose scores mean something else:
it also places a point, with some score, when the foot is outside the picture. Its s_min must be set
from live webcam clips.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MARGIN, MIN_VISIBLE = 0.02, 0.70
OK, FEET_OUT = "ok", "feet out of frame"
RTMPOSE_ANKLES = (15, 16)  # left, right: the same in COCO-17 and in the app's Halpe-26
BODY25_ANKLES = (14, 11)  # left, right


@dataclass(frozen=True)
class Result:
    status: str
    visible_share: float
    n_frames: int  # frames in the window


def ankles_visible(
    ankles: np.ndarray, frame_size: tuple[float, float], s_min: float, margin: float = MARGIN
) -> np.ndarray:
    """ankles (T, 2, 3) = x, y, score in pixels -> (T,) bool: both visible. NaN = not visible."""
    a = np.asarray(ankles, dtype=float)
    if a.ndim != 3 or a.shape[1:] != (2, 3):
        raise ValueError(f"ankles must be (T, 2, 3), got {a.shape}")
    size = np.asarray(frame_size, dtype=float)
    if size.shape != (2,) or not (size > 0).all():
        raise ValueError("frame_size must be (width, height)")
    xy = a[..., :2]
    inside = ((xy >= margin * size) & (xy <= (1 - margin) * size)).all(axis=2)
    return (inside & (a[..., 2] >= s_min)).all(axis=1)


def check(
    ankles: np.ndarray,
    frame_size: tuple[float, float],
    s_min: float,
    t: np.ndarray | None = None,
    window: tuple[float, float] | None = None,
    margin: float = MARGIN,
    min_visible: float = MIN_VISIBLE,
) -> Result:
    """window = (start, end) in the seconds of t, both ends included; None = every frame."""
    seen = ankles_visible(ankles, frame_size, s_min, margin)
    if window is not None:
        if t is None or len(t) != len(seen):
            raise ValueError("a window needs t, one time per frame")
        t = np.asarray(t, dtype=float)
        seen = seen[(t >= window[0] - 1e-6) & (t <= window[1] + 1e-6)]
    if not len(seen):
        raise ValueError("no frames in the window")
    share = float(seen.mean())
    return Result(OK if share >= min_visible else FEET_OUT, share, len(seen))


def from_rtmpose(
    keypoints: Sequence[np.ndarray],
    scores: Sequence[np.ndarray],
    person: Sequence[int] | None = None,
) -> np.ndarray:
    """RTMPose output, one entry per frame -> ankles (T, 2, 3).

    Per frame: keypoints (P, K, 2) and scores (P, K) as PoseStream.read() gives them, or (K, 2) and
    (K,) for one person; K = 17 (COCO) or 26 (Halpe, the app). The app's stored raw26 (T, 26, 3) is
    from_rtmpose(raw26[..., :2], raw26[..., 2]). Nobody in a frame = not visible. With several people
    give person: the child's index in each frame (-1 = not there).
    """
    if len(keypoints) != len(scores) or (person is not None and len(person) != len(scores)):
        raise ValueError("keypoints, scores and person need one entry per frame")
    out = np.zeros((len(keypoints), 2, 3))
    for i, (kp, sc) in enumerate(zip(keypoints, scores, strict=True)):
        kp, sc = np.asarray(kp, dtype=float), np.asarray(sc, dtype=float)
        if kp.ndim == 2:
            kp, sc = kp[None], sc[None]
        if len(kp) == 0:
            continue
        if kp.shape[1:] not in ((17, 2), (26, 2)) or sc.shape != kp.shape[:2]:
            raise ValueError(f"frame {i}: not COCO-17 or Halpe-26: {kp.shape}, {sc.shape}")
        if person is None and len(kp) > 1:
            raise ValueError(f"frame {i} has {len(kp)} people: say which one with person")
        who = 0 if person is None else int(person[i])
        if who >= 0:
            out[i, :, :2] = kp[who, list(RTMPOSE_ANKLES)]
            out[i, :, 2] = sc[who, list(RTMPOSE_ANKLES)]
    return out


def from_body25(points: np.ndarray) -> np.ndarray:
    """(T, 25, 3) of one person -> ankles (T, 2, 3)."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (25, 3):
        raise ValueError(f"BODY_25 points must be (T, 25, 3), got {p.shape}")
    return p[:, list(BODY25_ANKLES)]


def from_body25_json(
    source: str | Path | dict, pick: Callable[[list[np.ndarray]], np.ndarray] | None = None
) -> np.ndarray:
    """A group B file (path or parsed JSON) -> ankles (T, 2, 3). pick(frames of (P, 25, 3)) ->
    (T, 25, 3) chooses the child (common.pick.pick_child); needed when a frame has several people."""
    d = source if isinstance(source, dict) else json.loads(Path(source).read_text("utf-8"))
    frames = []
    for fr in d["data"]:
        people = [
            np.column_stack([np.reshape(s["pose"], (25, 2)), s["score"]])
            for s in fr.get("skeleton", [])
        ]
        frames.append(np.array(people, dtype=np.float32).reshape(-1, 25, 3))
    if pick is not None:
        return from_body25(pick(frames))
    if max(map(len, frames)) > 1:
        raise ValueError("several people in a frame: give pick")
    return from_body25(np.array([f[0] if len(f) else np.zeros((25, 3)) for f in frames]))
