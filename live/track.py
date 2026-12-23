"""Follow the same child live, frame by frame (#33). Owner: Freya (handed over by Revallo).

common.pick.pick_child works on a whole clip: it locks on the child at the start and then follows
the nearest neck. Live, the app gets one frame at a time, and calling pick_child on a single
frame forgets the lock, so with a parent or another child in the picture the choice can jump to
the other person in any frame. ChildTracker keeps the lock between frames with Marty's rules:

    tracker = ChildTracker(frame_size=(1280, 720))
    i = tracker.update(people25, t)     # index of the child in people25, or None (not found)
    tracker.reset()                     # new child, readiness accepted, or a new clip

- No lock yet: one person -> that person; several -> the best start-line candidate
  (common.pick's start score: well-detected legs and feet, near the centre, not at the edge).
- Locked: the person whose neck (or mid-hip) is nearest the last one, if it moved less than
  the step limit (Marty's 220 px + 60 px per missed frame, for a 1920 px wide picture; scaled to
  the live picture width). Anyone else is ignored, even if they look like a better start-line
  candidate. If nobody is near enough, the child counts as not found in that frame.
- Live, the step grows for at most MAX_MISSES = 2 missed frames (common.pick: 5). With 5, a
  person standing about 250 px away (1280 px picture) took over after 3 frames in which the
  child was hidden (tests/test_live_track.py). 2 is a guess: tune it at the dry run.
- Lost for longer than lost_s (the child left the picture): the lock is dropped and taken again.
- Picked by hand (pin, a click on the person in the window, 2026-11-29): the lock is kept until
  unpin() or a new child, even when the child is lost for longer than lost_s (it then waits for
  someone near the last place, so a bystander with a better start score never takes over).

    i = tracker.person_at(people25, x, y)   # who is under the click (unmirrored pixels), or None
    tracker.pin(people25[i], t)             # follow this person
    tracker.unpin()                         # back to the automatic choice

Units: the step limit is in pixels of the picture, like common.pick, scaled by width / 1920.
"""

from __future__ import annotations

import numpy as np

from common.pick import MAX_STEP_BASE_PX, MAX_STEP_PER_MISS_PX, _anchor, _initial_score

DATASET_WIDTH = 1920.0
MAX_MISSES = 2  # common.pick uses 5; live, 5 let a nearby person take over (see above)
LOST_S = 2.0  # not found for this long: drop the lock (a guess; tune at the dry run)


class ChildTracker:
    def __init__(self, frame_size=(1280, 720), lost_s: float = LOST_S):
        self.width, self.height = float(frame_size[0]), float(frame_size[1])
        self.scale = self.width / DATASET_WIDTH
        self.lost_s = lost_s
        self.reset()

    def reset(self, keep_pin: bool = False) -> None:
        """Drop the lock. keep_pin=True keeps a lock picked by hand (e.g. readiness accepted)."""
        if keep_pin and getattr(self, "pinned", False):
            return
        self.anchor: np.ndarray | None = None  # neck (or mid-hip) of the child, last time seen
        self.missed = 0
        self.last_seen: float | None = None
        self.pinned = False  # True: the operator picked this person; never re-chosen automatically

    def pin(self, person: np.ndarray, t: float | None = None) -> bool:
        """Lock on this person (25, 3) by hand. False if the person has no usable anchor."""
        anchor = _anchor(person)
        if anchor is None:
            return False
        self.anchor, self.missed, self.last_seen = anchor, 0, t
        self.pinned = True
        return True

    def start_on(self, person: np.ndarray, t: float | None = None) -> bool:
        """Lock on this person (25, 3) as if the tracker had chosen them: unlike pin, the lock is
        dropped when they are lost for longer than lost_s. False without a usable anchor."""
        ok = self.pin(person, t)
        self.pinned = False
        return ok

    def unpin(self) -> None:
        """Back to the automatic choice (the best start-line candidate in the next frame)."""
        self.reset()

    @staticmethod
    def person_at(people: np.ndarray, x: float, y: float, min_score: float = 0.3) -> int | None:
        """Index of the person under (x, y) in unmirrored frame pixels, or None.

        Inside a person's box (found points, padded by 15% of its height): the one whose box
        centre is nearest. Outside every box: None (a click on empty floor picks nobody)."""
        best, best_d = None, np.inf
        for i, p in enumerate(people):
            ok = p[:, 2] > min_score
            if ok.sum() < 3:
                continue
            x0, y0 = p[ok, :2].min(axis=0)
            x1, y1 = p[ok, :2].max(axis=0)
            pad = 0.15 * max(y1 - y0, 1.0)
            if not (x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad):
                continue
            d = float(np.hypot(x - (x0 + x1) / 2, y - (y0 + y1) / 2))
            if d < best_d:
                best, best_d = i, d
        return best

    @property
    def locked(self) -> bool:
        return self.anchor is not None

    def max_step(self) -> float:
        return (MAX_STEP_BASE_PX + MAX_STEP_PER_MISS_PX * min(self.missed, MAX_MISSES)) * self.scale

    def update(self, people: np.ndarray, t: float) -> int | None:
        """people: float32 (P, 25, 3) BODY_25 of everyone found in this frame (P may be 0)."""
        if (
            self.anchor is not None
            and self.last_seen is not None
            and t - self.last_seen > self.lost_s
            and not self.pinned
        ):
            self.reset()  # the child left the picture: take the lock again
        if len(people) == 0:
            self.missed += 1
            return None
        anchors = [_anchor(p) for p in people]
        if self.anchor is None:
            if len(people) == 1:
                i = 0
            else:
                i = int(np.argmax([_initial_score(p, self.width, self.height) for p in people]))
            if anchors[i] is None:
                return None
            return self._take(i, anchors[i], t)
        dists = [
            float(np.linalg.norm(a - self.anchor)) if a is not None else np.inf for a in anchors
        ]
        i = int(np.argmin(dists))
        if dists[i] > self.max_step():
            self.missed += 1
            return None
        return self._take(i, anchors[i], t)

    def _take(self, i: int, anchor: np.ndarray, t: float) -> int:
        self.anchor, self.missed, self.last_seen = anchor, 0, t
        return i
