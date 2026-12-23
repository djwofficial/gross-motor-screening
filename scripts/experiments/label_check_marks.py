"""Measuring help drawn on the label check page (group B, three cameras of the same attempt).

- `in_step`: cuts the start of the cameras that began earlier, so one frame number is one moment.
- `jump_frames`: first frame in the air and first frame back on the floor of the main jump (task 3).
- `tape`: a line on the floor from the toes at take-off in the direction of the jump, with marks at 0,
  half and one body height, as it looks from each camera. `distance` is the length of the jump on it.
- `foot_start`: where the standing foot was when the other foot went up (task 1).

The tape needs real lengths, and one camera alone can't give them. The three cameras are treated as far
away: then the rows x1 y1 x2 y2 x3 y3 of all points have rank 3, and the x and y axis of each camera
being at right angles and equally long fixes the rest (Tomasi and Kanade 1992). Body height = 1.1 x eyes
to heels while standing; the 1.1 for the top of the head is a guess, the dataset has no such point.
"""

import numpy as np

from data.load_b import FPS
from features.clues import LIFT_PEAK, ONE_FOOT_GAP, timeline

SEEN = 0.3
TOP_OF_HEAD = 1.1
# Body heights; a line that is further off than this in one camera is not drawn (bad points).
MISFIT = 0.06
EYES, HEELS, TOES = (15, 16), (21, 24), (19, 22)


def _found(p: np.ndarray) -> np.ndarray:
    return np.where(p[..., 2:3] > 0.05, p[..., :2], np.nan)


def _ups_and_downs(p: np.ndarray) -> np.ndarray:
    """Vertical speed of wrists, elbows, hips, knees and ankles: nearly the same in every camera."""
    y = _found(p)[:, [3, 4, 6, 7, 8, 10, 11, 13, 14], 1]
    k = np.arange(len(y))
    for col in y.T:
        ok = np.isfinite(col)
        if ok.any():
            col[:] = np.interp(k, k[ok], col[ok])
    smooth = np.array([y[max(i - 2, 0) : i + 3].mean(0) for i in k])
    return np.nan_to_num(np.diff(smooth, axis=0))


def in_step(views: list[np.ndarray], most: int = 20) -> list[np.ndarray]:
    """In about 1 of 12 attempts a camera is more than 2 frames off, up to 0.6 s (2026-12-20)."""
    moves = [_ups_and_downs(v) for v in views]
    late = [0]  # frames that each camera started before the first one
    for m in moves[1:]:
        fit = {}
        for k in range(-most, most + 1):
            a, b = m[max(k, 0) :], moves[0][max(-k, 0) :]
            n = min(len(a), len(b))
            if n > 15:
                fit[k] = np.corrcoef(a[:n].ravel(), b[:n].ravel())[0, 1]
        best = max(fit, key=fit.get, default=0)
        late.append(best if fit and fit[best] > 0.5 else 0)
    return [v[k - min(late) :] for v, k in zip(views, late, strict=True)]


def _jump_one_camera(p: np.ndarray) -> tuple[int, int] | None:
    """Frames of the longest jump that this camera sees."""
    t, xy = np.arange(len(p)) / FPS, _found(p)
    best = None
    for e in timeline(3, p, t):
        if e["state"] != "air":
            continue
        a, b = max(round(e["start_s"] * FPS) - 1, 0), min(round(e["end_s"] * FPS) + 1, len(p) - 1)
        size = np.linalg.norm(np.nanmean(xy[b, HEELS, :], 0) - np.nanmean(xy[a, TOES, :], 0))
        if np.isfinite(size) and (best is None or size > best[0]):
            best = (size, a, b)
    return best and best[1:]


def jump_frames(views: list[np.ndarray]) -> tuple[int, int] | None:
    """(take-off, landing) on which at least two cameras agree within 0.2 s, else None."""
    found = [f for f in map(_jump_one_camera, views) if f]
    if len(found) < 2:
        return None
    a = np.array(found)
    mid = np.median(a, axis=0)
    near = a[(np.abs(a - mid) <= 0.2 * FPS).all(1)]
    return tuple(int(v) for v in np.median(near, axis=0)) if len(near) >= 2 else None


def solve(views: list[np.ndarray]):
    """-> (M (3, 2, 3), centre (3, 2), points (T, 25, 3) in pixels of camera 1) or None."""
    n = min(map(len, views))
    a = np.stack([v[:n] for v in views]).astype(float)
    seen = a[..., 2] > SEEN
    every = seen.all(0)
    if every.sum() < 300:
        return None
    w = np.concatenate([a[c][every][:, :2].T for c in range(3)])
    keep = np.ones(w.shape[1], bool)
    for _ in range(4):  # leave out points that don't fit, e.g. left and right swapped in one camera
        centre = w[:, keep].mean(1, keepdims=True)
        r = np.linalg.svd(w[:, keep] - centre, full_matrices=False)[0][:, :3]
        miss = np.linalg.norm((w - centre) - r @ (r.T @ (w - centre)), axis=0)
        keep = miss <= max(3 * np.median(miss), 4)

    def row(u, v):
        i, j = np.triu_indices(3)
        return np.where(i == j, u[i] * v[j], u[i] * v[j] + u[j] * v[i])

    eq = [row(r[0], r[0]) + row(r[1], r[1])]
    for c in range(3):
        x, y = r[2 * c], r[2 * c + 1]
        eq += [row(x, y), row(x, x) - row(y, y)]
    q = np.zeros((3, 3))
    q[np.triu_indices(3)] = np.linalg.lstsq(np.array(eq), np.eye(7)[0] * 2, rcond=None)[0]
    q = q + q.T - np.diag(np.diag(q))
    size, axes = np.linalg.eigh(q)
    if size[0] <= 0:
        return None
    m = r @ axes @ np.diag(np.sqrt(size))
    pts = np.full((n, 25, 3), np.nan)
    flat = a[..., :2].transpose(1, 2, 0, 3).reshape(n, 25, 6) - centre[:, 0]
    both = np.repeat(seen.transpose(1, 2, 0), 2, axis=2)  # (T, 25, 6): which rows are usable
    for rows in ([0, 1, 2, 3, 4, 5], [0, 1, 2, 3], [0, 1, 4, 5], [2, 3, 4, 5]):
        use = both[..., rows].all(-1) & np.isnan(pts[..., 0])
        pts[use] = flat[use][:, rows] @ np.linalg.pinv(m[rows]).T
    return m.reshape(3, 2, 3), centre.reshape(3, 2), pts


def tape(views: list[np.ndarray], jump: tuple[int, int]) -> dict | None:
    """{"distance": body heights, "marks": per camera [0, half, one] -> two ends of the mark}."""
    out = solve(views)
    if out is None:
        return None
    m, centre, p = out
    a, b = jump
    with np.errstate(all="ignore"):
        toe = np.nanmedian(np.nanmean(p[max(a - 2, 0) : a + 1][:, TOES], 1), 0)
        heels = np.nanmedian(p[b : b + 3][:, HEELS], 0)
        body = np.nanmean(p[: max(a, 5)][:, EYES], 1) - np.nanmean(p[: max(a, 5)][:, HEELS], 1)
    height = TOP_OF_HEAD * np.nanpercentile(np.linalg.norm(body, axis=1), 90)
    far = np.linalg.norm(heels - toe, axis=1)
    if not np.isfinite(height) or not np.isfinite(toe).all() or not np.isfinite(far).any():
        return None
    near = heels[np.nanargmin(far)]
    heel = HEELS[int(np.nanargmin(far))]
    for c, v in enumerate(views):
        size = height * np.linalg.norm(m[c]) / np.sqrt(2)
        with np.errstate(all="ignore"):
            on_toe = np.nanmedian(np.nanmean(_found(v[max(a - 2, 0) : a + 1])[:, TOES], 1), 0)
            on_heel = np.nanmedian(_found(v[b : b + 3])[:, heel], 0)
        for point, shown in ((toe, on_toe), (near, on_heel)):
            if np.linalg.norm(m[c] @ point + centre[c] - shown) > MISFIT * size:
                return None
    up = np.nanmedian(body, 0)
    up /= np.linalg.norm(up)
    with np.errstate(all="ignore"):
        feet = np.nanmedian(
            p[max(a - 10, 0) : a + 1][:, TOES] - p[max(a - 10, 0) : a + 1][:, HEELS], 0
        )
    front = np.nanmean(feet, 0)  # where the toes point before take-off
    way = near - toe
    way, front = way - (way @ up) * up, front - (front @ up) * up  # along the floor
    length = float(np.linalg.norm(way) / height)
    if np.isfinite(front).all() and (length < 0.3 or way @ front < 0):
        way = front  # a short jump does not show its direction
    way /= np.linalg.norm(way)
    side = 0.14 * height * np.cross(up, way)
    marks = [
        [(m[c] @ (toe + k * height * way + s * side) + centre[c]).round().tolist() for s in (-1, 1)]
        for c in range(3)
        for k in (0, 0.5, 1)
    ]
    return {"distance": length, "marks": [marks[3 * c : 3 * c + 3] for c in range(3)]}


def lifts(views: list[np.ndarray]) -> list[tuple[int, int, bool]]:
    """Every stretch on one foot: (first frame, last frame, True when the left foot is the standing one).

    The height between the ankles is the middle value of the cameras. A foot further back looks higher,
    and one side camera alone took two feet on the floor for a lift (B286_GMS_1_1).
    """
    n = min(map(len, views))
    seen = []
    for p in views:
        q = _found(p[:n])
        trunk = np.nanmedian(np.linalg.norm(q[:, 1] - q[:, 8], axis=1))
        seen.append((q[:, 14, 1] - q[:, 11, 1]) / trunk)  # > 0: the left ankle is lower
    with np.errstate(all="ignore"):
        gap = np.nanmedian(seen, axis=0)
        gap = np.array([np.nanmedian(gap[max(i - 2, 0) : i + 3]) for i in range(n)])
    out = []
    for side in (1, -1):
        up = [i for i in range(n) if side * gap[i] > ONE_FOOT_GAP]
        cuts = [k for k in range(1, len(up)) if up[k] - up[k - 1] > 4]  # 0.1 s is a flicker
        for run in np.split(up, cuts) if up else []:
            a, b = int(run[0]), int(run[-1])
            if (side * gap[a : b + 1] >= LIFT_PEAK).any():
                out.append((a, b, side > 0))
    return sorted(out)


def foot_start(views: list[np.ndarray]) -> dict | None:
    """{"frame", "until", "spots": per camera x, y, "left"}: where the standing foot was at the first lift.

    The standing foot is the one the child stands on longest in all; "until" is the end of its last lift.
    Lifts under half a second are steps and don't start the count, unless there is nothing longer.
    """
    found = lifts(views)
    if not found:
        return None
    time = {left: sum(b - a for a, b, s in found if s == left) for left in (True, False)}
    left = time[True] >= time[False]
    mine = [(a, b) for a, b, s in found if s == left]
    a = next((a for a, b in mine if b - a >= FPS / 2), max(mine, key=lambda r: r[1] - r[0])[0])
    foot = [19, 20, 21] if left else [22, 23, 24]
    with np.errstate(all="ignore"):
        spots = [np.nanmedian(_found(p[a + 2 : a + 12])[:, foot], axis=(0, 1)) for p in views]
    if not np.isfinite(spots).all():
        return None
    return {"frame": a, "until": mine[-1][1], "spots": np.round(spots).tolist(), "left": left}
