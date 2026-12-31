"""EXPERIMENT (2026-12-20), task 3, group B: measure the landing when the feet have settled, not in a
fixed window after touchdown. Changes no existing file; features/clues.py is only called.

Jumps, take-off and touchdown: features.clues (the normal detector), time stamps divided by k for
B056, B059, B064 and B207 as in V1. The take-off position is the normal one (median of the last 0.35 s
before take-off). Only the landing window is new.
  foot speed   speed of the faster ankle; hips in frames without any ankle. Positions are smoothed over
               0.1 s, torso lengths per second.
  own sway     90th percentile of that speed while standing: from the first frame to 0.8 s before the
               first take-off, at least the first 0.3 s (the window features.clues uses for the standing
               height). Ankles and hips each have their own limit.
  settled      first moment after touchdown from which the speed stays at or under the own sway for
               0.2 s. Landing position = median over those 0.2 s.
  at the cap   not settled within 1.0 s: median of the 0.2 s up to 1.0 s after touchdown
  cut off      the clip ends first: last frame
  next jump    the next take-off comes first: median of the 0.2 s before it
Settled jump_size, best_jump_size and dx then use the formulas of features.clues. No jump found: the
same fill values as now (0, -9, -9).
Versions: V1; V1S = the three settled clues replace the current ones; V1S+ = added as extra clues.
Protocol, tests and 95% ranges: t3_final_compare.py, same splits and seeds.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_models/t3_settled_landing.py     (about 4 minutes)
      ... --checks   only the part without labels and training
      ... --report   rewrites the report from the saved runs
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: far less memory per worker

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE), str(HERE.parent / "task3_cleaning")]

import t3_filter_compare  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from t3_combo_compare import mean_table  # noqa: E402
from t3_filter4_compare import FOLDS, LABELS, REPEATS, SEED, load  # noqa: E402
from t3_final_compare import (  # noqa: E402
    DRAWS,
    METRICS,
    SEEDS,
    WORKERS,
    all_scores,
    build,
    fit_predict,
    start_worker,
    tests,
    weighted,
)

from common import body25 as b  # noqa: E402
from data.load_b import DEFAULT_ZIP, load_try  # noqa: E402
from features import clues as fc  # noqa: E402
from live.bouts import END_STILL_S, BoutSplitter  # noqa: E402
from model.train_rf import features_for  # noqa: E402

REPORTS = ROOT / "reports"
NAME = "t3_settled_landing_2026-12-20"
VIEW_FILE = REPORTS / f"{NAME}_views.csv"
TEXT_FILE, SCORE_FILE = REPORTS / f"{NAME}.txt", REPORTS / f"{NAME}.csv"
PROB_FILE = REPORTS / f"{NAME}_probs.npz"
VERSIONS = {
    "V1": "final model data",
    "V1S": "settled clues replace the current ones",
    "V1S+": "settled clues added",
}
CALM_S, CAP_S, EPS = 0.2, 1.0, 1e-6
NEW = ("jump_size", "best_jump_size", "dx")
ANKLES = [b.R_ANKLE, b.L_ANKLE]


# ---------------------------------------------------------------- one view


def speed(xy: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Speed of one point (T, 2), NaN where the point is missing."""
    ok = np.isfinite(xy).all(axis=1)
    if ok.sum() < 3:
        return np.full(len(t), np.nan)
    s = np.column_stack([fc._smooth(fc._fill_nan(xy[:, j]), t, 0.1) for j in (0, 1)])
    v = np.hypot(np.gradient(s[:, 0], t), np.gradient(s[:, 1], t))
    return np.where(ok, v, np.nan)


def size(p: np.ndarray, t: np.ndarray, before: dict, a0: float, post: np.ndarray, at: int) -> tuple:
    """jump_size and its parts (sideways, height, body size) as in features.clues._task3_clues, for any landing window `post`."""
    pre = (t >= max(before["start_s"], a0 - fc._JUMP_END_WIN_S) - EPS) & (t < a0)
    last = int(np.searchsorted(t, a0)) - 1
    hip = fc._mid_hip_xy(p)
    feet = p[:, ANKLES, 1]
    foot = np.where(np.isfinite(feet).all(axis=1), feet.mean(axis=1), np.nan)
    torso = np.linalg.norm(p[:, b.NECK, :2] - hip, axis=1)

    def ends(x: np.ndarray, positive: bool = False) -> tuple:
        return tuple(
            fc._window_median(x, m, i, positive=positive) for m, i in ((pre, last), (post, at))
        )

    x0, x1 = ends(hip[:, 0])
    y0, y1 = ends(foot)
    s0, s1 = ends(torso, positive=True)
    dx = abs(x1 - x0) if None not in (x0, x1) else 0.0
    dy = y0 - y1 if None not in (y0, y1) else 0.0
    gain = s1 / s0 - 1.0 if None not in (s0, s1) else 0.0
    return float(np.hypot(dx, 1.5 * max(0.0, dy) + 2.5 * max(0.0, gain))), dx, dy, gain


def normal_window(t: np.ndarray, events: list[dict], i: int) -> np.ndarray:
    """The landing window of features.clues._task3_clues for the jump events[i]: up to 0.35 s after
    touchdown, shorter when the "after" stretch ends (next jump, or an ankle or the hips missing)."""
    air, after = events[i], events[i + 1]
    end = int(np.searchsorted(t, after["end_s"]))
    is_last = i + 1 == len(events) - 1
    gap_after = (
        not is_last
        and events[i + 2]["state"] == fc.UNKNOWN
        and end + 1 < len(t)
        and t[end] == after["end_s"]
        and t[end + 1] == events[i + 2]["end_s"]
        and t[end + 1] - t[end] > fc._MAX_FRAME_GAP_S + EPS
    )
    inside = t <= after["end_s"] if (is_last or gap_after) else t < after["end_s"]
    return (t >= air["end_s"]) & inside & (t <= air["end_s"] + fc._JUMP_END_WIN_S + EPS)


def place(p: np.ndarray, m: np.ndarray, at: int) -> np.ndarray:
    """Median mid-ankle and mid-hip position in a window: foot x, foot y, hip x, hip y."""
    xy = np.hstack([np.nanmean(p[:, ANKLES, :2], axis=1), fc._mid_hip_xy(p)])
    return np.array(
        [fc._nanmed(xy[m, j]) if np.isfinite(xy[m, j]).any() else xy[at, j] for j in range(4)]
    )


def measure(p: np.ndarray, t: np.ndarray) -> dict:
    events = fc._task3_events(p, t)
    airs = [i for i in range(1, len(events) - 1) if events[i]["state"] == "air"]
    jumps = [
        i
        for i in airs
        if events[i - 1]["state"] in ("before", "after") and events[i + 1]["state"] == "after"
    ]
    out = {"now_jump_size": 0.0, "now_best_jump_size": -9.0, "now_dx": -9.0}
    out |= {f"set_{c}": v for c, v in zip(NEW, (0.0, -9.0, -9.0), strict=True)}
    if not jumps:
        return out
    v_feet = np.column_stack([speed(p[:, j, :2], t) for j in ANKLES])
    v_feet, v_hip = np.nanmax(v_feet, axis=1), speed(fc._mid_hip_xy(p), t)
    first = events[jumps[0]]["start_s"]
    stand = t <= max(t[0] + 0.3, first - 0.8) + EPS
    lim_feet, lim_hip = (
        np.nanpercentile(v[stand], 90) if np.isfinite(v[stand]).any() else np.nan
        for v in (v_feet, v_hip)
    )
    calm = np.where(np.isfinite(v_feet), v_feet <= lim_feet, v_hip <= lim_hip)
    out |= {"sway": lim_feet, "stand_s": float(t[stand][-1] - t[0])}
    now, new, now_best = [], [], []
    for n, i in enumerate(jumps):
        before, air, after = events[i - 1 : i + 2]
        a0, a1 = air["start_s"], air["end_s"]
        later = [events[j]["start_s"] for j in airs if events[j]["start_s"] > a1]
        stop = later[0] - EPS if later else np.inf
        old = normal_window(t, events, i)
        land = int(np.searchsorted(t, a1))
        usable = (t >= a1 - EPS) & (t < stop) & np.isfinite(fc._mid_hip_xy(p)).all(axis=1)
        start = None
        for k in np.flatnonzero(usable & (t <= a1 + CAP_S + EPS)):
            w = (t >= t[k] - EPS) & (t <= t[k] + CALM_S + EPS)
            if t[-1] < t[k] + CALM_S - EPS or stop < t[k] + CALM_S - EPS:
                break
            if calm[w].all():
                start = k
                break
        if start is not None:
            how, settle = "settled", t[start] - a1
            post = (t >= t[start] - EPS) & (t <= t[start] + CALM_S + EPS)
        elif stop <= a1 + CAP_S + EPS:
            how, settle = "next jump", np.nan
            post = usable & (t >= stop - CALM_S - EPS)
        elif t[-1] < a1 + CAP_S - EPS:
            how, settle = "cut off", np.nan
            post = np.arange(len(t)) == (np.flatnonzero(usable)[-1] if usable.any() else len(t) - 1)
        else:
            how, settle = "at the cap", np.nan
            post = usable & (t >= a1 + CAP_S - CALM_S - EPS) & (t <= a1 + CAP_S + EPS)
        if not post.any():
            post = np.arange(len(t)) == land
        at = int(np.flatnonzero(post)[-1])
        now.append(size(p, t, before, a0, old, land))
        # best_jump_size is measured with the jump as the last event: the end frame counts
        alone = normal_window(t, events[i - 1 : i + 2], 1)
        now_best.append(size(p, t, before, a0, alone, land)[0])
        new.append(size(p, t, before, a0, post, at))
        if n == 0:
            hx = fc._mid_hip_xy(p)[:, 0]
            x0 = fc._nanmed(hx[(t >= a0 - 0.35 - EPS) & (t < a0)])  # as dx in _task3_extra_raw
            win = (t >= a1 - EPS) & (t <= a1 + 0.35 + EPS)
            dxs = [abs(fc._nanmed(hx[w]) - x0) for w in (win, post)]
            move = place(p, post, at) - place(p, old, land)
            # a step: one ankle rises over the ground it stands on, between touchdown and the new point
            mid = (t >= a1 + 0.1 - EPS) & (t <= t[at] + EPS)
            lift = [
                fc._nanmax(p[mid, j, 1]) - max(fc._nanmed(p[old, j, 1]), fc._nanmed(p[post, j, 1]))
                for j in ANKLES
            ]
            out |= {
                "how": how,
                "settle_s": settle,
                "touchdown_s": a1,
                "normal_s": float(t[old][-1] - a1) if old.any() else 0.0,
                "window_cut": events[i + 1]["end_s"] < a1 + 0.35 - EPS,
                "after_s": min(t[-1], stop if np.isfinite(stop) else t[-1]) - a1,
                "foot_move": float(np.hypot(*move[:2])),
                "foot_move_x": float(abs(move[0])),
                "hip_move": float(np.hypot(*move[2:])),
                "step": bool(np.nanmax([*lift, -1.0]) > 0.1),
                "feet_seen": float(np.isfinite(p[post][:, ANKLES, 1]).any(axis=1).mean()),
            }
    out |= {"now_jump_size": now[0][0], "now_best_jump_size": max(now_best)}
    out |= {
        f"{n}_dx": v if np.isfinite(v) else -9.0 for n, v in zip(("now", "set"), dxs, strict=True)
    }
    out |= {"now_height": now[0][2], "set_height": new[0][2]}
    out |= {"now_gain": now[0][3], "set_gain": new[0][3]}
    out |= {"set_jump_size": new[0][0], "set_best_jump_size": max(v[0] for v in new)}
    return out


def live_keep(points: np.ndarray, t: np.ndarray, down: float | None) -> dict:
    """Seconds the gesture flow (live.bouts, read only) keeps after the touchdown `down`."""
    if down is None or not np.isfinite(down):
        return {}
    cut = BoutSplitter()
    cut.prime()
    for p, s in zip(points, t, strict=True):
        for bout in cut.update(float(s), p if p[:, 2].any() else None):
            if bout.t[0] <= down <= bout.t[-1]:
                return {"live": "ended", "live_s": float(bout.t[-1] - down)}
    open_ = cut.current()
    return {"live": "still open" if open_ and open_[0][0] <= down else "no start"}


def read(job: tuple[list[str], dict[str, float]]) -> list[dict]:
    warnings.simplefilter("ignore", RuntimeWarning)
    names, ks = job
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for n in names:
            tr, view = load_try(z, n), Path(n).stem
            t = tr.t / ks.get(view[:4], 1.0)
            row = {"view": view, **measure(fc._task3_pose(tr.points), t)}
            rows.append(row | live_keep(tr.points, t, row.get("touchdown_s")))
    return rows


def measure_all(d: pd.DataFrame, ks: dict, x1: np.ndarray) -> pd.DataFrame:
    """The new measures per view, in the order of d; the copied formula must give V1's clues."""
    want = set(d["file"])
    names = [n for n in zipfile.ZipFile(DEFAULT_ZIP).namelist() if Path(n).name in want]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = sum(pool.map(read, [(names[k::48], ks) for k in range(48)]), [])
    m = pd.DataFrame(rows).set_index("view").reindex(d["view"]).reset_index()
    cols = list(features_for(3))
    for c in NEW:
        far = np.abs(m[f"now_{c}"].to_numpy() - x1[:, cols.index(c)])
        assert far.max() < 1e-3, c
        print(
            f"copy of {c}: largest difference {far.max():.5f}, over 0.001 in {(far > 1e-3).sum()}"
        )
    return m


# ---------------------------------------------------------------- part 2: checks without labels


def draw_kids(d: pd.DataFrame) -> tuple[np.ndarray, pd.Index]:
    n = d["child"].nunique()
    w = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, DRAWS)
    return w, pd.Index(pd.factorize(d["child"])[1])


def camera_row(job: tuple) -> str:
    c, a, z, one, two, kid = job
    xs = [(one[:, k], two[:, k]) for k in (0, 1)]
    rho = [spearmanr(*x)[0] for x in xs]
    rng = np.random.default_rng(SEED)
    kids = list(pd.Series(range(len(kid))).groupby(kid).apply(np.array))
    boot = []
    for _ in range(500):
        i = np.concatenate([kids[k] for k in rng.integers(0, len(kids), len(kids))])
        q = [spearmanr(x[i], y[i])[0] for x, y in xs]
        boot.append(q[1] - q[0])
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return (
        f"    {c:<16} cameras {a} and {z} {len(kid):>6}{rho[0]:>9.3f}{rho[1]:>9.3f}"
        f"{rho[1] - rho[0]:>+9.3f}   {lo:+.3f} to {hi:+.3f}{'  *' if lo > 0 or hi < 0 else ''}"
    )


def camera_lines(d: pd.DataFrame, m: pd.DataFrame) -> list[str]:
    """Spearman between two cameras of the same attempt, current vs settled."""
    g = m.assign(id=d["id"], child=d["child"], cam=d["view"].str[-1], why=d["reason"])
    g = g[g["how"].notna()]
    clean = g["why"] == ""
    groups = {
        "all views with a jump": g["why"].notna(),
        "in no filter 1 list": clean,
        "... and settled in both cameras": clean & (g["how"] == "settled"),
        "... and a real standstill first (1 s or more, sway up to 0.5 torso/s)": clean
        & (g["stand_s"] >= 1.0 - EPS)
        & (g["sway"] <= 0.5),
    }
    jobs, titles = [], []
    for title, keep in groups.items():
        for c in NEW:
            for a, z in (("2", "3"), ("1", "2"), ("1", "3")):
                one, two = (g[keep & (g["cam"] == k)].set_index("id") for k in (a, z))
                ids = one.index.intersection(two.index)
                cols = [f"now_{c}", f"set_{c}"]
                x1, x2 = (v.loc[ids, cols].to_numpy() for v in (one, two))
                jobs.append((c, a, z, x1, x2, one.loc[ids, "child"].to_numpy(str)))
                titles.append(title)
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(camera_row, jobs))
    lines = [
        f"  {'':<34}{'pairs':>6}{'current':>9}{'settled':>9}{'change':>9}   95% range (children)"
    ]
    for k, row in enumerate(rows):
        if k == 0 or titles[k] != titles[k - 1]:
            lines.append(f"  {titles[k]}")
        lines.append(row)
    lines += [
        "",
        "  WHERE THE CHANGE COMES FROM  median of each part of jump_size, first jump, no filter 1 view",
    ]
    lines.append(
        f"  {'camera':<8}{'sideways (hips)':>20}{'down in the picture':>24}{'body looks bigger':>22}"
    )
    for cam, v in g[clean].groupby("cam"):
        cells = [
            f"{v[f'now_{c}'].median():+.2f} -> {v[f'set_{c}'].median():+.2f}"
            for c in ("dx", "height", "gain")
        ]
        lines.append(f"  {cam:<8}{cells[0]:>20}{cells[1]:>24}{cells[2]:>22}")
    return lines


def check_lines(d: pd.DataFrame, m: pd.DataFrame) -> list[str]:
    h = m[m["how"].notna()].join(d[["id", "child", "label", "reason"]])
    ok = h["reason"].isin(["", "outframe"])
    q = [0.1, 0.25, 0.5, 0.75, 0.9]

    def row(name: str, x: pd.Series) -> str:
        x = x.dropna()
        return f"  {name:<40}{len(x):>5}" + "".join(f"{v:>8.2f}" for v in x.quantile(q))

    lines = [
        "2. CHECKS WITHOUT LABELS",
        f"  {len(h)} of {len(m)} views have a jump; the others keep 0 / -9 / -9. First jump unless said.",
        "",
        f"  {'':<40}{'views':>5}" + "".join(f"{f'{int(100 * k)}%':>8}" for k in q),
        row("own sway limit, ankles (torso/s)", h["sway"]),
        row("standing time it comes from (s)", h["stand_s"]),
        row("settled after touchdown (s)", h["settle_s"]),
        row("clip left after touchdown (s)", h["after_s"]),
        row("now: length of the landing window (s)", h["normal_s"]),
        "",
        "  How the landing ended               views   share   median clip left (s)",
    ]
    for k, g in h.groupby("how"):
        lines.append(f"    {k:<32}{len(g):>7}{len(g) / len(h):>8.0%}{g['after_s'].median():>12.2f}")
    cut, short = h[h["how"] == "cut off"], h["window_cut"].astype(bool)
    lines += [
        f"    cut off: {len(cut)} views, {cut['id'].nunique()} attempts, {cut['child'].nunique()} children",
        f"    own sway limit over 1 torso/s (no real standstill before take-off): {(h['sway'] > 1).sum()} "
        f"views; standing time under 0.5 s: {(h['stand_s'] < 0.5).sum()} views",
        "",
        f"  Normal window under 0.35 s in {int(short.sum())} views: next jump or end of the clip "
        f"{int((short & (h['after_s'] < 0.35 - EPS)).sum())}, an ankle or the hips missing "
        f"{int((short & (h['after_s'] >= 0.35 - EPS)).sum())}",
        "",
        "  SETTLED POSITION minus CURRENT ONE (torso lengths)",
        f"  {'':<40}{'views':>5}" + "".join(f"{f'{int(100 * k)}%':>8}" for k in q) + "   over 0.1",
    ]
    for name, x in {
        "feet, distance": h["foot_move"],
        "  ... views without glitches": h.loc[ok, "foot_move"],
        "hips, distance (standing up counts)": h["hip_move"],
        "jump_size, absolute change": (h["set_jump_size"] - h["now_jump_size"]).abs(),
        "jump_size, signed change": h["set_jump_size"] - h["now_jump_size"],
        "dx, absolute change": (h["set_dx"] - h["now_dx"]).abs(),
    }.items():
        lines.append(row(name, x) + f"{(x.dropna().abs() > 0.1).mean():>10.0%}")
    far = h[ok & (h["foot_move"] > 0.1) & (h["how"] != "cut off")]
    two = far.groupby("id").filter(lambda g: len(g) >= 2)
    lines += [
        "",
        "  WHO MOVES THE FEET AFTER LANDING  over 0.1 torso in 2 or 3 cameras of the attempt, no glitch",
        f"  views, not cut off: {two['id'].nunique()} attempts of {two['child'].nunique()} children.",
        "  Step = an ankle also rises over 0.1 torso in at least half of those cameras, else slide.",
    ]
    att = two.groupby(["child", "id"]).agg(mv=("foot_move", "median"), step=("step", "mean"))
    for word, g in (("step", att[att["step"] >= 0.5]), ("slide", att[att["step"] < 0.5])):
        kids = [
            f"{c} ({', '.join(f'{i[1][11:]}: {v:.1f}' for i, v in e['mv'].items())})"
            for c, e in g.groupby(level=0)
        ]
        lines.append(f"  {word}: {len(g)} attempts, {len(kids)} children (attempt: torso lengths)")
        lines += ["    " + "; ".join(kids[i : i + 4]) for i in range(0, len(kids), 4)]
    lines += ["", "  CAMERA AGREEMENT  Spearman between two cameras of the same attempt"]
    lines += camera_lines(d, m)
    e = h[h["live"] == "ended"]
    s = e[e["how"] == "settled"]
    lines += [
        "",
        "  LIVE  how much is kept after the landing (live/ read and run, not changed)",
        f"  Gesture flow (live/bouts.py): an attempt ends after {END_STILL_S:.1f} s still with both feet down, so",
        "  about that long is kept after the landing, longer while the child still moves. Automatic",
        "  mode (live/segment.py): 1.5 s still and back in the ready pose. Shorter only if the child is lost",
        "  for 1 s, the operator stops, or after 20 s. The app scores the whole attempt, nothing is trimmed.",
        "  Gesture flow run on these clips: " + str(h["live"].value_counts().to_dict()),
        "  (still open = the dataset clip stops first; no start = the attempt was not found)",
        row("  kept after the first touchdown (s)", e["live_s"]),
        f"    first landing settled in {len(s)} of them; the settled 0.2 s is inside the kept part in "
        f"{(s['live_s'] >= s['settle_s'] + CALM_S - EPS).sum()}; kept 1.0 s or more: "
        f"{(e['live_s'] >= 1.0 - EPS).sum()} of {len(e)} (shortest {e['live_s'].min():.2f} s), 1.2 s "
        f"or more: {(e['live_s'] >= CAP_S + CALM_S - EPS).sum()}",
        "",
    ]
    return lines


# ---------------------------------------------------------------- part 3: training


def matrices(x1: np.ndarray, m: pd.DataFrame) -> dict:
    cols, new = list(features_for(3)), m[[f"set_{c}" for c in NEW]].to_numpy(float)
    swap = x1.copy()
    swap[:, [cols.index(c) for c in NEW]] = new
    return {"V1": x1, "V1S": swap, "V1S+": np.hstack([x1, new])}


def model_runs(d: pd.DataFrame, x: dict, use: np.ndarray) -> None:
    y, kid = d["label"].to_numpy(int), d["child"].to_numpy()
    jobs, where = [], []
    out = {v: np.full((REPEATS, len(SEEDS), len(d), 3), np.nan) for v in VERSIONS}
    for r in range(REPEATS):
        for train, test in GroupKFold(FOLDS, shuffle=True, random_state=SEED + r).split(y, y, kid):
            assert not set(kid[train]) & set(kid[test])
            for v in VERSIONS:
                for s in SEEDS:
                    jobs.append((v, train[use[train]], test, s))
                    where.append((v, r, s - 1, test))
    with ProcessPoolExecutor(WORKERS, initializer=start_worker, initargs=(x, y)) as pool:
        found = pool.map(fit_predict, jobs, chunksize=5)
        for (v, r, s, test), p in zip(where, found, strict=True):
            out[v][r, s, test] = p
    assert all(np.isfinite(p).all() for p in out.values())
    np.savez_compressed(PROB_FILE, view=d["view"].to_numpy(str), **out)


def auc_lines(d: pd.DataFrame, m: pd.DataFrame) -> list[str]:
    """One clue alone, Good vs Perfect, pooled over views."""
    y, (w, kids) = d["label"].to_numpy(int), draw_kids(d)
    of = kids.get_indexer(d["child"])
    lines = [
        f"  {'':<24}{'views':>6}{'current':>9}{'settled':>9}{'change':>9}   95% range (children)"
    ]
    jump = m["how"].notna().to_numpy()
    for title, keep in {
        "test 1, all views": y > 0,
        "test 2, clean views": (y > 0) & tests(d)[2],
        "clean views with a jump": (y > 0) & tests(d)[2] & jump,
    }.items():
        lines.append(f"  {title}")
        for c in NEW:
            x = [m[f"{n}_{c}"].to_numpy()[keep] for n in ("now", "set")]
            a = [roc_auc_score(y[keep] == 2, v) for v in x]
            b_ = [
                np.diff([roc_auc_score(y[keep] == 2, v, sample_weight=k[of[keep]]) for v in x])[0]
                for k in w[:500]
            ]
            lo, hi = np.quantile(b_, [0.025, 0.975])
            lines.append(
                f"    {c:<20}{keep.sum():>8}{a[0]:>9.3f}{a[1]:>9.3f}{a[1] - a[0]:>+9.3f}"
                f"   {lo:+.3f} to {hi:+.3f}{'  *' if lo > 0 or hi < 0 else ''}"
            )
    return lines


def compare_lines(d: pd.DataFrame, m: pd.DataFrame) -> list[str]:
    saved = np.load(PROB_FILE)
    assert (saved["view"] == d["view"].to_numpy(str)).all()
    prob, y = {v: saved[v] for v in VERSIONS}, d["label"].to_numpy(int)
    s = pd.DataFrame(
        {"version": v, "test": t, "repeat": r, "seed": k, "n": int(u.sum())}
        | all_scores(y[u], prob[v][r, k - 1, u])
        for t, u in tests(d).items()
        for v in VERSIONS
        for r in range(REPEATS)
        for k in SEEDS
    )
    s.round(5).to_csv(SCORE_FILE, index=False)
    old = pd.read_csv(REPORTS / "t3_final_compare_2026-12-20.csv")
    both = s[s["version"] == "V1"].merge(
        old, on=["version", "test", "repeat", "seed"], suffixes=("", "_o")
    )
    far = max(float((both[c] - both[f"{c}_o"]).abs().max()) for c in METRICS)
    ok = len(both) == 100 and far < 2e-5
    lines = ["3. COMPARE", *[f"  {v:<5}{text}" for v, text in VERSIONS.items()]]
    lines.append(
        f"  V1 against t3_final_compare, all 50 runs: {'MATCH' if ok else 'NO MATCH'} ({far:.5f})"
    )
    (w, kids), p = draw_kids(d), mean_table(d, prob)
    for t, u in tests(d).items():
        q = s[s["test"] == t].groupby(["version", "repeat"])[list(METRICS)].mean()
        title = (
            "all views, original expert labels (HEADLINE)"
            if t == 1
            else "clean views, in no drop list"
        )
        lines += ["", f"  TEST {t}  {title}: {int(u.sum())} views"]
        lines.append(f"  {'':<21}" + "".join(f"{v:>8}" for v in VERSIONS))
        for c, name in METRICS.items():
            lines.append(f"  {name:<21}" + "".join(f"{q.loc[v, c].mean():>8.3f}" for v in VERSIONS))
        of = w[:, kids.get_indexer(pd.factorize(d.loc[u, "child"])[1])].astype(float)
        boot = {v: weighted(d, p, u, v, of) for v in VERSIONS}
        lines += [
            "",
            "  change vs V1               mean     min     max   wins   95% range (children)",
        ]
        for v in ("V1S", "V1S+"):
            lines.append(f"  {v}")
            for c, name in METRICS.items():
                e = q.loc[v, c] - q.loc["V1", c]
                lo, hi = np.quantile(boot[v][c] - boot["V1"][c], [0.025, 0.975])
                lines.append(
                    f"    {name:<21}{e.mean():>+7.3f}{e.min():>+8.3f}{e.max():>+8.3f}"
                    f"{f'{(e > 0).sum()}/{len(e)}':>7}   {lo:+.3f} to {hi:+.3f}"
                    f"{'  *' if lo > 0 or hi < 0 else ''}"
                )
    lines += [
        "",
        "  JUMP SIZE ALONE  AUC, Good vs Perfect (0.5 = no information)",
        *auc_lines(d, m),
    ]
    bad = d["reason"].isin(["outframe", "both"]) & (d["label"] == 0)
    lines += [
        "",
        f"  FEET-OUT BAD VIEWS  {int(bad.sum())} views ({d.loc[bad, 'child'].nunique()} children), share "
        "of the 50 runs that call them Bad",
        f"  {'':<18}{'reason':<10}{'in training':<13}"
        + "".join(f"{v:>7}" for v in VERSIONS)
        + "   jump_size now / settled",
    ]
    for i in np.flatnonzero(bad):
        share = "".join(f"{p.loc[i, f'{v}|{LABELS[0]}']:>7.0%}" for v in VERSIONS)
        lines.append(
            f"  {d['view'][i]:<18}{d['reason'][i]:<10}{'no (lifted)' if d['f4'][i] else 'yes':<13}{share}"
            f"{m['now_jump_size'][i]:>11.2f} / {m['set_jump_size'][i]:.2f}"
        )
    both_ = "".join(f"{p.loc[bad, f'{v}|{LABELS[0]}'].mean():>7.0%}" for v in VERSIONS)
    return [*lines, f"  {'all':<41}{both_}", "  * = the 95% range does not include 0"]


HOW_NOW = """1. HOW THE LANDING IS MEASURED NOW  (features/clues.py; all in torso lengths of the first frame)
  Touchdown   first frame after the flight in which an ankle or the hips is no longer lifted over the
              line between its low points in the 0.45 s before and after.
  jump_size   first jump. Medians over the last 0.35 s before take-off and the first 0.35 s after
              touchdown: sideways = mid-hip x; down in the picture = mean height of both ankles; body
              looks bigger = length neck to mid-hip. Size = hypot(sideways, 1.5 x down + 2.5 x bigger);
              down and bigger count only when positive (the child comes closer to the camera).
  best_jump_size  the same for every jump, largest one.
  dx          sideways part of the first jump, with its own fixed 0.35 s windows.
  land_squat  lowest hip height over the ankles from touchdown to 1.0 s, against standing.
  land_move   sideways range of the hips, 0.3 to 1.2 s after touchdown.
  land_step   highest rise of an ankle, 0.3 to 1.2 s, over its median height in the first 0.35 s.
  So only the position (jump_size, best, dx, dy, scale_gain) stops at 0.35 s; the land_ clues already
  look at up to 1.0 or 1.2 s.
  Ankles missing: gaps up to 0.15 s are filled in to find the jump. Longer gaps become "unknown": in
  the flight, no jump is found (0, -9, -9); after touchdown, the jump_size window stops there. If no
  frame in the window has both ankles, the touchdown frame is used, and if that fails too the "down"
  part counts as 0. The hips still give the sideways part. dx needs only the hips and does not stop.
"""
NOTES = """IN PLAIN WORDS (written by hand from the tables above)
- Keep the fixed 0.35 s window. Replacing it (V1S) is worse: macro F1 -0.015 (-0.028 to -0.001), 0 of 10
  repeats better; clean views -0.024. Adding the settled clues (V1S+) changes nothing: -0.001.
- The label-free check says the same: for the same attempt, two cameras agree less on the settled jump
  size (cameras 2 and 3: 0.781 -> 0.753; 1 and 2: 0.806 -> 0.742; 1 and 3: 0.791 -> 0.708). Only dx
  agrees more when camera 1 is involved, from a very low level (0.07 -> 0.20, 0.17 -> 0.29).
- Likely reason (not tested): the later point also holds what happens after the jump. The sideways part
  and the body length in the picture both keep growing (standing up, stepping on), in every camera.
- "Settled" is hard to define here: only 48% of the jumps settle within 1.0 s, 24% reach the cap, 19% jump
  again first, 9% are cut off. In 295 views there is under 0.5 s of standing before take-off, and in 256
  the own sway limit is over 1 torso/s, so "settled" is then reached almost at once.
- Steps and slides are already seen by land_move and land_step, which look up to 1.2 s.
- Feet-out Bad views: no change. 10 of 12 are always called Bad because no jump is found in them, so the
  landing window plays no part. The two with a jump stay mostly missed.
- Live: enough time for the current clues. For a settled point with a 1.0 s cap (1.2 s needed) it would be
  short in more than half of the attempts that ended inside the clip."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", action="store_true", help="only the part without labels")
    ap.add_argument("--report", action="store_true", help="use the saved measures and runs")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    d = load()
    x, rows, ks = build(d)
    old = t3_filter_compare.load()
    assert (old["view"] == d["view"]).all()
    d["reason"] = old["reason"]
    if not args.report:
        measure_all(d, ks, x["V1"]).to_csv(VIEW_FILE, index=False)
    m = pd.read_csv(VIEW_FILE)
    assert (m["view"] == d["view"]).all()
    lines = check_lines(d, m)
    if args.checks:
        print("\n".join(lines))
        return
    if not args.report:
        model_runs(d, matrices(x["V1"], m), rows["V1"])
    head = [
        "Task 3 (standing long jump), group B: landing measured when the feet settle, 2026-12-20",
        "Method at the top of scripts/experiments/task3_models/t3_settled_landing.py.",
        "",
    ]
    text = "\n".join([*head, HOW_NOW, *lines, *compare_lines(d, m), "", NOTES]) + "\n"
    TEXT_FILE.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
