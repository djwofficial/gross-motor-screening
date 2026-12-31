"""EXPERIMENT (2026-12-20): repair the task 3 clues of views whose feet leave the picture.
Changes no repo file and no data: writes a summary and a repaired copy of the task 3 clue table.

Views: "outframe" = reason outframe in reports/filter1_t3_v2_drop_2026-12-20.csv (135 views). Clean =
not in that list, jump found, both ankles score > 0.1 in >= 90% of the jump window (takeoff - 0.5 s to
landing + 0.5 s of the first full jump).

Upper-body inputs (no ankle, heel, toe or knee): the hip-only jump, the repo's own clue functions run
on that jump, the hip and neck height change, and the camera. Two hip-only detectors are tested:
  standing  both hips > 0.08 torso above their median of the first second and back down, top >= 0.12
  baseline  features.clues._task3_events (the normal detector) with the hips in place of the ankles
The expert label is never an input.

Tests: (a) leave one child out on the clean views. (b) each clean view gets the missing-ankle frames of
a random outframe view of the same camera (lined up at takeoff), ankles, heels and toes are deleted
there, and the normal clues are computed again. (c) best_jump_size from another clean camera.

Applied per clue, whichever is better in (b): "repair" = always the upper-body estimate, or "keep" =
the measured value when the normal clues still find a jump, the estimate only when they don't.
The two foot gaps are never estimated (MEASURED_ONLY): they keep the normal clue, also its fill, which
is 0 for these two when there is no jump (only the 13 extra clues use -9).

Run:  .venv\\\\Scripts\\\\python.exe scripts/experiments/task3_cleaning/t3_repair.py
"""

from __future__ import annotations

import os
import sys
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from common import body25 as b  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try, parse_name  # noqa: E402
from features import clues as fc  # noqa: E402

REPORTS = ROOT / "reports"
DATE = "2026-12-20"
DROP_LIST = REPORTS / f"filter1_t3_v2_drop_{DATE}.csv"
CLUE_TABLE = ROOT / "runs" / "clue_table.csv"
LABELS = ("Bad", "Good", "Perfect")
SEED, DRAWS = 0, 3
PAD, CLEAN, TOL = 0.5, 0.9, 0.15
ANKLES = [b.R_ANKLE, b.L_ANKLE]
FEET = [*b.LEFT_FOOT, *b.RIGHT_FOOT]
WORKERS = max(1, min(6, (os.cpu_count() or 2) - 2))

USES = {  # clue -> (uses the ankle points, uses the air / jump timing, what it measures)
    "duration_s": (False, False, "length of the clip"),
    "feet_gap_takeoff": (True, True, "ankle distance / hip width at takeoff"),
    "feet_gap_landing": (True, True, "ankle distance / hip width at landing"),
    "air_s": (False, True, "length of the air period"),
    "jump_size": (True, True, "hip dx, ankle dy and torso growth of the first jump"),
    "n_air": (False, True, "number of air periods"),
    "best_jump_size": (True, True, "largest jump_size over all jumps"),
    "dx": (False, True, "sideways hip shift"),
    "dy": (True, True, "ankle height shift"),
    "scale_gain": (False, True, "torso growth"),
    "crouch": (True, True, "hip-to-ankle height before takeoff"),
    "hip_peak": (False, True, "hip rise in the air"),
    "arm_up": (False, True, "highest wrist over the neck"),
    "arm_range": (False, True, "wrist range before takeoff"),
    "land_squat": (True, True, "hip-to-ankle height after landing"),
    "land_move": (False, True, "hip shift after landing"),
    "land_step": (True, True, "ankle lift after landing"),
    "hands_low": (False, True, "lowest wrist over the knees after landing"),
}
MEASURED_ONLY = ("feet_gap_takeoff", "feet_gap_landing")
TARGETS = [c for c in fc.CLUE_NAMES[3] if any(USES[c][:2])]
FROM_HIP_JUMP = ["air_s", "best_jump_size", "jump_size", "dx", "scale_gain", "hip_peak"]
FROM_HIP_JUMP += ["arm_up", "arm_range", "land_move", "n_air"]
INPUTS = [f"hip_{c}" for c in FROM_HIP_JUMP] + ["hip_dy", "neck_dy", "cam_1", "cam_2", "cam_3"]


# --- one view ------------------------------------------------------------------------------------


def full_jumps(events: list[dict]) -> list[tuple[float, float]]:
    return [
        (e["start_s"], e["end_s"])
        for before, e, after in zip(events, events[1:], events[2:], strict=False)
        if e["state"] == "air"
        and before["state"] in ("before", "after")
        and after["state"] == "after"
    ]


def hips_as_ankles(p: np.ndarray) -> np.ndarray:
    q = p.copy()
    q[:, b.R_ANKLE], q[:, b.L_ANKLE] = p[:, b.R_HIP], p[:, b.L_HIP]
    return q


def standing_jump(p: np.ndarray, t: np.ndarray) -> tuple[float, float] | None:
    """The detector as asked: both hips over their height in the first second, and back."""
    hips = p[:, [b.R_HIP, b.L_HIP], 1]
    rise = hips - np.nanmedian(hips[t <= t[0] + 1.0], axis=0)
    rise = np.column_stack([fc._interp_short_gaps(rise[:, i], t, TOL) for i in (0, 1)])
    up = (rise > 0.08).all(axis=1)
    for s, e in np.flatnonzero(np.diff(np.r_[False, up, False])).reshape(-1, 2):
        if s > 0 and e < len(t) and rise[s:e].min(axis=1).max() >= 0.12:
            return float(t[s]), float(t[e])
    return None


def upper_inputs(p: np.ndarray, t: np.ndarray, events: list[dict]) -> dict[str, float]:
    """The clue functions on the hip-only jump; feet replaced by the hips, so no ankle gets in."""
    q = hips_as_ankles(p)
    jump = full_jumps(events)
    if not jump:
        return {}
    c = {**fc._task3_clues(q, t, events), **fc._task3_extra_raw(q, t, events)}
    out = {f"hip_{k}": c[k] for k in FROM_HIP_JUMP}
    (s, e), hip = jump[0], fc._mid_hip_xy(p)[:, 1]
    pre, post = (t >= s - 0.35) & (t < s), (t >= e) & (t <= e + 0.35)
    for name, y in (("hip_dy", hip), ("neck_dy", p[:, b.NECK, 1])):
        out[name] = fc._nanmed(y[pre]) - fc._nanmed(y[post])
    return out


def read_views(names: list[str]) -> list[dict]:
    warnings.simplefilter("ignore", RuntimeWarning)
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name in names:
            try:
                tr = load_try(z, name)
            except ValueError:  # under 30 frames: not in the clue table either
                continue
            p, t = fc._task3_pose(tr.points), tr.t
            events, clues = fc.timeline_and_compute(3, tr.points, t)
            jumps = full_jumps(events)
            hip_events = fc._task3_events(hips_as_ankles(p), t)
            hip = full_jumps(hip_events)
            seen = (tr.points[:, ANKLES, 2] > 0.1).all(axis=1)
            win = np.ones(len(t), bool)
            if jumps:
                win = (t >= jumps[0][0] - PAD - 1e-6) & (t <= jumps[0][1] + PAD + 1e-6)
            rows.append(
                {
                    "file": Path(name).stem,
                    **parse_name(name),
                    "label": tr.meta["label_index"],
                    **clues,
                    **upper_inputs(p, t, hip_events),
                    "jump": jumps[0] if jumps else None,
                    "hip_jump": hip[0] if hip else None,
                    "standing_jump": standing_jump(p, t),
                    "ankle_window": float(seen[win].mean()),
                    "hips_missing": float(
                        (~np.isfinite(p[win][:, [b.R_HIP, b.L_HIP], 1])).any(1).mean()
                    ),
                    "seen": seen,
                    "points": tr.points,
                    "t": t,
                }
            )
    return rows


def hide_feet(job: tuple) -> dict[str, float]:
    """The normal clues after deleting the feet in the donor's missing frames."""
    warnings.simplefilter("ignore", RuntimeWarning)
    points, t, takeoff, donor_seen, donor_t, donor_takeoff = job
    i = np.clip(np.searchsorted(donor_t, t - takeoff + donor_takeoff - 1e-6), 0, len(donor_t) - 1)
    points = points.copy()
    for j in FEET:
        points[~donor_seen[i], j] = 0
    events, clues = fc.timeline_and_compute(3, points, t)
    return {**clues, "found": bool(full_jumps(events))}


# --- models --------------------------------------------------------------------------------------


def forest():
    return RandomForestRegressor(100, min_samples_leaf=3, max_features=0.5, random_state=SEED)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 11)))


MODELS = {"ridge": ridge, "forest": forest}


def fit(job: tuple) -> np.ndarray:
    name, x, y, x_new = job
    return MODELS[name]().fit(x, y).predict(x_new)


def scores(true: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    return float(r2_score(true, pred)), float(spearmanr(true, pred).statistic)


def cell(s: tuple[float, float]) -> str:
    return f"{max(s[0], -99):>7.2f}{s[1]:>6.2f}"


def other_camera(clean: pd.DataFrame, views: pd.DataFrame, leave_out: bool) -> np.ndarray:
    """best_jump_size from the attempt's other clean cameras: one line per camera pair, averaged over
    the cameras there are (NaN without one). leave_out: fit each line without the view's own child."""
    size = clean.pivot(index="id", columns="camera", values="best_jump_size")
    kid = size.index.str[:4]
    lines: dict[tuple, np.ndarray] = {}
    out = []
    for v in views.itertuples():
        found = []
        for cam in (1, 2, 3):
            if cam == v.camera or v.id not in size.index or np.isnan(size.at[v.id, cam]):
                continue
            key = (cam, v.camera, v.child if leave_out else "")
            if key not in lines:
                pair = size[kid != key[2]][[cam, v.camera]].dropna()
                lines[key] = np.polyfit(pair[cam], pair[v.camera], 1)
            found.append(np.polyval(lines[key], size.at[v.id, cam]))
        out.append(np.mean(found) if found else np.nan)
    return np.array(out)


def medians(values: np.ndarray, label: pd.Series) -> str:
    m = [float(np.median(values[(label == k).to_numpy()])) for k in (0, 1, 2)]
    order = "order kept" if m[0] < m[1] < m[2] else "ORDER BROKEN"
    return " / ".join(f"{v:.2f}" for v in m) + f"  {order}"


def agreement(clean: pd.DataFrame, col: str) -> str:
    """Share of views with a jump, and with takeoff / landing / both within TOL of the ankle timing."""
    got = clean[col].notna()
    off = np.array(
        [
            [abs(h[k] - a[k]) if h is not None else np.inf for k in (0, 1)]
            for h, a in zip(clean[col].where(got, None), clean["jump"], strict=True)
        ]
    )
    good = off <= TOL + 1e-6
    cells = [got.mean(), good[:, 0].mean(), good[:, 1].mean(), good.all(axis=1).mean()]
    return "".join(f"{100 * v:>9.0f}%" for v in cells)


def main() -> None:
    names = [n for n in list_files() if parse_name(n)["task"] == 3]
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = pool.map(read_views, [names[i :: WORKERS * 4] for i in range(WORKERS * 4)])
        d = pd.DataFrame([r for part in parts for r in part]).sort_values("file")
        d = d.reset_index(drop=True)
        reason = pd.read_csv(DROP_LIST).set_index("file")["reason"]
        d["reason"] = d["file"].map(reason).fillna("")
        d["id"] = d["file"].str[:-2]
        for c in (1, 2, 3):
            d[f"cam_{c}"] = (d["camera"] == c).astype(float)
        d["clean"] = (d["reason"] == "") & d["jump"].notna() & (d["ankle_window"] >= CLEAN)
        out_view = d["reason"] == "outframe"
        clean = d[d["clean"]].reset_index(drop=True)

        # (a) leave one child out
        full = (clean[TARGETS] != fc._T3_FILL).all(axis=1).to_numpy()
        middle = clean[INPUTS].median()
        x, y = clean[INPUTS].fillna(middle).to_numpy(float), clean[TARGETS].to_numpy(float)
        child = clean["child"].to_numpy()
        kids = np.unique(child)
        oof = {}
        for m in MODELS:
            jobs = [
                (m, x[(child != k) & full], y[(child != k) & full], x[child == k]) for k in kids
            ]
            oof[m] = np.zeros_like(y)
            for k, p in zip(kids, pool.map(fit, jobs), strict=True):
                oof[m][child == k] = p

        # (b) the missing-ankle pattern of a random outframe view of the same camera
        rng = np.random.default_rng(SEED)
        donors = d[out_view & (d["jump"].notna() | d["hip_jump"].notna())]
        jobs = []
        for _ in range(DRAWS):
            for v in clean.itertuples():
                same = donors[donors["camera"] == v.camera]
                o = same.iloc[rng.integers(len(same))]
                start = (o["jump"] if o["jump"] is not None else o["hip_jump"])[0]
                jobs.append((v.points, v.t, v.jump[0], o["seen"], o["t"], start))
        hidden = pd.DataFrame(list(pool.map(hide_feet, jobs, chunksize=40)))
        # the models on every view, fitted on all clean views
        x_all = d[INPUTS].fillna(middle).to_numpy(float)
        final = {m: fit((m, x[full], y[full], x_all)) for m in MODELS}

    n, views = len(clean), d[out_view]
    out = [
        "Task 3 clues repaired for views whose feet leave the picture. No data was changed.",
        "",
        "STEP 1 which clues need the feet",
        f"  {'clue':<18}{'ankle points':<14}{'jump timing':<13}what",
    ]
    for c, (points, timing, what) in USES.items():
        yes = ["yes" if v else "-" for v in (points, timing)]
        out.append(f"  {c:<18}{yes[0]:<14}{yes[1]:<13}{what}")
    out.append(
        "  The jump itself is found with the ankles, so every clue but duration_s depends on them."
    )

    by_cam = [(str(k), clean["camera"] == k) for k in (1, 2, 3)]
    by_label = " / ".join(str(int((clean["label"] == k).sum())) for k in (0, 1, 2))
    out += [
        "",
        f"STEP 2 clean views: {n} of {len(d)} ({clean['child'].nunique()} children; camera 1/2/3 "
        + " / ".join(str(int(m.sum())) for _, m in by_cam)
        + f"; Bad/Good/Perfect {by_label}); outframe views to repair: {len(views)}",
        f"  hip-only jump against the ankle timing (first full jump, within {TOL} s)",
        f"  {'':<26}{'found':>10}{'takeoff':>10}{'landing':>10}{'both':>10}",
    ]
    for col, name in (("standing_jump", "standing (as asked)"), ("hip_jump", "baseline (used)")):
        out.append(f"  {name:<26}{agreement(clean, col)}")
        for cam, m in by_cam:
            out.append(f"    {'camera ' + cam:<24}{agreement(clean[m], col)}")
    still = d[
        d["jump"].isna() & (d["ankle_window"] >= CLEAN) & ~d["reason"].isin(["glitch", "both"])
    ]
    out.append(
        f"  views with clear ankles and NO jump: {len(still)}; a jump is wrongly seen by standing in "
        f"{int(still['standing_jump'].notna().sum())}, by baseline in "
        f"{int(still['hip_jump'].notna().sum())}"
    )

    # which model per clue, then repair or keep
    true = clean[TARGETS].to_numpy(float)
    ok = true != fc._T3_FILL
    best_model, rule, test_b = {}, {}, []
    for i, c in enumerate(TARGETS):
        m = ok[:, i]
        r2 = {k: scores(true[m, i], oof[k][m, i])[0] for k in MODELS}
        best_model[c] = max(r2, key=r2.get)
        guess = oof[best_model[c]][:, i]
        found, keep, shares = [], [], []
        for k in range(DRAWS):
            h = hidden.iloc[k * n : (k + 1) * n]
            value = h[c].to_numpy(float)
            has = h["found"].to_numpy(bool) & (value != fc._T3_FILL)
            shares.append(has.mean())
            found.append(scores(true[m & has, i], value[m & has]))
            keep.append(scores(true[m, i], np.where(has, value, guess)[m]))
        repair = scores(true[m, i], guess[m])
        keep_s = tuple(np.mean(keep, axis=0))
        rule[c] = "keep" if keep_s[0] > repair[0] else "repair"
        if c in MEASURED_ONLY:
            rule[c] = "measured"
        test_b.append((c, np.mean(shares), tuple(np.mean(found, axis=0)), repair, keep_s))

    out += [
        "",
        "STEP 3a leave one child out on the clean views: R2, Spearman (estimate from the upper body)",
        f"  {'clue':<18}{'model':<8}{'all':>13}"
        + "".join(f"{'camera ' + c:>13}" for c, _ in by_cam),
    ]
    for i, c in enumerate(TARGETS):
        guess = oof[best_model[c]][:, i]
        row = cell(scores(true[ok[:, i], i], guess[ok[:, i]]))
        for _, m in by_cam:
            w = ok[:, i] & m.to_numpy()
            row += cell(scores(true[w, i], guess[w]))
        out.append(f"  {c:<18}{best_model[c]:<8}{row}")
    lost = 1 - hidden["found"].mean()
    out += [
        "",
        f"STEP 3b feet hidden as in a random outframe view of the same camera ({DRAWS} draws per view,",
        f"  {len(donors)} donors). The normal clues then find no jump at all in {100 * lost:.0f}% of the"
        " tries.",
        "  The estimate never sees the feet, so hiding them does not change it: its scores are those of",
        "  3a. R2, Spearman:",
        f"  {'clue':<18}{'measured, if a jump':>21}{'repair':>13}{'keep':>13}   used",
    ]
    for c, _, found, repair, keep in test_b:
        out.append(f"  {c:<18}{cell(found):>21}{cell(repair)}{cell(keep)}   {rule[c]}")
    out += [
        "  measured = normal clue after hiding, only tries that still find a jump; keep = measured if",
        "  there is one, else the estimate.",
    ]
    i = TARGETS.index("best_jump_size")
    size, guess = true[:, i], oof[best_model["best_jump_size"]][:, i]
    h = hidden.iloc[:n]
    out += [
        "  best_jump_size, median Bad / Good / Perfect:",
        f"    true                     {medians(size, clean['label'])}",
        f"    repaired                 {medians(guess, clean['label'])}",
        f"    normal, feet hidden      "
        f"{medians(np.maximum(h['best_jump_size'].to_numpy(float), 0), clean['label'])}"
        "  (no jump found = 0)",
    ]
    for cam, m in by_cam:
        k = m.to_numpy()
        out.append(
            f"    camera {cam}: true {medians(size[k], clean['label'][m])}; repaired "
            f"{medians(guess[k], clean['label'][m])}"
        )

    cross = other_camera(clean, clean, leave_out=True)
    has = ~np.isnan(cross)
    wide = clean.pivot(index="id", columns="camera", values="best_jump_size")
    out += [
        "",
        "STEP 3c best_jump_size from another clean camera (lines fitted without the view's own child)",
        "  raw pairs: "
        + "; ".join(
            f"camera {a} and {z}: {len(w)} attempts, Spearman {spearmanr(w[a], w[z]).statistic:.2f}"
            for a, z in ((1, 2), (1, 3), (2, 3))
            for w in [wide[[a, z]].dropna()]
        ),
        f"  on the {int(has.sum())} clean views with another clean camera:",
        f"  {'':<26}{'all':>13}" + "".join(f"{'camera ' + c:>13}" for c, _ in by_cam),
    ]
    options = {"upper body": guess, "other camera": cross, "average of both": (guess + cross) / 2}
    for name, v in options.items():
        row = cell(scores(size[has], v[has]))
        row += "".join(
            cell(scores(size[has & m.to_numpy()], v[has & m.to_numpy()])) for _, m in by_cam
        )
        out.append(f"  {name:<26}{row}   {medians(v[has], clean['label'][has])}")
    use = max(options, key=lambda k: scores(size[has], options[k][has])[0])
    out.append(f"  used where another camera is clean: {use}")

    # the same check on real outframe views: the other clean camera saw the same jump
    real_cross = other_camera(clean, views, leave_out=True)
    real = views["hip_jump"].notna().to_numpy() & ~np.isnan(real_cross)
    upper_real = final[best_model["best_jump_size"]][views.index, i]
    has_jump = real & views["jump"].notna().to_numpy()
    normal = views["best_jump_size"].to_numpy(float)

    def against(v: np.ndarray, ref: np.ndarray, m: np.ndarray) -> str:
        return (
            f"Spearman {spearmanr(v[m], ref[m]).statistic:.2f}, median difference "
            f"{np.median(np.abs(v[m] - ref[m])):.2f} ({int(m.sum())} views)"
        )

    out += [
        "",
        "  REAL outframe views: best_jump_size against the value from the other clean camera",
        f"    estimate from the upper body     {against(upper_real, real_cross, real)}",
        f"    same, only where a jump is found {against(upper_real, real_cross, has_jump)}",
        f"    normal clue, where one is found  {against(normal, real_cross, has_jump)}",
        f"    for comparison, clean views: estimate {against(guess, cross, has)};",
        f"      normal clue {against(size, cross, has)}",
    ]

    # step 4
    table = pd.read_csv(CLUE_TABLE)
    table = table[table["task"] == 3].reset_index(drop=True)
    table.insert(0, "key", table["file"].str.removesuffix(".json"))
    assert set(table["key"]) == set(d["file"])
    pos = d.set_index("file").loc[table["key"]]
    assert np.allclose(table[fc.CLUE_NAMES[3]], pos[fc.CLUE_NAMES[3]], atol=1e-4)
    before = table.copy()
    table["n_air"] = table["n_air"].astype(float)
    table["repaired"], table["repair_source"] = 0, ""
    cross_all = other_camera(clean, d, leave_out=False)
    skipped, only_hip, capped = [], [], 0
    clear_no_jump = set(still["id"])
    for at, v in views.iterrows():
        row = table.index[table["key"] == v["file"]][0]
        other = not np.isnan(cross_all[at])
        why = ""
        if v["hip_jump"] is None or not isinstance(v["hip_jump"], tuple):
            why = "no jump in the hips or the ankles"
        elif not isinstance(v["jump"], tuple):
            if v["id"] in clear_no_jump and not other:
                why = "jump only in the hips, another camera with clear ankles shows none"
            else:
                only_hip.append((v["file"], other))
        if why:
            table.loc[row, "repair_source"] = "not repaired"
            skipped.append(f"{v['file']} ({why}{', another camera is clean' if other else ''})")
            continue
        for i, c in enumerate(TARGETS):
            has_value = isinstance(v["jump"], tuple) and v[c] != fc._T3_FILL
            if rule[c] == "measured" or (rule[c] == "keep" and has_value):
                continue
            table.loc[row, c] = final[best_model[c]][at, i]
        source = "upper body"
        if other and use != "upper body":
            mine = table.loc[row, "best_jump_size"]
            source = "other camera" if use == "other camera" else "both"
            table.loc[row, "best_jump_size"] = (
                cross_all[at] if use == "other camera" else (mine + cross_all[at]) / 2
            )
        table.loc[row, "n_air"] = max(1.0, round(table.loc[row, "n_air"]))
        for c in ("air_s", "best_jump_size", "jump_size", "feet_gap_takeoff", "feet_gap_landing"):
            table.loc[row, c] = max(0.0, table.loc[row, c])
        if table.loc[row, "jump_size"] > table.loc[row, "best_jump_size"]:
            table.loc[row, "jump_size"] = table.loc[row, "best_jump_size"]
            capped += 1
        table.loc[row, ["repaired", "repair_source"]] = [1, source]
    table[TARGETS] = table[TARGETS].round(4)
    glitch = table["key"].map(d.set_index("file")["reason"]).isin(["glitch", "both"])
    rep = table["repaired"] == 1
    same = ~rep
    assert table.loc[same, before.columns].equals(
        before.loc[same].astype({"n_air": float})[list(before.columns)]
    )
    final_table = table[~glitch].drop(columns="key")
    assert np.isfinite(final_table[fc.CLUE_NAMES[3]].to_numpy(float)).all()
    final_table.to_csv(REPORTS / f"clue_table_t3_repaired_{DATE}.csv", index=False)

    r = table[rep]
    b4 = before[rep]
    no_jump = b4["best_jump_size"] == fc._T3_FILL
    moved = (r["best_jump_size"] - b4["best_jump_size"])[~no_jump].abs()
    out += [
        "",
        f"STEP 4 repaired {int(rep.sum())} of {len(views)} outframe views",
        "  camera 1 / 2 / 3: " + " / ".join(str(int((r["camera"] == k).sum())) for k in (1, 2, 3)),
        "  Bad / Good / Perfect: "
        + " / ".join(str(int((r["label"] == k).sum())) for k in (0, 1, 2)),
        "  source: " + ", ".join(f"{k} {v}" for k, v in r["repair_source"].value_counts().items()),
        "  always estimated: " + ", ".join(c for c in TARGETS if rule[c] == "repair"),
        "  measured value kept if the normal clues found a jump: "
        + ", ".join(c for c in TARGETS if rule[c] == "keep"),
        "  never estimated, normal value and fill (0 = no jump) kept: " + ", ".join(MEASURED_ONLY),
        f"  best_jump_size: {int(no_jump.sum())} views had none and have one now; the other "
        f"{int((~no_jump).sum())} moved by {moved.median():.2f} (median), {moved.max():.2f} at most",
        f"  jump_size lowered to best_jump_size in {capped} views (it can't be larger)",
        f"  median best_jump_size of the repaired views, Bad / Good / Perfect: "
        f"{medians(r['best_jump_size'].to_numpy(), r['label'])}",
        f"  jump seen in the hips only, not in the ankles: {len(only_hip)} of the repaired views, "
        f"{sum(o for _, o in only_hip)} of them with a clean camera that does see a jump. The others",
        "    may be no jump at all: " + (", ".join(f for f, o in only_hip if not o) or "none"),
        f"  not repaired ({len(skipped)}), rows left as they were: "
        + ("; ".join(skipped) or "none"),
        f"  table: {len(final_table)} rows = {len(table)} task 3 rows - {int(glitch.sum())} glitch rows",
        "",
        "LIMITS",
        "  Tests 3a-3c use clean views. In the jump window a hip is missing in "
        f"{100 * views['hips_missing'].mean():.1f}% of the frames of outframe views and in "
        f"{100 * clean['hips_missing'].mean():.1f}% of clean ones.",
    ]
    text = "\n".join(out)
    print(text)
    (REPORTS / f"t3_repair_summary_{DATE}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
