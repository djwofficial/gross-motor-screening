"""EXPERIMENT (2026-12-20), task 3, group B, filter 4 "levitating": does the body rise like a jump or
like a lift? Changes no data, no model and no app code.

Window: the hip-based jumps of t3_repair.py (the normal detector with the hips in place of the
ankles). t3_repair takes the first one, which is often a small bob before the real jump, so this uses
the one with the largest hip rise over its surroundings (at least 5 frames if there is one). Lengths are in local torsos (median neck to mid-hip from 0.5 s before to 0.5 s after
the window), times in seconds. Cues per view:
  gravity    parabola through the mid-hip height in the window, -2 x its curve, x 0.30 m per torso
  fit_error  RMS distance from that parabola, torsos (both need 5 frames with hips)
  air_s, rise  length of the window; highest mid-hip above its median in the 0.35 s before
  time_ratio   air_s / time a free flight with that rise takes, sqrt(8 x rise / 9.8)
  crouch     standing mid-hip height minus the lowest in the 0.8 s before the window
  elbows     elbow minus shoulder height, median in the window (higher = arms more up)
  shrug      shoulder to ear distance, median in the window (smaller = more shrugged)
  knee       hip-knee-ankle angle, median in the window (180 = straight)
  land_squat the repo's clue, on this window
A cue separates if its AUC is 0.15 or more from 0.5 against all other views, under 5% of 2000 draws
of 3 random other children are that far, and all 3 children are on the same side.

Score: logistic regression (balanced classes, C = 1) on those cues, clipped to the 1st-99th percentile
and standardized; every child is scored by a model that has not seen that child. It is a ranking, not
a probability. Attempt score = mean over its views.

Slow video check: a clip at half speed also gives a quarter of the gravity. So the same parabola is
fitted to the hip peaks of the child's hops (task 2, 4 frames on each side, at least 2 peaks over 0.12
torso): low in the jump and in the hops = the video is probably slow, low in the jump only = not.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/filter4_levitating.py
      .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/filter4_levitating.py --answers "L01 yes, ..."
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from filter3_r2 import fold_prob  # noqa: E402
from filter3_takeoff import PAGE, STYLE  # noqa: E402
from t3_clean_compare import WORKERS  # noqa: E402
from t3_filter_compare import FOLDS, LABELS, REPEATS, SEED, load, measures  # noqa: E402
from t3_repair import full_jumps, hips_as_ankles  # noqa: E402
from t3_suspects import video_paths  # noqa: E402

from common import body25 as b  # noqa: E402
from data.load_b import DEFAULT_ZIP, load_try  # noqa: E402
from features import clues as fc  # noqa: E402
from model.train_rf import features_for  # noqa: E402

REPORTS = ROOT / "reports"
SUMMARY = REPORTS / "filter4_summary_2026-12-20.txt"
CUE_FILE, KEY = REPORTS / "filter4_cues.csv", REPORTS / "filter4_key.csv"
PAGE_FILE, LABEL_FILE = REPORTS / "filter4_review.html", REPORTS / "filter4_labels_t3.csv"
KNOWN = ("B113", "B214", "B244")
TOP, CONTROLS, LIST = 17, 3, 30
TORSO_M, G, EPS = 0.30, 9.8, 1e-6
CUES = {  # cue -> (unit, what a lift should do)
    "gravity": ("m/s2", "lower"),
    "fit_error": ("torso", "higher"),
    "air_s": ("s", "higher"),
    "rise": ("torso", "lower"),
    "time_ratio": ("x", "higher"),
    "crouch": ("torso", "lower"),
    "elbows": ("torso", "higher"),
    "shrug": ("torso", "lower"),
    "knee": ("deg", "higher"),
    "land_squat": ("share", "lower"),
}


# ---------------------------------------------------------------- cues


def biggest(jumps: list[int], events: list[dict], y: np.ndarray, t: np.ndarray) -> int:
    """The jump with the largest rise over the higher of the two lows within 0.5 s around it."""

    def size(i: int) -> tuple[bool, float]:
        a0, a1 = events[i]["start_s"], events[i]["end_s"]
        air = (t >= a0 - EPS) & (t <= a1 + EPS)
        left, right = (
            (t >= a0 - 0.5 - EPS) & (t <= a0 + EPS),
            (t >= a1 - EPS) & (t <= a1 + 0.5 + EPS),
        )
        rise = fc._nanmax(y[air]) - max(fc._nanmin(y[left]), fc._nanmin(y[right]))
        return bool(np.isfinite(y[air]).sum() >= 5), rise if np.isfinite(rise) else -np.inf

    return max(jumps, key=size)


def view_cues(points: np.ndarray, t: np.ndarray, first: bool = False) -> dict[str, float]:
    p = fc._task3_pose(points)
    hip = fc._mid_hip_xy(p)
    out = {"hip_range": float(np.nanmax(hip[:, 1]) - np.nanmin(hip[:, 1]))}
    events = fc._task3_events(hips_as_ankles(p), t)
    full = set(full_jumps(events))
    jumps = [
        i
        for i, e in enumerate(events)
        if e["state"] == "air" and (e["start_s"], e["end_s"]) in full
    ]
    if not jumps:
        return out
    i = jumps[0] if first else biggest(jumps, events, hip[:, 1], t)
    a0, a1 = events[i]["start_s"], events[i]["end_s"]
    out["other_window"] = float(i != jumps[0])

    def win(s0: float, s1: float) -> np.ndarray:
        return (t >= s0 - EPS) & (t <= s1 + EPS)

    torso = np.linalg.norm(p[:, b.NECK, :2] - hip, axis=1)
    unit = fc._nanmed(torso[win(a0 - 0.5, a1 + 0.5)])
    y, air, before = hip[:, 1] / unit, win(a0, a1), t < a0 - EPS
    out |= {"start_s": a0, "end_s": a1, "air_s": a1 - a0}
    ok = air & np.isfinite(y)
    if ok.sum() >= 5:
        curve = np.polyfit(t[ok] - a0, y[ok], 2)
        out["gravity"] = -2 * curve[0] * TORSO_M
        out["fit_error"] = float(np.sqrt(np.mean((np.polyval(curve, t[ok] - a0) - y[ok]) ** 2)))
    rise = fc._nanmax(y[air]) - fc._nanmed(y[win(a0 - 0.35, a0) & before])
    out["rise"] = rise
    if rise > 0:
        out["time_ratio"] = (a1 - a0) / np.sqrt(8 * rise * TORSO_M / G)
    stand = fc._nanmed(y[win(a0 - 1.3, max(t[0] + 0.3, a0 - 0.8))])
    out["crouch"] = stand - fc._nanmin(y[win(a0 - 0.8, a0) & before])
    elbow = np.nanmean(p[:, [b.R_ELBOW, b.L_ELBOW], 1], axis=1)
    shoulder = np.nanmean(p[:, [b.R_SHOULDER, b.L_SHOULDER], 1], axis=1)
    out["elbows"] = fc._nanmed(((elbow - shoulder) / unit)[air])
    sides = ((b.R_EAR, b.R_SHOULDER), (b.L_EAR, b.L_SHOULDER))
    ear = [np.linalg.norm(p[:, e, :2] - p[:, s, :2], axis=1) for e, s in sides]
    out["shrug"] = fc._nanmed((np.nanmean(ear, axis=0) / unit)[air])
    angles = []
    for h, k, a in ((b.R_HIP, b.R_KNEE, b.R_ANKLE), (b.L_HIP, b.L_KNEE, b.L_ANKLE)):
        u, v = p[:, h, :2] - p[:, k, :2], p[:, a, :2] - p[:, k, :2]
        cos = (u * v).sum(axis=1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    out["knee"] = fc._nanmed(np.nanmean(angles, axis=0)[air])
    around = [dict(events[i - 1], state="before"), events[i], dict(events[i + 1], state="after")]
    out["land_squat"] = fc._task3_extra_raw(p, t, around)["land_squat"]
    return out


def read(names: list[str]) -> list[dict]:
    warnings.simplefilter("ignore", RuntimeWarning)
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        tries = ((n, load_try(z, n)) for n in names)
        rows = []
        for n, tr in tries:
            old = view_cues(tr.points, tr.t, first=True)
            old = {f"first_{c}": old.get(c, np.nan) for c in CUES}
            rows.append({"view": Path(n).stem, **old, **view_cues(tr.points, tr.t)})
        return rows


def read_hops(names: list[str]) -> list[dict]:
    """Implied gravity at the hip peaks, and the time between them, per task 2 view."""
    warnings.simplefilter("ignore", RuntimeWarning)
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for n in names:
            try:
                tr = load_try(z, n)
            except ValueError:  # under 30 frames
                continue
            p, t = fc._task3_pose(tr.points), tr.t
            hip = fc._mid_hip_xy(p)
            y, torso = hip[:, 1], np.linalg.norm(p[:, b.NECK, :2] - hip, axis=1)
            peaks = find_peaks(np.nan_to_num(y, nan=-9), prominence=0.12, distance=5)[0]
            found = []
            for k in peaks:
                q = slice(max(0, k - 4), k + 5)
                ok = np.isfinite(y[q])
                if ok.sum() >= 8 and np.ptp(y[q][ok]) < 1.5:  # a bigger step is a tracking error
                    unit = np.nanmedian(torso[max(0, k - 15) : k + 16])
                    curve = np.polyfit(t[q][ok] - t[k], y[q][ok] / unit, 2)
                    found.append(-2 * curve[0] * TORSO_M)
            if len(found) >= 2:
                gap = np.median(np.diff(t[peaks])) if len(peaks) > 2 else np.nan
                rows.append({"child": Path(n).stem[:4], "hop_g": np.median(found), "gap": gap})
    return rows


# ---------------------------------------------------------------- which cues separate


def auc(pos: np.ndarray, x: pd.Series) -> float:
    ok = x.notna().to_numpy()
    return roc_auc_score(pos[ok], x[ok])


def test_cue(d: pd.DataFrame, cue: str) -> dict:
    pos, x = d["known"].to_numpy(), d[cue]
    other = d[~d["known"] & x.notna()]
    rank, kid = rankdata(other[cue]), other["child"].to_numpy()
    kids = np.unique(kid)
    total = {k: (rank[kid == k].sum(), int((kid == k).sum())) for k in kids}
    rng, far = np.random.default_rng(SEED), []
    for _ in range(2000):
        s, n = np.sum([total[k] for k in rng.choice(kids, 3, replace=False)], axis=0)
        far.append(abs((s - n * (n + 1) / 2) / (n * (len(rank) - n)) - 0.5))
    a = auc(pos, x)
    each = d[pos].groupby("child")[cue].median()
    side = np.sign(each - other[cue].median())
    bad, listed = pos | (d["label"] == 0), pos | (d["reason"] != "")
    return {
        "n": int((pos & x.notna()).sum()),
        "known": x[pos].median(),
        "others": other[cue].median(),
        "other_bad": other.loc[other["label"] == 0, cue].median(),
        "auc": a,
        "auc_bad": auc(pos[bad], x[bad]),
        "auc_listed": auc(pos[listed], x[listed]),
        "p": float(np.mean(np.array(far) >= abs(a - 0.5))),
        "same_side": bool((side == side.iloc[0]).all() and side.iloc[0] != 0),
        **each.to_dict(),
    }


# ---------------------------------------------------------------- score


def fit(x: np.ndarray, y: np.ndarray) -> tuple:
    lo, hi = np.percentile(x, [1, 99], axis=0)
    z = np.clip(x, lo, hi)
    mean, sd = z.mean(axis=0), z.std(axis=0)
    model = LogisticRegression(C=1.0, class_weight="balanced").fit((z - mean) / sd, y)
    return lo, hi, mean, sd, model


def apply(m: tuple, x: np.ndarray) -> np.ndarray:
    lo, hi, mean, sd, model = m
    return model.predict_proba((np.clip(x, lo, hi) - mean) / sd)[:, 1]


def unseen_scores(d: pd.DataFrame, cues: list[str]) -> pd.Series:
    """Score of every view with all cues, from a model without the view's own child."""
    s = d[d[cues].notna().all(axis=1)]
    x, y, kid = s[cues].to_numpy(float), s["known"].to_numpy(), s["child"].to_numpy()
    out = pd.Series(np.nan, d.index)
    for k in np.unique(kid):
        out[s.index[kid == k]] = apply(fit(x[kid != k], y[kid != k]), x[kid == k])
    return out


def r0_jobs(d: pd.DataFrame) -> tuple[list, list]:
    x, y = d[features_for(3)].to_numpy(float), d["label"].to_numpy(int)
    splits = []
    for r in range(REPEATS):
        cv = GroupKFold(FOLDS, shuffle=True, random_state=SEED + r)
        splits += list(cv.split(d, y, d["child"].to_numpy()))
    return splits, [(x, y, tr, te) for tr, te in splits]


def r0_probs(d: pd.DataFrame, splits: list, probs: list) -> np.ndarray:
    """Mean out-of-fold probabilities per view; checks that this is R0 of t3_clean_compare."""
    old = pd.read_csv(REPORTS / "t3_clean_compare_2026-12-20.csv")
    old = old[(old["run"] == "R0") & (old["test"] == "original")].reset_index(drop=True)
    y, total = d["label"].to_numpy(int), np.zeros((len(d), 3))
    for k, ((_, test), p) in enumerate(zip(splits, probs, strict=True)):
        m = measures(y[test], p.argmax(axis=1))
        assert all(np.isclose(m[c], old.at[k, c], atol=1e-5) for c in m), "this is not R0"
        total[test] += p
    return total / REPEATS


# ---------------------------------------------------------------- page


def write_page(c: pd.DataFrame, cues: list[str], typical: pd.Series) -> None:
    question = "Does the child look lifted or carried (not jumping by themselves)?"
    html = PAGE
    for a, z in (
        ("<title>Take-off review, filter 3</title>", "<title>Lifted or carried, filter 4</title>"),
        ("<h1>Take-off review, filter 3</h1>", "<h1>Lifted or carried, filter 4</h1>"),
        (
            "Step 1: do both feet leave the ground together? Step 2: see the expert label and the "
            "measurements, then decide.",
            "Step 1: does the child jump by themselves, or does the body look lifted? Then reveal "
            "the expert label, the cues and the score.</p>\n<p>If the whole clip is in slow motion, "
            "steps and arms too, that alone is not lifting: answer no and tell me the id.",
        ),
        (
            "<p><b>Good or Perfect:</b> remove only if the take-off is clearly one foot first.</p>\n"
            "<p><b>B027_GMS_3_4 (Bad):</b> remove only if the take-off is clearly both feet.</p>\n",
            "",
        ),
        ("Step 1: do both feet leave the ground together?", f"Step 1: {question}"),
        ("Step 2: remove this jump?", "Step 2: label, cues and score"),
        ('PRE="filter3_"', 'PRE="filter4_"'),
        (
            'line("Expert label",d.label),\n    line("KEE, both feet leave together",d.kee),'
            'line("takeoff_gap",d.gap),\n    el("p",{className:"dim",textContent:d.rule}),'
            'radios(d.id,"verdict",["remove","keep","unsure"],"verdict"))',
            'line("Expert label",d.label),...d.cues.map(x=>line(x[0],x[1])),'
            'line("Score (0 to 1, higher = more like a lift)",d.score))',
        ),
        ('get(d.id+"_feet"),get(d.id+"_verdict")', 'get(d.id+"_feet")'),
        ('left=DATA.filter(d=>!get(d.id+"_verdict"))', 'left=DATA.filter(d=>!get(d.id+"_feet"))'),
        ('DATA.some(d=>!get(d.id+"_verdict"))', 'DATA.some(d=>!get(d.id+"_feet"))'),
        ("__STYLE__", STYLE),
        ("__SIG__", " ".join(c.index)),
    ):
        assert html.count(a) == 1, a
        html = html.replace(a, z)
    assert "_verdict" not in html
    names = {
        "gravity": "Implied gravity (a real jump is near 9.8)",
        "crouch": "Crouch before take-off",
        "shrug": "Shoulder to ear distance",
        "knee": "Knee angle in the air",
    }
    paths, data = video_paths(), []
    for i, x in c.iterrows():
        data.append(
            {
                "id": x["review_id"],
                "label": x["expert_label"],
                "score": f"{x['score']:.2f}",
                "cues": [
                    [names.get(k, k), f"{x[k]:.2f} {CUES[k][0]} (typical {typical[k]:.2f})"]
                    for k in cues
                ],
                "videos": [
                    {
                        "cam": k,
                        "src": Path(paths[f"{i}_{k}"]).as_uri(),
                        "best": bool(k == x["best_cam"]),
                    }
                    for k in (1, 2, 3)
                ],
            }
        )
    PAGE_FILE.write_text(html.replace("__DATA__", json.dumps(data)), encoding="utf-8")


# ---------------------------------------------------------------- build


def build() -> None:
    d = load().reset_index(drop=True)
    d["attempt"] = d["view"].str[:-2]
    names = pd.read_csv(ROOT / "runs" / "clue_table.csv", usecols=["file", "task"])
    names = names.loc[names["task"] == 3, "file"]
    members = [n for n in zipfile.ZipFile(DEFAULT_ZIP).namelist() if Path(n).name in set(names)]
    hop_names = [n for n in zipfile.ZipFile(DEFAULT_ZIP).namelist() if "_GMS_2_" in n]
    splits, jobs = r0_jobs(d)
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = [pool.submit(read, members[k::32]) for k in range(32)]
        hop_parts = [pool.submit(read_hops, hop_names[k::32]) for k in range(32)]
        probs = list(pool.map(fold_prob, jobs))
        hops = pd.DataFrame([r for part in hop_parts for r in part.result()])
        cues = pd.DataFrame([r for part in parts for r in part.result()]).set_index("view")
    assert len(cues) == len(d) and cues.index.is_unique
    d = d.drop(columns=[c for c in cues if c in d]).join(cues, on="view")
    d["known"] = d["child"].isin(KNOWN)
    d[["p0", "p1", "p2"]] = r0_probs(d, splits, probs)

    tests = pd.DataFrame({c: test_cue(d, c) for c in CUES}).T
    far = (tests["auc"].astype(float) - 0.5).abs()
    tests["use"] = (far >= 0.15) & (tests["p"] < 0.05) & tests["same_side"].astype(bool)
    use = list(tests.index[tests["use"]])
    d["score"] = unseen_scores(d, use)
    full = d[d[use].notna().all(axis=1)]
    weights = fit(full[use].to_numpy(float), full["known"].to_numpy())[4].coef_[0]

    g = d.groupby("attempt")
    a = g[["child", "label", "known"]].first()
    a = a.join(g[["score", *use]].mean()).join(g["score"].count().rename("n_views"))
    a["n_listed"] = g["reason"].agg(lambda s: int((s != "").sum()))
    a["r0_call"] = [LABELS[k] for k in g[["p0", "p1", "p2"]].mean().to_numpy().argmax(axis=1)]
    a["expert_label"] = [LABELS[k] for k in a["label"]]
    gaps = pd.read_csv(REPORTS / "filter3_takeoff_gap.csv").set_index("attempt_id")
    a["best_cam"] = gaps["best_cam"]
    other = a[~a["known"] & a["score"].notna()]
    other = other.sort_values("score", ascending=False, kind="stable").copy()

    rng = np.random.default_rng(SEED + 4)
    low = other.index[len(other) * 3 // 4 :]
    top, controls = list(other.index[:TOP]), list(rng.choice(low, CONTROLS, replace=False))
    order = rng.permutation(top + controls)
    other["pick"] = ["top" if i in top else "control" if i in controls else "" for i in other.index]
    other["review_id"] = pd.Series({i: f"L{k:02d}" for k, i in enumerate(order, 1)})
    cols = ["review_id", "pick", "child", "expert_label", "r0_call", "score", "n_views", "n_listed"]
    other[[*cols, *use, "best_cam"]].round(4).to_csv(KEY)
    keep = ["view", "child", "label", "reason", "known", "start_s", "end_s", *CUES, "score"]
    d[keep].round(4).to_csv(CUE_FILE, index=False)
    write_page(other.loc[order], use, d.loc[~d["known"], use].median())

    # summary
    known, views = d[d["known"]], d[d["known"] & d["score"].notna()]
    still = known[known["start_s"].isna()]
    clean = d[(d["label"] == 2) & (d["reason"] == "")]
    got = d[d["score"].notna()]
    bad = got[got["known"] | (got["label"] == 0)]
    lines = [
        'Filter 4, "levitating", task 3, group B (2026-12-20). Nothing was removed or changed.',
        "Window, cues and score are defined at the top of scripts/experiments/task3_cleaning/filter4_levitating.py.",
        "",
        f"KNOWN  {', '.join(KNOWN)}: {len(known)} views, {known['attempt'].nunique()} attempts, "
        f"labels {known['label'].map(dict(enumerate(LABELS))).value_counts().to_dict()}",
        f"  {(known['reason'] != '').sum()} of the {len(known)} views are on the filter 1 v2 list; "
        f"{len(still)} have no hip-based jump window, {len(views)} get a score",
        f"  without a window: {', '.join(still['view'])}",
        f"  of those, the hips stay within 0.2 torso for the whole clip in: "
        f"{', '.join(still.loc[still['hip_range'] < 0.2, 'view']) or 'none'}",
        "",
        f"CHECK  implied gravity in {clean['gravity'].notna().sum()} Perfect views off the list: "
        f"median {clean['gravity'].median():.1f} m/s2 (middle half "
        f"{clean['gravity'].quantile(0.25):.1f} to {clean['gravity'].quantile(0.75):.1f}; "
        "real 9.8, at 0.30 m per torso)",
        "",
        "CUES  medians; AUC over 0.5 = higher in the 3 children. chance = how often 3 random other",
        "children are that far from 0.5",
        f"  {'cue':<11}{'n':>3}{'known':>8}{'others':>8}{'o. Bad':>8}{'AUC':>6}{'vs Bad':>8}"
        f"{'vs listed':>11}{'chance':>8}  {'B113':>7}{'B214':>7}{'B244':>7}  separates / lift should be",
    ]
    for c, r in tests.iterrows():
        each = "".join(f"{r[k]:>7.2f}" for k in KNOWN)
        fits = (r["auc"] > 0.5) == (CUES[c][1] == "higher")
        lines.append(
            f"  {c:<11}{r['n']:>3}{r['known']:>8.2f}{r['others']:>8.2f}{r['other_bad']:>8.2f}"
            f"{r['auc']:>6.2f}{r['auc_bad']:>8.2f}{r['auc_listed']:>11.2f}{r['p']:>8.3f}  {each}  "
            f"{'YES' if r['use'] else 'no':<4}{CUES[c][1]}{'' if fits else ' (it is not)'}"
        )
    old = ", ".join(f"{c} {auc(d['known'].to_numpy(), d[f'first_{c}']):.2f}" for c in CUES)
    moved = d.loc[~d["known"] & d["start_s"].notna(), "other_window"]
    lines += [
        f"  the largest rise is not the first one in {int(moved.sum())} of {len(moved)} other views; "
        "AUC with the first one:",
        f"    {old}",
        "",
        "SCORE  weights per standard deviation: "
        + ", ".join(f"{c} {w:+.2f}" for c, w in zip(use, weights, strict=True)),
        f"  {len(views)} views of the 3 children, each scored without that child: AUC "
        f"{roc_auc_score(got['known'], got['score']):.2f} against all others, "
        f"{roc_auc_score(bad['known'], bad['score']):.2f} against other Bad views "
        "(the cues were picked on the same 3 children, so this is too kind)",
    ]
    for i, r in a[a["known"]].iterrows():
        where = (
            f"score {r['score']:.2f}, would rank {int((other['score'] > r['score']).sum()) + 1} of "
            f"{len(other) + 1}"
            if pd.notna(r["score"])
            else "no score"
        )
        lines.append(f"    {i:<14}{where} ({r['n_views']} views), R0 says {r['r0_call']}")
    h = hops.groupby("child").agg(hop_g=("hop_g", "median"), gap=("gap", "median"))
    h = h.join(hops["child"].value_counts().rename("views"))
    kids = d.groupby("child")["gravity"].agg(["median", "count"]).join(h)
    slow, rest = kids[kids["median"] < 4].sort_values("median"), kids[kids["median"] >= 4]
    lines += [
        "",
        "SLOW VIDEO?  half speed also gives a quarter of the gravity. Children with a median jump "
        "gravity under 4:",
        f"  {'child':<7}{'jump':>6}{'views':>7}{'hops':>7}{'views':>7}{'s per hop':>11}",
    ]
    for k, r in slow.iterrows():
        hop = (
            f"{r['hop_g']:>7.2f}{r['views']:>7.0f}{r['gap']:>11.2f}"
            if pd.notna(r["hop_g"])
            else "   no hops measured"
        )
        lines.append(f"  {k:<7}{r['median']:>6.2f}{r['count']:>7.0f}{hop}")
    lines.append(
        f"  all others: jump {rest['median'].median():.2f}, hops {rest['hop_g'].median():.2f}, "
        f"{rest['gap'].median():.2f} s per hop ({int(rest['hop_g'].notna().sum())} children with hops)"
    )
    n_no = int((~a["known"]).sum()) - len(other)
    t30 = other.iloc[:LIST]
    lines += [
        "",
        f"RANKING  {len(other)} other attempts with a score, {n_no} without. Top {LIST}; R0 = the "
        "class with the highest mean out-of-fold probability",
        f"  {'':<4}{'attempt':<15}{'label':<9}{'R0':<9}{'score':>6}{'views':>7}{'listed':>8}"
        + "".join(f"{c:>10}" for c in use),
    ]
    for k, (i, r) in enumerate(t30.iterrows(), 1):
        lines.append(
            f"  {k:<4}{i:<15}{r['expert_label']:<9}{r['r0_call']:<9}{r['score']:>6.2f}"
            f"{r['n_views']:>7}{r['n_listed']:>8}" + "".join(f"{r[c]:>10.2f}" for c in use)
        )
    share = t30["expert_label"].value_counts().reindex(LABELS, fill_value=0).to_dict()
    base = other["expert_label"].value_counts().reindex(LABELS, fill_value=0).to_dict()
    wrong = t30[t30["expert_label"] != t30["r0_call"]]
    lines += [
        f"  labels in the top {LIST}: {share}; in all {len(other)}: {base}",
        f"  R0 disagrees with the label in {len(wrong)} of the {LIST}",
        "",
        f"PAGE  {PAGE_FILE.name}: the top {TOP} and {CONTROLS} random attempts from the lowest "
        "quarter, shuffled, L01-L20",
    ]
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- answers


def save_answers(line: str) -> None:
    key = pd.read_csv(KEY, keep_default_na=False)
    key = key[key["review_id"] != ""].set_index("review_id").sort_index()
    got = {}
    for part in filter(None, (q.strip() for q in re.split(r"[,;\n]", line))):
        m = re.fullmatch(r"(L\d\d)\s+(yes|no|cant|can't see)", part, re.I)
        if not m or m[1].upper() not in key.index or m[1].upper() in got:
            sys.exit(f"Can't read this answer (or it is there twice): {part!r}. Nothing was saved.")
        got[m[1].upper()] = "cant" if m[2].lower().startswith("can") else m[2].lower()
    if missing := sorted(set(key.index) - set(got)):
        sys.exit(f"No answer for {', '.join(missing)}. Nothing was saved.")
    d = key[["attempt", "expert_label", "r0_call", "score", "pick"]].copy()
    d.insert(1, "lifted", pd.Series(got))
    d = d.reset_index()
    if LABEL_FILE.exists() and list(pd.read_csv(LABEL_FILE)["lifted"]) != list(d["lifted"]):
        sys.exit(f"{LABEL_FILE} already has other answers. Nothing was saved.")
    d.to_csv(LABEL_FILE, index=False)

    top, control = d[d["pick"] == "top"], d[d["pick"] == "control"]
    print(f"{len(d)} answers in {LABEL_FILE.relative_to(ROOT).as_posix()}. Nothing was removed.\n")
    for name, g in ((f"top {TOP}", top), ("controls", control)):
        n = g["lifted"].value_counts().reindex(["yes", "no", "cant"], fill_value=0)
        print(f"{name:<10} lifted: {n['yes']} yes, {n['no']} no, {n['cant']} can't see")
    print(f"\nConfirmed: {int((top['lifted'] == 'yes').sum())} of the top {TOP}")
    for r in d[d["lifted"] == "yes"].sort_values("score", ascending=False).itertuples():
        print(f"  {r.review_id} {r.attempt:<15}{r.expert_label:<9}R0 {r.r0_call:<9}{r.score:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", help="the line copied from the page; rebuilds nothing")
    args = ap.parse_args()
    if args.answers is not None:
        save_answers(args.answers)
    elif LABEL_FILE.exists():
        sys.exit("The page was answered already, not rebuilding it.")
    else:
        build()


if __name__ == "__main__":
    main()
