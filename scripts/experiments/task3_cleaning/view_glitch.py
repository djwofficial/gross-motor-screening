"""EXPERIMENT (2026-12-19): find "glitched" camera views in group B and list them for an eye check.
Analysis only: removes nothing, changes no repo file, no label and no model.

Every file is measured on what the model sees: data.load_b.load_try (pick_child, clips of at least
30 frames). Distances are in torso lengths = common.geometry.torso_length of the picked child over
the whole clip. "Valid" = score > common.geometry.MIN_SCORE.

1 switch   step of the picked neck between consecutive valid frames (mid-hip when the neck is
           missing in one of the two; never neck against hip): max_step, n_steps_over_1.
2 size     n_size_jumps: neck-to-mid-hip length changing by more than 40% (of the earlier value)
           between consecutive valid frames.
3 phantom  the people the picker did not choose, linked frame to frame to the nearest track within
           LINK torso lengths. static_phantom = a track present in >= 50% of the frames whose median
           step is < 0.05 torso lengths; phantom_size = its torso length / the child's.
4 conf     low_conf_share: share of frames with mean joint score < 0.3 (child not found = 0).
5 views    per attempt: does each view find the movement (task 3: "air") and when does it first
           start. The odd view out is marked: the other two agree with each other (found or not;
           start within 0.3 s) and it agrees with neither. Two views left: nobody can be marked.

Extra, NOT a flag: other_moves_more = a person the picker did not choose, present in >= 50% of the
frames, whose neck covers more ground than the picked one (possible wrong pick).

Cutoffs (a file is a suspect if any flag fires):
  switch, size, conf  at or above the 99th percentile of the task's own files (and above 0). The
                      known example B159_GMS_3_3_3 is ordinary on these, so it can't set them.
  phantom             static phantom with a median step < FROZEN_STEP. Task 3 has an empty gap:
                      figures that are frozen (up to 0.0017) and people standing still (from 0.0090).
  views               the odd view out (0.3 s, as asked).

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/view_glitch.py [--task 3]
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from common import body25 as b  # noqa: E402
from common.geometry import MIN_SCORE, torso_length  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try, parse_name, read_file  # noqa: E402
from features.clues import timeline  # noqa: E402

VIDEOS = Path(r"C:\Users\USER\Downloads\B_video")
REPORTS = ROOT / "reports"
DATE = "2026-12-19"
EXAMPLE = "B159_GMS_3_3_3"
LABELS = ("Bad", "Good", "Perfect")
EVENT = {1: ("steady", "wobble"), 2: ("hop",), 3: ("air",)}  # the movement each task looks for
BIG_STEP, SIZE_CHANGE, LOW_CONF, START_TOL = 1.0, 0.40, 0.3, 0.3
PRESENT, STATIC_STEP = 0.5, 0.05
FROZEN_STEP = 0.005  # inside the empty gap 0.0017 - 0.0090 of task 3, see the docstring
LINK = 1.0  # torso lengths; a static person stays far inside this
FLAGS = ("switch", "size", "phantom", "conf", "views")
P99 = {"switch": "n_steps_over_1", "size": "n_size_jumps", "conf": "low_conf_share"}
WORKERS = max(1, min(6, (os.cpu_count() or 2) - 2))


def ok(p: np.ndarray, joint: int) -> np.ndarray:
    return p[..., joint, 2] > MIN_SCORE


def anchor(person: np.ndarray) -> np.ndarray | None:
    for j in (b.NECK, b.MID_HIP):
        if person[j, 2] > MIN_SCORE:
            return person[j, :2].astype(float)
    return None


def steps(p: np.ndarray) -> np.ndarray:
    """Pixels moved between consecutive valid frames (neck, else mid-hip)."""
    frames = np.flatnonzero(ok(p, b.NECK) | ok(p, b.MID_HIP))
    out = []
    for i, j in zip(frames, frames[1:], strict=False):
        for joint in (b.NECK, b.MID_HIP):
            if ok(p[i], joint) and ok(p[j], joint):
                out.append(float(np.linalg.norm(p[j, joint, :2] - p[i, joint, :2])))
                break
    return np.array(out)


def ground(p: np.ndarray) -> float:
    """Diagonal of the box the neck moves in, pixels."""
    xy = p[ok(p, b.NECK), b.NECK, :2]
    return float(np.hypot(*np.ptp(xy, axis=0))) if len(xy) else 0.0


def torsos(p: np.ndarray) -> np.ndarray:
    p = p[ok(p, b.NECK) & ok(p, b.MID_HIP)]
    d = np.linalg.norm(p[:, b.NECK, :2] - p[:, b.MID_HIP, :2], axis=1).astype(float)
    return d[d > 0]


def other_tracks(frames: list[np.ndarray], picked: np.ndarray, torso: float) -> list[np.ndarray]:
    """Tracks (n, 25, 3) of the people the picker did not choose."""
    tracks: list[dict] = []
    for people, child in zip(frames, picked, strict=True):
        rest = [q for q in people if not np.array_equal(q[:, :2], child[:, :2])]
        rest = [(q, a) for q in rest if (a := anchor(q)) is not None]
        pairs = sorted(
            (float(np.linalg.norm(a - tr["at"])), i, j)
            for i, (_, a) in enumerate(rest)
            for j, tr in enumerate(tracks)
        )
        used_i, used_j = set(), set()
        for d, i, j in pairs:
            if d <= LINK * torso and i not in used_i and j not in used_j:
                tracks[j]["people"].append(rest[i][0])
                tracks[j]["at"] = rest[i][1]
                used_i.add(i)
                used_j.add(j)
        tracks += [{"people": [q], "at": a} for i, (q, a) in enumerate(rest) if i not in used_i]
    return [np.stack(tr["people"]) for tr in tracks]


def measure(names: list[str]) -> list[dict]:
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name in names:
            m = parse_name(name)
            frames, label, _ = read_file(z, name)
            r = {"file": Path(name).stem, **m, "label": label, "n_frames": len(frames)}
            rows.append(r)
            r["usable"] = len(frames) >= 30
            if not r["usable"]:
                continue
            tr = load_try(z, name)
            p = tr.points
            torso = torso_length(p)
            r["max_people"] = max(len(f) for f in frames)
            s = steps(p) / torso
            r["max_step"] = float(s.max()) if s.size else 0.0
            r["n_steps_over_1"] = int((s > BIG_STEP).sum())
            size = torsos(p)
            r["n_size_jumps"] = int((np.abs(np.diff(size)) / size[:-1] > SIZE_CHANGE).sum())
            r["low_conf_share"] = float((p[..., 2].mean(axis=1) < LOW_CONF).mean())
            neck_x = p[ok(p, b.NECK), b.NECK, 0]
            r["neck_x_range_px"] = float(np.ptp(neck_x)) if neck_x.size else np.nan

            static, r["other_moves_more"] = [], False
            for q in other_tracks(frames, p, torso):
                if len(q) / len(frames) >= PRESENT and ground(q) > ground(p):
                    r["other_moves_more"] = True
                move, share = steps(q) / torso, len(q) / len(frames)
                if share >= PRESENT and move.size and np.median(move) < STATIC_STEP:
                    qs = torsos(q)
                    rel = float(np.median(qs)) / torso if qs.size else np.nan
                    static.append((share, float(np.median(move)), rel))
            r["static_phantom"] = bool(static)
            if static:
                r["phantom_share"], r["phantom_step"], r["phantom_size"] = max(static)

            events = timeline(m["task"], p, tr.t)
            hit = [e["start_s"] for e in events if e["state"] in EVENT[m["task"]]]
            r["found"] = bool(hit)
            r["start_s"] = hit[0] if hit else np.nan
    return rows


def cross_view(d: pd.DataFrame) -> pd.DataFrame:
    """Adds view_odd (bool) and view_note per file."""
    d = d.assign(view_odd=False, view_note="")
    for _, g in d[d["usable"]].groupby(["child", "attempt"]):

        def agree(i: int, j: int) -> bool:
            if d.at[i, "found"] != d.at[j, "found"]:
                return False
            gap = abs(d.at[i, "start_s"] - d.at[j, "start_s"])
            return not d.at[i, "found"] or gap <= START_TOL + 1e-6

        ids = list(g.index)
        pairs = {(i, j): agree(i, j) for k, i in enumerate(ids) for j in ids[k + 1 :]}
        if all(pairs.values()):
            note = "agree"
        elif len(ids) < 3:
            note = "two views differ"
        elif sum(pairs.values()) == 0:
            note = "all differ"
            if g["found"].sum() == 2:  # still clear who is alone on found / not found
                i = g.index[~g["found"]][0]
                d.loc[i, "view_odd"] = True
                note = "odd: not found; others differ in time"
        elif sum(pairs.values()) == 2:
            note = "agree in a chain"
        else:
            i, j = next(k for k, v in pairs.items() if v)
            k = next(x for x in ids if x not in (i, j))
            d.loc[k, "view_odd"] = True
            note = "odd: found" if d.at[k, "found"] != d.at[i, "found"] else "odd: start time"
        d.loc[ids, "view_note"] = note
    return d


def load(task: int) -> pd.DataFrame:
    same_attempt = EXAMPLE[:-1]
    names = [
        n
        for n in list_files()
        if parse_name(n)["task"] == task or Path(n).stem[:-1] == same_attempt
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(measure, [names[i :: WORKERS * 2] for i in range(WORKERS * 2)]))
    d = pd.DataFrame([r for p in parts for r in p])
    for c in ("static_phantom", "other_moves_more", "found"):
        d[c] = d[c].eq(True)
    d = d.sort_values(["task", "child", "attempt", "camera"]).reset_index(drop=True)
    d = pd.concat([cross_view(g) for _, g in d.groupby("task")])
    assert (d["file"] == EXAMPLE).sum() == 1
    return d


def add_flags(d: pd.DataFrame, u: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Flags for every file of d; the percentile cutoffs come from u (usable files of the task)."""
    cut = {k: float(u[c].quantile(0.99)) for k, c in P99.items()}
    d = d.copy()
    for k, c in P99.items():
        d[f"flag_{k}"] = (d[c] >= cut[k]) & (d[c] > 0)
    d["flag_phantom"] = d["static_phantom"] & (d["phantom_step"] < FROZEN_STEP)
    d["flag_views"] = d["view_odd"]
    d["flags"] = [
        " ".join(k for k in FLAGS if row[f"flag_{k}"]) for row in d.to_dict(orient="records")
    ]
    d["suspect"] = d["flags"] != ""
    return d, cut


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", type=int, choices=(1, 2, 3), default=3)
    task = ap.parse_args().task

    d = load(task)
    d, cut = add_flags(d, d[(d["task"] == task) & d["usable"]])
    ex = d[d["file"] == EXAMPLE].iloc[0]
    d = d[d["task"] == task].copy()
    u = d[d["usable"]]
    d["expert_label"] = d["label"].map(lambda k: LABELS[k])
    videos: dict[str, str] = {}
    for p in sorted((VIDEOS / str(task)).glob("*/*.mp4")):
        videos[p.stem.removeprefix("[SHANA]").strip()] = str(p)
    d["video"] = [videos.get(f, "") for f in d["file"]]
    d.loc[~d["usable"], "view_note"] = "not measured: under 30 frames, the model drops it"

    cols = ["file", "child", "attempt", "camera", "expert_label", "suspect", "flags", "n_frames"]
    cols += ["max_people", "max_step", "n_steps_over_1", "n_size_jumps", "static_phantom"]
    cols += ["phantom_share", "phantom_step", "phantom_size", "low_conf_share", "found", "start_s"]
    cols += ["view_note", *(f"flag_{k}" for k in FLAGS), "neck_x_range_px", "other_moves_more"]
    REPORTS.mkdir(exist_ok=True)
    table = d.assign(n=d[[f"flag_{k}" for k in FLAGS]].sum(axis=1))
    table = table.sort_values(["n", "file"], ascending=[False, True])
    stem = f"view_glitch_t{task}"
    table[[*cols, "video"]].round(5).to_csv(REPORTS / f"{stem}_{DATE}.csv", index=False)

    def split(x: pd.DataFrame) -> str:
        cam = " / ".join(f"{int((x['camera'] == c).sum()):>3}" for c in (1, 2, 3))
        lab = " / ".join(f"{int((x['label'] == k).sum()):>3}" for k in (0, 1, 2))
        return f"{len(x):>5}   {cam}   {lab}"

    def lost(gone: pd.Series) -> int:
        return int((gone | ~d["usable"]).groupby([d["child"], d["attempt"]]).all().sum())

    n_att = d.groupby(["child", "attempt"]).ngroups
    out = [
        f"Glitched camera views, group B task {task}. Counts are FILES (views) unless it says",
        "attempts. Distances in torso lengths of the picked child. Nothing was removed.",
        "",
        f"files {len(d)}, measured {len(u)}, under 30 frames (the model drops them): "
        + (", ".join(d.loc[~d["usable"], "file"]) or "none"),
        "",
        f"DISTRIBUTIONS, and {EXAMPLE} (files >= it = what a cutoff that catches it would flag)",
        f"  {'measure':<32}{'n':>6}{'median':>10}{'95th':>10}{'99th':>10}{'max':>10}{'example':>11}"
        f"{'files >=':>10}",
    ]
    ph = u[u["static_phantom"]]
    for c, name, src in (
        ("max_step", "1 max neck step", u),
        ("n_steps_over_1", "1 steps > 1.0", u),
        ("n_size_jumps", "2 size jumps > 40%", u),
        ("low_conf_share", "4 share of low-conf frames", u),
        ("phantom_share", "3 phantom: share of frames", ph),
        ("phantom_step", "3 phantom: median step", ph),
        ("phantom_size", "3 phantom: size / child", ph),
        ("neck_x_range_px", "(info) neck x range, px", u),
    ):
        x = src[c].astype(float).dropna()
        q = [x.median(), x.quantile(0.95), x.quantile(0.99), x.max(), float(ex[c])]
        out.append(
            f"  {name:<32}{len(x):>6}"
            + "".join(f"{v:>10.4f}" for v in q[:4])
            + f"{q[4]:>11.4f}{int((x >= q[4]).sum()):>10}"
        )
    below = ph.loc[ph["phantom_step"] < FROZEN_STEP, "phantom_step"]
    above = ph.loc[ph["phantom_step"] >= FROZEN_STEP, "phantom_step"]
    fired = ex["flags"] or "none"
    out += [
        f"  3 static phantom yes/no as asked (>= 50% of frames, step < {STATIC_STEP}): {len(ph)} yes;"
        f" example: {'yes' if ex['static_phantom'] else 'no'}",
        f"    steps just under / over the {FROZEN_STEP} cutoff: {below.max():.4f} / {above.min():.4f};"
        f" at or under the example's step: {int((ph['phantom_step'] <= ex['phantom_step']).sum())}",
        f"  5 cross-view, example: {ex['view_note']} (found {ex['found']}, start {ex['start_s']:.2f} s)",
        "",
        "CUTOFFS",
        f"  switch   steps > 1.0 torso: >= {cut['switch']:.4g} (99th percentile)",
        f"  size     size jumps: >= {cut['size']:.4g} (99th percentile)",
        f"  conf     share of low-confidence frames: >= {cut['conf']:.4f} (99th percentile)",
        f"  phantom  static phantom with median step < {FROZEN_STEP} (empty gap in task 3)",
        f"  views    the odd view out (found or not; start more than {START_TOL} s apart)",
        f"  flags that fire on {EXAMPLE}: {fired}",
        "",
        "SUSPECT FILES               total   cam 1/2/3         Bad/Good/Perfect",
    ]
    for k in FLAGS:
        out.append(f"  {k:<24}{split(d[d[f'flag_{k}']])}")
    out.append(f"  {'any flag (suspects)':<24}{split(d[d['suspect']])}")
    out.append(f"  {'all measured files':<24}{split(u)}")
    other = [f"flag_{k}" for k in FLAGS if k != "phantom"]
    out += [
        "",
        "CROSS-VIEW, attempts: "
        + ", ".join(
            f"{k} {v}"
            for k, v in u.drop_duplicates(["child", "attempt"])["view_note"].value_counts().items()
        ),
        "",
        f"ATTEMPTS that would lose ALL views (of {n_att}; under-30-frame files count as lost)",
        f"  every suspect removed:            {lost(d['suspect'])}",
        f"  same, without the phantom flag:   {lost(d[other].any(axis=1))}",
        "",
        "EXTRA, not a flag: an unpicked person covers more ground than the picked one",
        f"  {'other_moves_more':<24}{split(d[d['other_moves_more']])}",
        f"  movement found in {int(d.loc[d['other_moves_more'], 'found'].sum())} of them; "
        f"already suspects: {int(d.loc[d['other_moves_more'], 'suspect'].sum())}",
        "  " + ", ".join(d.loc[d["other_moves_more"], "file"]),
        "",
        f"missing videos: {int((d['video'] == '').sum())}",
    ]
    text = "\n".join(out)
    print(text)
    (REPORTS / f"{stem}_summary_{DATE}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
