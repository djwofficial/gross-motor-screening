"""EXPERIMENT (2026-12-19): active learning for "glitched" task 3 camera views, one round at a time.
Analysis only: removes nothing, changes no data, no expert label and no model of the app.

Human verdicts per view: fine / glitch (broken most of the clip) / p-start, p-mid, p-end (broken
only for a short part there). The videos the reviewer watched draw EVERY skeleton in the JSON, not
only the child that pick_child chooses. Verdicts live in reports/glitch_labels_t3.csv; a new round
adds its verdicts to VERDICTS below and the script appends them to that file.

Features (points as the model sees them: load_try -> picked child; distances in torso lengths):
  multi_share      share of frames with 2+ skeletons
  bad_share        share of "bad" frames, see bad frame
  low_conf_share, max_step, n_size_jumps, phantom_share (0 without a static phantom),
  other_moves_more: from scripts/experiments/task3_cleaning/view_glitch.py
  neck_x_range     view_glitch's neck_x_range_px / torso
  bone_off_share   share of frames with a thigh or shin more than 40% off its median in the file
  other_size       median torso of the other skeletons / child's torso (0 = nobody else)
  other_motion     median step of the other skeletons, nearest one in the frame before
  other_near       median of 1 / (1 + neck distance to the child); 0 = nobody else
Bad frame = another skeleton whose box of found joints overlaps the child's box or whose neck is
within 1 torso length, OR a neck step > 1.0, OR a thigh/shin changing by more than 40% of its median
since the frame before. The limits are view_glitch's own, not tuned on the verdicts.
Location = the third of the clip (start / mid / end) with the most bad frames.

Model: target any glitch vs fine, leave one CHILD out. Chosen by the lowest log loss, not by the
most right answers: step 3 needs graded probabilities, and a depth-2 tree only has up to 4 values
of P. Fitted on all verdicts for P(glitch).

From round 2 on (report_typed) every glitch has a type: person (extra or wrong person on or near the
child), pose (joints in an impossible place), other, unspecified. Glitch = the CHILD's skeleton is
disturbed. Two small logistic models, P(person) and P(pose); P(any) = 1 - (1-P(person))(1-P(pose)).
"other" counts as neither type; "unspecified" views train neither model; both count for "any".
Extra features, per frame on the picked child:
  pose_share       pose_bad = head (nose or neck) below every found knee; knee above hip or ankle
                   above knee outside the timeline's "air"; an arm or leg bone > 1.6x or < 0.5x its
                   file median; hips or shoulders swapping side for 1-3 frames; a joint moving > 0.5
                   torso lengths in a frame while the neck does not
  overlap_share    another skeleton's box overlaps the child's box
  far_share        another skeleton is there, but no box overlap and neck > 1 torso length away
  *_elsewhere      the highest bad_share / pose_share / low_conf_share of the attempt's other cameras

--final (report_final): refit on every verdict, choose a cutoff on P(any) and list the views that
filter 1 would drop: reason "glitch" (a verdict beats the model) and reason "outframe" (both ankles
found with score >= 0.3 in under 70% of the frames). Only a list: no data is removed.
"minor" = small glitch, body structure still OK: counts as keep, like fine.

--final --v2 (report_v2): the same model with other rules, compared with the list of --final:
  window     takeoff - 0.5 s to landing + 0.5 s of the first full jump of features.clues.timeline (the
             jump the clues measure); no jump found -> the whole clip
  glitch     verdict glitch, or no verdict and P(any) >= 0.6, or verdict p-start / p-mid / p-end
  partial    a p-* verdict or a glitch by the model is kept when its bad frames (bad frame or
             pose_bad) exist but none is inside the window; a "glitch" verdict is always dropped
  outframe   both ankles with score > 0.1 in under 70% of the window's frames

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/glitch_al.py --round 2
      .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/glitch_al.py --final [--v2]
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

sys.path.insert(0, str(Path(__file__).resolve().parent))

import view_glitch as vg  # noqa: E402  (also puts the repo root on sys.path)

from common import body25 as b  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try, parse_name, read_file  # noqa: E402
from features.clues import timeline  # noqa: E402
from model.train_rf import _task_arrays, load_table, make_forest  # noqa: E402

REPORTS = vg.REPORTS
LABEL_FILE = REPORTS / "glitch_labels_t3.csv"
CLUE_TABLE = vg.ROOT / "runs" / "clue_table.csv"
SEED = 113000163
DATES = {
    1: "2026-12-19",
    2: "2026-12-20",
    3: "2026-12-20",
}  # round -> date in its output file names
THIRDS = ("start", "mid", "end")
ARMS = (
    (b.R_SHOULDER, b.R_ELBOW),
    (b.R_ELBOW, b.R_WRIST),
    (b.L_SHOULDER, b.L_ELBOW),
    (b.L_ELBOW, b.L_WRIST),
)
BONES = ((b.R_HIP, b.R_KNEE), (b.R_KNEE, b.R_ANKLE), (b.L_HIP, b.L_KNEE), (b.L_KNEE, b.L_ANKLE))
NEAR = 1.0  # torso lengths
BUCKETS = (("unsure", 8), ("glitch", 6), ("fine", 6))
MAX_PER_CHILD = 2

WORDS = {"f": "fine", "n": "minor", "g": "glitch", "s": "p-start", "m": "p-mid", "e": "p-end"}
VERDICTS = {  # round -> attempt, then camera 1, 2, 3: verdict[:type]; "ggs" = three views, person
    1: """B113_GMS_3_1 ggg  B113_GMS_3_3 ggs  B113_GMS_3_4 ggm  B214_GMS_3_1 ggg  B214_GMS_3_2 ggs
          B214_GMS_3_3 ggg  B214_GMS_3_4 ggg  B236_GMS_3_1 fge  B237_GMS_3_2 ffg  B244_GMS_3_2 ggs
          B278_GMS_3_5 fgf  B299_GMS_3_1 ggf  B010_GMS_3_4 fff  B011_GMS_3_1 fff  B016_GMS_3_1 fff
          B024_GMS_3_4 fff  B024_GMS_3_5 fff  B025_GMS_3_4 mff  B029_GMS_3_1 fff  B031_GMS_3_2 fmf""",
    2: """B020_GMS_3_5 f f f   B211_GMS_3_2 e:pose e:pose e:pose   B227_GMS_3_1 f f f
          B307_GMS_3_3 f f f   B019_GMS_3_5 f f f   B317_GMS_3_1 s:unspecified f f
          B196_GMS_3_1 e:unspecified f f   B207_GMS_3_1 g:pose g:pose g:pose
          B026_GMS_3_5 f g:person g:person   B374_GMS_3_1 f f e:pose   B248_GMS_3_2 f f e:pose
          B159_GMS_3_2 f g:other g:person+pose   B222_GMS_3_2 f f g:pose
          B120_GMS_3_1 g:person f g:person   B109_GMS_3_1 f f f   B113_GMS_3_2 f f f
          B068_GMS_3_3 f f f   B111_GMS_3_2 g:person g:person g:person
          B064_GMS_3_1 f f g:person   B015_GMS_3_4 g:person f g:person""",
    3: """B126_GMS_3_2 n f g:person   B222_GMS_3_1 f f f   B011_GMS_3_4 f f f
          B225_GMS_3_4 f f f   B022_GMS_3_1 f g:person f   B020_GMS_3_4 n f f
          B225_GMS_3_2 f f n   B016_GMS_3_3 g:person f g:person   B174_GMS_3_1 f f f
          B012_GMS_3_3 f f n   B286_GMS_3_5 n f n   B063_GMS_3_1 s:person f f
          B033_GMS_3_1 f f f   B032_GMS_3_2 f f f   B198_GMS_3_4 g:person f f
          B013_GMS_3_6 f f e:pose   B174_GMS_3_3 f f f   B317_GMS_3_2 n f n
          B202_GMS_3_3 f f n:other   B068_GMS_3_2 g:unspecified f f""",
}
CORRECTIONS = {  # view -> (round it was corrected in, verdict, type)
    "B113_GMS_3_2_2": (3, "p-end", "person"),
    "B113_GMS_3_2_3": (3, "p-end", "person"),
}
KEEP = ("fine", "minor")
CUTOFFS = (0.4, 0.5, 0.6, 0.7)
MIN_PRECISION = 0.8
ANKLE_SCORE, MIN_VISIBLE = 0.3, 0.7
CUTOFF_V2, WINDOW_PAD = 0.6, 0.5  # P(any); seconds around the jump

FEATURES = {
    "multi_share": "share of frames with 2 or more skeletons",
    "bad_share": "share of bad frames (someone close to or over the child, or a tracking jump)",
    "low_conf_share": "share of frames where the child's joints are found with low confidence",
    "max_step": "biggest frame-to-frame jump of the child's neck",
    "bone_off_share": "share of frames where a thigh or shin has an odd length",
    "neck_x_range": "how far the child's neck travels sideways",
    "n_size_jumps": "number of sudden changes of the child's torso length",
    "phantom_share": "share of frames with the same nearly still other person",
    "other_moves_more": "another person covers more ground than the picked child",
    "other_size": "size of the other skeletons compared with the child",
    "other_motion": "how much the other skeletons move",
    "other_near": "how close the other skeletons are to the child",
}
FEW = list(FEATURES)[:6]

TYPED_WORDS = {
    "bad_share": FEATURES["bad_share"],
    "overlap_share": "share of frames where another skeleton's box overlaps the child's box",
    "far_share": "share of frames with another skeleton that is far from the child",
    "bad_elsewhere": "highest share of bad frames in the attempt's other cameras",
    "pose_share": "share of frames that break one of the pose rules",
    "low_conf_share": FEATURES["low_conf_share"],
    "pose_elsewhere": "highest pose-rule share in the attempt's other cameras",
    "low_conf_elsewhere": "highest low-confidence share in the attempt's other cameras",
}
TYPED = {  # type -> candidate feature sets; the lowest leave-one-child-out log loss is used
    "person": {"person": ["bad_share", "overlap_share", "far_share", "bad_elsewhere"]},
    "pose": {
        "pose rules only": ["pose_share", "pose_elsewhere"],
        "pose rules + low confidence": ["pose_share", "low_conf_share", "low_conf_elsewhere"],
    },
}
TYPED_BUCKETS = (("unsure", 6), ("pose", 5), ("person", 4), ("fine", 5))


def parse_verdicts(round_: int) -> list[dict]:
    rows: list[dict] = []
    text = VERDICTS[round_].split()
    starts = [i for i, w in enumerate(text) if "_GMS_" in w]
    for i, end in zip(starts, [*starts[1:], len(text)], strict=True):
        codes = text[i + 1 : end]
        if len(codes) == 1:  # round 1: three letters, every glitch is type person
            codes = [c if c == "f" else f"{c}:person" for c in codes[0]]
        for cam, code in zip((1, 2, 3), codes, strict=True):
            letter, _, kind = code.partition(":")
            assert letter == "n" or (letter == "f") == (kind == ""), code
            row = {"file": f"{text[i]}_{cam}", "child": text[i][:4], "verdict": WORDS[letter]}
            rows.append({**row, "round": round_, "type": kind})
    return rows


def verdict_table(round_: int) -> pd.DataFrame:
    """Every verdict up to this round, with the corrections made up to this round."""
    d = pd.DataFrame([row for k in VERDICTS if k <= round_ for row in parse_verdicts(k)])
    assert d["file"].is_unique, "a view has two verdicts"
    d["note"] = ""
    for file, (when, verdict, kind) in CORRECTIONS.items():
        if when <= round_:
            i = d.index[d["file"] == file][0]
            was = d.at[i, "verdict"] + (f"[{d.at[i, 'type']}]" if d.at[i, "type"] else "")
            d.loc[i, ["verdict", "type"]] = [verdict, kind]
            d.at[i, "note"] = f"corrected in round {when} (was {was})"
    return d


def save_verdicts(round_: int) -> pd.DataFrame:
    """Bring the file up to this round (never back); -> the verdicts as known in this round."""
    top = round_
    if LABEL_FILE.exists():
        old = pd.read_csv(LABEL_FILE, keep_default_na=False)
        if "type" not in old.columns:  # written in round 1, before the types
            old["type"] = np.where(old["verdict"] == "fine", "", "person")
        cols = ["file", "verdict", "type"]
        known = verdict_table(int(old["round"].max()))
        if not np.array_equal(old[cols].to_numpy(str), known[cols].to_numpy(str)):
            raise SystemExit(f"{LABEL_FILE.name} disagrees with VERDICTS; fix one of them by hand")
        top = max(top, int(old["round"].max()))
    REPORTS.mkdir(exist_ok=True)
    verdict_table(top).to_csv(LABEL_FILE, index=False)
    return verdict_table(round_)


# --- step 1: features ----------------------------------------------------------------------------


def box(person: np.ndarray) -> np.ndarray | None:
    xy = person[person[:, 2] > vg.MIN_SCORE, :2]
    return np.concatenate([xy.min(axis=0), xy.max(axis=0)]) if len(xy) else None


def overlap(a: np.ndarray | None, c: np.ndarray | None) -> bool:
    return a is not None and c is not None and bool((a[:2] < c[2:]).all() and (c[:2] < a[2:]).all())


def frame_features(frames: list[np.ndarray], p: np.ndarray) -> dict[str, float]:
    n, torso = len(frames), vg.torso_length(p)
    close, over, far = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    size, dist, motion = [], [], []
    before: list[np.ndarray] = []
    for i, (people, child) in enumerate(zip(frames, p, strict=True)):
        here, at = [], vg.anchor(child)
        for q in people:
            a = vg.anchor(q)
            if a is None or np.array_equal(q[:, :2], child[:, :2]):
                continue
            here.append(a)
            t = vg.torsos(q[None])
            if t.size:
                size.append(t[0] / torso)
            if before:
                motion.append(min(np.linalg.norm(a - o) for o in before) / torso)
            if at is not None:
                d = np.linalg.norm(a - at) / torso
                dist.append(d)
                hit = overlap(box(child), box(q))
                over[i] |= hit
                close[i] |= d <= NEAR or hit
                far[i] |= not (d <= NEAR or hit)
        before = here

    jump = np.zeros(n, bool)  # same step as view_glitch.steps, kept per frame
    seen = np.flatnonzero(vg.ok(p, b.NECK) | vg.ok(p, b.MID_HIP))
    for i, j in zip(seen, seen[1:], strict=False):
        jump[j] = (vg.steps(p[[i, j]]) / torso > vg.BIG_STEP).any()

    bone_off, bone_jump = np.zeros(n, bool), np.zeros(n, bool)
    for i, j in BONES:
        found = vg.ok(p, i) & vg.ok(p, j)
        if not found.any():
            continue
        length = np.where(found, np.linalg.norm(p[:, i, :2] - p[:, j, :2], axis=1), np.nan)
        rel = length / np.nanmedian(length)
        bone_off |= np.abs(rel - 1) > vg.SIZE_CHANGE  # NaN -> False
        bone_jump[1:] |= np.abs(np.diff(rel)) > vg.SIZE_CHANGE

    bad = close | jump | bone_jump
    thirds = [float(x.mean()) for x in np.array_split(bad, 3)]

    def med(x: list[float]) -> float:
        return float(np.median(x)) if x else 0.0

    return {
        "torso_px": torso,
        "ankle_visible": float((p[:, [b.R_ANKLE, b.L_ANKLE], 2] >= ANKLE_SCORE).all(1).mean()),
        "ankle_visible_01": float((p[:, [b.R_ANKLE, b.L_ANKLE], 2] > 0.1).all(1).mean()),
        "multi_share": float(np.mean([len(f) >= 2 for f in frames])),
        "bad_share": float(bad.mean()),
        "close_share": float(close.mean()),
        "overlap_share": float(over.mean()),
        "far_share": float((far & ~close).mean()),
        "jump_share": float(jump.mean()),
        "bone_jump_share": float(bone_jump.mean()),
        "bone_off_share": float(bone_off.mean()),
        "other_size": med(size),
        "other_motion": med(motion),
        "other_near": med([1 / (1 + d) for d in dist]),
        **{f"bad_{k}": v for k, v in zip(THIRDS, thirds, strict=True)},
        "bad_location": THIRDS[int(np.argmax(thirds))] if bad.any() else "none",
        "bad_mask": bad,
    }


def pose_features(p: np.ndarray, t: np.ndarray) -> dict[str, float | str]:
    """The pose rules of round 2 on the picked child, shares of frames and the worst third."""
    n, torso = len(p), vg.torso_length(p)
    found = vg.ok(p, np.arange(b.N_POINTS))
    x = np.where(found, p[..., 0], np.nan) / torso
    y = np.where(found, p[..., 1], np.nan) / torso  # pixels: y grows downwards
    air = np.zeros(n, bool)
    for e in timeline(3, p, t):
        if e["state"] == "air":
            air |= (t >= e["start_s"] - 1e-6) & (t <= e["end_s"] + 1e-6)

    knees = np.fmax(y[:, b.R_KNEE], y[:, b.L_KNEE])
    rules = {"head": np.fmax(y[:, b.NOSE], y[:, b.NECK]) > knees, "leg": np.zeros(n, bool)}
    for top, low in BONES:  # hip-knee and knee-ankle; NaN compares as False
        rules["leg"] |= ~air & (y[:, low] < y[:, top])

    rules["bone"] = np.zeros(n, bool)
    for i, j in (*BONES, *ARMS):
        length = np.hypot(x[:, i] - x[:, j], y[:, i] - y[:, j])
        if np.isfinite(length).any():
            rel = length / np.nanmedian(length)
            rules["bone"] |= (rel > 1.6) | (rel < 0.5)

    rules["swap"] = np.zeros(n, bool)
    for i, j in ((b.R_HIP, b.L_HIP), (b.R_SHOULDER, b.L_SHOULDER)):
        side = np.sign(x[:, i] - x[:, j])
        seen = np.flatnonzero(np.isfinite(side) & (side != 0))
        cuts = np.flatnonzero(np.diff(side[seen])) + 1
        for a, z in zip(cuts, cuts[1:], strict=False):  # a short run between two changes
            if z - a <= 3:
                rules["swap"][seen[a:z]] = True

    step = np.full((n, b.N_POINTS), np.nan)
    step[1:] = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0))
    rules["joint"] = (step > 0.5).any(axis=1) & (step[:, b.NECK] <= 0.5)

    bad = np.any(list(rules.values()), axis=0)
    thirds = [float(v.mean()) for v in np.array_split(bad, 3)]
    return {
        "pose_share": float(bad.mean()),
        **{f"pose_{k}": float(v.mean()) for k, v in rules.items()},
        "pose_location": THIRDS[int(np.argmax(thirds))] if bad.any() else "none",
        "pose_mask": bad,
    }


def window_features(
    p: np.ndarray, t: np.ndarray, person: np.ndarray, pose: np.ndarray
) -> dict[str, float | bool]:
    """The jump window, the ankles inside it, and whether the bad frames touch it."""
    events = timeline(3, p, t)
    jumps = [
        e
        for before, e, after in zip(events, events[1:], events[2:], strict=False)
        if e["state"] == "air"
        and before["state"] in ("before", "after")
        and after["state"] == "after"
    ]

    def inside(start: float, end: float) -> np.ndarray:
        return (t >= start - WINDOW_PAD - 1e-6) & (t <= end + WINDOW_PAD + 1e-6)

    win = wide = np.ones(len(t), bool)
    if jumps:
        win = inside(jumps[0]["start_s"], jumps[0]["end_s"])
        wide = inside(jumps[0]["start_s"], jumps[-1]["end_s"])
    ankles = vg.ok(p, np.array([b.R_ANKLE, b.L_ANKLE])).all(axis=1)
    return {
        "n_jumps": len(jumps),
        "window_start_s": float(t[win][0]),
        "window_end_s": float(t[win][-1]),
        "ankle_window": float(ankles[win].mean()),
        "ankle_window_wide": float(ankles[wide].mean()),
        **{
            f"{name}_{where}": bool(m.any())
            for name, mask in (("person", person), ("pose", pose))
            for where, m in (("somewhere", mask), ("in_window", mask & win))
        },
    }


def views(names: list[str]) -> list[dict]:
    rows = vg.measure(names)
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name, r in zip(names, rows, strict=True):
            if r["usable"]:
                tr = load_try(z, name)
                r.update(frame_features(read_file(z, name)[0], tr.points))
                r.update(pose_features(tr.points, tr.t))
                masks = r.pop("bad_mask"), r.pop("pose_mask")
                r.update(window_features(tr.points, tr.t, *masks))
    return rows


def load_views() -> pd.DataFrame:
    names = [n for n in list_files() if parse_name(n)["task"] == 3]
    with ProcessPoolExecutor(vg.WORKERS) as pool:
        parts = list(pool.map(views, [names[i :: vg.WORKERS * 4] for i in range(vg.WORKERS * 4)]))
    d = pd.DataFrame([r for p in parts for r in p]).sort_values("file").reset_index(drop=True)
    d["id"] = d["file"].str[:-2]
    d["other_moves_more"] = d["other_moves_more"].eq(True).astype(float)
    d["phantom_share"] = d["phantom_share"].fillna(0.0)
    d["neck_x_range"] = d["neck_x_range_px"] / d["torso_px"]
    for c in ("bad_share", "pose_share", "low_conf_share"):
        wide = d.pivot(index="id", columns="camera", values=c)
        rest = {cam: wide.drop(columns=cam).max(axis=1) for cam in wide}  # skips unmeasured views
        d[f"{c.removesuffix('_share')}_elsewhere"] = [
            rest[cam][i] for i, cam in zip(d["id"], d["camera"], strict=True)
        ]
    need = [*FEATURES, *TYPED_WORDS]
    assert np.isfinite(d.loc[d["usable"], need].to_numpy(float)).all()
    return d


# --- step 2: model -------------------------------------------------------------------------------


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression())


def tree():
    return DecisionTreeClassifier(max_depth=2, min_samples_leaf=3, random_state=0)


MODELS = {  # name -> (maker, features), fixed before looking at any score
    "logistic, 6 features": (logistic, FEW),
    "logistic, all 12 features": (logistic, list(FEATURES)),
    "tree depth 2, all 12 features": (tree, list(FEATURES)),
    "logistic, 2+ skeletons only": (logistic, ["multi_share"]),  # simplest reference
}


def leave_child_out(maker, x: np.ndarray, y: np.ndarray, child: np.ndarray) -> np.ndarray:
    p = np.zeros(len(y))
    for train, test in LeaveOneGroupOut().split(x, y, child):
        p[test] = maker().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return p


# --- step 3: pick --------------------------------------------------------------------------------


def pick(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """20 attempts from the table of one row per attempt (p_1, p_2, p_3); -> (picks, notes)."""
    rng = np.random.default_rng(SEED)
    p = d[["p_1", "p_2", "p_3"]]
    order = {  # sort value (low = first), and who really belongs in the bucket
        "unsure": ((p - 0.5).abs().min(axis=1), pd.Series(True, d.index)),
        "glitch": (1 - p.max(axis=1), p.max(axis=1) > 0.9),
        "fine": (p.max(axis=1), (p < 0.1).all(axis=1)),  # an unmeasured view (NaN) -> no
    }
    used: dict[str, int] = {}
    taken, notes = [], []
    for bucket, size in BUCKETS:
        value, member = order[bucket]
        shuffled = d.index[rng.permutation(len(d))]
        real = [i for i in shuffled if member[i]]
        rest = [i for i in shuffled if not member[i]]
        if bucket == "unsure":
            real = list(value[real].sort_values(kind="stable").index)
        if bucket == "fine":
            rest = [i for i in rest if p.loc[i].notna().all()]
        rest = list(value[rest].sort_values(kind="stable").index)
        n = 0
        for group, kind in ((real, "real"), (rest, "fill")):
            for i in group:
                child = d.at[i, "child"]
                if n == size or i in {t[0] for t in taken} or used.get(child, 0) == MAX_PER_CHILD:
                    continue
                taken.append((i, bucket if kind == "real" else f"{bucket} (filled)"))
                used[child] = used.get(child, 0) + 1
                n += 1
        filled = sum(1 for _, k in taken if k == f"{bucket} (filled)")
        pool = "every attempt ranked" if bucket == "unsure" else f"{int(member.sum())} qualify"
        notes.append(f"  {bucket:<8}{n} of {size} ({pool}; {filled} filled from the nearest P)")
    out = d.loc[[i for i, _ in taken]].assign(bucket=[k for _, k in taken])
    out = out.iloc[rng.permutation(len(out))]  # so the R number does not give the bucket away
    out.insert(0, "review_id", [f"R{i:02d}" for i in range(1, len(out) + 1)])
    return out, notes


# --- step 4: the app's forest on these views -----------------------------------------------------


def forest_errors() -> pd.DataFrame:
    table = load_table(CLUE_TABLE)
    x, y, child = _task_arrays(table, 3)
    pred = np.full(len(y), -1)
    for train, test in GroupKFold(n_splits=5).split(x, y, child):
        pred[test] = make_forest().fit(x[train], y[train]).predict(x[test])
    files = table.loc[table["task"] == 3, "file"].str.removesuffix(".json")
    return pd.DataFrame({"file": files.to_numpy(), "expert": y, "wrong": pred != y})


def rate(x: pd.DataFrame) -> str:
    return f"{int(x['wrong'].sum())} of {len(x)} wrong" + (
        f" ({100 * x['wrong'].mean():.0f}%)" if len(x) else ""
    )


# --- report --------------------------------------------------------------------------------------


def report_round1(a: argparse.Namespace) -> None:
    verdicts = save_verdicts(a.round)
    d = load_views().merge(verdicts[["file", "verdict"]], on="file", how="left", validate="1:1")
    assert d["verdict"].notna().sum() == len(verdicts), "a verdict has no task 3 file"
    lab = d[d["verdict"].notna()].reset_index(drop=True)
    assert lab["usable"].all()
    y = (lab["verdict"] != "fine").to_numpy(int)
    child = lab["child"].to_numpy()
    two = lab["child"].value_counts().index[:2]  # the children with the most verdicts

    out = [
        f"Glitched task 3 views, active learning round {a.round}. Nothing was removed or changed.",
        f"Verdicts: {len(lab)} views, {lab['child'].nunique()} children: "
        + ", ".join(f"{k} {v}" for k, v in lab["verdict"].value_counts().items()),
        "",
        "STEP 1 features (median over fine / glitch / partial views; all task 3 views)",
    ]
    kind = lab["verdict"].where(lab["verdict"].isin(["fine", "glitch"]), "partial")
    shown = [*FEATURES, "close_share", "jump_share", "bone_jump_share"]
    for f in shown:
        m = [lab.loc[kind == k, f].median() for k in ("fine", "glitch", "partial")]
        out.append(f"  {f:<18}" + "".join(f"{v:>8.3f}" for v in m) + f"   all {d[f].median():.3f}")

    out += ["", "STEP 2 any glitch vs fine, leave one child out"]
    probs, score = {}, {}
    others = ~np.isin(child, two)
    for name, (maker, cols) in MODELS.items():
        p = leave_child_out(maker, lab[cols].to_numpy(float), y, child)
        hit = (p > 0.5) == (y == 1)
        probs[name], score[name] = p, log_loss(y, p, labels=[0, 1])
        out.append(
            f"  {name:<31}right {hit.sum()} of {len(y)} ({100 * hit.mean():.0f}%), AUC "
            f"{roc_auc_score(y, p):.2f}, log loss {log_loss(y, p, labels=[0, 1]):.2f}; without "
            f"{two[0]} and {two[1]}: {hit[others].sum()} of {others.sum()}"
        )
    base = max(y.mean(), 1 - y.mean())
    out.append(
        f"  always the most common answer: {100 * base:.0f}%; without {two[0]} and {two[1]}: "
        f"{100 * max(y[others].mean(), 1 - y[others].mean()):.0f}%"
    )
    best = min(score, key=score.get)
    maker, cols = MODELS[best]
    p = probs[best]
    said = p > 0.5
    out += [
        f"  chosen: {best} (lowest log loss = best graded P; picked on the same "
        f"{len(y)} views, so its score is a little optimistic)",
        "                    said fine  said glitch",
        f"    verdict fine    {int((~said & (y == 0)).sum()):>9}{int((said & (y == 0)).sum()):>13}",
        f"    verdict glitch  {int((~said & (y == 1)).sum()):>9}{int((said & (y == 1)).sum()):>13}",
        "    wrong views: "
        + (
            ", ".join(
                f"{f} ({v}, P {q:.2f})"
                for f, v, q, s, t in zip(lab["file"], lab["verdict"], p, said, y, strict=True)
                if s != t
            )
            or "none"
        ),
    ]
    model = maker().fit(lab[cols].to_numpy(float), y)
    if maker is logistic:
        w = pd.Series(model[-1].coef_[0], cols)
        unit = "weight per standard deviation"
    else:
        w = pd.Series(model.feature_importances_, cols)
        unit = "importance"
        out += ["    " + line for line in export_text(model, feature_names=cols).splitlines()]
    out.append(f"  most important features ({unit}, fitted on all {len(y)}):")
    for f in w.abs().sort_values(ascending=False).index[:3]:
        if w[f]:
            out.append(f"    {w[f]:+.2f} {f}: {FEATURES[f]}")

    use = d["usable"]
    d.loc[use, "p_glitch"] = model.predict_proba(d.loc[use, cols].to_numpy(float))[:, 1]
    new = d[use & d["verdict"].isna()]
    every = list(FEATURES)
    t = tree().fit(lab[every].to_numpy(float), y)
    t_new = t.predict_proba(new[every].to_numpy(float))[:, 1] > 0.5
    m_new = new["p_glitch"].to_numpy() > 0.5
    out += [
        "  the tree fitted on all, for comparison:",
        *("    " + line for line in export_text(t, feature_names=every, decimals=3).splitlines()),
        f"    on the {len(new)} unlabelled views both say glitch {int((t_new & m_new).sum())}, only the "
        f"chosen model {int((m_new & ~t_new).sum())}, only the tree {int((t_new & ~m_new).sum())}",
    ]

    part = lab[(kind == "partial")]
    whole = lab[(kind == "glitch")]
    out += ["", f"  whole ({len(whole)}) vs partial ({len(part)}) by share of frames:"]
    for f in ("bad_share", "multi_share"):
        auc = roc_auc_score([1] * len(whole) + [0] * len(part), [*whole[f], *part[f]])
        w_hit, p_hit = int((whole[f] >= 0.5).sum()), int((part[f] < 0.5).sum())
        out.append(
            f"    {f:<12} cut at half the clip: whole {w_hit} of {len(whole)}, partial {p_hit} of "
            f"{len(part)} right; AUC {auc:.2f}; partial values "
            + " ".join(f"{v:.2f}" for v in sorted(part[f]))
        )
    want = part["verdict"].str.removeprefix("p-")
    out.append(
        f"  where (third with the most bad frames): {int((want == part['bad_location']).sum())} of "
        f"{len(part)} right (guessing: 1 in 3)"
    )
    for _, r in part.iterrows():
        cells = " / ".join(f"{r[f'bad_{k}']:.2f}" for k in THIRDS)
        out.append(
            f"    {r['file']}: {r['verdict']}, bad frames start / mid / end {cells}"
            f" -> {r['bad_location']}"
        )

    hist = np.histogram(new["p_glitch"], bins=[0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])[0]
    out += [
        "",
        f"  P(glitch) of the {len(new)} unlabelled views (not measured: "
        f"{', '.join(d.loc[~use, 'file'])}, under 30 frames):",
        "    <0.1 / 0.1-0.3 / 0.3-0.5 / 0.5-0.7 / 0.7-0.9 / >0.9: " + " / ".join(map(str, hist)),
    ]

    wide = d.pivot(index=["id", "child"], columns="camera", values="p_glitch")
    wide = wide.add_prefix("p_").reset_index()
    labelled = set(lab["id"])
    pool = wide[~wide["id"].isin(labelled)].reset_index(drop=True)
    picks, notes = pick(pool)
    videos = {p.stem.removeprefix("[SHANA]").strip(): str(p) for p in vg.VIDEOS.glob("3/*/*.mp4")}
    for c in (1, 2, 3):
        picks[f"video_cam{c}"] = [videos[f"{i}_{c}"] for i in picks["id"]]
    out += [
        "",
        f"STEP 3 picks for the next review, from {len(pool)} unlabelled attempts, seed {SEED},",
        f"  at most {MAX_PER_CHILD} per child ({picks['child'].nunique()} children). Filled in this "
        "order; R numbers are shuffled.",
        *notes,
    ]

    e = d[use].merge(forest_errors(), on="file", validate="1:1")
    assert len(e) == use.sum()
    assert (e["expert"] == e["label"]).all()
    v = e["verdict"].fillna("")
    hi, lo = e[e["p_glitch"] > 0.5], e[e["p_glitch"] <= 0.5]
    out += [
        "",
        "STEP 4 score forest of the app, out-of-fold (model/train_rf.py folds, runs/clue_table.csv)",
        f"  all views:                {rate(e)}",
        f"  verdict glitch / partial: {rate(e[~v.isin(['', 'fine'])])}",
        f"  verdict fine:             {rate(e[v == 'fine'])}",
        f"  P(glitch) > 0.5:          {rate(hi)}",
        f"  P(glitch) <= 0.5:         {rate(lo)}",
        "  same split inside each expert label (the labels differ in how hard they are):",
    ]
    for k, name in enumerate(vg.LABELS):
        out.append(
            f"    {name:<8} P > 0.5: {rate(hi[hi['expert'] == k])}; "
            f"P <= 0.5: {rate(lo[lo['expert'] == k])}"
        )

    stem = f"glitch_al_r{a.round}"
    d["labelled"] = np.where(d["verdict"].notna(), "yes", "no")
    table = ["file", "child", "attempt", "camera", "p_glitch", "bad_share", "bad_location"]
    d[[*table, "labelled"]].round(4).to_csv(
        REPORTS / f"{stem}_predictions_{a.date}.csv", index=False
    )
    key = ["review_id", "id", "bucket", "p_1", "p_2", "p_3"]
    key += [f"video_cam{c}" for c in (1, 2, 3)]
    picks[key].rename(columns={"id": "attempt"}).round(4).to_csv(
        REPORTS / f"{stem}_review_key_{a.date}.csv", index=False
    )
    text = "\n".join(out)
    print(text)
    (REPORTS / f"{stem}_summary_{a.date}.txt").write_text(text + "\n", encoding="utf-8")


# --- round 2 and later ---------------------------------------------------------------------------


def auc(y: np.ndarray, p: np.ndarray) -> str:
    return f"{roc_auc_score(y, p):.2f}" if 0 < np.sum(y) < len(y) else "-"


def bins(y: np.ndarray, p: np.ndarray, name: str) -> list[str]:
    """P-bin table: how many views per bin and how many of them are really glitched."""
    out = [f"    {name:<26}" + "".join(f"{f'{k / 5:.1f}-{(k + 1) / 5:.1f}':>12}" for k in range(5))]
    which = np.minimum((np.asarray(p) * 5).astype(int), 4)
    cells = [(int(np.sum(y[which == k])), int((which == k).sum())) for k in range(5)]
    out.append(
        f"    {'glitched / views':<26}"
        + "".join(f"{f'{a}/{n}' + (f' {100 * a / n:.0f}%' if n else ''):>12}" for a, n in cells)
    )
    return out


def typed_oof(d: pd.DataFrame, cols: list[str], y: np.ndarray, train_ok: np.ndarray) -> np.ndarray:
    """Leave one child out for every labelled view; only rows in train_ok are trained on."""
    x, child, p = d[cols].to_numpy(float), d["child"].to_numpy(), np.zeros(len(d))
    for c in np.unique(child):
        train = (child != c) & train_ok
        p[child == c] = logistic().fit(x[train], y[train]).predict_proba(x[child == c])[:, 1]
    return p


def pick_typed(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """20 attempts by rank; d has one row per attempt with any_1..3, person_1..3, pose_1..3."""
    rng = np.random.default_rng(SEED)
    d = d.iloc[rng.permutation(len(d))]  # ties in random order
    p = {k: d[[f"{k}_{c}" for c in (1, 2, 3)]] for k in ("any", "person", "pose")}
    value = {  # low = first
        "unsure": (p["any"] - 0.5).abs().min(axis=1),
        "pose": -p["pose"].max(axis=1),
        "person": -p["person"].max(axis=1),
        "fine": p["any"].max(axis=1).where(p["any"].notna().all(axis=1)),
    }
    used: dict[str, int] = {}
    taken: dict[int, str] = {}
    notes = []
    for bucket, size in TYPED_BUCKETS:
        mine: list[int] = []
        for i in value[bucket].dropna().sort_values(kind="stable").index:
            child = d.at[i, "child"]
            if len(mine) < size and i not in taken and used.get(child, 0) < MAX_PER_CHILD:
                taken[i] = bucket
                used[child] = used.get(child, 0) + 1
                mine.append(i)
        key = {"unsure": "any", "fine": "any"}.get(bucket, bucket)
        top = p[key].loc[mine].max(axis=1)
        what = f"highest P({key}) of their views {top.min():.2f} to {top.max():.2f}"
        if bucket == "unsure":
            near = value[bucket][mine]
            what = f"a view within {near.max():.3f} of P(any) = 0.5"
        notes.append(f"  {bucket:<7}{len(mine)} of {size}: {what}")
    out = d.loc[list(taken)].assign(bucket=list(taken.values()))
    out = out.iloc[rng.permutation(len(out))]  # so the R number does not give the bucket away
    out.insert(0, "review_id", [f"R{i:02d}" for i in range(1, len(out) + 1)])
    return out, notes


def report_typed(a: argparse.Namespace) -> None:
    verdicts = save_verdicts(a.round)
    d = load_views().merge(
        verdicts[["file", "verdict", "type", "round"]], on="file", how="left", validate="1:1"
    )
    assert d["verdict"].notna().sum() == len(verdicts), "a verdict has no task 3 file"
    lab = d[d["verdict"].notna()].reset_index(drop=True)
    assert lab["usable"].all()
    drop = ~lab["verdict"].isin(KEEP)
    y = {
        "any": drop.to_numpy(int),
        "person": (drop & lab["type"].str.contains("person")).to_numpy(int),
        "pose": (drop & lab["type"].str.contains("pose")).to_numpy(int),
    }
    known = (lab["type"] != "unspecified").to_numpy()
    out = [
        f"Glitched task 3 views, active learning round {a.round}. Nothing was removed or changed.",
        f"Verdicts: {len(lab)} views, {lab['child'].nunique()} children, {y['any'].sum()} glitched "
        f"({100 * y['any'].mean():.0f}%); types: "
        + ", ".join(f"{k} {v}" for k, v in lab.loc[y["any"] == 1, "type"].value_counts().items()),
    ]

    # step 0
    prev = sorted(REPORTS.glob(f"glitch_al_r{a.round - 1}_predictions_*.csv"))[-1]
    old = pd.read_csv(prev)
    col = "p_any" if "p_any" in old.columns else "p_glitch"
    now = lab[lab["round"] == a.round].merge(old[["file", col]], on="file", validate="1:1")
    ny, np_ = (~now["verdict"].isin(KEEP)).to_numpy(int), now[col].to_numpy()
    person = now["verdict"].isin(KEEP) | now["type"].str.contains("person")
    out += [
        "",
        f"STEP 0 the round {a.round - 1} model on the {len(now)} new views ({prev.name}, no refit)",
        "  the views were picked by that model (unsure, high, low), so this is no random sample",
        f"  all glitches: AUC {auc(ny, np_)}, right at P 0.5: {int(((np_ > 0.5) == ny).sum())} of "
        f"{len(ny)}",
        *bins(ny, np_, "P of the old model"),
        f"  type person only (other glitches left out): AUC {auc(ny[person], np_[person])}",
        *bins(ny[person], np_[person], "P of the old model"),
    ]
    att = now.assign(y=ny).groupby("id").agg(p=(col, "max"), y=("y", "max"))
    out += [
        f"  per attempt, highest P of 3 cameras vs any camera glitched: AUC {auc(att['y'], att['p'])},"
        f" right at P 0.5: {int(((att['p'] > 0.5) == att['y']).sum())} of {len(att)}",
        *bins(att["y"].to_numpy(), att["p"].to_numpy(), "attempts"),
    ]

    # step 1
    groups = {
        "fine": y["any"] == 0,
        "person": y["person"] == 1,
        "pose": y["pose"] == 1,
        "all": None,
    }
    out += [
        "",
        "STEP 1 features, mean over views",
        f"  {'':<20}" + "".join(f"{k:>9}" for k in groups),
    ]
    rules = ["pose_head", "pose_leg", "pose_bone", "pose_swap", "pose_joint"]
    for f in [*TYPED_WORDS, *rules]:
        m = [(d if g is None else lab[g])[f].mean() for g in groups.values()]
        out.append(f"  {f:<20}" + "".join(f"{v:>9.3f}" for v in m))
    pose_part = lab[(y["pose"] == 1) & lab["verdict"].str.startswith("p-")]
    where = pose_part["verdict"].str.removeprefix("p-") == pose_part["pose_location"]
    out.append(
        f"  worst third by the pose rules matches your start/mid/end: {int(where.sum())} of "
        f"{len(where)} partial pose views"
    )

    # step 2
    out += ["", "STEP 2 two logistic models, leave one child out"]
    oof, fitted = {}, {}
    for kind, sets in TYPED.items():
        tried = {k: typed_oof(lab, cols, y[kind], known) for k, cols in sets.items()}
        loss = {k: log_loss(y[kind][known], p[known], labels=[0, 1]) for k, p in tried.items()}
        best = min(loss, key=loss.get)
        yk = y[kind][known]
        out.append(
            f"  P({kind}): {yk.sum()} of {len(yk)} views, "
            f"{lab.loc[y[kind] == 1, 'child'].nunique()} children"
        )
        for k, p in tried.items():
            said = p[known] > 0.5
            out.append(
                f"    {k + (' (used)' if k == best and len(tried) > 1 else ''):<37}right "
                f"{int((said == yk).sum())} of {len(yk)} ({100 * (said == yk).mean():.0f}%), "
                f"caught {int((said & (yk == 1)).sum())} of {yk.sum()}, false alarms "
                f"{int((said & (yk == 0)).sum())}, AUC {auc(yk, p[known])}, log loss {loss[k]:.2f}"
            )
        out.append(
            f"    {'always no':<37}right {int((yk == 0).sum())} of {len(yk)} "
            f"({100 * (yk == 0).mean():.0f}%)"
        )
        oof[kind] = tried[best]
        out += bins(yk, oof[kind][known], f"P({kind})")
        cols = sets[best]
        model = logistic().fit(lab.loc[known, cols].to_numpy(float), yk)
        fitted[kind] = (model, cols)
        w = pd.Series(model[-1].coef_[0], cols)
        out.append("    features (weight per standard deviation, fitted on all):")
        out += [
            f"      {w[f]:+.2f} {f}: {TYPED_WORDS[f]}"
            for f in w.abs().sort_values(ascending=False).index
        ]
    p = 1 - (1 - oof["person"]) * (1 - oof["pose"])
    said, ya = p > 0.5, y["any"]
    out += [
        f"  P(any) on all {len(ya)} views: right {int((said == ya).sum())} "
        f"({100 * (said == ya).mean():.0f}%), caught {int((said & (ya == 1)).sum())} of {ya.sum()}, "
        f"false alarms {int((said & (ya == 0)).sum())} of {int((ya == 0).sum())}, AUC {auc(ya, p)}, "
        f"log loss {log_loss(ya, np.clip(p, 1e-6, 1 - 1e-6)):.2f}; always fine: "
        f"{100 * (ya == 0).mean():.0f}%",
        *bins(ya, p, "P(any)"),
        "    still wrong:",
    ]
    for i in np.flatnonzero(said != ya):
        r = lab.iloc[i]
        kind = f" [{r['type']}]" if r["type"] else ""
        out.append(
            f"      {r['file']}: {r['verdict']}{kind}, P(person) {oof['person'][i]:.2f}, "
            f"P(pose) {oof['pose'][i]:.2f}"
        )

    use = d["usable"]
    for kind, (model, cols) in fitted.items():
        d.loc[use, f"p_{kind}"] = model.predict_proba(d.loc[use, cols].to_numpy(float))[:, 1]
    d["p_any"] = 1 - (1 - d["p_person"]) * (1 - d["p_pose"])
    allp = d.loc[use, "p_any"]
    rest = d[use & d["verdict"].isna()].merge(old[["file", col]], on="file", validate="1:1")
    k_old = np.minimum((rest[col] * 5).astype(int), 4)
    k_new = np.minimum((np_ * 5).astype(int), 4)
    rate_old = {k: ny[k_new == k].mean() if (k_new == k).any() else np.nan for k in range(5)}
    guess = float(np.nansum([rate_old[k] * (k_old == k).sum() for k in range(5)]))
    out += [
        "",
        "  calibration over all task 3",
        f"    labelled views glitched: {100 * ya.mean():.0f}%",
        f"    all {len(allp)} measured views: P(any) > 0.5 in {int((allp > 0.5).sum())} "
        f"({100 * (allp > 0.5).mean():.0f}%), P(person) > 0.5 in {int((d['p_person'] > 0.5).sum())}, "
        f"P(pose) > 0.5 in {int((d['p_pose'] > 0.5).sum())}; mean P(any) {allp.mean():.2f}, lowest "
        f"{allp.min():.2f}",
        f"    rough guess of glitched views among the {len(rest)} unlabelled: {guess:.0f} "
        f"({100 * guess / len(rest):.0f}%) = step 0's share per old-P bin times the views in that bin;",
        f"    the model's P(any) adds up to {rest['p_any'].sum():.0f} there and flags "
        f"{int((rest['p_any'] > 0.5).sum())}",
    ]

    # step 3
    wide = [
        d.pivot(index=["id", "child"], columns="camera", values=f"p_{k}").add_prefix(f"{k}_")
        for k in ("any", "person", "pose")
    ]
    pool = pd.concat(wide, axis=1).reset_index()
    pool = pool[~pool["id"].isin(set(lab["id"]))].reset_index(drop=True)
    picks, notes = pick_typed(pool)
    videos = {p.stem.removeprefix("[SHANA]").strip(): str(p) for p in vg.VIDEOS.glob("3/*/*.mp4")}
    for c in (1, 2, 3):
        picks[f"video_cam{c}"] = [videos[f"{i}_{c}"] for i in picks["id"]]
    out += [
        "",
        f"STEP 3 picks for the next review, from {len(pool)} unlabelled attempts, seed {SEED},",
        f"  at most {MAX_PER_CHILD} per child ({picks['child'].nunique()} children), in this order; "
        "R numbers are shuffled.",
        *notes,
    ]

    # step 4
    e = d[use].merge(forest_errors(), on="file", validate="1:1")
    assert len(e) == use.sum() and (e["expert"] == e["label"]).all()
    v = e["verdict"].fillna("")
    kinds = e["type"].fillna("")
    pairs = {
        "your glitch (any type)": ~v.isin(["", *KEEP]),
        "  of these person": kinds.str.contains("person"),
        "  of these pose": kinds.str.contains("pose"),
        "your fine": v.isin(KEEP),
        "P(any) > 0.5": e["p_any"] > 0.5,
        "P(any) <= 0.5": e["p_any"] <= 0.5,
    }
    out += [
        "",
        "STEP 4 score forest of the app, out-of-fold (model/train_rf.py folds, runs/clue_table.csv)",
        f"  {'':<26}{'all':<24}" + "".join(f"{k:<24}" for k in vg.LABELS),
    ]
    for name, m in {"all views": v == v, **pairs}.items():
        cells = [e[m], *(e[m & (e["expert"] == k)] for k in (0, 1, 2))]
        out.append(f"  {name:<26}" + "".join(f"{rate(c):<24}" for c in cells))

    stem = f"glitch_al_r{a.round}"
    d["labelled"] = np.where(d["verdict"].notna(), "yes", "no")
    table = ["file", "child", "attempt", "camera", "p_person", "p_pose", "p_any", "bad_share"]
    table += ["bad_location", "pose_share", "pose_location", "low_conf_share", "labelled"]
    d[table].round(4).to_csv(REPORTS / f"{stem}_predictions_{a.date}.csv", index=False)
    key = ["review_id", "id", "bucket", *(f"any_{c}" for c in (1, 2, 3))]
    key += [f"video_cam{c}" for c in (1, 2, 3)]
    names = {"id": "attempt", **{f"any_{c}": f"p_any_{c}" for c in (1, 2, 3)}}
    picks[key].rename(columns=names).round(4).to_csv(
        REPORTS / f"{stem}_review_key_{a.date}.csv", index=False
    )
    text = "\n".join(out)
    print(text)
    (REPORTS / f"{stem}_summary_{a.date}.txt").write_text(text + "\n", encoding="utf-8")


# --- the final list of filter 1 ------------------------------------------------------------------


def glitch_share(
    p: np.ndarray, y: np.ndarray, child: np.ndarray, rest: np.ndarray
) -> tuple[float, float, float]:
    """Estimated drops among the unlabelled views: the labelled share per P bin times the unlabelled
    views in that bin; -> (estimate, 2.5%, 97.5%), the range from drawing the children 2000 times."""
    edges = [0, 0.1, 0.2, 0.4, 0.6, 1.01]
    k, n = np.digitize(p, edges) - 1, np.histogram(rest, edges)[0]
    kids = np.unique(child)
    hit = np.array([np.bincount(k[child == c], y[child == c], 5) for c in kids])
    seen = np.array([np.bincount(k[child == c], minlength=5) for c in kids])

    def total(rows: np.ndarray) -> float:
        h, s = hit[rows].sum(axis=0), seen[rows].sum(axis=0)
        return float(np.sum(n * np.where(s > 0, h / np.maximum(s, 1), y.mean())))

    rng = np.random.default_rng(SEED)
    draws = [total(rng.integers(len(kids), size=len(kids))) for _ in range(2000)]
    return total(np.arange(len(kids))), *np.percentile(draws, [2.5, 97.5])


def report_final(a: argparse.Namespace) -> None:
    verdicts = save_verdicts(a.round)
    d = load_views().merge(
        verdicts[["file", "verdict", "type", "round"]], on="file", how="left", validate="1:1"
    )
    use = d["usable"]
    lab = d[d["verdict"].notna()].reset_index(drop=True)
    assert len(lab) == len(verdicts) and lab["usable"].all()
    drop = ~lab["verdict"].isin(KEEP)
    y = {
        "any": drop.to_numpy(int),
        "person": (drop & lab["type"].str.contains("person")).to_numpy(int),
        "pose": (drop & lab["type"].str.contains("pose")).to_numpy(int),
    }
    ya = y["any"]
    known = ~(drop & (lab["type"] == "unspecified")).to_numpy()
    n = lab["verdict"].value_counts()
    out = [
        "Filter 1 of task 3: views to drop (glitched or feet out of frame). A list only, nothing was",
        "removed or changed.",
        f"Verdicts: {len(lab)} views, {lab['child'].nunique()} children: {ya.sum()} drop "
        f"(glitch {n['glitch']}, partial {ya.sum() - n['glitch']}), {len(lab) - ya.sum()} keep "
        f"(fine {n['fine']}, minor {n['minor']}); corrected: {', '.join(CORRECTIONS)}",
    ]

    # step 0
    prev = sorted(REPORTS.glob(f"glitch_al_r{a.round - 1}_predictions_*.csv"))[-1]
    old = pd.read_csv(prev)[["file", "p_any"]]
    now = lab[lab["round"] == a.round].merge(old, on="file", validate="1:1")
    ny, np_ = (~now["verdict"].isin(KEEP)).to_numpy(int), now["p_any"].to_numpy()
    k = np.minimum((np_ * 5).astype(int), 4)
    group = np.where(ny == 1, "glitch or partial", now["verdict"])
    out += [
        "",
        f"STEP 0 the round {a.round - 1} model on the {len(now)} round {a.round} views "
        f"({prev.name}, no refit)",
        f"  drop vs keep: AUC {auc(ny, np_)}; {ny.sum()} drops",
        f"    {'P(any)':<20}" + "".join(f"{f'{i / 5:.1f}-{(i + 1) / 5:.1f}':>9}" for i in range(5)),
    ]
    for g in ("glitch or partial", "minor", "fine"):
        cells = [int(((group == g) & (k == i)).sum()) for i in range(5)]
        out.append(f"    {g:<20}" + "".join(f"{v:>9}" for v in cells))

    # step 1: the round 2 models, no new choice
    sets = {
        "person": TYPED["person"]["person"],
        "pose": TYPED["pose"]["pose rules + low confidence"],
    }
    oof = {}
    out += ["", f"STEP 1 final model, all {len(lab)} views, leave one child out"]
    for kind, cols in sets.items():
        oof[kind] = typed_oof(lab, cols, y[kind], known)
        p, yk = oof[kind][known], y[kind][known]
        said = p >= 0.5
        out.append(
            f"  P({kind}): right {int((said == yk).sum())} of {len(yk)} "
            f"({100 * (said == yk).mean():.0f}%; always no {100 * (yk == 0).mean():.0f}%), caught "
            f"{int((said & (yk == 1)).sum())} of {yk.sum()}, false alarms "
            f"{int((said & (yk == 0)).sum())}, AUC {auc(yk, p)}"
        )
        model = logistic().fit(lab.loc[known, cols].to_numpy(float), yk)
        out.append(
            "    weights: "
            + ", ".join(f"{c} {w:+.2f}" for c, w in zip(cols, model[-1].coef_[0], strict=True))
        )
        d.loc[use, f"p_{kind}"] = model.predict_proba(d.loc[use, cols].to_numpy(float))[:, 1]
    d["p_any"] = 1 - (1 - d["p_person"]) * (1 - d["p_pose"])
    p = 1 - (1 - oof["person"]) * (1 - oof["pose"])
    said = p >= 0.5
    out += [
        f"  P(any), drop vs keep: right {int((said == ya).sum())} of {len(ya)} "
        f"({100 * (said == ya).mean():.0f}%; always keep {100 * (ya == 0).mean():.0f}%), AUC "
        f"{auc(ya, p)}",
        *bins(ya, p, "P(any)"),
        "",
        "  cutoffs on P(any), out-of-fold on the labelled views; right part: the old model on the",
        f"  round {a.round} views only (never used to fit it)",
        f"    {'cutoff':<8}{'dropped':>8}{'true':>6}{'precision':>11}{'recall':>8}"
        f"   |{'dropped':>8}{'true':>6}{'precision':>11}{'recall':>8}",
    ]
    precision = {}
    for c in CUTOFFS:
        cells = ""
        for q, t in ((p, ya), (np_, ny)):
            m = q >= c
            hit = int((m & (t == 1)).sum())
            prec = hit / m.sum() if m.any() else float("nan")
            precision.setdefault(c, prec)  # the first pair: out-of-fold
            cells += f"{int(m.sum()):>8}{hit:>6}{prec:>11.2f}{hit / t.sum():>8.2f}   |"
        out.append(f"    {c:<8}{cells.removesuffix('   |')}")
    good = [c for c in CUTOFFS if precision[c] >= MIN_PRECISION]
    cut = good[0] if good else max(precision, key=precision.get)
    out.append(
        f"  chosen: {cut} = the lowest cutoff with precision >= {MIN_PRECISION} (a lower cutoff "
        "catches more)"
        if good
        else f"  NO cutoff reaches precision {MIN_PRECISION}; using the most precise, {cut}"
    )
    two = lab.loc[drop, "child"].value_counts().index[:2]  # the children with the most drops
    m = (p >= cut) & ~lab["child"].isin(two).to_numpy()
    out.append(
        f"  caution: without {two[0]} and {two[1]}, the children with the most drops, precision at "
        f"{cut} is {int(ya[m].sum())} of {int(m.sum())} ({ya[m].mean():.2f})"
    )
    said = p >= cut
    out.append(f"  still wrong at {cut} ({int((said != ya).sum())}):")
    for i in np.flatnonzero(said != ya):
        v = lab.iloc[i]
        kind = f" [{v['type']}]" if v["type"] else ""
        out.append(
            f"    {v['file']}: {v['verdict']}{kind}, P(person) {oof['person'][i]:.2f}, "
            f"P(pose) {oof['pose'][i]:.2f}, P(any) {p[i]:.2f}"
        )

    # step 2
    mine = d["verdict"].notna()
    by_model = use & ~mine & (d["p_any"] >= cut)
    by_me = mine & ~d["verdict"].isin(KEEP)
    d["glitch"] = by_model | by_me
    d["outframe"] = use & (d["ankle_visible"] < MIN_VISIBLE)
    loose = use & (d["ankle_visible_01"] < MIN_VISIBLE)
    d["reason"] = np.select(
        [d["glitch"] & d["outframe"], d["glitch"], d["outframe"]],
        ["both", "glitch", "outframe"],
        "",
    )
    gone = d["reason"] != ""

    def split(m: pd.Series) -> str:
        cells = [int((m & (d["camera"] == c)).sum()) for c in (1, 2, 3)]
        cells += [int((m & (d["label"] == q)).sum()) for q in (0, 1, 2)]
        return f"{int(m.sum()):>7}   " + "".join(f"{v:>6}" for v in cells)

    out += [
        "",
        f"STEP 2 filter 1 on all {len(d)} task 3 views (glitch: P(any) >= {cut} or your verdict; "
        f"outframe: both",
        f"  ankles with score >= {ANKLE_SCORE} in under {100 * MIN_VISIBLE:.0f}% of the frames)",
        f"  {'':<26}{'total':>7}   {'cam1':>6}{'cam2':>6}{'cam3':>6}" + f"{'Bad':>6}{'Good':>6}"
        f"{'Perf.':>6}",
    ]
    for name, m in (
        ("glitch only", d["reason"] == "glitch"),
        ("outframe only", d["reason"] == "outframe"),
        ("both", d["reason"] == "both"),
        ("DROPPED", gone),
        ("all measured views", use),
        ("glitch by your verdict", by_me),
        ("glitch by the model", by_model),
    ):
        out.append(f"  {name:<26}{split(m)}")
    share = [gone[use & (d["label"] == q)].mean() for q in (0, 1, 2)]
    out.append(
        f"  dropped share {100 * gone[use].mean():.0f}%; per expert label "
        + ", ".join(f"{k} {100 * v:.0f}%" for k, v in zip(vg.LABELS, share, strict=True))
    )
    kept_mine = mine & d["verdict"].isin(KEEP)
    out += [
        f"  views you called fine or minor that go anyway as outframe: {int((kept_mine & gone).sum())}",
        f"  outframe with ankle score > 0.1, the rule t3_suspects.py really uses: {int(loose.sum())} "
        f"views instead of {int(d['outframe'].sum())}; dropped in total would be "
        f"{int((d['glitch'] | loose).sum())} instead of {int(gone.sum())}",
        "  under 30 frames, not measured and not in the list (the model already leaves them out): "
        + ", ".join(d.loc[~use, "file"]),
    ]
    lost = gone.groupby(d["id"]).sum()
    left = (use & ~gone).groupby(d["id"]).sum()
    label = d.groupby("id")["label"].first()
    out.append(f"  attempts ({len(lost)}) that lose")
    for q in (0, 1, 2, 3):
        m = lost == q
        cells = " / ".join(str(int((m & (label == x)).sum())) for x in (0, 1, 2))
        out.append(f"    {q} views: {int(m.sum()):>4}   (Bad / Good / Perfect {cells})")
    out.append(
        f"    no view left, counting the two short files: {int((left == 0).sum())}; children with no "
        f"view left: {int((~(use & ~gone).groupby(d['child']).any()).sum())}"
    )
    rest = d.loc[use & ~mine, "p_any"].to_numpy()
    est, lo, hi = glitch_share(p, ya, lab["child"].to_numpy(), rest)
    total, base = int(use.sum()), int(ya.sum())
    out += [
        "",
        f"  estimated glitched (glitch or partial) views in all {total}: about "
        f"{base + est:.0f} ({100 * (base + est) / total:.0f}%), rough range {base + lo:.0f} to "
        f"{base + hi:.0f} ({100 * (base + lo) / total:.0f}% to {100 * (base + hi) / total:.0f}%)",
        f"    = {base} you marked + for the {len(rest)} unlabelled views the share of drops among your",
        "    verdicts in the same P(any) bin; range = 95% when the children are redrawn. The reviewed",
        "    attempts were not picked at random, which the range does not cover.",
        f"    the filter lists {int(d['glitch'].sum())} for glitch",
    ]

    d["expert_label"] = d["label"].map(lambda q: vg.LABELS[q])
    d["labelled"] = np.where(mine, "yes", "no")
    cols = ["file", "child", "attempt", "camera", "expert_label", "p_person", "p_pose", "p_any"]
    cols += ["ankle_visible", "ankle_visible_01", "reason", "labelled"]
    d.loc[gone, cols].round(4).to_csv(REPORTS / f"filter1_t3_drop_{a.date}.csv", index=False)
    text = "\n".join(out)
    print(text)
    (REPORTS / f"filter1_t3_summary_{a.date}.txt").write_text(text + "\n", encoding="utf-8")


def report_v2(a: argparse.Namespace) -> None:
    verdicts = save_verdicts(a.round)
    d = load_views().merge(
        verdicts[["file", "verdict", "type", "round"]], on="file", how="left", validate="1:1"
    )
    use, mine = d["usable"], d["verdict"].notna()
    drop = mine & ~d["verdict"].isin(KEEP)
    train = mine & ~(drop & (d["type"] == "unspecified"))
    for kind, cols in (
        ("person", TYPED["person"]["person"]),
        ("pose", TYPED["pose"]["pose rules + low confidence"]),
    ):
        yk = (drop & d["type"].fillna("").str.contains(kind))[train].to_numpy(int)
        model = logistic().fit(d.loc[train, cols].to_numpy(float), yk)
        d.loc[use, f"p_{kind}"] = model.predict_proba(d.loc[use, cols].to_numpy(float))[:, 1]
    d["p_any"] = 1 - (1 - d["p_person"]) * (1 - d["p_pose"])

    v1 = pd.read_csv(REPORTS / f"filter1_t3_drop_{a.date}.csv")
    both = v1.merge(d, on="file", suffixes=("_v1", ""), validate="1:1")
    assert len(both) == len(v1) and np.allclose(both["p_any"], both["p_any_v1"], atol=1e-4)
    d["v1"] = d["file"].map(v1.set_index("file")["reason"]).fillna("")

    def flag(name: str) -> pd.Series:
        return d[name].eq(True)  # unmeasured views -> False

    partial = mine & d["verdict"].fillna("").str.startswith("p-")
    by_model = use & ~mine & (d["p_any"] >= CUTOFF_V2)
    can_save = partial | by_model
    somewhere = flag("person_somewhere") | flag("pose_somewhere")
    in_window = flag("person_in_window") | flag("pose_in_window")
    d["partial_outside_jump"] = can_save & somewhere & ~in_window

    # the other reading: only the mask of the glitch's own type
    kind = d["type"].where(mine, np.where(d["p_pose"] > d["p_person"], "pose", "person")).fillna("")
    own = {
        k: kind.str.contains(k) | kind.isin(["unspecified", "other"]) for k in ("person", "pose")
    }
    own_some = (own["person"] & flag("person_somewhere")) | (own["pose"] & flag("pose_somewhere"))
    own_in = (own["person"] & flag("person_in_window")) | (own["pose"] & flag("pose_in_window"))
    own_saved = can_save & own_some & ~own_in

    d["glitch"] = (drop | by_model) & ~d["partial_outside_jump"]
    d["outframe"] = use & (d["ankle_window"] < MIN_VISIBLE)
    d["reason"] = np.select(
        [d["glitch"] & d["outframe"], d["glitch"], d["outframe"]],
        ["both", "glitch", "outframe"],
        "",
    )
    gone = {"v1": d["v1"] != "", "v2": d["reason"] != ""}
    why = {"v1": d["v1"], "v2": d["reason"]}

    def pair(name: str, m1: pd.Series, m2: pd.Series) -> str:
        cells = []
        for m in (m1, m2):
            c = [int((m & (d["camera"] == k)).sum()) for k in (1, 2, 3)]
            c += [int((m & (d["label"] == k)).sum()) for k in (0, 1, 2)]
            cells.append(f"{int(m.sum()):>6} |" + "".join(f"{v:>5}" for v in c))
        return f"  {name:<20}{cells[0]}   ||{cells[1]}"

    head = "|" + "".join(f"{k:>5}" for k in ("c1", "c2", "c3", "Bad", "Good", "Perf"))
    out = [
        "Filter 1 of task 3, v2 compared with v1. A list only, nothing was removed or changed.",
        f"  v1: P(any) >= 0.4; ankles with score >= {ANKLE_SCORE} in the whole clip",
        f"  v2: P(any) >= {CUTOFF_V2}; ankles with score > 0.1 from {WINDOW_PAD} s before takeoff to "
        f"{WINDOW_PAD} s after landing;",
        "      a partial glitch whose bad frames are all outside that window is kept",
        "",
        f"  {'VIEWS DROPPED':<20}{'v1':>6} {head}   ||{'v2':>6} {head}",
    ]
    for name, reasons in (
        ("glitch only", ["glitch"]),
        ("outframe only", ["outframe"]),
        ("both", ["both"]),
        ("glitch (all)", ["glitch", "both"]),
        ("outframe (all)", ["outframe", "both"]),
        ("DROPPED", ["glitch", "outframe", "both"]),
    ):
        out.append(pair(name, *(why[k].isin(reasons) for k in ("v1", "v2"))))
    out.append(pair("all measured views", use, use))
    for k in ("v1", "v2"):
        share = [100 * gone[k][use & (d["label"] == q)].mean() for q in (0, 1, 2)]
        out.append(
            f"  {k} dropped share {100 * gone[k][use].mean():.0f}%: "
            + ", ".join(f"{n} {v:.0f}%" for n, v in zip(vg.LABELS, share, strict=True))
        )
    m1 = ~mine & d["v1"].isin(["glitch", "both"])
    out += [
        f"  glitch by the model alone: v1 {int(m1.sum())}, v2 {int((by_model & d['glitch']).sum())}; "
        f"by your verdict: v1 {int(drop.sum())}, v2 {int((drop & d['glitch']).sum())}",
        f"  dropped in both {int((gone['v1'] & gone['v2']).sum())}, only in v1 "
        f"{int((gone['v1'] & ~gone['v2']).sum())}, only in v2 {int((gone['v2'] & ~gone['v1']).sum())}",
    ]

    label = d.groupby("id")["label"].first()
    out += ["", "ATTEMPTS that lose         v1 (Bad / Good / Perfect)    v2 (Bad / Good / Perfect)"]
    lost = {k: gone[k].groupby(d["id"]).sum() for k in gone}
    for q in (0, 1, 2, 3):
        cells = []
        for k in ("v1", "v2"):
            m = lost[k] == q
            by = " / ".join(str(int((m & (label == x)).sum())) for x in (0, 1, 2))
            cells.append(f"{int(m.sum()):>4} ({by})")
        out.append(f"  {q} views              {cells[0]:<29}{cells[1]}")
    for k in ("v1", "v2"):
        left = use & ~gone[k]
        kids = left.groupby(d["child"]).any()
        tries = left.groupby(d["id"]).any()
        out.append(
            f"  {k}: attempts with no view left, counting the two files under 30 frames: "
            f"{int((~tries).sum())}; children with no view left: {int((~kids).sum())} "
            f"({', '.join(kids[~kids].index) or 'none'})"
        )

    kept = mine & d["verdict"].isin(KEEP)
    was, still = kept & gone["v1"], kept & gone["v2"]
    out += [
        "",
        f"YOUR FINE OR MINOR VIEWS dropped as outframe: v1 {int(was.sum())}, of these still dropped in "
        f"v2 {int((was & still).sum())}; new in v2 {int((still & ~was).sum())}",
    ]
    for i in d.index[still]:
        w = d.loc[i]
        out.append(
            f"  {w['file']} ({w['verdict']}{'' if was[i] else ', new in v2'}): ankles in "
            f"{100 * w['ankle_window']:.0f}% of the window {w['window_start_s']:.2f}-"
            f"{w['window_end_s']:.2f} s{'' if w['n_jumps'] else ' (no jump found, whole clip)'}"
        )

    n_save = int(d["partial_outside_jump"].sum())
    out += [
        "",
        f"PARTIAL OUTSIDE JUMP: {int(can_save.sum())} views could be saved ({int(partial.sum())} p-* "
        f"verdicts, {int(by_model.sum())} by the model); saved from the glitch reason: {n_save}",
    ]
    for i in d.index[d["partial_outside_jump"]]:
        w = d.loc[i]
        out.append(
            f"  {w['file']} ({w['verdict'] if mine[i] else 'model'}): window "
            f"{w['window_start_s']:.2f}-{w['window_end_s']:.2f} s; "
            f"{'still dropped as outframe' if w['outframe'] else 'KEPT'}"
        )
    ps = flag("pose_in_window")
    out += [
        f"  p-* verdicts where the masks find nothing, so your verdict stands: "
        f"{int((partial & ~somewhere).sum())}",
        f"  why so few: the pose mask alone touches the window in {int((use & ps).sum())} of all "
        f"{int(use.sum())} views ({100 * ps[use].mean():.0f}%)",
        f"  other reading, only the mask of the glitch's own type: {int(own_saved.sum())} saved: "
        + (
            ", ".join(
                f"{d.at[i, 'file']} ({d.at[i, 'verdict'] if mine[i] else 'model'}"
                f"{', outframe anyway' if d.at[i, 'outframe'] else ''})"
                for i in d.index[own_saved]
            )
            or "none"
        ),
        "  your p-* verdicts one by one (bad frames in the window: person mask / pose mask):",
    ]
    for i in d.index[partial]:
        w = d.loc[i]
        cells = " / ".join(
            "yes" if w[f"{m}_in_window"] else "outside" if w[f"{m}_somewhere"] else "none"
            for m in ("person", "pose")
        )
        out.append(
            f"    {w['file']} {w['verdict']} [{w['type']}]: {cells} -> {w['reason'] or 'keep'}"
        )

    out += [
        "",
        f"ATTEMPTS THAT LOSE ALL 3 VIEWS in v2 ({int((lost['v2'] == 3).sum())}), reason cam 1 / 2 / 3",
    ]
    for i in lost["v2"].index[lost["v2"] == 3]:
        g = d[d["id"] == i].sort_values("camera")
        out.append(f"  {i}: " + " / ".join(g["reason"]))
    short = set(d.loc[~use, "id"])
    gone_short = [
        i
        for i in sorted(short)
        if not (use & ~gone["v2"])[d["id"] == i].any() and lost["v2"][i] < 3
    ]
    if gone_short:
        out.append(
            "  also no view left because of a file under 30 frames: " + ", ".join(gone_short)
        )

    wide = use & (d["ankle_window_wide"] < MIN_VISIBLE)
    out += [
        "",
        "DETAILS",
        f"  views with no jump found (whole clip used): {int((use & (d['n_jumps'] == 0)).sum())}, "
        f"{int((d['outframe'] & (d['n_jumps'] == 0)).sum())} of them outframe",
        f"  views with 2+ jumps: {int((d['n_jumps'] > 1).sum())}; a window over all jumps instead of "
        f"the first would give {int(wide.sum())} outframe views instead of {int(d['outframe'].sum())}",
        "  window cut by the start or end of the clip is used as far as it goes",
        f"  under 30 frames, not measured, not in the list: {', '.join(d.loc[~use, 'file'])}",
    ]

    d["expert_label"] = d["label"].map(lambda q: vg.LABELS[q])
    d["labelled"] = np.where(mine, "yes", "no")
    cols = [*v1.columns, "ankle_window", "window_start_s", "window_end_s", "partial_outside_jump"]
    d.loc[gone["v2"], cols].round(4).to_csv(
        REPORTS / f"filter1_t3_v2_drop_{a.date}.csv", index=False
    )
    text = "\n".join(out)
    print(text)
    (REPORTS / f"filter1_t3_v2_summary_{a.date}.txt").write_text(text + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--round", type=int, default=max(VERDICTS))
    ap.add_argument("--date", help="date in the output file names (default: the round's own)")
    ap.add_argument("--final", action="store_true", help="refit on all rounds, write the drop list")
    ap.add_argument("--v2", action="store_true", help="with --final: the v2 rules, next to v1")
    a = ap.parse_args()
    if a.round not in VERDICTS:
        raise SystemExit(f"no verdicts for round {a.round} in VERDICTS yet")
    a.date = a.date or DATES[a.round]
    if a.final:
        (report_v2 if a.v2 else report_final)(a)
    else:
        (report_round1 if a.round == 1 else report_typed)(a)


if __name__ == "__main__":
    main()
