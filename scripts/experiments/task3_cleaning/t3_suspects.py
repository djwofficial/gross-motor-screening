"""EXPERIMENT (2026-12-18): ranked list of possibly mislabeled task 3 (standing long jump) attempts
in group B, for blind human review. Analysis only: changes no repo file, no label and no model.

Unit = attempt (child + attempt number), up to 3 cameras (1 front, 2 right 45, 3 left 45) with one
expert label. Points: data.load_b.load_try. Clues: features.clues.timeline_and_compute(3, ...),
rounded to 4 decimals like scripts/make_clue_table.py. Files under 30 frames are dropped, as there.

STEP 1 (per file)  ankle_visible = share of frames with both ankle scores > 0.1; jump_found = the
  timeline has an "air" period; best_jump_size = the clue. best_cam = camera with jump_found (and a
  measured best_jump_size) and the highest ankle_visible. No camera finds a jump but some camera has
  ankle_visible >= 0.7 -> "no jump": stays in, jump size 0, best_cam = highest ankle_visible.
  Jump found, but only in cameras with ankle_visible < 0.7 (or no jump and no such camera)
  -> camera problem list, not a suspect.
STEP 2 (per attempt, camera problems left out)
  Jump sizes are only compared within one camera.
  a  within child, same label: this attempt against each other attempt, in their best_cam if it is
     the same, else in the shared camera (both sizes usable: ankle_visible >= 0.7) where the lower of
     the two ankle_visible is highest; no shared camera -> that pair is skipped. Perfect = largest
     (other - this), Good = largest (this - other), torso lengths, at least 0. a_cam / a_vs = camera
     and attempt behind the gap. a_rank 1 = most suspicious of the child's a_n. Bad: not defined.
  b  percentile (ties count half) of this jump size among the next label's attempts with the same
     best_cam: Perfect in Good (low = suspicious), Good in Perfect (high), Bad in Good (high).
  c  confident learning: GroupKFold(5) by child, make_forest, all camera rows; out-of-fold
     probabilities averaged over the attempt's cameras; t_k = mean P(k) over attempts labelled k;
     flag if another class j has P(j) >= t_j and P(j) > P(label).
STEP 3  a and b flag the top 15% of the attempts that have the signal (all labels pooled, ties at
  the cut-off included). Order: number of flags, then the mean of the available suspicion
  percentiles (rank percentile of a, b and 1 - self_conf). Suspect = at least 1 flag.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/t3_suspects.py
"""

from __future__ import annotations

import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from common import body25 as b  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try, parse_name, read_file  # noqa: E402
from features.clues import _T3_FILL, timeline_and_compute  # noqa: E402
from model.train_rf import _kappa, _macro_f1, features_for, make_forest  # noqa: E402

VIDEOS = Path(r"C:\Users\USER\Downloads\B_video\3")
REPORTS = ROOT / "reports"
DATE = "2026-12-18"
ANKLE_SCORE, MIN_VISIBLE, TOP = 0.1, 0.7, 0.15
CAMS = (1, 2, 3)
LABELS = ("Bad", "Good", "Perfect")
WORKERS = max(1, min(6, (os.cpu_count() or 2) - 2))


def read_rows(names: list[str]) -> list[dict]:
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name in names:
            m = parse_name(name)
            row = {"file": Path(name).stem, **m}
            try:
                tr = load_try(z, name)
            except ValueError:
                frames, label, _ = read_file(z, name)
                if len(frames) >= 30:  # only the short-clip rule may drop a file
                    raise
                rows.append({**row, "label": label, "n_frames": len(frames), "usable": False})
                continue
            events, clues = timeline_and_compute(3, tr.points, tr.t)
            ankles = tr.points[:, [b.R_ANKLE, b.L_ANKLE], 2]
            row.update(
                label=tr.meta["label_index"],
                n_frames=tr.n_frames,
                usable=True,
                ankle_visible=float((ankles > ANKLE_SCORE).all(axis=1).mean()),
                jump_found=any(e["state"] == "air" for e in events),
            )
            row.update({k: round(v, 4) for k, v in clues.items()})
            rows.append(row)
    return rows


def load_files() -> pd.DataFrame:
    names = [n for n in list_files() if parse_name(n)["task"] == 3]
    with ProcessPoolExecutor(WORKERS) as ex:
        parts = list(ex.map(read_rows, [names[i :: WORKERS * 2] for i in range(WORKERS * 2)]))
    d = pd.DataFrame([r for p in parts for r in p])
    d["id"] = d["child"] + "_GMS_3_" + d["attempt"].astype(str)
    d["jump_found"] = d["jump_found"].eq(True)
    d["measured"] = d["jump_found"] & (d["best_jump_size"] != _T3_FILL)
    return d.sort_values(["child", "attempt", "camera"]).reset_index(drop=True)


def attempts_table(files: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (child, attempt), g in files.groupby(["child", "attempt"]):
        assert g["label"].nunique() == 1, f"{child} {attempt}: cameras disagree on the label"
        r = {"id": g["id"].iloc[0], "child": child, "attempt": attempt, "label": g["label"].iloc[0]}
        for cam in CAMS:
            c = g[g["camera"] == cam]
            r[f"ankle_visible_{cam}"] = c["ankle_visible"].iloc[0] if len(c) else np.nan
            r[f"jump_found_{cam}"] = bool(c["jump_found"].iloc[0]) if len(c) else False
        ok = g[g["measured"]].sort_values(["ankle_visible", "camera"], ascending=[False, True])
        seen = g[g["ankle_visible"] >= MIN_VISIBLE]
        r["no_jump"] = not g["jump_found"].any() and len(seen) > 0
        if r["no_jump"]:
            ok = seen.sort_values(["ankle_visible", "camera"], ascending=[False, True])
            ok = ok.assign(best_jump_size=0.0)
        r["ok"] = bool(len(ok)) and ok["ankle_visible"].iloc[0] >= MIN_VISIBLE
        r["best_cam"] = int(ok["camera"].iloc[0]) if len(ok) else 0
        r["jump_size"] = float(ok["best_jump_size"].iloc[0]) if len(ok) else np.nan
        usable = ok[ok["ankle_visible"] >= MIN_VISIBLE].set_index("camera")["best_jump_size"]
        for cam in CAMS:
            r[f"size_{cam}"] = float(usable.get(cam, np.nan))
        rows.append(r)
    return pd.DataFrame(rows)


def out_of_fold(files: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """-> (mean out-of-fold probability per attempt, mean fold macro-F1, mean fold kappa)."""
    d = files[files["usable"]].reset_index(drop=True)
    x, y = d[features_for(3)].to_numpy(float), d["label"].to_numpy(int)
    groups = d["child"].to_numpy()
    prob = np.full((len(d), 3), np.nan)
    f1, kappa = [], []
    for train, test in GroupKFold(n_splits=5).split(x, y, groups):
        assert not set(groups[train]) & set(groups[test])
        forest = make_forest().fit(x[train], y[train])
        assert list(forest.classes_) == [0, 1, 2]
        prob[test] = forest.predict_proba(x[test])
        pred = prob[test].argmax(axis=1)
        f1.append(_macro_f1(y[test], pred))
        kappa.append(_kappa(y[test], pred))
    assert np.isfinite(prob).all()
    mean = pd.DataFrame(prob, columns=["p0", "p1", "p2"]).groupby(d["id"]).mean()
    return mean, float(np.mean(f1)), float(np.mean(kappa))


def shared_cam(x: pd.Series, y: pd.Series) -> int:
    """Camera to compare two attempts in: the same best_cam, else the best shared one; 0 = none."""
    if x["best_cam"] == y["best_cam"]:
        return int(x["best_cam"])
    both = [c for c in CAMS if np.isfinite(x[f"size_{c}"]) and np.isfinite(y[f"size_{c}"])]
    return max(both, key=lambda c: min(x[f"ankle_visible_{c}"], y[f"ankle_visible_{c}"]), default=0)


def within_child(a: pd.DataFrame) -> pd.DataFrame:
    """Signal (a) for every Good and Perfect attempt with a comparable attempt; index = a.index."""
    rows = {}
    for (_, label), g in a[a["label"] > 0].groupby(["child", "label"]):
        for i, x in g.iterrows():
            pairs = []
            for _, y in g.drop(index=i).iterrows():
                if c := shared_cam(x, y):
                    diff = y[f"size_{c}"] - x[f"size_{c}"]
                    pairs.append((diff if label == 2 else -diff, c, y["id"]))
            if pairs:
                gap, cam, vs = max(pairs)
                rows[i] = (gap, cam, vs) if gap > 0 else (0.0, 0, "")
    return pd.DataFrame.from_dict(rows, orient="index", columns=["a_gap", "a_cam", "a_vs"])


def signals(a: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    a = a.copy()
    size = a["jump_size"]
    # (a) within the child, same label
    a = a.join(within_child(a))
    g = a.groupby(["child", "label"])["a_gap"]
    a["a_n"] = g.transform("count").where(a["a_gap"].notna())
    a["a_rank"] = g.rank(ascending=False, method="min")
    # (b) against the next label, same best_cam
    ref = {2: 1, 1: 2, 0: 1}
    a["b_pct"] = np.nan
    for i in a.index:
        next_label, same_cam = a["label"] == ref[a["label"][i]], a["best_cam"] == a["best_cam"][i]
        pool = size[next_label & same_cam].to_numpy()
        a.loc[i, "b_pct"] = 100 * (np.mean(pool < size[i]) + 0.5 * np.mean(pool == size[i]))
    b_susp = a["b_pct"].where(a["label"] != 2, 100 - a["b_pct"])
    # (c) confident learning
    p, y = a[["p0", "p1", "p2"]].to_numpy(), a["label"].to_numpy()
    a["self_conf"] = p[np.arange(len(a)), y]
    thr = np.array([p[y == k, k].mean() for k in range(3)])
    other = (p >= thr) & (p > a["self_conf"].to_numpy()[:, None])
    other[np.arange(len(a)), y] = False
    a["flag_c"] = other.any(axis=1)
    best = np.where(other, p, -1).argmax(axis=1)
    a["c_suggests"] = [LABELS[j] if f else "" for j, f in zip(best, a["flag_c"], strict=True)]

    for key, s in (("a", a["a_gap"]), ("b", b_susp)):
        n_top = round(TOP * s.notna().sum())
        a[f"flag_{key}"] = s >= s.nlargest(n_top).iloc[-1]  # NaN -> False
        a[f"{key}_susp"] = 100 * s.rank(pct=True)
    a["c_susp"] = 100 * (1 - a["self_conf"]).rank(pct=True)
    a["n_flags"] = a[["flag_a", "flag_b", "flag_c"]].sum(axis=1)
    a["mean_susp"] = a[["a_susp", "b_susp", "c_susp"]].mean(axis=1)  # over the signals it has
    a = a.sort_values(["n_flags", "mean_susp", "id"], ascending=[False, False, True])
    return a.reset_index(drop=True), thr


def video_paths() -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(VIDEOS.glob("*/*.mp4")):
        stem = p.stem.removeprefix("[SHANA]").strip()
        assert stem not in out, f"two videos for {stem}"
        out[stem] = str(p)
    return out


def main() -> None:
    files = load_files()
    att = attempts_table(files)
    oof, f1, kappa = out_of_fold(files)
    att = att.join(oof, on="id")
    bad_cam = att[~att["ok"]].copy()
    ranked, thr = signals(att[att["ok"]])
    sus = ranked[ranked["n_flags"] > 0].copy()
    sus.insert(0, "rank", range(1, len(sus) + 1))
    sus.insert(1, "review_id", [f"S{i:02d}" for i in sus["rank"]])
    for d in (att, bad_cam, ranked, sus):
        d["expert_label"] = d["label"].map(lambda k: LABELS[k])

    REPORTS.mkdir(exist_ok=True)
    vis = [f"ankle_visible_{c}" for c in CAMS]
    videos = video_paths()
    for c in CAMS:
        sus[f"video_cam{c}"] = [videos.get(f"{i}_{c}", "") for i in sus["id"]]
    missing = int((sus[[f"video_cam{c}" for c in CAMS]] == "").sum().sum())
    blind = ["rank", "review_id", *(f"video_cam{c}" for c in CAMS), "best_cam", *vis]
    sus[blind].round(3).to_csv(REPORTS / f"t3_suspects_blind_{DATE}.csv", index=False)
    key = ["rank", "review_id", "id", "child", "expert_label", "best_cam", "no_jump", "jump_size"]
    key += [
        "a_gap",
        "a_cam",
        "a_vs",
        "a_rank",
        "a_n",
        "b_pct",
        "self_conf",
        "c_suggests",
        "p0",
        "p1",
        "p2",
    ]
    key += ["flag_a", "flag_b", "flag_c", "n_flags", "a_susp", "b_susp", "c_susp", "mean_susp"]
    sus[key].round(3).to_csv(REPORTS / f"t3_suspects_key_{DATE}.csv", index=False)
    jf = [f"jump_found_{c}" for c in CAMS]
    cam_cols = ["id", "expert_label", *vis, *jf]
    bad_cam[cam_cols].round(3).to_csv(REPORTS / f"t3_camera_problem_{DATE}.csv", index=False)

    def by_label(d: pd.DataFrame) -> str:
        n = d["label"].value_counts()
        return " / ".join(f"{LABELS[k]} {n.get(k, 0)}" for k in range(3)) + f" (total {len(d)})"

    has_jump = bad_cam[jf].any(axis=1)
    edge = int((files["jump_found"] & ~files["measured"]).sum())
    n_a = int(ranked["a_gap"].notna().sum())
    out = [
        "Task 3 possible label errors, group B. Counts are ATTEMPTS unless it says files.",
        "",
        "STEP 1 camera visibility",
        f"  files: {len(files)}, usable: {int(files['usable'].sum())}, dropped under 30 frames: "
        + ", ".join(files.loc[~files["usable"], "file"]),
        f"  attempts:             {by_label(att)}, {att['child'].nunique()} children",
        f"  camera problem:       {by_label(bad_cam)}",
        f"    no camera finds a jump, ankles under {MIN_VISIBLE} in every camera: "
        f"{by_label(bad_cam[~has_jump])}",
        f"    jump found, but not in a camera with ankles >= {MIN_VISIBLE}: "
        f"{by_label(bad_cam[has_jump])}",
        f"  analysed in step 2:   {by_label(ranked)}",
        f"    of these no jump (size 0): {by_label(ranked[ranked['no_jump']])}",
        f"  files with an air period but no measurable jump size: {edge}",
        "  median jump size (torso lengths, no jump = 0) and attempts, by best camera:",
    ]
    for c in CAMS:
        cells = []
        for k in range(3):
            s = ranked.loc[(ranked["best_cam"] == c) & (ranked["label"] == k), "jump_size"]
            cells.append(
                f"{LABELS[k]} {s.median():.2f} (n={len(s)})" if len(s) else f"{LABELS[k]} -"
            )
        out.append(f"    cam {c}: " + ", ".join(cells))
    out += [
        "",
        "STEP 2 signals",
        f"  a within child: {n_a} attempts have it, {int(ranked['flag_a'].sum())} flagged "
        f"(gap >= {ranked.loc[ranked['flag_a'], 'a_gap'].min():.2f} torso lengths)",
        f"  b against next label: {len(ranked)} have it, {int(ranked['flag_b'].sum())} flagged",
        f"  c model disagreement: {len(ranked)} have it, {int(ranked['flag_c'].sum())} flagged; "
        f"t_Bad {thr[0]:.3f}, t_Good {thr[1]:.3f}, t_Perfect {thr[2]:.3f}",
        f"    forest check (camera rows, 5 folds, seed 0): macro-F1 {f1:.3f}, kappa {kappa:.3f}",
        "",
        "STEP 3 flags per attempt",
    ]
    for n in (3, 2, 1, 0):
        out.append(f"  {n} flags: {by_label(ranked[ranked['n_flags'] == n])}")
    out += ["", "  flags by best camera and by label:"]
    for c in CAMS:
        n = [int(ranked.loc[ranked["best_cam"] == c, f"flag_{k}"].sum()) for k in "abc"]
        total = int((ranked["best_cam"] == c).sum())
        out.append(f"    best camera {c}: a {n[0]}, b {n[1]}, c {n[2]} (of {total} attempts)")
    for k, name in (("a", "a within child"), ("b", "b next label"), ("c", "c model")):
        out.append(f"    {name:<16}{by_label(ranked[ranked[f'flag_{k}']])}")
    out += ["", f"  suspects (1+ flags): {len(sus)}, missing videos: {missing}", ""]
    show = ["review_id", "id", "expert_label", "best_cam", "jump_size", "a_gap", "a_rank", "a_n"]
    show += ["b_pct", "self_conf", "c_suggests", "flag_a", "flag_b", "flag_c", "mean_susp"]
    top = sus[show].head(15).round(2)
    for f in ("flag_a", "flag_b", "flag_c"):
        top[f] = top[f].map({True: "x", False: ""})
    out += ["15 strongest suspects (from the key file)", top.to_string(index=False, na_rep="-")]
    text = "\n".join(out)
    print(text)
    (REPORTS / f"t3_suspects_summary_{DATE}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
