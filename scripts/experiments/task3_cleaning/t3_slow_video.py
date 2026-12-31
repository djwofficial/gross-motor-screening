"""EXPERIMENT (2026-12-20), task 3, group B: slow-motion clips. Which children, does correcting the
time help, and does it beat leaving them out? Changes no data, no model and no app code.

Slow factor k = sqrt(9.8 / g). g = median implied gravity of the child's task 2 hops
(filter4_levitating.read_hops), else of the task 3 jumps (reports/filter4_cues.csv). Flag: k >= 1.5.
"Hops" are often only knee bobs, with a low g at normal speed. A clip in slow motion can't show a jump
with normal gravity, so a flagged child counts as SLOW only if the task 3 jumps give k >= 1.5 too.

Checks without the jump (child / median child; a clip at half speed should give 2, 0.5 and 0.5):
  frames  median task 3 clip length
  speed   90th percentile speed of wrists, elbows, knees, ankles, neck and mid-hip, smoothed over 5
          frames, up to 0.4 s before the jump window (task 3) or in the whole clip (task 1)
  tempo   median of acceleration / speed in the fastest 20% of the same frames: how quickly a movement
          changes, whatever its size

Fix: features.clues gets the time stamps divided by k, the same as a frame rate of 30 x k.
Versions (all without filter 4): V0 as is, V1 fixed clues, V2 without the slow children in training.
Same protocol as t3_filter4_compare.py: 10 x 5 folds by child, forest seeds 1 to 5. Test A = views not
in filter 1 or 4, test B = all views, A' = A without the slow children.
Simulation: every clip is slowed 2x (a frame put between each two) and scored by the V0 forests.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/t3_slow_video.py            (about 5 minutes)
      ... --prepare   only the child table and the page
      ... --report    rewrites the report from the saved model runs
      ... --answers "S01 yes, ..."
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: far less memory per worker

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from filter3_takeoff import PAGE, STYLE  # noqa: E402
from filter4_levitating import read_hops  # noqa: E402
from t3_clean_compare import WORKERS  # noqa: E402
from t3_filter4_compare import FOLDS, LABELS, REPEATS, SEED, load  # noqa: E402
from t3_suspects import video_paths  # noqa: E402

from common import body25 as b  # noqa: E402
from data.load_b import DEFAULT_ZIP, load_try  # noqa: E402
from features import clues as fc  # noqa: E402
from model.train_rf import features_for, make_forest  # noqa: E402

REPORTS = ROOT / "reports"
NAME = "t3_slow_video_2026-12-20"
CHILD_FILE, PROB_FILE = REPORTS / f"{NAME}_children.csv", REPORTS / f"{NAME}_probs.csv"
SCORE_FILE, TEXT_FILE = REPORTS / f"{NAME}.csv", REPORTS / f"{NAME}.txt"
PAGE_FILE, KEY = REPORTS / "slow_check.html", REPORTS / "slow_check_key.csv"
ANSWER_FILE = REPORTS / "slow_check_labels.csv"
G, FLAG, NORMAL, SEEDS = 9.8, 1.5, 1.3, range(1, 6)
JOINTS = [b.L_WRIST, b.R_WRIST, b.L_ELBOW, b.R_ELBOW, b.L_KNEE, b.R_KNEE]
JOINTS += [b.L_ANKLE, b.R_ANKLE, b.NECK, b.MID_HIP]
METRICS = ["macro_f1", "kappa", "f1_bad", "f1_good", "f1_perfect", "auc", "spec80", "spec90"]
CHECKS = ["frames", "speed3", "speed1", "tempo3", "tempo1"]


# ---------------------------------------------------------------- slow factor


def read_motion(names: list[str]) -> list[dict]:
    warnings.simplefilter("ignore", RuntimeWarning)
    start = pd.read_csv(REPORTS / "filter4_cues.csv").set_index("view")["start_s"]
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for n in names:
            view = Path(n).stem
            try:
                tr = load_try(z, n)
            except ValueError:  # under 30 frames
                continue
            row = {"child": view[:4], "task": int(view.split("_")[2]), "frames": len(tr.t)}
            jump = start.get(view, np.nan)
            still = tr.t < (jump - 0.4 if np.isfinite(jump) else np.inf)
            if still.sum() >= 15:
                xy = fc._task3_pose(tr.points)[:, JOINTS, :2].reshape(len(tr.t), -1)
                xy = pd.DataFrame(xy).interpolate(limit=5).rolling(5, center=True).mean().to_numpy()
                v = np.gradient(xy, tr.t, axis=0)
                a = np.gradient(v, tr.t, axis=0)
                v, a = (np.hypot(q[:, 0::2], q[:, 1::2])[still] for q in (v, a))
                row["speed"] = np.nanpercentile(v, 90)
                fast = v > np.nanpercentile(v, 80)
                row["tempo"] = np.nanmedian(a[fast] / v[fast])
            rows.append(row)
    return rows


def child_table(pool: ProcessPoolExecutor, d: pd.DataFrame) -> pd.DataFrame:
    names = [n for n in zipfile.ZipFile(DEFAULT_ZIP).namelist() if n.endswith(".json")]
    hops = [n for n in names if "_GMS_2_" in n]
    moves = [n for n in names if "_GMS_1_" in n or "_GMS_3_" in n]
    h = pool.map(read_hops, [hops[k::32] for k in range(32)])
    m = pool.map(read_motion, [moves[k::64] for k in range(64)])
    h, m = pd.DataFrame(sum(h, [])), pd.DataFrame(sum(m, []))
    cues = pd.read_csv(REPORTS / "filter4_cues.csv")
    c = d.groupby("child").agg(views=("view", "size"), attempts=("id", "nunique"))
    c["lifted"] = d.groupby("child")["f4"].any()
    c = c.join(cues.groupby("child")["gravity"].median().rename("g_jump"))
    c = c.join(h.groupby("child")["hop_g"].agg(g_hop="median", hop_views="size"))
    c["from"] = np.where(c["g_hop"].notna(), "hops", np.where(c["g_jump"].notna(), "jumps", ""))
    c["k"] = np.sqrt(G / c["g_hop"].fillna(c["g_jump"]))
    c["k_jump"] = np.sqrt(G / c["g_jump"])
    c["flag"] = (c["k"] >= FLAG) & ~c["lifted"]
    c["slow"] = c["flag"] & (c["k_jump"] >= FLAG)
    by = m.groupby(["task", "child"])[["frames", "speed", "tempo"]].median()
    for name, task, col in (
        ("frames", 3, "frames"),
        ("speed3", 3, "speed"),
        ("speed1", 1, "speed"),
        ("tempo3", 3, "tempo"),
        ("tempo1", 1, "tempo"),
    ):
        c[name] = by.loc[task][col] / by.loc[task][col].median()
    c["n_frames"] = by.loc[3]["frames"]
    return c


# ---------------------------------------------------------------- clues


def slowed(points: np.ndarray) -> np.ndarray:
    """2x slow motion: the middle of each two frames in between; missing if either is missing."""
    out = np.zeros((2 * len(points) - 1, *points.shape[1:]), points.dtype)
    out[0::2] = points
    both = (points[:-1, :, 2] > 0) & (points[1:, :, 2] > 0)
    out[1::2] = (points[:-1] + points[1:]) / 2 * both[..., None]
    return out


def read_clues(job: tuple[list[str], dict[str, float]]) -> list[dict]:
    """Clues as they are, with the child's corrected time, slowed 2x, and slowed 2x + corrected."""
    warnings.simplefilter("ignore", RuntimeWarning)
    names, ks = job
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for n in names:
            tr, view = load_try(z, n), Path(n).stem
            p2 = slowed(tr.points)
            t2 = np.arange(len(p2)) / 30.0
            todo = {"as_is": (tr.points, tr.t), "sim": (p2, t2), "sim_fixed": (p2, t2 / 2)}
            if view[:4] in ks:
                todo["fixed"] = (tr.points, tr.t / ks[view[:4]])
            for kind, (p, t) in todo.items():
                rows.append({"view": view, "kind": kind, **fc.timeline_and_compute(3, p, t)[1]})
    return rows


def clue_sets(pool: ProcessPoolExecutor, d: pd.DataFrame, c: pd.DataFrame) -> dict:
    """One clue matrix per kind, in the row order of d."""
    want = set(d["file"])
    names = [n for n in zipfile.ZipFile(DEFAULT_ZIP).namelist() if Path(n).name in want]
    ks = c.loc[c["flag"], "k"].to_dict()
    rows = sum(pool.map(read_clues, [(names[k::64], ks) for k in range(64)]), [])
    t, cols = pd.DataFrame(rows), fc.CLUE_NAMES[3]
    sets = {k: g.set_index("view")[cols].reindex(d["view"]) for k, g in t.groupby("kind")}
    # atol: the clue table is saved with rounded values
    assert np.allclose(sets["as_is"], d[cols], atol=1e-3), "the clues are not those of the table"
    return sets


# ---------------------------------------------------------------- model runs


def start_worker(sets: dict, y: np.ndarray) -> None:
    global _X, _Y
    _X, _Y = sets, y


def fit_predict(job: tuple) -> dict[str, np.ndarray]:
    name, train, test, seed = job
    forest = make_forest(seed).set_params(n_jobs=1).fit(_X[name][train], _Y[train])
    more = ("sim", "sim_fixed") if name == "V0" else ()
    return {k: forest.predict_proba(_X[k][test]) for k in (name, *more)}


def spec_at(y_bad: np.ndarray, p: np.ndarray, sens: float) -> float:
    """Specificity at the highest threshold that still finds `sens` of the Bad views."""
    s = np.sort(p[y_bad])[::-1]
    cut = s[int(np.ceil(sens * len(s) - 1e-9)) - 1]
    return float((p[~y_bad] < cut).mean())


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    call, bad = p.argmax(axis=1), y == 0
    f = f1_score(y, call, labels=[0, 1, 2], average=None, zero_division=0)
    screen = [roc_auc_score(bad, p[:, 0]), spec_at(bad, p[:, 0], 0.8), spec_at(bad, p[:, 0], 0.9)]
    return dict(zip(METRICS, [f.mean(), cohen_kappa_score(y, call), *f, *screen], strict=True))


def tests(d: pd.DataFrame, c: pd.DataFrame) -> dict[str, np.ndarray]:
    a = ~(d["f1"] | d["f4"]).to_numpy()
    slow = d["child"].isin(c.index[c["slow"]]).to_numpy()
    return {"A": a, "B": np.ones(len(d), bool), "A'": a & ~slow}


def model_runs(d: pd.DataFrame, c: pd.DataFrame, sets: dict) -> None:
    feats, y = features_for(3), d["label"].to_numpy(int)
    kid, f4 = d["child"], d["f4"].to_numpy()
    base = sets["as_is"][feats].to_numpy(float)
    groups = {"": c.index[c["slow"]], " all flagged": c.index[c["flag"]]}
    x = {"V0": base, "sim": sets["sim"][feats].to_numpy(float)}
    x["sim_fixed"] = sets["sim_fixed"][feats].to_numpy(float)
    # V0 uses the saved table itself, so that it is exactly "R0 - F4" of t3_filter4_compare
    x["V0"] = d[feats].to_numpy(float)
    gone = {"V0": f4}
    for tail, kids in groups.items():
        m = kid.isin(kids).to_numpy()
        fixed = x["V0"].copy()
        fixed[m] = sets["fixed"][feats].to_numpy(float)[m]
        x |= {f"V1{tail}": fixed, f"V2{tail}": x["V0"]}
        gone |= {f"V1{tail}": f4, f"V2{tail}": f4 | m}
    jobs, where = [], []
    for r in range(REPEATS):
        cv = GroupKFold(FOLDS, shuffle=True, random_state=SEED + r)
        for train, test in cv.split(base, y, kid.to_numpy()):
            assert not set(kid.iloc[train]) & set(kid.iloc[test])
            for seed in SEEDS:
                for v, out in gone.items():
                    jobs.append((v, train[~out[train]], test, seed))
                    where.append((r, seed, test))
    prob: dict = {}
    with ProcessPoolExecutor(WORKERS, initializer=start_worker, initargs=(x, y)) as pool:
        for (r, seed, test), got in zip(
            where, pool.map(fit_predict, jobs, chunksize=5), strict=True
        ):
            for v, p in got.items():
                prob.setdefault((v, r, seed), np.full((len(d), 3), np.nan))[test] = p
    assert all(np.isfinite(p).all() for p in prob.values())
    rows = [
        {"version": v, "repeat": r, "seed": s, "test": t, "n": int(m.sum()), **score(y[m], p[m])}
        for (v, r, s), p in prob.items()
        for t, m in tests(d, c).items()
    ]
    pd.DataFrame(rows).round(5).to_csv(SCORE_FILE, index=False)
    out = d[["view", "label"]].copy()
    for v in dict.fromkeys(k[0] for k in prob):
        p = np.array([q for k, q in prob.items() if k[0] == v])
        out[f"{v}|P(Bad)"] = p[:, :, 0].mean(axis=0)
        for j, name in enumerate(LABELS):
            out[f"{v}|{name}"] = (p.argmax(axis=2) == j).mean(axis=0)
    out.round(5).to_csv(PROB_FILE, index=False)


# ---------------------------------------------------------------- page


def write_page(d: pd.DataFrame, c: pd.DataFrame) -> None:
    rng = np.random.default_rng(SEED + 6)
    cues = pd.read_csv(REPORTS / "filter4_cues.csv")
    windows = cues.assign(id=cues["view"].str[:-2]).groupby("id")["start_s"].count()
    a = d.groupby("id").agg(child=("child", "first"), n=("view", "size"))
    a = a[a["n"] == 3].assign(windows=windows)
    a["seen"] = a.index.isin(pd.read_csv(REPORTS / "filter4_labels_t3.csv")["attempt"])
    a["luck"] = rng.random(len(a))  # most jump windows, then not seen in filter 4, then random
    a = a.sort_values(["windows", "seen", "luck"], ascending=[False, True, True])
    one = a.reset_index().drop_duplicates("child").set_index("child")
    flagged = list(c.index[c["flag"]])
    fine = c[~c["flag"] & ~c["lifted"] & (c["k"] < NORMAL) & (c["k_jump"] < NORMAL)]
    normal = list(rng.choice(fine.index, len(flagged), replace=False))
    key = one.loc[rng.permutation(flagged + normal)].reset_index()[["child", "id"]]
    key.insert(0, "review_id", [f"S{k:02d}" for k in range(1, len(key) + 1)])
    key = key.rename(columns={"id": "attempt"}).join(c[["flag", "slow", "k", "k_jump"]], on="child")
    key.round(3).to_csv(KEY, index=False)

    html = PAGE
    i, j = html.index("function show(p)"), html.index("function refresh()")
    html = html[:i] + html[j:]
    i, j = html.index("for(const p of Object.values(parts))"), html.index("const left=")
    html = html[:i] + html[j:]
    i, j = html.index('  const why=el("span"'), html.index('  document.getElementById("list")')
    html = html[:i] + html[j:]
    i, j = html.index("<p><b>Good or Perfect:"), html.index('<p class="dim">')
    html = html[:i] + html[j:]
    for old, new in (
        ("<title>Take-off review, filter 3</title>", "<title>Slow motion check</title>"),
        ("<h1>Take-off review, filter 3</h1>", "<h1>Slow motion check</h1>"),
        (
            "Step 1: do both feet leave the ground together? Step 2: see the expert label and the "
            "measurements, then decide.",
            "Is the clip in slow motion? Look at everything: standing, steps and arms, not only the "
            "jump. A child who moves little or slowly in a normal clip is a no.",
        ),
        (
            "The outlined camera has the clearest view. Your step 1 answer is locked when you press "
            "reveal. ",
            "",
        ),
        ('PRE="filter3_"', 'PRE="slowcheck_"'),
        ('["yes","no","cant"],"both feet together"', '["yes","no","unsure"],"slow motion"'),
        ("Step 1: do both feet leave the ground together?", "Slow motion?"),
        (
            'controls(vids),first,\n    el("div",{className:"row"},btn,why),step2));',
            "controls(vids),first));",
        ),
        ("parts[d.id]={d,first,btn,why,step2}}", "parts[d.id]={d,first}}"),
        (',get(d.id+"_verdict")]', "]"),
        ("__STYLE__", STYLE),
        ("__SIG__", " ".join(key["attempt"])),
    ):
        assert html.count(old) == 1, old
        html = html.replace(old, new)
    html = html.replace("_verdict", "_feet")
    paths = video_paths()
    data = [
        {
            "id": x.review_id,
            "videos": [
                {"cam": k, "src": Path(paths[f"{x.attempt}_{k}"]).as_uri(), "best": False}
                for k in (1, 2, 3)
            ],
        }
        for x in key.itertuples()
    ]
    PAGE_FILE.write_text(html.replace("__DATA__", json.dumps(data)), encoding="utf-8")


def save_answers(line: str) -> None:
    key = pd.read_csv(KEY).set_index("review_id")
    got = {}
    for part in filter(None, (q.strip() for q in re.split(r"[,;\n]", line))):
        m = re.fullmatch(r"(S\d\d)\s+(yes|no|unsure)", part, re.I)
        if not m or m[1].upper() not in key.index or m[1].upper() in got:
            sys.exit(f"Can't read this answer (or it is there twice): {part!r}. Nothing was saved.")
        got[m[1].upper()] = m[2].lower()
    if missing := sorted(set(key.index) - set(got)):
        sys.exit(f"No answer for {', '.join(missing)}. Nothing was saved.")
    k = key.reset_index()
    k.insert(1, "slow_motion", k["review_id"].map(got))
    if ANSWER_FILE.exists():
        if list(pd.read_csv(ANSWER_FILE)["slow_motion"]) != list(k["slow_motion"]):
            sys.exit(f"{ANSWER_FILE} already has other answers. Nothing was saved.")
    k.to_csv(ANSWER_FILE, index=False)
    k["group"] = np.select([k["slow"], k["flag"]], ["slow", "flagged by hops only"], "normal")
    print(pd.crosstab(k["group"], k["slow_motion"]).to_string(), "\n")
    print(
        k.sort_values(["group", "child"], ascending=[False, True]).round(2).to_string(index=False)
    )


# ---------------------------------------------------------------- report


def child_lines(c: pd.DataFrame) -> list[str]:
    rest = c[~c["flag"] & ~c["lifted"]]
    lo, hi = rest[CHECKS].quantile(0.05), rest[CHECKS].quantile(0.95)

    def cells(x: pd.Series) -> str:
        out = ""
        for k in CHECKS:
            off = x[k] > hi[k] if k == "frames" else x[k] < lo[k]
            out += "       -" if pd.isna(x[k]) else f"{x[k]:>7.2f}{'*' if off else ' '}"
        return out

    lines = [
        f"  {'child':<7}{'k':>5}  {'from':<6}{'g hops':>7}{'g jumps':>8}{'k jumps':>8}{'frames':>8}"
        f"{'/med.':>7} {'speed3':>7} {'speed1':>7} {'tempo3':>7} {'tempo1':>7}  views",
    ]
    for title, g in (
        ("slow in the jumps too = SLOW", c[c["slow"]]),
        ("flagged by hops, but normal (or no) task 3 jumps = not slow", c[c["flag"] & ~c["slow"]]),
        ("filter 4 (lifted), only for comparison", c[c["lifted"]]),
    ):
        lines.append(f"  {title}")
        for kid, x in g.sort_values("k", ascending=False).iterrows():
            num = "".join(
                f"{x[k]:>{w}.2f}" if pd.notna(x[k]) else f"{'-':>{w}}"
                for k, w in (("g_hop", 7), ("g_jump", 8), ("k_jump", 8))
            )
            lines.append(
                f"  {kid:<7}{x['k']:>5.2f}  {x['from']:<6}{num}{x['n_frames']:>8.0f}{cells(x)}"
                f"{x['views']:>5}"
            )
    both = "".join(f"  {k} {lo[k]:.2f}-{hi[k]:.2f}" for k in CHECKS)
    lines.append(f"  5-95% of the {len(rest)} other children:{both}")
    lines.append(
        "  * = beyond that range on the slow side. speed3 / tempo3: task 3, speed1: task 1"
    )
    none = list(c.index[c["k"].isna()])
    lines.append(f"  no k (neither hops nor a jump window): {', '.join(none)}")
    return lines


def compare_lines(s: pd.DataFrame, test: str, cols: list[str]) -> list[str]:
    q = s[s["test"] == test].groupby(["version", "repeat"])[METRICS].mean()
    v0 = q.loc["V0"]
    head = f"  {'':<17}" + "".join(f"{k:>11}" for k in cols)
    lines = [head, f"  {'V0':<17}" + "".join(f"{v0[k].mean():>11.3f}" for k in cols)]
    for v in ("V1", "V2", "V1 all flagged", "V2 all flagged"):
        e = q.loc[v] - v0
        f = e[cols[0]]
        lines.append(
            f"  {v + ' - V0':<17}"
            + "".join(f"{e[k].mean():>+11.3f}" for k in cols)
            + f"   {cols[0]}"
            f" {f.min():+.3f} to {f.max():+.3f}, {(f > 0).sum()}/{len(f)} wins"
        )
    return lines


def bootstrap(d: pd.DataFrame, p: pd.DataFrame, m: np.ndarray, v: str) -> str:
    """Macro F1 and AUC change when the children are drawn again (mean over the 50 runs)."""
    kid, kids = pd.factorize(d.loc[m, "child"])
    y, n = d.loc[m, "label"].to_numpy(int), len(kids)
    w = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, 5000).astype(float)
    ones = np.ones((1, n))

    def both(name: str, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        conf = np.zeros((n, 3, 3))
        np.add.at(conf, (kid, y), p.loc[m, [f"{name}|{k}" for k in LABELS]].to_numpy(float))
        c = np.einsum("bk,kij->bij", w, conf)
        hit = np.diagonal(c, axis1=1, axis2=2)
        f1 = (2 * hit / (c.sum(2) + c.sum(1))).mean(1)
        pb, bad = p.loc[m, f"{name}|P(Bad)"].to_numpy(), y == 0
        win = (pb[bad][:, None] > pb[~bad]) + 0.5 * (pb[bad][:, None] == pb[~bad])
        wins = np.zeros((n, n))
        np.add.at(wins, (kid[bad][:, None], kid[~bad][None, :]), win)
        nb, ng = np.bincount(kid[bad], minlength=n), np.bincount(kid[~bad], minlength=n)
        return f1, np.einsum("bi,ij,bj->b", w, wins, w) / ((w @ nb) * (w @ ng))

    out = f"  {v:<15}"
    for k, name in enumerate(("macro F1", "AUC")):
        g, real = both(v, w)[k] - both("V0", w)[k], both(v, ones)[k][0] - both("V0", ones)[k][0]
        out += (
            f"  {name} {real:+.3f} (95% {np.quantile(g, 0.025):+.3f} to "
            f"{np.quantile(g, 0.975):+.3f}, above 0 in {(g > 0).mean():.0%})"
        )
    return out


def clue_lines(d: pd.DataFrame, c: pd.DataFrame, sets: dict) -> list[str]:
    feats = features_for(3)
    old, new = d.set_index("view")[feats], sets["fixed"][feats]
    sim, back = sets["sim"][feats], sets["sim_fixed"][feats]
    m = d["child"].isin(c.index[c["slow"]]).to_numpy()
    ok = (~d["child"].isin(c.index[c["flag"]]) & ~d["f1"] & ~d["f4"]).to_numpy()
    lines = [
        f"  {'':<18}{'slow children (' + str(int(m.sum())) + ' views)':^26}"
        f"{'simulation (' + str(int(ok.sum())) + ' normal views)':^46}",
        f"  {'median':<18}{'now':>9}{'fixed':>9}{'':>8}{'normal':>9}{'2x slow':>9}{'corrected':>11}"
        "   rank corr. normal/slow, normal/corrected",
    ]
    for k in feats:
        a = rankdata(old.loc[ok, k])
        rho = [np.corrcoef(a, rankdata(q.loc[ok, k]))[0, 1] for q in (sim, back)]
        lines.append(
            f"  {k:<18}{old.loc[m, k].median():>9.2f}{new.loc[m, k].median():>9.2f}{'':>8}"
            f"{old.loc[ok, k].median():>9.2f}{sim.loc[ok, k].median():>9.2f}"
            f"{back.loc[ok, k].median():>11.2f}{rho[0]:>10.2f}{rho[1]:>8.2f}"
        )
    found = [(q["air_s"] > 0).mean() for q in (old[m], new[m], old[ok], sim[ok], back[ok])]
    lines.append(
        f"  {'jump found':<18}{found[0]:>9.0%}{found[1]:>9.0%}{'':>8}"
        f"{found[2]:>9.0%}{found[3]:>9.0%}{found[4]:>11.0%}"
    )
    return lines


def own_lines(d: pd.DataFrame, c: pd.DataFrame, p: pd.DataFrame) -> list[str]:
    lines = [f"  {'attempt':<14}{'label':<9}{'views':>5}   calls Bad / Good / Perfect   V0 -> V1"]
    m = d["child"].isin(c.index[c["slow"]])
    for i, g in d[m].groupby("id"):
        cell = [
            " / ".join(f"{p.loc[g.index, f'{v}|{k}'].mean():.0%}" for k in LABELS)
            + f" (P(Bad) {p.loc[g.index, f'{v}|P(Bad)'].mean():.2f})"
            for v in ("V0", "V1")
        ]
        lines.append(
            f"  {i:<14}{LABELS[g['label'].iloc[0]]:<9}{len(g):>5}   {cell[0]}  ->  {cell[1]}"
        )
    y = d.loc[m, "label"].to_numpy()
    right = [
        np.mean([p.loc[j, f"{v}|{LABELS[k]}"] for j, k in zip(d.index[m], y, strict=True)])
        for v in ("V0", "V1")
    ]
    lines.append(f"  right calls: {right[0]:.0%} -> {right[1]:.0%}")
    return lines


CONCLUSION = """IN PLAIN WORDS (written by hand from the tables above)
- Slow clips: B064 and B056 are slow in hops and jumps, and their other movements change slowly too;
  B207 as well, but it has one attempt and no hops. B059 is doubtful: long clips, but the child hardly
  moves and the tempo is normal, so the low gravity may be a small bob instead of slow video.
- The rule "hops first" flags 11 more children. 10 of them jump with normal gravity (8.1 to 11.2), which
  slow motion can't show; B352 has no jump to check. Correcting or dropping all 15 makes the AUC
  worse (-0.016 and -0.014), so the main V1 and V2 use only the 4.
- Fixing (V1): macro F1 +0.010 on test A, 8/10 wins, but the range over children (-0.002 to +0.026)
  touches zero. Without the slow children in the test it is +0.004: most of the gain is their own
  calls, 46% -> 76% right, nearly all from B064 (4 Perfect attempts, called Good before).
- Dropping (V2): macro F1 +0.002, AUC -0.006. Fixing is better than dropping.
- Screening hardly changes: V1 AUC -0.002, specificity +0.000 / +0.006. Slow motion makes Perfect look
  like Good, it does not make a child look Bad. The simulation says the same: slowing every clip 2x
  costs Perfect F1 0.07, the AUC does not fall, and correcting the time brings F1 back.
- Why: the hip shift is measured up to 0.35 s after landing. In slow motion that is half the real time,
  so the measured jump is too short (simulation: jump_size 1.95 -> 1.16, corrected 1.93)."""


def report(d: pd.DataFrame, c: pd.DataFrame, sets: dict) -> None:
    s, p = pd.read_csv(SCORE_FILE), pd.read_csv(PROB_FILE)
    assert (p["view"] == d["view"]).all()
    old = pd.read_csv(REPORTS / "t3_filter4_compare_2026-12-20_seeds.csv")
    old = old[(old["version"] == "R0 - F4") & (old["test"] == "B") & (old["draw"] == 1)]
    both = s[(s["version"] == "V0") & (s["test"] == "B")].merge(old, on=["repeat", "seed"])
    assert len(both) == 50 and np.allclose(both["macro_f1_x"], both["macro_f1_y"], atol=2e-5)
    t = tests(d, c)
    slow = d["child"].isin(c.index[c["slow"]])
    cls, scr = METRICS[:5], METRICS[5:]
    lines = [
        "Task 3, group B: slow-motion clips (2026-12-20). Definitions at the top of "
        "scripts/experiments/task3_cleaning/t3_slow_video.py.",
        f"V0 = R0 minus filter 4, equal to the earlier run in all 50 runs. Test A {t['A'].sum()} views "
        f"({int((slow & t['A']).sum())} of slow children), B {t['B'].sum()}, A' {t[chr(65) + chr(39)].sum()}",
        "",
        f"1. SLOW FACTOR  {int(c['flag'].sum())} children with k >= {FLAG}, "
        f"{int(c['slow'].sum())} of them slow in their jumps too",
        *child_lines(c),
        "",
        "3. FIX  every time in the task 3 clues comes from the time stamps (jump window 0.45 s, shortest",
        "air 0.06 s, gaps 0.15 / 0.25 s, all windows around the jump, air_s), nothing is counted in",
        "frames. So time / k corrects all 17 clues and none stays wrong, except for an error in k.",
        *clue_lines(d, c, sets),
        "",
        "4. COMPARE  mean of 10 repeats x 5 seeds",
    ]
    for name, title in (("A", "test A"), ("B", "test B"), ("A'", "test A' (no slow children)")):
        lines += [title, *compare_lines(s, name, cls), *compare_lines(s, name, scr), ""]
    lines += ["children drawn again, test A, against V0"]
    lines += [bootstrap(d, p, t["A"], v) for v in ("V1", "V2", "V1 all flagged", "V2 all flagged")]
    lines += ["", "the slow children themselves", *own_lines(d, c, p), ""]
    q = s[s["test"] == "A'"].groupby("version")[METRICS].mean()
    lines += ["SIMULATION  the V0 forests on test A', all clips slowed 2x"]
    lines += [f"  {'':<22}" + "".join(f"{k:>11}" for k in METRICS)]
    for v, name in (
        ("V0", "normal speed"),
        ("sim", "2x slow"),
        ("sim_fixed", "2x slow, corrected"),
    ):
        lines.append(f"  {name:<22}" + "".join(f"{q.loc[v, k]:>11.3f}" for k in METRICS))
    if CONCLUSION:
        lines += ["", CONCLUSION]
    TEXT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", help="the line copied from the page")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.answers is not None:
        return save_answers(args.answers)
    d = load()
    with ProcessPoolExecutor(WORKERS) as pool:
        c = child_table(pool, d)
        sets = clue_sets(pool, d, c)
    c.round(4).to_csv(CHILD_FILE)
    if not ANSWER_FILE.exists():
        write_page(d, c)
    if args.prepare:
        return print("\n".join([*child_lines(c), "", *clue_lines(d, c, sets)]))
    if not args.report:
        model_runs(d, c, sets)
    report(d, c, sets)


if __name__ == "__main__":
    main()
