"""EXPERIMENT, task 3, group B: do clues from the child's OTHER attempts help? Changes no existing file
and writes no model file.

Base = V1 of t3_final_compare.py: same rows, splits (10 x 5 folds by child), forest and seeds 1 to 5.
Context clues, from the same child's other task 3 attempts on the SAME camera: median and max of
jump_size, best_jump_size and arm_range; share of them with no jump found; this jump minus that median
(for the same three clues). -9 = missing, as in the normal clues: no other attempt, or not measured.
A jump that was not found counts as jump_size 0 (as in the normal clue) and is left out of the other two.
Labels of other attempts are never a clue, nor is the number of attempts. No attempt is filtered out of
the context (the app can't know which clips are bad); slow clips have the corrected time, as in V1.

Versions
  V1       the 17 clues
  C-all    V1 + context from all other attempts (score at the end of the session)
  C-past   V1 + context from earlier attempts only (score right away)
  C-task   V1 + the child's task 1 and task 2 clues, same camera: median over the attempts, computed with
           today's features/clues.py (runs/clue_table.csv has older task 1 values), slow children / k
  CONTROL  C-all, but the other attempts are those of a random other child: a new draw per repeat, from
           the same fold (so train and test never mix), as many attempts as the child's own context has
Learning curve: V1 trained on 40 / 60 / 80 / 100% of the training children, nested, new draw per fold.

Rule, fixed before the run: a version replaces V1 only if, on all views, its mean macro F1 change is over
0 with at least 8 of 10 wins, the 95% range over children stays above 0, its mean macro F1 is higher than
CONTROL's, and Bad recall and specificity at 0.90 sensitivity do not drop by more than 0.01.

Groups in the report, also fixed before the run (they use labels, the models never do):
  strong child  another attempt is labelled Perfect        weak child  other attempts, none Perfect
  short jump    median best_jump_size over the cameras under 1.25 torso lengths
  found         called Bad in at least half of the 50 runs
Every fold is saved in runs/t3_child_context_parts/ as soon as it is done; a new start continues there.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_models/t3_child_context.py     (about 10 minutes)
      ... --report   rewrites the report from the saved folds
      ... --smoke DIR   2 repeats, written to DIR, to test the code
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # before numpy: one thread per worker
    os.environ[_name] = "1"

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE), str(HERE.parent / "task3_cleaning")]

import t3_final_compare as final  # noqa: E402
from t3_combo_compare import mean_table  # noqa: E402
from t3_filter4_compare import FOLDS, KNOWN, SEED, load  # noqa: E402
from t3_model_search import METRICS, change_text  # noqa: E402

from data.load_b import DEFAULT_ZIP, load_try, parse_name  # noqa: E402
from features import clues as fc  # noqa: E402
from model.train_rf import features_for, make_forest  # noqa: E402

REPORTS = ROOT / "reports"
PARTS = ROOT / "runs" / "t3_child_context_parts"
TEXT_FILE, SCORE_FILE = REPORTS / "t3_child_context.txt", REPORTS / "t3_child_context.csv"
REPEATS = final.REPEATS
VERSIONS = {
    "V1": "the 17 clues",
    "C-all": "V1 + all other attempts",
    "C-past": "V1 + earlier attempts only",
    "C-task": "V1 + task 1 and task 2 clues",
    "CONTROL": "C-all from a random other child",
}
CURVE = {"V1 40%": 0.4, "V1 60%": 0.6, "V1 80%": 0.8}
SIZES = ("jump_size", "best_jump_size", "arm_range")
CONTEXT = [f"{c}_{k}" for c in SIZES for k in ("median", "max", "minus")] + ["no_jump_share"]
SHORT, MISSING = 1.25, -9.0


# ---------------------------------------------------------------- clues


def context(own: np.ndarray, others: list[np.ndarray]) -> np.ndarray:
    """Context clues per view. own: SIZES and "no jump found" per view, NaN = not measured;
    others: the rows each view may look at."""
    out = np.full((len(own), len(CONTEXT)), np.nan)
    for i, rows in enumerate(others):
        if not len(rows):
            continue
        for j in range(len(SIZES)):
            seen = own[rows, j]
            seen = seen[np.isfinite(seen)]
            if len(seen):
                mid = np.median(seen)
                out[i, 3 * j : 3 * j + 3] = mid, seen.max(), own[i, j] - mid
        out[i, -1] = own[rows, -1].mean()
    assert not (out <= MISSING).any()
    return np.where(np.isfinite(out), out, MISSING)


def same_child(d: pd.DataFrame, past: bool) -> list[np.ndarray]:
    kid, cam, n = (d[c].to_numpy() for c in ("child", "camera", "attempt"))
    found = []
    for i in range(len(d)):
        m = (kid == kid[i]) & (cam == cam[i]) & (n < n[i] if past else n != n[i])
        found.append(np.flatnonzero(m))
    return found


def random_child(d: pd.DataFrame, fold: np.ndarray, r: int) -> list[np.ndarray]:
    """Per view as many attempts as its own context has, from one random other child of the fold."""
    rng = np.random.default_rng([SEED, 9100, r])
    kid, cam, n = (d[c].to_numpy() for c in ("child", "camera", "attempt"))
    count = d.groupby("child")["attempt"].nunique()
    home = pd.Series(fold, index=kid).groupby(level=0).first()
    mine = same_child(d, past=False)
    donor, order = {}, {}
    for c in count.index:
        pool = [k for k in count.index if k != c and home[k] == home[c] and k not in KNOWN]
        need = min(count[c] - 1, max(count[k] for k in pool))
        donor[c] = rng.choice([k for k in pool if count[k] >= need])
        for a in np.unique(n[kid == c]):
            order[c, a] = rng.permutation(np.unique(n[kid == donor[c]]))
    found = []
    for i in range(len(d)):
        rows = [
            np.flatnonzero((kid == donor[kid[i]]) & (cam == cam[i]) & (n == a))
            for a in order[kid[i], n[i]]
        ]
        rows = np.concatenate(rows)[: len(mine[i])]
        assert (kid[rows] != kid[i]).all() and (fold[rows] == fold[i]).all()
        found.append(rows)
    return found


def read_other_tasks(job: tuple[list[str], dict]) -> list[dict]:
    warnings.simplefilter("ignore", RuntimeWarning)
    names, ks = job
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for n in names:
            info = parse_name(n)
            try:
                tr = load_try(z, n)
            except ValueError:  # under 30 frames
                continue
            c = fc.timeline_and_compute(info["task"], tr.points, tr.t / ks.get(info["child"], 1.0))
            clues = {f"t{info['task']}_{k}": c[1][k] for k in features_for(info["task"])}
            rows.append({"child": info["child"], "camera": info["camera"], **clues})
    return rows


def other_tasks(d: pd.DataFrame, ks: dict) -> tuple[np.ndarray, str]:
    """Median task 1 and task 2 clues of the child on the camera of the view."""
    code = [ROOT / p for p in ("features/clues.py", "data/load_b.py", "common/pick.py")]
    code.append(ROOT / "common" / "geometry.py")
    mark = joblib.hash(([p.read_bytes() for p in code], ks, DEFAULT_ZIP.stat().st_size))
    path = PARTS / "task1_task2_clues.joblib"
    if not (path.exists() and joblib.load(path)["mark"] == mark):
        kids = set(d["child"])
        names = zipfile.ZipFile(DEFAULT_ZIP).namelist()
        names = [n for n in names if "_GMS_1_" in n or "_GMS_2_" in n]
        names = sorted(n for n in names if n.endswith(".json") and Path(n).name[:4] in kids)
        jobs = [(names[i :: final.WORKERS * 4], ks) for i in range(final.WORKERS * 4)]
        with ProcessPoolExecutor(final.WORKERS) as pool:
            rows = [r for part in pool.map(read_other_tasks, jobs) for r in part]
        save(path, {"mark": mark, "rows": pd.DataFrame(rows)})
    table = joblib.load(path)["rows"]
    cols = [f"t{t}_{k}" for t in (1, 2) for k in features_for(t)]
    mid = table.groupby(["child", "camera"])[cols].median()
    x = mid.reindex(pd.MultiIndex.from_frame(d[["child", "camera"]])).to_numpy(float)
    assert np.nanmin(x) > MISSING
    n1, n2 = (int(np.isnan(x[:, cols.index(c)]).sum()) for c in ("t1_sway", "t2_hops"))
    text = f"{len(table)} clips; views without task 1: {n1}, without task 2: {n2}"
    return np.where(np.isfinite(x), x, MISSING), text


# ---------------------------------------------------------------- the runs


def save(path: Path, what: dict) -> None:
    part = path.with_suffix(f".tmp{os.getpid()}")
    joblib.dump(what, part, compress=3)
    os.replace(part, path)  # whole file or no file


def outer_folds(y: np.ndarray, kid: np.ndarray):
    for r in range(REPEATS):
        cv = GroupKFold(FOLDS, shuffle=True, random_state=SEED + r)
        for f, (train, test) in enumerate(cv.split(y, y, kid)):
            assert not set(kid[train]) & set(kid[test])
            yield r, f, train, test


def make_jobs(d: pd.DataFrame, x: dict, rows: np.ndarray) -> list[tuple]:
    """(path, version, repeat, matrix, train rows, test rows), V1 first."""
    y, kid = d["label"].to_numpy(int), d["child"].to_numpy(str)
    own = d[["n_air"]].assign(**{c: x["V1"][:, features_for(3).index(c)] for c in SIZES})
    own["none"] = x["V1"][:, features_for(3).index("n_air")] == 0
    own = own[[*SIZES, "none"]].to_numpy(float)
    own[own == MISSING] = np.nan
    x["C-all"] = np.hstack([x["V1"], context(own, same_child(d, past=False))])
    x["C-past"] = np.hstack([x["V1"], context(own, same_child(d, past=True))])
    fold = np.full((REPEATS, len(d)), -1)
    splits = list(outer_folds(y, kid))
    for r, f, _, test in splits:
        fold[r, test] = f
    for r in range(REPEATS):
        x["CONTROL", r] = np.hstack([x["V1"], context(own, random_child(d, fold[r], r))])
    jobs = []
    for v in (*VERSIONS, *CURVE):
        for r, f, train, test in splits:
            key = "V1" if v in CURVE else ("CONTROL", r) if v == "CONTROL" else v
            mine = train[rows[train]]
            if v in CURVE:
                kids = np.random.default_rng([SEED, 9000, r, f]).permutation(np.unique(kid[mine]))
                mine = mine[np.isin(kid[mine], kids[: round(CURVE[v] * len(kids))])]
            path = PARTS / f"{v.replace(' ', '_').replace('%', '')}_r{r}_f{f}.joblib"
            jobs.append((path, v, r, key, mine, test))
    return jobs


def mark_of(job: tuple, x: dict, y: np.ndarray) -> str:
    """A saved fold only counts if its clues, rows, labels and forest settings are the same."""
    _, _, _, key, train, test = job
    forest = repr(sorted(make_forest().get_params().items()))
    return joblib.hash((x[key], y, train, test, list(final.SEEDS), forest))


def one_fold(job: tuple) -> str:
    t = time.perf_counter()
    (path, _, _, key, train, test), mark = job
    p = np.array([final.fit_predict((key, train, test, s)) for s in final.SEEDS])
    assert np.isfinite(p).all() and p.shape[2] == 3
    save(path, {"mark": mark, "test": test, "p": p})
    return f"{path.stem} {time.perf_counter() - t:.0f} s"


def run(jobs: list, x: dict, y: np.ndarray, title: str) -> None:
    marked = [(j, mark_of(j, x, y)) for j in jobs]
    todo = [j for j in marked if not (j[0][0].exists() and joblib.load(j[0][0])["mark"] == j[1])]
    print(f"{title}: {len(todo)} of {len(jobs)} folds to do", flush=True)
    if not todo:
        return
    t = time.perf_counter()
    with ProcessPoolExecutor(
        final.WORKERS, initializer=final.start_worker, initargs=(x, y)
    ) as pool:
        for k, line in enumerate(pool.map(one_fold, todo), start=1):
            if k % 10 == 0 or k == len(todo):
                gone = (time.perf_counter() - t) / 60
                print(f"{k}/{len(todo)} {gone:.1f} min  {line}", flush=True)


def collect(jobs: list, x: dict, y: np.ndarray) -> dict[str, np.ndarray]:
    """Test probabilities per version: repeat, seed, view, class."""
    prob = {}
    for job in jobs:
        path, v, r, _, _, test = job
        got = joblib.load(path)
        assert got["mark"] == mark_of(job, x, y) and (got["test"] == test).all()
        p = prob.setdefault(v, np.full((REPEATS, len(final.SEEDS), len(y), 3), np.nan))
        p[r][:, test] = got["p"]
    assert all(np.isfinite(p).all() for p in prob.values())
    return prob


# ---------------------------------------------------------------- report


def scores(y: np.ndarray, prob: dict, masks: dict) -> pd.DataFrame:
    out = []
    for t, m in masks.items():
        for v, p in prob.items():
            for r in range(p.shape[0]):
                for j, s in enumerate(final.SEEDS):
                    q = p[r, j, m]
                    bad = float((q[y[m] == 0].argmax(axis=1) == 0).mean())
                    row = {"test": t, "version": v, "repeat": r, "seed": s, "n": int(m.sum())}
                    out.append(row | final.all_scores(y[m], q) | {"recall_bad": bad})
    return pd.DataFrame(out)


class Compare:
    """Changes per repeat, and their 95% range over children (the draws of t3_final_compare.py)."""

    def __init__(self, d: pd.DataFrame, prob: dict, masks: dict) -> None:
        self.d, self.masks, self.table = d, masks, mean_table(d, prob)
        self.s = scores(d["label"].to_numpy(int), prob, masks)
        n = d["child"].nunique()
        self.w = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, final.DRAWS)
        self.w, self.of_all = self.w.astype(float), pd.Index(pd.factorize(d["child"])[1])
        self.saved = {}

    def kids(self, m: np.ndarray) -> np.ndarray:
        return self.w[:, self.of_all.get_indexer(pd.factorize(self.d.loc[m, "child"])[1])]

    def draws(self, t: str, v: str) -> dict:
        if (t, v) not in self.saved:
            m = self.masks[t]
            ww = self.kids(m)
            now = final.weighted(self.d, self.table, m, v, ww)
            bad = (self.d.loc[m, "label"] == 0).to_numpy()
            view = ww[:, pd.factorize(self.d.loc[m, "child"])[0]][:, bad]
            hit = self.table.loc[m, f"{v}|Bad"].to_numpy()[bad]
            self.saved[t, v] = now | {"recall_bad": (view * hit).sum(1) / view.sum(1)}
        return self.saved[t, v]

    def mean(self, t: str, v: str, c: str) -> float:
        g = self.s[(self.s["test"] == t) & (self.s["version"] == v)]
        return float(g[c].mean())

    def change(self, t: str, v: str, base: str, c: str) -> tuple:
        g = self.s[self.s["test"] == t].groupby(["version", "repeat"])[c].mean()
        e = (g.loc[v] - g.loc[base]).to_numpy()
        lo, hi = np.nanquantile(self.draws(t, v)[c] - self.draws(t, base)[c], [0.025, 0.975])
        return e, lo, hi


HEAD = "   mean     min     max   wins   95% range over children"


def match_lines(s: pd.DataFrame) -> tuple[list[str], bool]:
    old = pd.read_csv(REPORTS / f"{final.NAME}.csv")
    old = old[old["version"] == "V1"].assign(test=lambda q: q["test"].map({1: "all", 2: "clean"}))
    lines, fine = ["CHECK  V1 against t3_final_compare_2026-12-20, run by run"], True
    for t in ("all", "clean"):
        now = s[(s["version"] == "V1") & (s["test"] == t)]
        both = now.merge(old[old["test"] == t], on=["repeat", "seed"], suffixes=("", "_old"))
        far = max(float((both[c] - both[f"{c}_old"]).abs().max()) for c in final.METRICS)
        ok = len(both) == len(now) and far < 2e-5 and (both["n"] == both["n_old"]).all()
        fine &= bool(ok)
        lines.append(
            f"  {t:<6}{'MATCH' if ok else 'NO MATCH'} ({len(both)} runs, {len(final.METRICS)} "
            f"metrics, largest difference {far:.6f})"
        )
    return lines, fine


def test_lines(c: Compare, t: str, title: str) -> list[str]:
    n = c.d.loc[c.masks[t], "label"].value_counts().reindex([0, 1, 2]).tolist()
    lines = ["", f"TEST  {title}: {sum(n)} views, Bad/Good/Perfect {n}"]
    lines.append(f"  {'':<21}" + "".join(f"{v:>9}" for v in VERSIONS))
    for m, text in METRICS.items():
        lines.append(f"  {text:<21}" + "".join(f"{c.mean(t, v, m):>9.3f}" for v in VERSIONS))
    lines += ["", f"  {'change vs V1':<21}{HEAD}"]
    for v in list(VERSIONS)[1:]:
        lines.append(f"  {v}")
        for m, text in METRICS.items():
            lines.append(f"    {text:<19}{change_text(*c.change(t, v, 'V1', m))}")
    lines += ["", f"  {'macro F1 vs CONTROL':<21}{HEAD}"]
    for v in ("C-all", "C-past", "C-task"):
        lines.append(f"    {v:<19}{change_text(*c.change(t, v, 'CONTROL', 'macro_f1'))}")
    return lines


def rule_line(c: Compare, v: str) -> str:
    e, lo, _ = c.change("all", v, "V1", "macro_f1")
    more = c.mean("all", v, "macro_f1") - c.mean("all", "CONTROL", "macro_f1")
    bad = c.change("all", v, "V1", "recall_bad")[0].mean()
    spec = c.change("all", v, "V1", "spec90")[0].mean()
    parts = {
        f"mean {e.mean():+.3f}": e.mean() > 0,
        f"wins {int((e > 0).sum())}/{len(e)}": (e > 0).sum() >= 0.8 * len(e),
        f"range from {lo:+.3f}": lo > 0,
        f"vs CONTROL {more:+.3f}": more > 0,
        f"Bad recall {bad:+.3f}": bad >= -0.01,
        f"spec. at 0.90 {spec:+.3f}": spec >= -0.01,
    }
    text = ", ".join(f"{k} {'ok' if ok else 'NO'}" for k, ok in parts.items())
    return f"  {v:<8}{'REPLACES V1' if all(parts.values()) else 'does not replace V1'}: {text}"


def anchor_lines(c: Compare) -> list[str]:
    lines = [
        "",
        "ABILITY OR ANCHORING  children with 2 or more attempts, so both rows have the same children.",
        "  If the other attempts only show ability, they should help attempt 1 too. If the expert was",
        "  anchored by what came before, they should help later attempts more.",
    ]
    names = {"first": "attempt 1", "later": "later attempts"}
    for m in ("macro_f1", "kappa", "recall_bad", "auc"):
        lines += ["", f"  {METRICS[m]:<30}{'V1':>7}{'new':>7} {HEAD}"]
        for v in ("C-all", "C-past", "CONTROL"):
            for t, text in names.items():
                a, b = c.mean(t, "V1", m), c.mean(t, v, m)
                cells = change_text(*c.change(t, v, "V1", m))
                lines.append(f"  {v + ', ' + text:<30}{a:>7.3f}{b:>7.3f} {cells}")
            gain = {t: c.change(t, v, "V1", m)[0] for t in names}
            boot = {t: c.draws(t, v)[m] - c.draws(t, "V1")[m] for t in names}
            lo, hi = np.nanquantile(boot["later"] - boot["first"], [0.025, 0.975])
            cells = change_text(gain["later"] - gain["first"], lo, hi)
            lines.append(f"  {'  later minus attempt 1':<30}{'':>14} {cells}")
    lines.append(
        "  C-past has no context on attempt 1: a change there only comes from the new forest."
    )
    return lines


def risk_lines(d: pd.DataFrame, c: Compare, prob: dict) -> list[str]:
    y = d["label"].to_numpy(int)
    strong, weak, short = (d[k].to_numpy() for k in ("strong", "weak", "short"))
    groups = {
        "weak jumps, strong child: label Bad": (strong & (y == 0), 0),
        "good jumps, weak child: label Perfect": (weak & (y == 2), 2),
        "good jumps, weak child: label Good": (weak & (y == 1), 1),
        "short jump, strong child: Bad or Good": (strong & short & (y < 2), None),
        "short jump, strong child: Perfect": (strong & short & (y == 2), 2),
        "for comparison: Bad, weak child": (weak & (y == 0), 0),
        "for comparison: Perfect, strong child": (strong & (y == 2), 2),
    }
    call = {v: prob[v].argmax(-1) for v in VERSIONS}
    lines = [
        "",
        "RISK  share of the calls that are right, and what the calls are (Bad/Good/Perfect)",
        "  strong child = another attempt is labelled Perfect; weak child = other attempts, none Perfect",
    ]
    for title, (m, _) in groups.items():
        lines += [
            "",
            f"  {title}: {int(m.sum())} views, {d.loc[m, 'id'].nunique()} attempts, "
            f"{d.loc[m, 'child'].nunique()} children",
        ]
        code = pd.factorize(d.loc[m, "child"])[0]
        ww = c.kids(m)[:, code]
        hit = {v: (call[v][..., m] == y[m]) for v in VERSIONS}
        for v in ("V1", "C-all", "C-past", "CONTROL"):
            mix = "/".join(f"{(call[v][..., m] == k).mean():.0%}" for k in range(3))
            text = f"    {v:<9}right {hit[v].mean():>4.0%}   calls {mix:<14}"
            if v != "V1":
                e = hit[v].mean(axis=(1, 2)) - hit["V1"].mean(axis=(1, 2))
                per = hit[v].mean(axis=(0, 1)) - hit["V1"].mean(axis=(0, 1))
                with np.errstate(invalid="ignore"):
                    lo, hi = np.nanquantile((ww * per).sum(1) / ww.sum(1), [0.025, 0.975])
                text += change_text(e, lo, hi)
            else:
                text += HEAD
            lines.append(text)
    a, b = (c.table[f"{v}|Bad"].to_numpy() for v in ("V1", "C-all"))
    lost, won = (y == 0) & (a >= 0.5) & (b < 0.5), (y == 0) & (a < 0.5) & (b >= 0.5)
    lines += [
        "",
        f"  Bad views that V1 finds and C-all misses: {int(lost.sum())} of {int((y == 0).sum())} "
        f"({d.loc[lost, 'child'].nunique()} children; strong child {int((lost & strong).sum())}, weak "
        f"child {int((lost & weak).sum())}). The other way round: {int(won.sum())} "
        f"(strong child {int((won & strong).sum())}, weak child {int((won & weak).sum())}).",
        "  'Bad calls' = share of the 50 runs; sizes in torso lengths, same camera; -9 = missing",
    ]
    for title, m in (("V1 finds, C-all misses", lost), ("C-all finds, V1 misses", won)):
        lines += [
            "",
            f"  {title:<24}{'Bad calls':>18}{'C-all calls':>16}{'best jump':>11}{'others, median':>16}"
            "   labels of the other attempts",
            f"  {'view':<24}{'V1':>9}{'C-all':>9}{'Good/Perf.':>16}",
        ]
        for i in np.flatnonzero(m):
            mix = "/".join(f"{c.table.loc[i, f'C-all|{k}']:.0%}" for k in ("Good", "Perfect"))
            lines.append(
                f"  {d.loc[i, 'view']:<24}{a[i]:>9.0%}{b[i]:>9.0%}{mix:>16}{d.loc[i, 'size']:>11.2f}"
                f"{d.loc[i, 'others_size']:>16.2f}   {d.loc[i, 'others']}"
            )
    return lines


def curve_lines(d: pd.DataFrame, c: Compare, jobs: list) -> list[str]:
    kid, steps = d["child"].to_numpy(), [*CURVE, "V1"]
    n = {v: np.mean([len(set(kid[j[4]])) for j in jobs if j[1] == v]) for v in steps}
    lines = [
        "",
        "LEARNING CURVE  V1 with fewer training children, all views, tested on the same children",
    ]
    lines.append(f"  {'':<21}" + "".join(f"{v if v != 'V1' else 'V1 100%':>9}" for v in steps))
    lines.append(f"  {'training children':<21}" + "".join(f"{n[v]:>9.0f}" for v in steps))
    for m, text in METRICS.items():
        lines.append(f"  {text:<21}" + "".join(f"{c.mean('all', v, m):>9.3f}" for v in steps))
    for m in ("macro_f1", "auc", "recall_bad"):
        lines += ["", f"  {'step, ' + METRICS[m]:<21}{HEAD}"]
        for a, b in (*zip(steps, steps[1:], strict=False), (steps[0], "V1")):
            text = f"{a[3:]} to {b[3:] or '100%'}"
            lines.append(f"    {text:<19}{change_text(*c.change('all', b, a, m))}")
    return lines


def add_groups(d: pd.DataFrame, x: dict) -> None:
    """Groups for the report only; labels of other attempts never reach a model."""
    one = d.groupby("id").agg(child=("child", "first"), label=("label", "first"))
    size = x["V1"][:, features_for(3).index("best_jump_size")]
    d["size"] = size
    d["others_size"] = x["C-all"][:, 17 + CONTEXT.index("best_jump_size_median")]
    mid = pd.Series(np.where(size == MISSING, np.nan, size)).groupby(d["id"]).median()
    d["short"] = d["id"].map(mid).lt(SHORT).to_numpy()
    rest = {
        i: one.loc[(one["child"] == r.child) & (one.index != i), "label"] for i, r in one.iterrows()
    }
    d["strong"] = d["id"].map({i: bool((v == 2).any()) for i, v in rest.items()})
    d["weak"] = d["id"].map({i: bool(len(v) and not (v == 2).any()) for i, v in rest.items()})
    text = {
        i: ", ".join(
            f"{int((v == k).sum())} {w}" for k, w in enumerate(final.LABELS) if (v == k).any()
        )
        for i, v in rest.items()
    }
    d["others"] = d["id"].map(text).replace("", "none")


def report(d: pd.DataFrame, x: dict, rows: np.ndarray, jobs: list, prob: dict, notes: str) -> None:
    masks = {"all": final.tests(d)[1], "clean": final.tests(d)[2]}
    many = d.groupby("child")["attempt"].transform("nunique").to_numpy() > 1
    first = d["attempt"].to_numpy() == 1
    masks |= {"first": many & first, "later": many & ~first}
    c = Compare(d, prob, masks)
    c.s.round(5).to_csv(SCORE_FILE, index=False)
    alone = int((x["C-all"][:, -1] == MISSING).sum())
    start = int((x["C-past"][:, -1] == MISSING).sum())
    lines = [
        "Task 3 (standing long jump), group B: clues from the child's other attempts",
        "Method at the top of scripts/experiments/task3_models/t3_child_context.py.",
        "",
        "VERSIONS  " + f"{int(rows.sum())} training views, {REPEATS} repeats x 5 seeds",
    ]
    for v, text in VERSIONS.items():
        k = x[("CONTROL", 0) if v == "CONTROL" else v].shape[1]
        lines.append(f"  {v:<9}{text:<34}{k} clues")
    lines += [
        f"  views without context: C-all {alone}, C-past {start} (attempt 1); C-task: {notes}",
        "",
        *match_lines(c.s)[0],
        *test_lines(c, "all", "all views, original expert labels (HEADLINE)"),
        *test_lines(c, "clean", "clean views"),
        "  * = the 95% range does not include 0",
        "",
        "RULE  (fixed before the run)",
        *[rule_line(c, v) for v in ("C-all", "C-past", "C-task")],
        *anchor_lines(c),
        *risk_lines(d, c, prob),
        *curve_lines(d, c, jobs),
    ]
    TEXT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main() -> None:
    global PARTS, TEXT_FILE, SCORE_FILE, REPEATS
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="use the saved folds")
    ap.add_argument("--smoke", type=Path, help="2 repeats, written to this folder")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
    if args.smoke:
        PARTS, REPEATS = args.smoke / "parts", 2
        TEXT_FILE, SCORE_FILE = args.smoke / "report.txt", args.smoke / "scores.csv"
    PARTS.mkdir(parents=True, exist_ok=True)
    if os.name == "nt" and not args.report:  # keep the laptop awake while this program runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    d = load()
    built, rows, ks = final.build(d)
    x, rows, y = {"V1": built["V1"]}, rows["V1"], d["label"].to_numpy(int)
    more, notes = other_tasks(d, ks)
    x["C-task"] = np.hstack([x["V1"], more])
    jobs = make_jobs(d, x, rows)
    add_groups(d, x)
    base = [j for j in jobs if j[1] == "V1"]
    if not args.report:
        run(base, x, y, "V1")
    masks = {"all": final.tests(d)[1], "clean": final.tests(d)[2]}
    lines, fine = match_lines(scores(y, collect(base, x, y), masks))
    print("\n".join(lines), flush=True)
    if not fine:
        raise SystemExit("V1 is not the V1 of t3_final_compare: stopped before the other versions")
    if not args.report:
        run([j for j in jobs if j[1] != "V1"], x, y, "other versions")
    report(d, x, rows, jobs, collect(jobs, x, y), notes)


if __name__ == "__main__":
    main()
