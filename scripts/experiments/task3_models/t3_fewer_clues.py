"""EXPERIMENT, task 3, group B: do FEWER clues work better? Changes no existing file and writes no
model file.

Base = V1 of t3_final_compare.py: same rows, splits (10 x 5 folds by child), forest and seeds 1 to 5.
Clues are chosen inside each outer training set only, so a test child never has a say in them:
backward elimination with an inner 4-fold by child. Every step removes the clue whose removal gives the
best inner score (pooled macro F1 over the outer training set, forest seed 0; ties: the first clue),
from 17 down to 4 clues.

Versions
  V1       the 17 clues
  S-best   the size with the best inner score (ties: the fewest clues)
  S-small  the smallest size with an inner score within 0.005 of the best
  CONTROL  random clues, as many as S-best has in that fold, a new draw per outer fold

Rule, fixed before the run: a version replaces V1 only if, on all views, its mean macro F1 change is over
0 with at least 8 of 10 wins, the 95% range over children stays above 0, its mean macro F1 is higher than
CONTROL's, and Bad recall and specificity at 0.90 sensitivity do not drop by more than 0.01.

The search needs about 29,000 forests. forest_fast grows them with scikit-learn's own compiled tree
builder but without the Python work around each tree. In every outer fold it is checked bit for bit
against the normal forest, and all test predictions come from the normal forest.
Every fold is saved in runs/t3_fewer_clues_parts/ as soon as it is done; a new start continues there.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_models/t3_fewer_clues.py     (prints the time after 1 fold)
      ... --report   rewrites the report from the saved folds
      ... --smoke DIR   1 repeat, only down to 15 clues, written to DIR, to test the code
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # before numpy: one thread per worker
    os.environ[_name] = "1"

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.tree._classes import CRITERIA_CLF, DENSE_SPLITTERS  # noqa: E402
from sklearn.tree._tree import DepthFirstTreeBuilder, Tree  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE), str(HERE.parent / "task3_cleaning")]

import t3_final_compare as final  # noqa: E402
from t3_child_context import (  # noqa: E402
    HEAD,
    Compare,
    match_lines,
    outer_folds,
    rule_line,
    save,
    scores,
)
from t3_filter4_compare import SEED, load  # noqa: E402
from t3_model_search import METRICS, change_text  # noqa: E402

from model.train_rf import features_for, make_forest  # noqa: E402

REPORTS = ROOT / "reports"
PARTS = ROOT / "runs" / "t3_fewer_clues_parts"
TEXT_FILE, SCORE_FILE = REPORTS / "t3_fewer_clues.txt", REPORTS / "t3_fewer_clues.csv"
CLUES = features_for(3)
REPEATS, INNER, LEAST, CLOSE = final.REPEATS, 4, 4, 0.005
VERSIONS = {
    "V1": "the 17 clues",
    "S-best": "best inner size",
    "S-small": "smallest size within 0.005",
    "CONTROL": "random clues, as many as S-best",
}


# ---------------------------------------------------------------- forests


def forest(cols: tuple, train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
    """The current random forest on some of the clues."""
    x = _X[:, list(cols)]
    f = make_forest(seed).set_params(n_jobs=1).fit(x[train], _Y[train])
    assert (f.classes_ == [0, 1, 2]).all()
    return f.predict_proba(x[test])


def tree_draws(y: np.ndarray, seed: int, trees: int) -> list[tuple[int, np.ndarray]]:
    """Seed and bootstrap counts of every tree, as RandomForestClassifier.fit draws them. They do not
    depend on the clues, so one draw serves every clue set."""
    w = compute_sample_weight("balanced", y)
    p, n, big = w / w.sum(), len(y), np.iinfo(np.int32).max
    rng, out = np.random.RandomState(seed), []
    for s in [rng.randint(big) for _ in range(trees)]:
        rows = np.random.RandomState(s).choice(n, n, replace=True, p=p)
        out.append((s, np.bincount(rows, minlength=n).astype(np.float64)))
    return out


def forest_fast(cols: tuple, train: np.ndarray, test: np.ndarray, draws: list) -> np.ndarray:
    """The same probabilities as forest(), bit for bit."""
    a = np.ascontiguousarray(_X[np.ix_(train, cols)], dtype=np.float32)
    b = np.ascontiguousarray(_X[np.ix_(test, cols)], dtype=np.float32)
    y = np.ascontiguousarray(_Y[train].reshape(-1, 1), dtype=np.float64)
    k, leaf = np.array([3], dtype=np.intp), make_forest().min_samples_leaf
    per_split, deep = max(1, int(np.sqrt(len(cols)))), np.iinfo(np.int32).max
    total = np.zeros((len(test), 3))
    for s, w in draws:
        split = DENSE_SPLITTERS["best"](
            CRITERIA_CLF["gini"](1, k), per_split, leaf, 0.0, np.random.RandomState(s), None
        )
        tree = Tree(len(cols), k, 1)
        DepthFirstTreeBuilder(split, 2 * leaf, leaf, 0.0, deep, 0.0).build(tree, a, y, w, None)
        total += tree.predict(b)
    return total / len(draws)


def start(x: np.ndarray, y: np.ndarray) -> None:
    global _X, _Y, _DRAWS
    _X, _Y, _DRAWS = x, y, {}


def inner_job(job: tuple) -> np.ndarray:
    key, cols, train, test = job
    if key not in _DRAWS:
        if len(_DRAWS) > INNER:
            _DRAWS.clear()
        _DRAWS[key] = tree_draws(_Y[train], 0, make_forest().n_estimators)
    return forest_fast(cols, train, test, _DRAWS[key])


def same_job(job: tuple) -> bool:
    _, cols, train, test = job
    return bool((inner_job(job) == forest(cols, train, test, 0)).all())


def test_job(job: tuple) -> np.ndarray:
    cols, train, test = job
    return np.array([forest(cols, train, test, s) for s in final.SEEDS])


# ---------------------------------------------------------------- the search


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_score(y, p.argmax(axis=1), labels=[0, 1, 2], average="macro", zero_division=0))


def inner_folds(kid: np.ndarray, train: np.ndarray, r: int, f: int) -> list[tuple]:
    cv = GroupKFold(INNER, shuffle=True, random_state=SEED + 20000 + 10 * r + f)
    out = [(train[a], train[b]) for a, b in cv.split(train, train, kid[train])]
    assert all(not set(kid[a]) & set(kid[b]) for a, b in out)
    return out


def eliminate(pool, y: np.ndarray, kid: np.ndarray, train: np.ndarray, r: int, f: int) -> list:
    """[(clues, inner score)] from all clues down to LEAST; only sees the outer training rows."""
    folds = inner_folds(kid, train, r, f)

    def rate(sets: list[tuple]) -> list[float]:
        jobs = [((r, f, i), c, a, b) for c in sets for i, (a, b) in enumerate(folds)]
        found = pool.map(inner_job, jobs)
        out = []
        for _ in sets:
            p = np.full((len(y), 3), np.nan)
            for _, b in folds:
                p[b] = next(found)
            assert np.isfinite(p[train]).all()
            out.append(macro_f1(y[train], p[train]))
        return out

    now = tuple(range(len(CLUES)))
    path = [(now, rate([now])[0])]
    while len(now) > LEAST:
        sets = [tuple(c for c in now if c != out) for out in now]
        got = rate(sets)
        now = sets[int(np.argmax(got))]
        path.append((now, max(got)))
    i = (r * final.FOLDS + f) % len(path)  # another size in every fold
    checks = [((r, f, k), path[i][0], a, b) for k, (a, b) in enumerate(folds[:2])]
    assert all(pool.map(same_job, checks)), "forest_fast is not the normal forest"
    return path


def choose(path: list, r: int, f: int) -> dict[str, tuple]:
    top = max(s for _, s in path)
    best = min((c for c, s in path if s == top), key=len)
    small = min((c for c, s in path if s >= top - CLOSE), key=len)
    rng = np.random.default_rng([SEED, 9200, r, f])
    some = tuple(sorted(int(c) for c in rng.choice(len(CLUES), len(best), replace=False)))
    return {"V1": path[0][0], "S-best": best, "S-small": small, "CONTROL": some}


def mark_of(*what) -> str:
    """A saved fold only counts if its clues, rows, labels and settings are the same."""
    return joblib.hash((what, repr(sorted(make_forest().get_params().items()))))


def saved(path: Path, mark: str):
    got = joblib.load(path) if path.exists() else None
    return got["out"] if got and got["mark"] == mark else None


def predictions(pool, name: str, folds: list, sets: dict, x, y, wait: bool) -> np.ndarray:
    """Test probabilities of one version: repeat, seed, view, class."""
    prob, todo = np.full((REPEATS, len(final.SEEDS), len(y), 3), np.nan), []
    for r, f, train, test in folds:
        path = PARTS / f"test_{name}_r{r}_f{f}.joblib"
        mark = mark_of(x, y, train, test, sets[r, f], list(final.SEEDS))
        got = saved(path, mark)
        if got is None:
            todo.append((path, mark, r, test, (sets[r, f], train, test)))
        else:
            prob[r][:, test] = got
    print(f"test {name}: {len(todo)} of {len(folds)} folds to do", flush=True)
    assert not (todo and wait), "not every fold is saved, run without --report"
    if todo:
        for (path, mark, r, test, _), p in zip(
            todo, pool.map(test_job, [t[-1] for t in todo]), strict=True
        ):
            save(path, {"mark": mark, "out": p})
            prob[r][:, test] = p
    assert np.isfinite(prob).all()
    return prob


def searches(pool, folds: list, x, y, kid, wait: bool) -> dict:
    marks = {
        (r, f): mark_of(x[train], y[train], kid[train], train, r, f, INNER, LEAST)
        for r, f, train, _ in folds
    }
    paths = {k: saved(PARTS / f"search_r{k[0]}_f{k[1]}.joblib", m) for k, m in marks.items()}
    todo = [q for q in folds if paths[q[0], q[1]] is None]
    print(f"search: {len(todo)} of {len(folds)} folds to do", flush=True)
    assert not (todo and wait), "not every fold is saved, run without --report"
    t = time.perf_counter()
    for n, (r, f, train, _) in enumerate(todo, start=1):
        paths[r, f] = eliminate(pool, y, kid, train, r, f)
        save(PARTS / f"search_r{r}_f{f}.joblib", {"mark": marks[r, f], "out": paths[r, f]})
        gone = (time.perf_counter() - t) / 60
        text = f"{n}/{len(todo)} r{r} f{f} {gone:.1f} min"
        if n == 1:
            text += (
                f"  -> one fold takes {gone:.2f} min, all {len(todo)}: {gone * len(todo):.0f} min"
            )
        print(text, flush=True)
    return paths


# ---------------------------------------------------------------- report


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
    for v in ("S-best", "S-small"):
        lines.append(f"    {v:<19}{change_text(*c.change(t, v, 'CONTROL', 'macro_f1'))}")
    return lines


def clue_lines(paths: dict, sets: dict, c: Compare) -> list[str]:
    n = len(paths)
    lines = ["", f"HOW MANY CLUES ARE KEPT  {n} outer training sets"]
    lines.append(f"  {'clues':<10}" + "".join(f"{k:>5}" for k in range(len(CLUES), LEAST - 1, -1)))
    for v in ("S-best", "S-small"):
        size = [len(s[v]) for s in sets.values()]
        cells = "".join(f"{size.count(k) or '.':>5}" for k in range(len(CLUES), LEAST - 1, -1))
        mid = f"mean {np.mean(size):.1f}, median {np.median(size):.0f}, {min(size)} to {max(size)}"
        lines.append(f"  {v:<10}{cells}   {mid}")
    lines += [
        "",
        "HOW OFTEN EACH CLUE IS KEPT  share of the outer training sets; last column = how many clues",
        "  were left when it was removed, on average (lower = kept longer; never removed counts as "
        f"{LEAST})",
        f"  {'clue':<20}{'S-best':>8}{'S-small':>9}{'last ' + str(LEAST):>8}{'removed at':>12}",
    ]
    rows = []
    for i, name in enumerate(CLUES):
        kept = {v: np.mean([i in s[v] for s in sets.values()]) for v in ("S-best", "S-small")}
        end = np.mean([i in p[-1][0] for p in paths.values()])
        at = np.mean([min(len(s) for s, _ in p if i in s) for p in paths.values()])
        rows.append((at, name, kept["S-best"], kept["S-small"], end))
    for at, name, a, b, end in sorted(rows):
        lines.append(f"  {name:<20}{a:>8.0%}{b:>9.0%}{end:>8.0%}{at:>12.1f}")
    a, b = (np.mean([len(s[v]) for s in sets.values()]) / len(CLUES) for v in ("S-best", "S-small"))
    lines.append(f"  {'(if it were random)':<20}{a:>8.0%}{b:>9.0%}{LEAST / len(CLUES):>8.0%}")
    best = [set(k["S-best"]) for k in sets.values()]
    pairs = [(s, t) for i, s in enumerate(best) for t in best[i + 1 :]]
    same = np.mean([len(s & t) / len(s | t) for s, t in pairs])
    lines.append(f"  two S-best sets share on average {same:.0%} of the clues that either one has")
    inner = np.array([[s for _, s in p] for p in paths.values()])
    top = inner.max(axis=1)
    lines += [
        "",
        "OPTIMISM  mean inner macro F1 per number of clues",
        "  clues " + "".join(f"{k:>7}" for k in range(len(CLUES), LEAST - 1, -1)),
        "  inner " + "".join(f"{k:>7.3f}" for k in inner.mean(axis=0)),
        f"  S-best beats the 17 clues by {np.mean(top - inner[:, 0]):+.3f} where it was chosen, and by "
        f"{c.change('all', 'S-best', 'V1', 'macro_f1')[0].mean():+.3f} on new children (all views)",
    ]
    return lines


def main() -> None:
    global PARTS, TEXT_FILE, SCORE_FILE, REPEATS, LEAST
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="use the saved folds")
    ap.add_argument("--smoke", type=Path, help="tiny run, written to this folder")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
    if args.smoke:
        PARTS, REPEATS, LEAST = args.smoke / "parts", 1, 15
        TEXT_FILE, SCORE_FILE = args.smoke / "report.txt", args.smoke / "scores.csv"
    PARTS.mkdir(parents=True, exist_ok=True)
    if os.name == "nt" and not args.report:  # keep the laptop awake while this program runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    d = load()
    built, rows, _ = final.build(d)
    x, rows = built["V1"], rows["V1"]
    y, kid = d["label"].to_numpy(int), d["child"].to_numpy(str)
    folds = [(r, f, a[rows[a]], b) for r, f, a, b in outer_folds(y, kid) if r < REPEATS]
    masks = {"all": final.tests(d)[1], "clean": final.tests(d)[2]}
    with ProcessPoolExecutor(final.WORKERS, initializer=start, initargs=(x, y)) as pool:
        full = {(r, f): tuple(range(len(CLUES))) for r, f, _, _ in folds}
        prob = {"V1": predictions(pool, "V1", folds, full, x, y, args.report)}
        check, fine = match_lines(scores(y, prob, masks))
        print("\n".join(check), flush=True)
        if not fine:
            raise SystemExit("V1 is not the V1 of t3_final_compare: stopped before the search")
        paths = searches(pool, folds, x, y, kid, args.report)
        sets = {k: choose(paths[k], *k) for k in full}
        for v in list(VERSIONS)[1:]:
            mine = {k: s[v] for k, s in sets.items()}
            prob[v] = predictions(pool, v, folds, mine, x, y, args.report)
    c = Compare(d, prob, masks)
    c.s.round(5).to_csv(SCORE_FILE, index=False)
    lines = [
        "Task 3 (standing long jump), group B: do fewer clues work better?",
        "Method at the top of scripts/experiments/task3_models/t3_fewer_clues.py.",
        "",
        f"VERSIONS  {int(rows.sum())} training views, {REPEATS} repeats x {len(final.SEEDS)} seeds",
        *[f"  {v:<9}{text}" for v, text in VERSIONS.items()],
        "",
        *check,
        *test_lines(c, "all", "all views, original expert labels (HEADLINE)"),
        *test_lines(c, "clean", "clean views"),
        "  * = the 95% range does not include 0",
        "",
        "RULE  (fixed before the run)",
        *[rule_line(c, v) for v in ("S-best", "S-small")],
        *clue_lines(paths, sets, c),
    ]
    TEXT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
