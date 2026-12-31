"""EXPERIMENT (2026-12-20), task 3, group B: filter 1 and the feet-out repair on top of the final model
data V1, and how much decision weights could give each version at best. Changes no existing file.

Versions (R0, F4, V1, V1L, M1 as in t3_final_compare.py)
  V1F   V1 minus every filter 1 v2 view
  V1G   V1 minus the glitch views (reason glitch or both); feet-out views stay
  V1R   V1 with the repaired clues of t3_repair.py for the feet-out views (129 of 135 could be
        repaired; the 12 views with reason both have no repair and stay as they are)
  V1GR  V1 minus the glitch views, feet-out views repaired
A version's own clues (slow fix, repair) are also used when a view is tested: that is what the live
step would have to do. The repair models never see a label.
Protocol, test 1, test 2 and the 95% range: see t3_final_compare.py. Same splits and seeds.
Weight ceiling: ORACLE weights (w_Bad, w_Good, 1), tuned per run on the test predictions themselves,
NOT USABLE. The nested search of t3_decision_weights.py is run only for versions whose oracle gain on
test 1 is above +0.015 over their own plain calls.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/t3_combo_compare.py      (about 8 minutes)
      ... --report   rewrites the report from the saved probabilities
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: far less memory per worker

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE), str(HERE.parent / "task3_models")]

import t3_filter_compare  # noqa: E402
from t3_decision_weights import GRID, PLAIN, best, grid_f1  # noqa: E402
from t3_filter4_compare import FOLDS, LABELS, REPEATS, SEED, load  # noqa: E402
from t3_final_compare import (  # noqa: E402
    DRAWS,
    METRICS,
    SEEDS,
    SLOW,
    WORKERS,
    all_scores,
    build,
    fit_predict,
    start_worker,
    tests,
    weighted,
)

from model.train_rf import features_for  # noqa: E402

REPORTS = ROOT / "reports"
NAME = "t3_combo_compare_2026-12-20"
TEXT_FILE, SCORE_FILE = REPORTS / f"{NAME}.txt", REPORTS / f"{NAME}.csv"
PROB_FILE = REPORTS / f"{NAME}_probs.npz"
LIMIT = 0.015
VERSIONS = {
    "R0": "all views",
    "F4": "without lifted clips",
    "V1": "F4 + slow clips corrected",
    "V1L": "V1 without 17 label errors",
    "V1F": "V1 without filter 1",
    "V1G": "V1 without glitch views",
    "V1R": "V1 + feet-out views repaired",
    "V1GR": "V1G + feet-out views repaired",
    "M1": "R0 without filter 1",
}


def build_all(d: pd.DataFrame) -> tuple[dict, dict, np.ndarray]:
    x, rows, _ = build(d)
    old = t3_filter_compare.load()
    assert (old["view"] == d["view"]).all()
    d["reason"], d["repaired"] = old["reason"], old["repaired"] == 1
    glitch, fixed = d["reason"].isin(["glitch", "both"]).to_numpy(), d["repaired"].to_numpy()
    assert not (fixed & d["child"].isin(SLOW).to_numpy()).any(), "a view is slow and repaired"
    assert (d.loc[fixed, "reason"] == "outframe").all()
    x_rep = x["V1"].copy()
    x_rep[fixed] = old.loc[fixed, [f"rep_{c}" for c in features_for(3)]].to_numpy(float)
    v1 = rows["V1"]
    x |= {"V1F": x["V1"], "V1G": x["V1"], "V1R": x_rep, "V1GR": x_rep}
    rows |= {"V1F": v1 & ~d["f1"].to_numpy(), "V1G": v1 & ~glitch, "V1R": v1, "V1GR": v1 & ~glitch}
    return {v: x[v] for v in VERSIONS}, {v: rows[v] for v in VERSIONS}, fixed


def model_runs(d: pd.DataFrame, x: dict, rows: dict) -> None:
    y, kid = d["label"].to_numpy(int), d["child"].to_numpy()
    jobs, where = [], []
    out = {v: np.full((REPEATS, len(SEEDS), len(d), 3), np.nan) for v in VERSIONS}
    for r in range(REPEATS):
        for train, test in GroupKFold(FOLDS, shuffle=True, random_state=SEED + r).split(y, y, kid):
            assert not set(kid[train]) & set(kid[test])
            for v in VERSIONS:
                for s in SEEDS:
                    jobs.append((v, train[rows[v][train]], test, s))
                    where.append((v, r, s - 1, test))
    with ProcessPoolExecutor(WORKERS, initializer=start_worker, initargs=(x, y)) as pool:
        found = pool.map(fit_predict, jobs, chunksize=5)
        for (v, r, s, test), p in zip(where, found, strict=True):
            out[v][r, s, test] = p
    assert all(np.isfinite(p).all() for p in out.values())
    np.savez_compressed(PROB_FILE, view=d["view"].to_numpy(str), **out)


def mean_table(d: pd.DataFrame, prob: dict) -> pd.DataFrame:
    """Mean P(Bad) and share of each call per view, the input of t3_final_compare.weighted."""
    t = d[["view", "label"]].copy()
    for v, p in prob.items():
        t[f"{v}|P(Bad)"] = p[..., 0].mean(axis=(0, 1))
        for j, name in enumerate(LABELS):
            t[f"{v}|{name}"] = (p.argmax(axis=3) == j).mean(axis=(0, 1))
    return t


def score_table(d: pd.DataFrame, prob: dict) -> pd.DataFrame:
    y, out = d["label"].to_numpy(int), []
    for t, m in tests(d).items():
        for v, p in prob.items():
            for r in range(REPEATS):
                for s in SEEDS:
                    q = p[r, s - 1, m]
                    g = grid_f1(y[m], q)
                    i = best(g)
                    row = {"version": v, "test": t, "repeat": r, "seed": s, "n": int(m.sum())}
                    row |= all_scores(y[m], q)
                    assert abs(row["macro_f1"] - g[PLAIN]) < 1e-9
                    row |= {"oracle_gain": g[i] - g[PLAIN]}
                    row |= {"oracle_w_bad": GRID[i, 0], "oracle_w_good": GRID[i, 1]}
                    out.append(row)
    return pd.DataFrame(out)


def match_line(s: pd.DataFrame) -> list[str]:
    old = pd.read_csv(REPORTS / "t3_final_compare_2026-12-20.csv")
    both = s.merge(old, on=["version", "test", "repeat", "seed"], suffixes=("", "_old"))
    lines = ["CHECK  against t3_final_compare, run by run (10 repeats x 5 seeds x 2 tests)"]
    for v, g in both.groupby("version"):
        far = max(float((g[c] - g[f"{c}_old"]).abs().max()) for c in METRICS)
        ok = len(g) == 100 and far < 2e-5
        lines.append(f"  {v:<4} {'MATCH' if ok else 'NO MATCH'}, largest difference {far:.5f}")
    return lines


def feet_lines(d: pd.DataFrame, prob: dict, fixed: np.ndarray) -> list[str]:
    """The repaired views alone: share of each call per true label."""
    y = d["label"].to_numpy(int)
    lines = [
        f"  {'':<6}"
        + "".join(
            f"{k + ' (' + str(int((fixed & (y == j)).sum())) + ')':^27}"
            for j, k in enumerate(LABELS)
        )
    ]
    lines.append(
        f"  {'called':<6}" + "".join(f"{k:>9}" for _ in LABELS for k in LABELS) + "   right"
    )
    for v in VERSIONS:
        call = prob[v].argmax(axis=3)
        cells = "".join(
            f"{(call[..., fixed & (y == j)] == k).mean():>9.0%}" for j in range(3) for k in range(3)
        )
        lines.append(f"  {v:<6}{cells}{(call[..., fixed] == y[fixed]).mean():>8.0%}")
    return lines


def report(d: pd.DataFrame, rows: dict, fixed: np.ndarray) -> None:
    saved = np.load(PROB_FILE)
    assert (saved["view"] == d["view"].to_numpy(str)).all()
    prob = {v: saved[v] for v in VERSIONS}
    s, p = score_table(d, prob), mean_table(d, prob)
    s.round(5).to_csv(SCORE_FILE, index=False)
    n = d["child"].nunique()
    w = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, DRAWS).astype(float)
    of_all = pd.Index(pd.factorize(d["child"])[1])
    lines = [
        "Task 3 (standing long jump), group B: combinations on top of V1, 2026-12-20",
        "Method at the top of scripts/experiments/task3_cleaning/t3_combo_compare.py.",
        "",
        "VERSIONS",
    ]
    for v, text in VERSIONS.items():
        k = d.loc[rows[v], "label"].value_counts().reindex([0, 1, 2]).tolist()
        lines.append(
            f"  {v:<5}{text:<32}{int(rows[v].sum()):>5} training views, {k} Bad/Good/Perfect"
        )
    lines += ["", *match_line(s)]
    span = {}
    for t, m in tests(d).items():
        q = s[s["test"] == t].groupby(["version", "repeat"])[[*METRICS, "oracle_gain"]].mean()
        title = (
            "all views, original expert labels (HEADLINE)" if t == 1 else "views in no drop list"
        )
        lines += ["", f"TEST {t}  {title}: {int(m.sum())} views"]
        lines.append(f"  {'':<21}" + "".join(f"{v:>8}" for v in VERSIONS))
        for c, name in METRICS.items():
            lines.append(f"  {name:<21}" + "".join(f"{q.loc[v, c].mean():>8.3f}" for v in VERSIONS))
        kids = w[:, of_all.get_indexer(pd.factorize(d.loc[m, "child"])[1])]
        boot = {v: weighted(d, p, m, v, kids) for v in VERSIONS}
        for base in ("R0", "V1"):
            names = [v for v in VERSIONS if v != base]
            lines += [
                "",
                f"  change vs {base:<12}    mean     min     max   wins   95% range over children",
            ]
            for v in names:
                lines.append(f"  {v}")
                for c, name in METRICS.items():
                    e = q.loc[v, c] - q.loc[base, c]
                    lo, hi = np.quantile(boot[v][c] - boot[base][c], [0.025, 0.975])
                    span[t, v, base, c] = (e.mean(), int((e > 0).sum()), lo, hi)
                    lines.append(
                        f"    {name:<21}{e.mean():>+7.3f}{e.min():>+8.3f}{e.max():>+8.3f}"
                        f"{f'{(e > 0).sum()}/{len(e)}':>7}   {lo:+.3f} to {hi:+.3f}"
                        f"{'  *' if lo > 0 or hi < 0 else ''}"
                    )
    lines += ["  * = the 95% range does not include 0", ""]
    lines += [
        f"FEET-OUT VIEWS  the {int(fixed.sum())} views that could be repaired, alone, calls per label"
    ]
    lines += feet_lines(d, prob, fixed)
    lines += [
        "",
        "WEIGHT CEILING  ORACLE, NOT USABLE: weights tuned on the test predictions themselves",
        f"  {'':<6}{'plain':>8}{'oracle':>8}{'gain':>8}{'min':>8}{'max':>8}{'w_Bad':>8}{'w_Good':>8}"
        f"{'test 2 gain':>13}   nested search",
    ]
    again = []
    for v in VERSIONS:
        one, two = (s[(s["version"] == v) & (s["test"] == t)] for t in (1, 2))
        g = one.groupby("repeat")["oracle_gain"].mean()
        if g.mean() > LIMIT:
            again.append(v)
        lines.append(
            f"  {v:<6}{one['macro_f1'].mean():>8.3f}{(one['macro_f1'] + one['oracle_gain']).mean():>8.3f}"
            f"{g.mean():>+8.3f}{g.min():>+8.3f}{g.max():>+8.3f}{one['oracle_w_bad'].median():>8.1f}"
            f"{one['oracle_w_good'].median():>8.1f}{two['oracle_gain'].mean():>+13.3f}"
            f"   {'YES, above' if v in again else 'no, not above'} {LIMIT:+.3f}"
        )
    lines.append(f"  versions for the nested search: {', '.join(again) or 'none'}")
    q = s[s["test"] == 1].groupby("version")[list(METRICS)].mean()
    q2 = s[s["test"] == 2].groupby("version")["macro_f1"].mean()
    lines += [
        "",
        "TABLE FOR THE REPORT (test 1; last column test 2)",
        "",
        "| Training data | Views | Macro F1 | Change vs R0 (95% range) | Change vs V1 (95% range) | "
        "Kappa | Good recall | AUC (Bad) | Spec. at 80% sens. | Spec. at 90% sens. | "
        "Macro F1, clean views |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def change(v: str, base: str) -> str:
        if v == base or (1, v, base, "macro_f1") not in span:
            return "–"
        e, _, lo, hi = span[1, v, base, "macro_f1"]
        return f"{e:+.3f} ({lo:+.3f} to {hi:+.3f})".replace("-", "−")

    for v, text in VERSIONS.items():
        x = q.loc[v]
        lines.append(
            f"| {v}: {text} | {int(rows[v].sum()):,} | {x['macro_f1']:.3f} | {change(v, 'R0')} | "
            f"{change(v, 'V1')} | {x['kappa']:.3f} | {x['recall_good']:.3f} | {x['auc']:.3f} | "
            f"{x['spec80']:.3f} | {x['spec90']:.3f} | {q2[v]:.3f} |"
        )
    lines += [
        "",
        f"Tested on all {len(d):,} views ({d['id'].nunique()} attempts, {n} children) with the "
        f"original expert labels, and on the {int(tests(d)[2].sum())} views in no drop list; mean of "
        "10 x 5-fold cross-validation by child and 5 forest seeds. 95% range: bootstrap over children.",
    ]
    if NOTES:
        lines += ["", NOTES]
    TEXT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))


NOTES = """IN PLAIN WORDS (written by hand from the tables above)
- Filter 1 on top of V1 (V1F, V1G) adds nothing: +0.000 and -0.001 against V1. V1L neither.
- The repair gives the highest headline numbers (V1GR 0.575, V1R 0.573), but not proven better than V1:
  +0.008 (-0.007 to +0.024) and +0.006 (-0.008 to +0.020). On the clean views they are not better
  (-0.003 and -0.001), so the forest did not get better; the gain is in scoring the repaired views.
- That gain has a price. Of the 129 repaired views 103 are Perfect, and those are called Perfect more
  often (75% -> 87%). But the 4 Bad ones, found in 79% of the runs with V1, are found in 0% and mostly
  called Perfect. Specificity at 0.90 sensitivity falls from 0.718 to 0.655, the AUC a little. Only 4
  views, so the size is uncertain, but missing a Bad jump is the worst mistake for a screening aid.
- Weight ceiling: even weights tuned on the test answers gain only +0.006 to +0.012 on test 1. No version
  passes +0.015, so the nested search was not run for any.
- Nine versions were compared on the same children, so the best one looks a little too good.
- Recommendation: keep V1."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="use the saved probabilities")
    again = ap.parse_args().report
    d = load()
    x, rows, fixed = build_all(d)
    if not again:
        model_runs(d, x, rows)
    report(d, rows, fixed)


if __name__ == "__main__":
    main()
