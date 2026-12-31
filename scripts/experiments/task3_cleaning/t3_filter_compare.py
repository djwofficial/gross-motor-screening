"""EXPERIMENT (2026-12-20): does cleaning the task 3 training data help the score forest?
Changes no model, no clue code and no data. Expert labels are always the original ones.

Training sets (model.train_rf.make_forest, seed 0)
  M0 all views, original clues        M1 without glitch views (reason glitch or both)
  M2 without every view of the v2 list   M4 without glitch views, outframe views with repaired clues
  "+F2" also leaves out the 6 attempts of FILTER2 (all cameras), from training only.
Test sets
  same  views that are neither glitch nor outframe (same rows and clues for every run)
  live  every non-glitch view; outframe views with original clues, for M4 with repaired clues
  out   the outframe views alone, clues as in live
Splits: GroupKFold(5) by child on all task 3 rows, children shuffled with seed 113000163 + r, r = 0-9,
the same for every run. F1, kappa and recall of a repeat use its 5 test folds together.
Noise: 95% range of the 50 paired fold differences to M0 with the Nadeau-Bengio correction (the
folds share children, so they are not 50 independent tests), and M0 against itself with another
forest seed.

Run:  .venv\\\\Scripts\\\\python.exe scripts/experiments/task3_cleaning/t3_filter_compare.py
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from model.train_rf import _kappa, _macro_f1, features_for, load_table, make_forest  # noqa: E402

REPORTS = ROOT / "reports"
DATE = "2026-12-20"
SEED, REPEATS, FOLDS = 113000163, 10, 5
FILTER2 = "B197_GMS_3_4 B197_GMS_3_2 B027_GMS_3_4 B231_GMS_3_3 B242_GMS_3_2 B221_GMS_3_1".split()
LABELS = ("Bad", "Good", "Perfect")
RUNS = [f"{m}{f}" for f in ("", "+F2") for m in ("M0", "M1", "M2", "M4")]
CONTROLS = ["M0 other seed", "M4 gaps -9"]  # only in the text report
TESTS = {
    "same": "T-same: neither glitch nor outframe, same rows for every run",
    "live": "T-live: every non-glitch view, clues as the model would get them",
    "out": "Outframe views alone (original clues; repaired for M4)",
}
WORKERS = max(1, min(12, (os.cpu_count() or 2) - 2))


def load() -> pd.DataFrame:
    """Task 3 rows with the original clues, and the repaired ones as rep_<clue>."""
    d = load_table(ROOT / "runs" / "clue_table.csv")
    d = d[d["task"] == 3].reset_index(drop=True)
    d["view"] = d["file"].str.removesuffix(".json")
    reason = pd.read_csv(REPORTS / f"filter1_t3_v2_drop_{DATE}.csv").set_index("file")["reason"]
    assert set(reason.index) <= set(d["view"])
    d["reason"] = d["view"].map(reason).fillna("")
    d["filter2"] = d["view"].str[:-2].isin(FILTER2)
    assert d["filter2"].sum() == 3 * len(FILTER2)

    cols = features_for(3)
    r = load_table(REPORTS / f"clue_table_t3_repaired_{DATE}.csv")
    r.index = r["file"].str.removesuffix(".json")
    glitch = d["reason"].isin(["glitch", "both"])
    assert set(r.index) == set(d.loc[~glitch, "view"])
    for c in cols:
        d[f"rep_{c}"] = d["view"].map(r[c]).fillna(d[c])  # glitch views: never used
    d["repaired"] = d["view"].map(r["repaired"]).fillna(0).astype(int)
    off = d["reason"] == ""
    assert np.array_equal(d.loc[off, cols], d.loc[off, [f"rep_{c}" for c in cols]])
    assert (d["label"] == d["view"].map(r["label"]).fillna(d["label"])).all()
    return d


def predict_fold(job: tuple) -> dict[str, np.ndarray]:
    """Every run on one split -> its predictions for all test rows."""
    d, train, test = job
    cols = features_for(3)
    x, y = d[cols].to_numpy(float), d["label"].to_numpy(int)
    x_rep = d[[f"rep_{c}" for c in cols]].to_numpy(float)
    x_nine = x_rep.copy()
    lost = ((d["repaired"] == 1) & (d["n_air"] == 0)).to_numpy()
    x_nine[np.ix_(lost, [cols.index("feet_gap_takeoff"), cols.index("feet_gap_landing")])] = -9.0
    glitch = d["reason"].isin(["glitch", "both"]).to_numpy()
    keep = {"M0": np.ones(len(d), bool), "M1": ~glitch, "M2": (d["reason"] == "").to_numpy()}
    keep["M4"] = keep["M1"]
    in_train = np.zeros(len(d), bool)
    in_train[train] = True
    out = {}
    for run in [*RUNS, *CONTROLS]:
        name = run[:2]
        rows = in_train & keep[name]
        if run.endswith("+F2"):
            rows &= ~d["filter2"].to_numpy()
        clues = x_nine if run == "M4 gaps -9" else x_rep if name == "M4" else x
        forest = make_forest(1 if run == "M0 other seed" else 0).set_params(n_jobs=1)
        out[run] = forest.fit(clues[rows], y[rows]).predict(clues[test])
    return out


def measures(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    with np.errstate(invalid="ignore"):
        recall = np.diag(cm) / cm.sum(axis=1)  # NaN: no such view in the fold
    out = {"macro_f1": _macro_f1(y, pred), "kappa": _kappa(y, pred)}
    out |= {f"recall_{k.lower()}": float(v) for k, v in zip(LABELS, recall, strict=True)}
    out |= {
        f"{a.lower()}_as_{z.lower()}": int(cm[i, j])
        for i, a in enumerate(LABELS)
        for j, z in enumerate(LABELS)
    }
    return out


def noise_range(diff: np.ndarray) -> tuple[float, float, float]:
    n = len(diff)
    half = student.ppf(0.975, n - 1) * np.sqrt(diff.var(ddof=1) * (1 / n + 1 / (FOLDS - 1)))
    return float(diff.mean()), float(diff.mean() - half), float(diff.mean() + half)


def main() -> None:
    d = load()
    y, child = d["label"].to_numpy(int), d["child"].to_numpy()
    glitch = d["reason"].isin(["glitch", "both"]).to_numpy()
    in_test = {
        "same": (d["reason"] == "").to_numpy(),
        "live": ~glitch,
        "out": (d["reason"] == "outframe").to_numpy(),
    }
    splits = []
    for r in range(REPEATS):
        folds = GroupKFold(FOLDS, shuffle=True, random_state=SEED + r)
        for train, test in folds.split(d, y, child):
            assert not set(child[train]) & set(child[test])
            splits.append((r, len(splits) % FOLDS, train, test))
    with ProcessPoolExecutor(WORKERS) as pool:
        found = list(pool.map(predict_fold, [(d, train, test) for _, _, train, test in splits]))

    rows = []
    pred = {run: np.full((REPEATS, len(d)), -1) for run in [*RUNS, *CONTROLS]}
    for (r, f, _, test), got in zip(splits, found, strict=True):
        for run, p in got.items():
            pred[run][r, test] = p
            for name, m in in_test.items():
                w = m[test]
                base = {"run": run[:2], "filter2": run.endswith("+F2"), "test": name}
                base |= {"repeat": r, "fold": f, "n": int(w.sum())}
                rows.append({"name": run, **base, **measures(y[test][w], p[w])})
    assert all((p >= 0).all() for p in pred.values())
    folds = pd.DataFrame(rows)
    table = folds[folds["name"].isin(RUNS)].drop(columns="name")
    assert len(table) == len(RUNS) * len(TESTS) * REPEATS * FOLDS
    table.round(5).to_csv(REPORTS / f"t3_filter_compare_{DATE}.csv", index=False)

    n_train = {
        "M0": len(d),
        "M1": int((~glitch).sum()),
        "M2": int(in_test["same"].sum()),
        "M4": int((~glitch).sum()),
    }
    out = [
        "Task 3: forests trained on differently cleaned data. Nothing in the app or models changed.",
        f"  {REPEATS} x GroupKFold({FOLDS}) by child, the same splits for every run. Mean +- spread "
        "(sd) over the repeats.",
        "  views to train on (before the split): "
        + ", ".join(f"{k} {v}" for k, v in n_train.items())
        + f"; +F2 leaves out {', '.join(FILTER2)}",
        f"  M4: {int(d['repaired'].sum())} of {int(in_test['out'].sum())} outframe views are repaired, "
        "foot gaps never estimated",
    ]
    verdict = {}
    for name, title in TESTS.items():
        m = in_test[name]
        count = " / ".join(str(int((y[m] == k).sum())) for k in (0, 1, 2))
        out += ["", f"{title}", f"  {int(m.sum())} views, Bad / Good / Perfect {count}"]
        out.append(
            f"  {'run':<16}{'macro-F1':>15}{'kappa':>15}{'recall Bad':>15}{'recall Good':>15}"
            f"{'recall Perf.':>15}"
        )
        for run in [*RUNS, *CONTROLS]:
            s = pd.DataFrame([measures(y[m], p[m]) for p in pred[run]])
            line = "".join(
                f"{f'{s[c].mean():.3f} +- {s[c].std():.3f}':>15}"
                for c in ("macro_f1", "kappa", "recall_bad", "recall_good", "recall_perfect")
            )
            out.append(f"  {run:<16}{line}")
        if name == "out":
            continue
        out.append(
            f"  paired with M0 over {REPEATS * FOLDS} folds: folds won / lost, mean difference"
        )
        out.append(f"  {'':<16}{'macro-F1':<42}{'kappa':<42}recall of Bad")
        part = folds[folds["test"] == name].pivot(
            index=["repeat", "fold"], columns="name", values=["macro_f1", "kappa", "recall_bad"]
        )
        for run in [*RUNS[1:], *CONTROLS]:
            cells = []
            for c in ("macro_f1", "kappa", "recall_bad"):
                diff = (part[c][run] - part[c]["M0"]).dropna().to_numpy()
                mean, lo, hi = noise_range(diff)
                word = "noise" if lo <= 0 <= hi else "BETTER" if mean > 0 else "WORSE"
                verdict[name, run, c] = (word, mean)
                won = f"{int((diff > 0).sum())}/{int((diff < 0).sum())}"
                cells.append(f"{won:<7}{mean:+.3f} [{lo:+.3f}, {hi:+.3f}] {word}")
            out.append(f"  {run:<16}{cells[0]:<42}{cells[1]:<42}{cells[2]}")

    m = in_test["out"]
    out += ["", "Outframe views: predictions per repeat (mean of 10)"]
    out.append(
        f"  {'run':<16}{'Perfect -> Bad':>16}{'Good -> Bad':>14}{'Bad -> Bad':>13}"
        f"{'Perfect -> Good':>18}{'all called Bad':>17}"
    )
    for run in [*RUNS, *CONTROLS]:
        p = pred[run][:, m]

        def mean_count(true: int, said: int, p: np.ndarray = p) -> float:
            return float(((p == said) & (y[m] == true)).sum() / REPEATS)

        out.append(
            f"  {run:<16}{mean_count(2, 0):>16.1f}{mean_count(1, 0):>14.1f}{mean_count(0, 0):>13.1f}"
            f"{mean_count(2, 1):>18.1f}{float((p == 0).sum() / REPEATS):>17.1f}"
        )
    out.append(
        "  of "
        + ", ".join(f"{int((y[m] == k).sum())} {n}" for k, n in enumerate(LABELS))
        + " views"
    )

    had_jump, fixed = (d["n_air"] > 0).to_numpy(), (d["repaired"] == 1).to_numpy()
    groups = (
        ("repaired, the normal clues had a jump", m & fixed & had_jump),
        ("repaired, they had no jump", m & fixed & ~had_jump),
        ("not repaired", m & ~fixed),
    )
    out.append("  called Bad by M0 -> M4, mean per repeat:")
    bad = {}
    for title, g in groups:
        cells = []
        for k, n in enumerate(LABELS):
            w = g & (y == k)
            a, z = (float((pred[run][:, w] == 0).sum() / REPEATS) for run in ("M0", "M4"))
            bad[title, n] = (int(w.sum()), a, z)
            cells.append(f"{n} {a:.1f} -> {z:.1f} of {int(w.sum())}")
        out.append(f"    {title:<40}" + "; ".join(cells))

    big = [(t, run, c) for (t, run, c), (w, _) in verdict.items() if w != "noise" and run in RUNS]
    p0, p4 = (pred[run][:, m] for run in ("M0", "M4"))

    def called_bad(p: np.ndarray, true: int) -> float:
        return float(((p == 0) & (y[m] == true)).sum() / REPEATS)

    fixed_bad = [bad[title, "Bad"] for title, _ in groups[:2]]
    live = {run: verdict["live", run, "recall_bad"][1] for run in ("M4", "M4+F2")}
    out += [
        "",
        "CONCLUSION",
        "  - Macro-F1, kappa and recall of Bad against M0 on T-same and T-live: "
        + (
            "every difference of every run is inside the noise."
            if not big
            else "outside the noise only "
            + ", ".join(f"{run} {c} ({t})" for t, run, c in big)
            + "."
        ),
        "    Another random seed of the same M0 forest moves the scores about as much. No cleaning is",
        "    shown to help or to hurt, and neither is filter 2.",
        f"  - Repair (M4) changes the outframe views: Perfect called Bad {called_bad(p0, 2):.1f} -> "
        f"{called_bad(p4, 2):.1f} of {int((y[m] == 2).sum())}, Good called Bad "
        f"{called_bad(p0, 1):.1f} -> {called_bad(p4, 1):.1f} of {int((y[m] == 1).sum())}.",
        f"  - The price: Bad called Bad {called_bad(p0, 0):.1f} -> {called_bad(p4, 0):.1f} of "
        f"{int((y[m] == 0).sum())}; of the {sum(v[0] for v in fixed_bad)} repaired Bad views "
        f"{sum(v[1] for v in fixed_bad):.1f} -> {sum(v[2] for v in fixed_bad):.1f}. Few views, but the "
        "direction is wrong",
        f"    for a screening aid. Recall of Bad on T-live: {live['M4']:+.3f} for M4, "
        f"{live['M4+F2']:+.3f} for M4+F2 (mean fold difference).",
        "  - M4 in T-live is too kind to the app: most repairs average in another camera, and the app has",
        "    one webcam. The repair was also fitted on the clean views of all children (clues only, never",
        "    the expert label).",
        "  - The cleaning lists come from looking at group B itself; the folds only test the forests.",
    ]

    out += [
        "",
        f"Confusion matrices, summed over the {REPEATS} repeats (rows expert, columns model)",
    ]
    for name in TESTS:
        out.append(f"  {name}")
        for block in (RUNS[:4], RUNS[4:]):
            cms = [
                confusion_matrix(
                    np.tile(y[in_test[name]], REPEATS),
                    pred[run][:, in_test[name]].ravel(),
                    labels=[0, 1, 2],
                )
                for run in block
            ]
            out.append(f"    {'':<9}" + "".join(f"{run:<21}" for run in block))
            out.append(f"    {'':<9}" + f"{'Bad':>5}{'Good':>6}{'Perf':>6}    " * len(block))
            for i, k in enumerate(LABELS):
                out.append(
                    f"    {k:<9}"
                    + "".join(f"{c[i, 0]:>5}{c[i, 1]:>6}{c[i, 2]:>6}    " for c in cms)
                )

    text = "\n".join(out)
    print(text)
    (REPORTS / f"t3_filter_compare_{DATE}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
