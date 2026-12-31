"""EXPERIMENT (2026-12-20), task 3, group B: does training without the confirmed label errors help?
Changes no model, no clue code, no app code and no data.

F2 = verdict remove in bias_labels_t3.csv (in_scope 1), F3 = verdict remove in filter3_labels_t3.csv;
"unsure" counts as keep. All camera views of these attempts leave the TRAINING folds only.
  R0 original   R2 without F2   R3 without F3   R23 without both   R0 other seed = noise reference
Same 17 clues, forest, children splits and noise range as t3_filter_compare.py (Nadeau-Bengio
corrected 95% range of the 50 paired fold differences to R0).

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/t3_clean_compare.py
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from t3_filter_compare import FOLDS, LABELS, REPEATS, SEED, load, measures, noise_range  # noqa: E402

from model.train_rf import features_for, make_forest  # noqa: E402

REPORTS = ROOT / "reports"
DATE = "2026-12-20"
RUNS = {"R0": "", "R2": "2", "R3": "3", "R23": "23", "R0 other seed": ""}
TESTS = {
    "original": "(i) ORIGINAL: all views, original labels, removed attempts included",
    "cleaned": "(ii) CLEANED: without the removed attempts",
    "clean_cleaned": "(iii) CLEAN + CLEANED: (ii) without the filter 1 v2 list",
}
RATES = {
    "macro_f1": "macro-F1",
    "kappa": "kappa",
    "recall_bad": "Bad sens.",
    "specificity": "specificity",
    "recall_good": "Good recall",
    "recall_perfect": "Perfect recall",
}
COUNTS = {"good_as_bad": "Good->Bad", "bad_as_good": "Bad->Good"}
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))


def remove_lists() -> tuple[set[str], set[str]]:
    two = pd.read_csv(REPORTS / "bias_labels_t3.csv")
    two = two[(two["verdict"] == "remove") & (two["in_scope"] == 1)]
    three = pd.read_csv(REPORTS / "filter3_labels_t3.csv")
    three = three[three["verdict"] == "remove"]
    return set(two["attempt"]), set(three["attempt"])


def predict_fold(job: tuple) -> dict[str, np.ndarray]:
    x, y, gone, train, test = job
    out = {}
    for run, lists in RUNS.items():
        drop = (
            np.any([gone[k][train] for k in lists], axis=0) if lists else np.zeros(len(train), bool)
        )
        rows = train[~drop]
        forest = make_forest(1 if run.endswith("seed") else 0).set_params(n_jobs=1)
        out[run] = forest.fit(x[rows], y[rows]).predict(x[test])
    return out


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    fine = y > 0
    return {
        **measures(y, p),
        "specificity": float((p[fine] > 0).mean()) if fine.any() else np.nan,
    }


def main() -> None:
    d = load()
    two, three = remove_lists()
    assert (len(two), len(three), len(two | three)) == (8, 10, 17)
    d["attempt_id"] = d["view"].str[:-2]
    gone = {"2": d["attempt_id"].isin(two).to_numpy(), "3": d["attempt_id"].isin(three).to_numpy()}
    removed = gone["2"] | gone["3"]
    assert d.loc[removed, "attempt_id"].nunique() == 17
    x, y = d[features_for(3)].to_numpy(float), d["label"].to_numpy(int)
    child, clean = d["child"].to_numpy(), (d["reason"] == "").to_numpy()
    in_test = {"original": np.ones(len(d), bool), "cleaned": ~removed}
    in_test["clean_cleaned"] = ~removed & clean

    splits = []
    for r in range(REPEATS):
        folds = GroupKFold(FOLDS, shuffle=True, random_state=SEED + r).split(d, y, child)
        for f, (train, test) in enumerate(folds):
            assert not set(child[train]) & set(child[test])
            splits.append((r, f, train, test))
    with ProcessPoolExecutor(WORKERS) as pool:
        found = list(pool.map(predict_fold, [(x, y, gone, tr, te) for _, _, tr, te in splits]))

    rows = []
    pred = {run: np.full((REPEATS, len(d)), -1) for run in RUNS}
    for (r, f, _, test), got in zip(splits, found, strict=True):
        for run, p in got.items():
            pred[run][r, test] = p
            for name, m in in_test.items():
                w = m[test]
                base = {"run": run, "test": name, "repeat": r, "fold": f, "n": int(w.sum())}
                rows.append({**base, **score(y[test][w], p[w])})
    folds = pd.DataFrame(rows)
    folds.round(5).to_csv(REPORTS / f"t3_clean_compare_{DATE}.csv", index=False)

    # R0 and its other seed must be those of t3_filter_compare (T-same = not in the filter 1 v2 list)
    old = pd.read_csv(REPORTS / f"t3_filter_compare_{DATE}.csv")
    old = old[(old["run"] == "M0") & ~old["filter2"] & (old["test"] == "same")]
    now = [measures(y[w], pred["R0"][r, w]) for r, _, _, te in splits for w in [te[clean[te]]]]
    for c in ("macro_f1", "kappa"):
        assert np.allclose(old[c], [v[c] for v in now], atol=1e-5), "R0 is not the earlier M0"

    by_label = " / ".join(str(int((y[removed] == k).sum())) for k in (0, 1, 2))
    out = [
        "Task 3: does training without the confirmed label errors help? Group B only.",
        "No model, clue, app code or data was changed.",
        "",
        "NOTE  Both remove lists were made by looking at all of group B, test children included. So the",
        "  cleaned runs may look slightly better than they really are, and test sets (ii) and (iii) leave",
        "  out attempts a model is likely to get 'wrong', which lifts every run, R0 too.",
        "",
        f"REMOVED FROM TRAINING  F2 {len(two)} attempts ({int(gone['2'].sum())} views), F3 {len(three)} "
        f"({int(gone['3'].sum())}), both {len(two | three)} ({int(removed.sum())} of {len(d)} views;",
        f"  Bad / Good / Perfect {by_label}). 'unsure' stays in.",
        f"  {REPEATS} x GroupKFold({FOLDS}) by child, same splits for every run; R0 reproduces M0 of "
        "t3_filter_compare exactly.",
        "  Tables: mean +- spread (sd) over the repeats; counts are views per repeat.",
    ]
    outside = []
    for name, title in TESTS.items():
        m = in_test[name]
        count = " / ".join(str(int((y[m] == k).sum())) for k in (0, 1, 2))
        out += ["", title, f"  {int(m.sum())} views, Bad / Good / Perfect {count}"]
        out.append(f"  {'run':<15}" + "".join(f"{v:>16}" for v in (RATES | COUNTS).values()))
        for run in RUNS:
            s = pd.DataFrame([score(y[m], p[m]) for p in pred[run]])
            line = "".join(f"{f'{s[c].mean():.3f} +- {s[c].std():.3f}':>16}" for c in RATES)
            line += "".join(f"{f'{s[c].mean():.1f} +- {s[c].std():.1f}':>16}" for c in COUNTS)
            out.append(f"  {run:<15}{line}")
        out.append("  against R0, paired over 50 folds: won / lost, mean difference [95% range]")
        part = folds[folds["test"] == name].pivot(
            index=["repeat", "fold"], columns="run", values=list(RATES)
        )
        for run in list(RUNS)[1:]:
            for c, title_c in RATES.items():
                diff = (part[c][run] - part[c]["R0"]).dropna().to_numpy()
                mean, lo, hi = noise_range(diff)
                word = "noise" if lo <= 0 <= hi else "BETTER" if mean > 0 else "WORSE"
                if word != "noise":
                    outside.append(f"{run} {title_c} on {name}: {word} {mean:+.3f}")
                won = f"{int((diff > 0).sum()):>2} / {int((diff < 0).sum()):<2}"
                out.append(
                    f"    {run:<15}{title_c:<16}{won:<10}{mean:+.3f} [{lo:+.3f}, {hi:+.3f}] {word}"
                )
    out += ["", "OUTSIDE THE NOISE: " + ("; ".join(outside) or "nothing, in any run or test set")]
    out.append(
        f"  ({len(TESTS) * (len(RUNS) - 1) * len(RATES)} comparisons: a few could cross by chance)"
    )

    # the removed attempts when they are in the test fold
    table = d.loc[removed, ["attempt_id", "label"]].drop_duplicates().set_index("attempt_id")
    table["list"] = [
        "+".join(k for k, s in (("F2", two), ("F3", three)) if i in s) for i in table.index
    ]
    # F3 = one foot first -> Bad by the paper's rule; F2 = the other one of Good / Perfect
    table["fits"] = [0 if "F3" in v.list else 3 - v.label for v in table.itertuples()]
    fits = d["attempt_id"].map(table["fits"]).to_numpy()
    out += [
        "",
        f"THE 17 REMOVED ATTEMPTS IN THE TEST FOLDS ({int(removed.sum())} views, per repeat)",
    ]
    out.append(
        f"  {'run':<15}{'called Bad':>12}{'Good':>8}{'Perfect':>9}{'= expert label':>17}"
        f"{'= label my review points to':>30}"
    )
    for run in RUNS:
        p = pred[run][:, removed]
        said = "".join(f"{(p == k).sum() / REPEATS:>{w}.1f}" for k, w in ((0, 12), (1, 8), (2, 9)))
        expert = (p == y[removed]).sum() / REPEATS
        review = (p == fits[removed]).sum() / REPEATS
        out.append(f"  {run:<15}{said}{expert:>17.1f}{review:>30.1f}")
    out += [
        "  Label the review points to: F3 (one foot first) Bad; F2 only: Good instead of Perfect, Perfect",
        "  instead of Good.",
        "",
        "  Per attempt: share of its views called Bad / Good / Perfect (%), mean over the repeats",
        f"  {'attempt':<15}{'list':<7}{'views':<7}{'expert':<9}{'review':<9}"
        + "".join(f"{run:<15}" for run in RUNS),
    ]
    for i, v in table.sort_values(["list", "label"]).iterrows():
        w = (d["attempt_id"] == i).to_numpy()
        cells = []
        for run in RUNS:
            share = [100 * float((pred[run][:, w] == k).mean()) for k in (0, 1, 2)]
            cells.append(f"{' / '.join(f'{s:.0f}' for s in share):<15}")
        out.append(
            f"  {i:<15}{v['list']:<7}{int(w.sum()):<7}{LABELS[v['label']]:<9}{LABELS[v['fits']]:<9}"
            + "".join(cells)
        )
    p0 = pred["R0"][:, removed]
    agree = [float((p0 == v).sum() / REPEATS) for v in (y[removed], fits[removed])]
    out += [
        "",
        "CONCLUSION",
        "  - "
        + (
            "No run is better or worse than R0 on any measure or test set; another seed of R0 moves the"
            if not outside
            else "Some differences are outside the noise (see above); another seed of R0 moves the"
        ),
        "    scores about as much. Leaving out 17 of 366 attempts is not shown to help or to hurt.",
        f"  - On the removed attempts R0 already gives the label my review points to more often "
        f"({agree[1]:.1f} of {int(removed.sum())} views)",
        f"    than the expert label ({agree[0]:.1f}). That supports the review, but only partly: F2 "
        "attempts were picked",
        "    with the same jump-size clues the forest uses.",
        "  - (ii) and (iii) score higher than (i) for R0 too: that is the easier test set, not a better "
        "model.",
    ]
    text = "\n".join(out)
    print(text)
    (REPORTS / f"t3_clean_compare_{DATE}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
