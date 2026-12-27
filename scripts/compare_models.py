"""Simple rules and other classifiers against the random forest, group B, all three tasks.

Six models on the same clues and the same folds (GroupKFold, 5 folds by child, so no child is in
train and test at once):

    always guessing      the most common score of the training children
    one-clue rule        thresholds on one clue (decision tree of depth 2): task 1 one_foot_s,
                         task 2 hops, task 3 jump_size
    logistic regression, SVM (RBF kernel), gradient boosting, random forest (model/train_rf.py)

Default settings, nothing is tuned here. Every model except "always guessing" weights the scores by
how rare they are (class_weight="balanced").

Output per task
    macro-F1 and kappa   mean over the 5 folds and the seeds, sd over the 5 folds. "kappa quad" has
                         quadratic weights (as model/train_rf.py prints), "kappa plain" has none.
    TPR Bad, TNR Bad     share of the Bad files called Bad, share of the other files not called Bad
    confusion matrices   rows expert, columns model, all test folds and seeds together
    random split         the forest again with files split at random. The same child is then in train
                         and test, so these numbers are too high; they only show why we split by child.

The seeds change the one-clue tree, gradient boosting, the forest and the random split. The folds by
child are fixed, so the other models give the same result for every seed and run once.

Run:  python scripts/make_clue_table.py --tasks 1 2 3 --out runs/clue_table.csv
      python scripts/compare_models.py --table runs/clue_table.csv     (about 7 minutes)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.train_rf import (  # noqa: E402
    LABELS,
    N_SPLITS,
    _kappa,
    _macro_f1,
    _task_arrays,
    features_for,
    load_table,
    make_forest,
)

SEEDS = range(5)
WORDS = ("Bad", "Good", "Perfect")
RULE_CLUE = {1: "one_foot_s", 2: "hops", 3: "jump_size"}
MODELS = {
    "always guessing": lambda s: DummyClassifier(strategy="most_frequent"),
    "one-clue rule": lambda s: DecisionTreeClassifier(
        max_depth=2, class_weight="balanced", random_state=s
    ),
    "logistic regression": lambda s: make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)
    ),
    "SVM (RBF)": lambda s: make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
    "gradient boosting": lambda s: HistGradientBoostingClassifier(
        class_weight="balanced", random_state=s
    ),
    "random forest": make_forest,
}
SAME_EVERY_SEED = ("always guessing", "logistic regression", "SVM (RBF)")


def by_child(x: np.ndarray, y: np.ndarray, child: np.ndarray) -> list:
    folds = list(GroupKFold(N_SPLITS).split(x, y, child))
    for train, test in folds:
        assert not set(child[train]) & set(child[test]), "a child is in train and test"
    return folds


def by_file(x: np.ndarray, seed: int) -> list:
    return list(KFold(N_SPLITS, shuffle=True, random_state=seed).split(x))


def plain_kappa(y: np.ndarray, pred: np.ndarray) -> float:
    k = cohen_kappa_score(y, pred, labels=list(LABELS))
    return 0.0 if np.isnan(k) else float(k)


def run(make, x: np.ndarray, y: np.ndarray, folds: list, seed: int) -> tuple:
    """Macro-F1, quadratic kappa and plain kappa per fold, and the confusion counts of all folds."""
    scores, counts = [], np.zeros((3, 3), int)
    for train, test in folds:
        pred = make(seed).fit(x[train], y[train]).predict(x[test])
        scores.append((_macro_f1(y[test], pred), _kappa(y[test], pred), plain_kappa(y[test], pred)))
        counts += confusion_matrix(y[test], pred, labels=LABELS)
    return np.array(scores), counts


def score_line(name: str, scores: np.ndarray, counts: np.ndarray) -> str:
    """scores: seeds x folds x 3 metrics; counts: rows expert, columns model."""
    f1, quad, plain = scores.mean(axis=(0, 1))
    sd = scores[..., 0].mean(axis=0).std()
    tpr = counts[0, 0] / counts[0].sum()
    tnr = 1 - counts[1:, 0].sum() / counts[1:].sum()
    return f"  {name:<21}{f1:>8.3f}{sd:>7.3f}{quad:>12.3f}{plain:>13.3f}{tpr:>9.3f}{tnr:>9.3f}"


def compare(table, task: int) -> list[str]:
    x, y, child = _task_arrays(table, task)
    folds, rule = by_child(x, y, child), [features_for(task).index(RULE_CLUE[task])]
    lines = [
        f"TASK {task}: {len(y)} files, {len(set(child))} children, {x.shape[1]} clues, "
        f"Bad/Good/Perfect {np.bincount(y, minlength=3).tolist()}; one-clue rule: {RULE_CLUE[task]}",
        f"  {'split by child':<21}{'macro-F1':>8}{'sd':>7}{'kappa quad':>12}{'kappa plain':>13}"
        f"{'TPR Bad':>9}{'TNR Bad':>9}",
    ]
    matrices = {}
    for name, make in MODELS.items():
        clues = x[:, rule] if name == "one-clue rule" else x
        seeds = SEEDS[:1] if name in SAME_EVERY_SEED else SEEDS
        found = [run(make, clues, y, folds, s) for s in seeds]
        scores, matrices[name] = np.array([f[0] for f in found]), sum(f[1] for f in found)
        lines.append(score_line(name, scores, matrices[name]))
    found = [run(make_forest, x, y, by_file(x, s), s) for s in SEEDS]
    lines += [
        "  files split at random (the same child in train and test, too high)",
        score_line("random forest", np.array([f[0] for f in found]), sum(f[1] for f in found)),
        "",
        "  confusion matrices: rows expert, columns model, share of the row",
    ]
    for name, counts in matrices.items():
        share = counts / counts.sum(axis=1, keepdims=True)
        lines.append(f"  {name:<21}" + "".join(f"{w:>9}" for w in WORDS))
        lines += [
            f"    {w:<19}" + "".join(f"{v:>9.3f}" for v in r)
            for w, r in zip(WORDS, share, strict=True)
        ]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, default=Path("runs/clue_table.csv"))
    ap.add_argument("--task", type=int, choices=(1, 2, 3), help="only this task (default: all)")
    args = ap.parse_args()
    table = load_table(args.table)
    print(f"{args.table}: {len(table)} files, {table['child'].nunique()} children, seeds 0-4")
    for task in [args.task] if args.task else (1, 2, 3):
        print("\n" + "\n".join(compare(table, task)), flush=True)


if __name__ == "__main__":
    main()
