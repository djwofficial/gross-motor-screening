"""EXPERIMENT (2026-12-20), task 3, group B: is the expert score easier to predict when the forest also sees
the yes/no labels of people? Section VI-G of the final report. Changes no model and no app code.

    python scripts/make_clue_table.py --tasks 3 --out runs/clue_table_t3.csv
    python scripts/experiments/task3_models/t3_labels_as_inputs.py --table runs/clue_table_t3.csv --labels runs/labels/T3h.csv

Same forest, same clips and same split by child (GroupKFold, 5 folds) for every version, forest seeds 0 to 4:
    clues        the 17 clues of today's model
    + 3.3        and "both feet took off together"
    + 3.3, 3.7   and "far enough" too: the two things that the experts' rule names
    + all 8      and all eight labels
    + shuffled   all eight labels, handed to the wrong clips. A control: this must give nothing

The labels were given by eleven people. Where more than one person answered, each seed draws one of them. A
missing answer becomes the most common answer of the training part.

The label file has the names of these people, so it is not in the repo. It has one row per person and
attempt: attempt (B011_GMS_3_3) and the answers 3.1 to 3.8 (Y yes, N no, U unsure, H one arm, O both arms,
C can't see).

Printed: macro-F1 as the mean of the 25 runs, in how many runs a version beats "clues", and the middle 95% of
the gain when the children are drawn again 4,000 times.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from model.train_rf import N_SPLITS, features_for, load_table, make_forest  # noqa: E402

SEEDS = range(5)
ITEMS = [f"3.{i}" for i in range(1, 9)]
VALUE = {"Y": 1.0, "N": 0.0, "U": 0.0, "H": 1.0, "O": 2.0}  # C and an empty answer stay missing
VERSIONS = {  # which labels are added to the clues
    "clues": [],
    "+ 3.3": ["3.3"],
    "+ 3.3, 3.7": ["3.3", "3.7"],
    "+ all 8": ITEMS,
    "+ shuffled": ITEMS,
}
DRAWS = 4000


def load_clips(path: str) -> pd.DataFrame:
    table = load_table(path)
    table = table[table.task == 3].reset_index(drop=True)
    names = table.file.str.replace(".json", "", regex=False)
    return table.assign(attempt=names.str.rsplit("_", n=1).str[0], child=table.child.astype(str))


def load_labels(path: str) -> pd.DataFrame:
    labels = pd.read_csv(path, dtype=dict.fromkeys(ITEMS, str))[["attempt", *ITEMS]]
    for item in ITEMS:
        labels[item] = labels[item].map(VALUE)
    return labels


def labels_of(
    clips: pd.DataFrame, labels: pd.DataFrame, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """One person's answers per clip (clips, 8), and the same answers handed to the wrong attempts."""
    one = labels.sample(frac=1, random_state=seed).drop_duplicates("attempt")
    one = one.set_index("attempt")[ITEMS]
    wrong = one.copy()
    wrong[:] = one.to_numpy()[np.random.default_rng(1000 + seed).permutation(len(one))]
    return tuple(t.reindex(clips.attempt).to_numpy(float) for t in (one, wrong))


def _filled(answers: np.ndarray, train: np.ndarray) -> np.ndarray:
    usual = [pd.Series(column).mode().iloc[0] for column in answers[train].T]
    return np.where(np.isnan(answers), usual, answers)


def _fit(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int):
    forest = make_forest(seed).set_params(n_jobs=1)  # the fits run side by side instead
    return forest.fit(x[train], y[train]).predict(x[test])


def _f1(cm: np.ndarray) -> np.ndarray:
    hit = np.einsum("...ii->...i", cm)
    return 2 * hit / np.maximum(cm.sum(-1) + cm.sum(-2), 1e-9)


def report(clips: pd.DataFrame, preds: dict[str, np.ndarray], folds: list) -> None:
    """preds: version -> (seeds, clips) predictions. Every version is compared with the first one."""
    y = clips.label.to_numpy(int)
    children, child = np.unique(clips.child, return_inverse=True)
    share = np.full(len(children), 1 / len(children))
    draws = np.random.default_rng(0).multinomial(len(children), share, size=DRAWS).astype(float)
    first = None
    for name, pred in preds.items():
        runs = np.array([f1_score(y[te], p[te], average="macro") for p in pred for _, te in folds])
        cm = np.zeros((len(pred), len(children), 3, 3))
        for s, p in enumerate(pred):
            np.add.at(cm[s], (child, y, p), 1)
        drawn = _f1(np.einsum("bk,skij->bsij", draws, cm)).mean(-1)
        first = (runs, drawn) if first is None else first
        lo, hi = np.percentile((drawn - first[1]).mean(1), [2.5, 97.5])
        print(
            f"{name:12s} macro-F1 {runs.mean():.3f} ({runs.mean() - first[0].mean():+.3f},"
            f" 95% range {lo:+.3f} to {hi:+.3f})  better in {(runs > first[0]).sum()} of {len(runs)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()
    clips, labels = load_clips(args.table), load_labels(args.labels)
    x, y = clips[features_for(3)].to_numpy(float), clips.label.to_numpy(int)
    folds = list(GroupKFold(N_SPLITS).split(x, y, clips.child))
    jobs = []
    for s in SEEDS:
        right, wrong = labels_of(clips, labels, s)
        for name, items in VERSIONS.items():
            use = [ITEMS.index(i) for i in items]
            for tr, te in folds:
                answers = _filled(wrong if name == "+ shuffled" else right, tr)[:, use]
                jobs.append((name, s, te, np.c_[x, answers], tr))
    done = Parallel(n_jobs=-1)(delayed(_fit)(m, y, tr, te, s) for _, s, te, m, tr in jobs)
    preds = {name: np.full((len(SEEDS), len(y)), -1) for name in VERSIONS}
    for (name, s, te, _, _), p in zip(jobs, done, strict=True):
        preds[name][s, te] = p
    report(clips, preds, folds)


if __name__ == "__main__":
    main()
