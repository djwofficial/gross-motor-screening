"""EXPERIMENT (2026-12-20), task 3, group B: would more children help? Section VI-G of the final report.
Changes no model and no app code.

    python scripts/make_clue_table.py --tasks 3 --out runs/clue_table_t3.csv
    python scripts/experiments/task3_models/t3_fewer_children.py --table runs/clue_table_t3.csv

Today's forest is trained on 20, 40, 60 and 80 of the training children and always tested on the same
left-out children: 5 folds by child, 10 new ways to divide the children. The smaller groups are part of the
larger ones. Printed: macro-F1 over all clips, mean and standard deviation of the 10 repeats.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from model.train_rf import N_SPLITS, features_for, load_table, make_forest  # noqa: E402

SIZES = (20, 40, 60, 80)
REPEATS = 10


def _repeat(x: np.ndarray, y: np.ndarray, child: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    pred = {n: np.full(len(y), -1) for n in SIZES}
    folds = GroupKFold(N_SPLITS, shuffle=True, random_state=seed)
    for train, test in folds.split(x, y, child):
        children = rng.permutation(np.unique(child[train]))
        for n in SIZES:
            part = train[np.isin(child[train], children[:n])]
            forest = make_forest(seed).set_params(n_jobs=1)  # the repeats run side by side instead
            pred[n][test] = forest.fit(x[part], y[part]).predict(x[test])
    return [f1_score(y, pred[n], average="macro") for n in SIZES]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", required=True)
    args = parser.parse_args()
    table = load_table(args.table)
    table = table[table.task == 3].reset_index(drop=True)
    x, y = table[features_for(3)].to_numpy(float), table.label.to_numpy(int)
    child = table.child.to_numpy(str)
    scores = Parallel(n_jobs=-1)(delayed(_repeat)(x, y, child, s) for s in range(REPEATS))
    for n, f1 in zip(SIZES, np.transpose(scores), strict=True):
        print(f"{n} children: macro-F1 {f1.mean():.3f} (sd over the repeats {f1.std():.3f})")


if __name__ == "__main__":
    main()
