"""EXPERIMENT (2026-12-20), task 3, group B: TabPFN v2 in place of the forest. Section VI-G of the final
report. Changes no model and no app code.

    pip install tabpfn==10.5.0      (in an environment of its own, it is not in requirements.txt)
    python scripts/experiments/task3_models/t3_tabpfn.py --table runs/clue_table_t3.csv --device cpu

Same 17 clues, same clips and same split by child as the forest, seeds 0 to 4. TabPFN has 8 estimators and a
clue that could not be measured (-9) is missing. Its probabilities are divided by how common each score is in
the training part, because the forest is balanced too. This version was fixed before the run.

Result of 2026-12-20: forest 0.558, TabPFN 0.544 (-0.015, 95% range -0.048 to +0.016), better in 9 of 25 runs.
The code was tidied up for this repo on 2026-12-31 and TabPFN was not run again since.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3_labels_as_inputs import SEEDS, _fit, load_clips, report  # noqa: E402

from model.train_rf import N_SPLITS, features_for  # noqa: E402

MISSING = -9.0


def _tabpfn(x: np.ndarray, y: np.ndarray, train, test, seed: int, device: str) -> np.ndarray:
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, device=device, random_state=seed, n_estimators=8
    )
    chance = model.fit(x[train], y[train]).predict_proba(x[test])
    return (chance / np.bincount(y[train], minlength=3)).argmax(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    clips = load_clips(args.table)
    x, y = clips[features_for(3)].to_numpy(float), clips.label.to_numpy(int)
    gaps = np.where(x == MISSING, np.nan, x)
    folds = list(GroupKFold(N_SPLITS).split(x, y, clips.child))
    preds = {name: np.full((len(SEEDS), len(y)), -1) for name in ("forest", "TabPFN v2")}
    for s in SEEDS:
        for train, test in folds:
            preds["forest"][s, test] = _fit(x, y, train, test, s)
            preds["TabPFN v2"][s, test] = _tabpfn(gaps, y, train, test, s, args.device)
        print("seed", s, "done", flush=True)
    report(clips, preds, folds)


if __name__ == "__main__":
    main()
