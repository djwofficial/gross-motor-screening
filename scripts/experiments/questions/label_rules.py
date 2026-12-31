"""How well can the app answer each question of the observation sheet from its own clues?

    python scripts/experiments/questions/label_rules.py runs/labels

runs/labels (not in git) holds the tidy tabs of the team's sheet 'Group B Observation Labeling'
without names, each row joined with the clues of the same group B file: T1.csv, T2.csv (labels by
Claude) and T3h.csv (labels by 11 people). One rule per question: one clue and one limit. Where the
sheet itself gives the limit (3 s, 3 hops, one touch, more than one jump) the rule uses it; the
other limits are chosen on the training children only (GroupKFold(5) by child), so every share
below is measured on children the rule did not see. A clip that several people labelled counts
once. The table app/observe.py copies: the limit on all clips, and how often a YES and a NO of the
rule matched the label.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

FIXED = {  # question: (clue, limit) where the sheet's own wording gives the limit
    "1.1": ("one_foot_s", 3.0),
    "1.2": ("touchdowns", 1.0),
    "2.1": ("hops", 3.0),
    "3.8": ("n_air", 2.0),
}
SKIP = ("file", "child", "task", "attempt", "camera", "label", "n_frames", "max_people", "picked")
YES = ("Y", "H", "O")  # 3.7: half a body height or more
ANSWERS = (*YES, "N", "U")


def best_rule(x: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> tuple[str, float, int]:
    """The clue, limit and direction with the highest balanced share of right answers."""
    best = (-1.0, "", 0.0, 1)
    for name in x.columns:
        v = x[name].to_numpy(float)
        for limit in np.unique(np.quantile(v, np.linspace(0.03, 0.97, 48))):
            for sign in (1, -1):
                said = sign * v >= sign * limit
                right = (w[said & y].sum() / w[y].sum() + w[~said & ~y].sum() / w[~y].sum()) / 2
                if right > best[0]:
                    best = (right, name, float(limit), sign)
    return best[1:]


def share(hit: np.ndarray, w: np.ndarray) -> float:
    return float(np.average(hit, weights=w)) if len(hit) else float("nan")


def main(folder: str) -> None:
    clue_names = pd.read_csv(f"{folder}/clues_all.csv", nrows=1).columns
    print("item clips yes | clue limit | same  yes-right no-right | always the usual answer")
    for task, tab in ((1, "T1"), (2, "T2"), (3, "T3h")):
        items = [f"{task}.{i}" for i in range(1, 9)]
        d = pd.read_csv(f"{folder}/{tab}.csv", dtype=dict.fromkeys(items, str))
        d = d[d.label.notna()]
        clues = [c for c in clue_names if c not in SKIP and d[c].notna().all()]
        for item in [i for i in items if i in d.columns]:
            q = d[d[item].isin(ANSWERS)]
            y = q[item].isin(YES).to_numpy()
            w = (1 / q.groupby("attempt").attempt.transform("size")).to_numpy()
            x = q[clues].replace(-9.0, np.nan)
            x = x.fillna(x.median())
            said = np.zeros(len(y), bool)
            for a, b in GroupKFold(5).split(x, y, q.child):
                name, limit, sign = (
                    (*FIXED[item], 1) if item in FIXED else best_rule(x.iloc[a], y[a], w[a])
                )
                said[b] = sign * x[name].to_numpy(float)[b] >= sign * limit
            name, limit, sign = (*FIXED[item], 1) if item in FIXED else best_rule(x, y, w)
            usual = max(share(y, w), 1 - share(y, w))
            print(
                f"{item} {q.attempt.nunique():4d} {share(y, w):4.0%} | {name} "
                f"{'>=' if sign > 0 else '<='} {limit:.2f} | {share(said == y, w):4.0%}  "
                f"{share(y[said], w[said]):4.0%}  {share(~y[~said], w[~said]):4.0%} | {usual:4.0%}"
            )


if __name__ == "__main__":
    main(sys.argv[1])
