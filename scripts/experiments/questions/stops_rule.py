"""Learns question 2.3 (app/stops.py) from Marty's answers and checks 1.2 and 2.2, on group B's front camera.
The weights of 2.2 in the app come from key_rules.py; the ones printed here are from Marty's answers alone.

    python scripts/experiments/questions/stops_rule.py <result_marty.json>

The file (not in git) is what the label pages gave back (reports/label_tasks): answers such as
"2.3|B031_GMS_2_5_2" -> {"a": "Y", "d": "1"}. The app's own measures run on camera 1, which stands in
front of the child as our webcam does. (The label pages tested on camera 2, which stands at 45 degrees.)

Per question: how often the card gave Marty's answer before (BEFORE); then the new rule, each child
answered by weights learned without that child (10 parts, 5 different splits, the mean chance); its
answers when sure; the weights for app/stops.py; how many answers stay the same at 15 and 10 frames
per second. Yes and no count the same. B245 and B249 hop the same recording, so they count as one child.
"""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from app.observe import SURE_FROM  # noqa: E402
from app.stops import NEEDS, measure  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try  # noqa: E402
from features.clues import compute  # noqa: E402

FRONT = 1
BEFORE = {
    "1.2": ("touchdowns", 1),
    "2.2": ("longest_pause_s", 0.43),
    "2.3": ("longest_pause_s", 0.40),
}


def read(path: str) -> pd.DataFrame:
    rows = []
    names = {Path(n).stem: n for n in list_files()}
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for key, v in json.loads(Path(path).read_text(encoding="utf-8"))["answers"].items():
            q, clip = key.split("|")
            if q not in BEFORE or v["a"] not in ("Y", "N"):
                continue
            a = clip.rsplit("_", 1)[0]
            tr = load_try(z, names[f"{a}_{FRONT}"])
            row = {
                "q": q,
                "attempt": a,
                "child": a[:4].replace("B245", "B249"),
                "yes": v["a"] == "Y",
            }
            row["before"] = compute(int(q[0]), tr.points, tr.t)[BEFORE[q][0]]
            if q in NEEDS:
                for k in (1, 2, 3):
                    got = measure(tr.points[::k], tr.t[::k]) or {}
                    row |= {f"{n}@{k}": x for n, x in got.items()}
            rows.append(row)
    return pd.DataFrame(rows)


def tell(name: str, said: np.ndarray, yes: np.ndarray, number: np.ndarray) -> None:
    right = said == yes
    print(
        f"  {name}: {right.sum()}/{len(yes)} Marty's answer, AUC {roc_auc_score(yes, number):.2f}, "
        f"its yes {right[said].sum()}/{said.sum()}, its no {right[~said].sum()}/{(~said).sum()}"
    )


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))


def learn(q: str, d: pd.DataFrame) -> None:
    names = [f"{n}@1" for n in NEEDS[q]]
    gone = d[names].isna().any(axis=1)
    if gone.any():
        print(f"  not measured (fewer than two hops seen): {', '.join(d.attempt[gone])}")
    d = d[~gone].reset_index(drop=True)
    x, yes, child = d[names].to_numpy(float), d.yes.to_numpy(bool), d.child.to_numpy()
    runs = []
    for seed in range(5):
        kids = np.unique(child)
        np.random.default_rng(seed).shuffle(kids)
        p = np.zeros(len(yes))
        for part in np.array_split(kids, 10):
            out = np.isin(child, part)
            p[out] = model().fit(x[~out], yes[~out]).predict_proba(x[out])[:, 1]
        runs.append(p)
    p = np.mean(runs, axis=0)
    tell("now, children left out", p >= 0.5, yes, p)
    sure = np.maximum(p, 1 - p) >= SURE_FROM
    tell(f"  when sure ({sure.sum()} clips)", p[sure] >= 0.5, yes[sure], p[sure])
    m = model().fit(x, yes)
    w = m[1].coef_[0] / m[0].scale_
    first = m[1].intercept_[0] - w @ m[0].mean_
    print(f'  "{q}": ({", ".join(f"{v:.4f}" for v in (first, *w))}),')
    for k, fps in ((2, 15), (3, 10)):
        x2 = d[[f"{n}@{k}" for n in NEEDS[q]]].to_numpy(float)
        ok = np.isfinite(x2).all(axis=1)
        same = (first + x2[ok] @ w >= 0) == (first + x[ok] @ w >= 0)
        print(f"  at {fps} fps: {same.mean():.0%} stay the same ({ok.sum()} measured)")


def main(path: str) -> None:
    for q, d in read(path).groupby("q"):
        yes = d.yes.to_numpy(bool)
        print(f"{q}: {len(d)} answers, {yes.sum()} yes")
        clue, limit = BEFORE[q]
        number = d.before.to_numpy(float)
        tell(f"before ({clue} >= {limit})", number >= limit, yes, number)
        if q in NEEDS:
            learn(q, d)


if __name__ == "__main__":
    main(sys.argv[1])
