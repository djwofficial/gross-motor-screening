"""Learns the weights of app/stops.py (2.2), app/hop.py (2.4, 2.5), app/landing.py (3.3, 3.4, 3.6, 3.7,
3.8) and app/swing.py (3.swing) from the answer key of group B, and says how often the card is then right.

    python scripts/experiments/questions/key_rules.py runs/labels/key_2026-12-23.csv runs/labels/people_answers.csv

Neither file is in git. The key has one row per question and attempt: q, attempt, chance (that YES is the
right answer), clear (the evidence agrees), people, who, read. It was made on 2026-12-23 (research_notes,
key_2026-12-23) because single answers of the team often disagreed: where two or more people had given the
same answer, the movement measured in 3D from the three cameras said the same as they did.
  - Claude looked at stick figures of all 352 hop and 366 jump clips from the front and from the side (made
    from three cameras), blind and in a mixed order, and a second time, closer, at the clips where that
    look, the team and the cameras disagreed.
  - 2.2, 3.8: that look. 2.4, 2.5: how far the hands get in front of the shoulders and how far the raised
    ankle goes forward and back, in 3D, with the limits that fit Theresia's answers best.
  - 3.3, 3.4, 3.6, 3.7: the chance that the team says YES, learned from their answers, the look and the 3D
    measures. 3.swing: the look and the way of the arms in 3D.
The app sees only the FRONT camera (camera 1), as our webcam does. Every child is answered by weights that
were learned without that child (GroupKFold, 8 parts, 3 different splits). "key, all" counts every clip that
the key has an answer for, also the doubtful ones near the limit: its shares when sure are the ones in
app/observe.py. "key, clear" counts only the clips on which the evidence agrees and looks better than the card is.
"people" are the team's own answers, also the ones by one person. Which measures to use was chosen on the same
clips, so the numbers are a little too good. Group B points come from another pose model than ours, so
this says nothing about the webcam itself.
"""

import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from app import hop, landing, stops, swing  # noqa: E402
from app.observe import SURE_FROM  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try  # noqa: E402

FRONT, WIDTH = 1, 1920  # pixels, group B's pictures
NAMES = {Path(n).stem: n for n in list_files()}
SAME = {"B245": "B249"}  # these two children hop the same recording
SWING = ("reach", "late", "up")
NEEDS = {"2.2": stops.NEEDS["2.2"]} | hop.NEEDS | landing.NEEDS | {"3.swing": SWING}
# how many times a NO counts against a YES: a rare NO that is missed is worse than one question mark more
NO_COUNTS = {"3.3": 4.0, "3.4": 2.0}
CLEAR = 0.15  # the key counts from this far away from 0.5, and more the further it is


def look(attempt: str) -> dict:
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        tr = load_try(z, NAMES[f"{attempt}_{FRONT}"])
    row = {"attempt": attempt}
    for k in (1, 2, 3):  # 30, 15 and 10 frames per second
        p, t = tr.points[::k], tr.t[::k]
        if attempt.split("_")[2] == "2":
            got = (stops.measure(p, t) or {}) | (hop.measure(p, t) or {})
        else:
            got = landing.measure(p, t, WIDTH) or {}
            arms = swing.numbers(p, t)
            got |= {} if arms is None else dict(zip(SWING, arms, strict=True))
        row |= {f"{name}@{k}": v for name, v in got.items()}
    return row


def fit(x: np.ndarray, yes: np.ndarray, weight: np.ndarray, no_counts: float):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    return m.fit(x, yes, logisticregression__sample_weight=weight * np.where(yes, 1, no_counts))


def share(right: np.ndarray) -> str:
    return f"{right.sum():3d}/{len(right):3d} {right.mean():4.0%}" if len(right) else "     -     "


def tell(name: str, p: np.ndarray, yes: np.ndarray) -> None:
    sure = np.maximum(p, 1 - p) >= SURE_FROM
    said = p >= 0.5
    right = said == yes
    auc = roc_auc_score(yes, p) if 0 < yes.sum() < len(yes) else np.nan
    print(
        f"   {name:10s} {len(yes):3d} clips, {yes.mean():3.0%} yes, AUC {auc:.2f} | YES {share(right[said])}  "
        f"NO {share(right[~said])} | sure {sure.mean():4.0%}: YES {share(right[sure & said])}  "
        f"NO {share(right[sure & ~said])}"
    )


def main(key: str, people: str) -> None:
    keys = pd.read_csv(key, dtype={"q": str})
    answers = pd.read_csv(people, dtype={"q": str})
    answers = answers[~answers.who.str.startswith("Claude")]
    with ProcessPoolExecutor() as pool:
        seen = pd.DataFrame(pool.map(look, sorted(set(keys.attempt)), chunksize=8))
    for q, names in NEEDS.items():
        cols = [f"{n}@1" for n in names]
        d = keys[keys.q == q].merge(seen, on="attempt")
        gone = d[cols].isna().any(axis=1)
        d = d[~gone].reset_index(drop=True)
        yes, far = (d.chance >= 0.5).to_numpy(), (d.chance - 0.5).abs().to_numpy()
        kid = d.attempt.str[:4].replace(SAME).to_numpy()
        x, use, p = d[cols].to_numpy(float), far >= CLEAR, np.zeros(len(d))
        for seed in range(3):
            order = np.random.default_rng(seed).permutation(len(d))
            for a, out in GroupKFold(8).split(order, groups=kid[order]):
                a, out = order[a], order[out]
                a = a[use[a]]
                m = fit(x[a], yes[a], far[a], NO_COUNTS.get(q, 1.0))
                p[out] += m.predict_proba(x[out])[:, 1] / 3
        print(f"{q}  {', '.join(names)} | not measured in {gone.sum()} clips")
        known = (d.chance != 0.5).to_numpy()  # exactly 0.5: nothing could be measured or seen
        tell("key, all", p[known], yes[known])
        tell("key, clear", p[use], yes[use])
        mine = answers[answers.q == q].drop_duplicates("attempt").set_index("attempt")
        known = d.attempt.isin(mine.index).to_numpy()
        if known.any():
            said = mine.yes.reindex(d.attempt[known]).astype(str).eq("True").to_numpy()
            tell("people", p[known], said)
            two = mine.raters.reindex(d.attempt[known]).fillna(1).to_numpy() >= 2
            if two.sum() > 10:
                tell("2+ people", p[known][two], said[two])
        m = fit(x[use], yes[use], far[use], NO_COUNTS.get(q, 1.0))
        w = m[1].coef_[0] / m[0].scale_
        start = m[1].intercept_[0] - w @ m[0].mean_
        print(f"   WEIGHTS ({', '.join(f'{v:.4f}' for v in (start, *w))})", end="")
        for k, fps in ((2, 15), (3, 10)):
            z = d[[f"{n}@{k}" for n in names]].to_numpy(float)
            ok = np.isfinite(z).all(axis=1)
            same = (start + z[ok] @ w >= 0) == (start + x[ok] @ w >= 0)
            print(f" | {fps} fps: {same.mean():.0%} the same", end="")
        print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
