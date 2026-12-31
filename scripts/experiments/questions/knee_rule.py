"""Learns the weights of app/knees.py and says how often it gives the answer of a person.

    python scripts/experiments/questions/knee_rule.py runs/labels/task3_check.json
    python scripts/experiments/questions/knee_rule.py --limits      STILL_MOST and RISE_LEAST, no answers used

The file (not in git) holds Daryn's answers on group B clips: "3.1a|B031_GMS_3_5_2" -> {"a": "Y"}.
3.1a = both knees bend before the jump, 3.1b = both arms go back before the jump; C (can't tell)
is left out. An answer is about the whole attempt, so each camera that sees the jump is one row.
Every child is answered by a fit that did not see that child. The answer of an attempt is the mean
of its cameras; the app has one camera, so each camera is also counted on its own.

Also printed: the row of app/observe.py for the arms (one clue and one limit, like label_rules.py).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from app.knees import _steady_legs, _takeoff, measure, standing_jump  # noqa: E402
from app.observe import SURE_FROM  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try, parse_name  # noqa: E402
from features.clues import compute  # noqa: E402

KNEES = ["shorter", "sink", "angle"]


def read_answers(path: str) -> dict[str, pd.Series]:
    """{question: attempt -> True for yes}"""
    out = {"3.1a": {}, "3.1b": {}}
    for key, value in json.loads(Path(path).read_text(encoding="utf-8")).items():
        item, clip = key.split("|")
        if item in out and value["a"] in ("Y", "N"):
            out[item][clip.rsplit("_", 1)[0]] = value["a"] == "Y"
    return {k: pd.Series(v) for k, v in out.items()}


def views(attempts: set[str]) -> pd.DataFrame:
    """One row per attempt and camera: the knee measures and the app's jump size."""
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name in list_files():
            attempt = Path(name).stem.rsplit("_", 1)[0]
            if attempt not in attempts:
                continue
            try:
                tr = load_try(z, name)
            except ValueError:  # under 30 frames
                continue
            seen = measure(tr.points, tr.t) or (np.nan,) * 3
            size = compute(3, tr.points, tr.t)["jump_size"]
            info = parse_name(name)
            rows.append((attempt, info["child"], info["camera"], *seen, size))
    return pd.DataFrame(rows, columns=["attempt", "child", "camera", *KNEES, "jump_size"])


def fit(d: pd.DataFrame, yes: pd.Series):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3)).fit(d[KNEES], yes)


def left_out(d: pd.DataFrame, yes: pd.Series) -> pd.Series:
    """Log odds of yes for every row, from a fit without that child."""
    out = pd.Series(np.nan, d.index)
    for child in d.child.unique():
        k = d.child == child
        out[k] = fit(d[~k], yes[~k]).decision_function(d.loc[k, KNEES])
    return out


def report(name: str, odds: pd.Series, yes: pd.Series) -> None:
    said, p = odds > 0, 1 / (1 + np.exp(-odds))
    right, sure = said == yes, np.maximum(p, 1 - p) >= SURE_FROM
    print(
        f"{name:9} same answer {right.sum()}/{len(right)}, AUC {roc_auc_score(yes, odds):.2f} | "
        f"its yes {right[said].sum()}/{said.sum()}, its no {right[~said].sum()}/{(~said).sum()} | "
        f"when sure {right[sure].sum()}/{sure.sum()} | always yes {yes.sum()}/{len(yes)}"
    )


def arms_row(d: pd.DataFrame, yes: pd.Series) -> None:
    """One limit on the jump size for the arms: yes and no count the same, as in label_rules.py."""

    def best(x, y):
        limits = np.unique(np.quantile(x, np.linspace(0.03, 0.97, 48)))
        return max(limits, key=lambda v: (x[y] >= v).mean() + (x[~y] < v).mean())

    said = pd.Series(False, d.index)
    for child in d.child.unique():
        k = d.child == child
        said[k] = d.jump_size[k] >= best(d.jump_size[~k], yes[~k])
    w = 1 / d.groupby("attempt").attempt.transform("size")  # an attempt counts once
    print(
        f"arms: jump_size >= {best(d.jump_size, yes):.2f}, a yes is right in "
        f"{np.average(yes[said], weights=w[said]):.2f}, a no in "
        f"{np.average(~yes[~said], weights=w[~said]):.2f} ({d.attempt.nunique()} attempts)"
    )


def limits() -> None:
    """What 95% of the group B front-camera jumps stay under (feet) and above (hips)."""
    seen = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name in list_files():
            info = parse_name(name)
            if info["task"] != 3 or info["camera"] != 1:
                continue
            try:
                tr = load_try(z, name)
                legs = _steady_legs(tr.points, tr.t)
            except ValueError:  # under 30 frames, or no torso
                continue
            a = _takeoff(legs, tr.points, tr.t, check=False)
            if a is not None:
                seen.append((*standing_jump(legs, tr.t, a), _takeoff(legs, tr.points, tr.t)))
    moved, rise = np.array([s[:2] for s in seen], float).T
    print(f"STILL_MOST = {np.nanpercentile(moved, 95):.2f}")
    print(f"RISE_LEAST = {np.nanpercentile(rise, 5):.2f}")
    print(
        f"{sum(s[2] is not None for s in seen)} of {len(seen)} clips still have a jump to look at"
    )


def main(path: str) -> None:
    answers = read_answers(path)
    d = views(set(answers["3.1a"].index) | set(answers["3.1b"].index))
    knees = d[d.attempt.isin(answers["3.1a"].index)].dropna(subset=KNEES)
    yes = knees.attempt.map(answers["3.1a"]).astype(bool)
    odds = left_out(knees, yes)
    print(
        f"{len(answers['3.1a'])} answers, {knees.attempt.nunique()} with a jump, {len(knees)} views"
    )
    report("together", odds.groupby(knees.attempt).mean(), yes.groupby(knees.attempt).first())
    for camera in (1, 2, 3):
        k = knees.camera == camera
        report(f"camera {camera}", odds[k], yes[k])
    scale, model = fit(knees, yes)
    weights = model.coef_[0] / scale.scale_
    print("WEIGHTS =", tuple(round(float(v), 4) for v in weights))
    print("SHIFT =", round(float(model.intercept_[0] - weights @ scale.mean_), 4))
    arms = d[d.attempt.isin(answers["3.1b"].index)]
    arms_row(arms, arms.attempt.map(answers["3.1b"]).astype(bool))


if __name__ == "__main__":
    limits() if sys.argv[1] == "--limits" else main(sys.argv[1])
