"""How far can each YES or NO on the result card be trusted? The questions with a teacher of their own:
1.1, 1.2, 1.4, 1.5, 2.1, 2.3 and 3.1a. The other nine are learned from the key: key_rules.py.

    python scripts/experiments/questions/label_scoreboard.py runs/labels/people_answers.csv runs/labels/key_2026-12-23.csv

The files are not in git. people_answers.csv: q, attempt, yes, who (see front_rules.py). The key (see
key_rules.py) is only used for 2.1: nobody of the team counted the hops, and the first labels (Claude, one
look at one camera) were too rough.

Every clip is seen by the FRONT camera of group B (camera 1), like our webcam. A rule that was learned
from answers is learned again for every group of children without their own answers, in the same way as
the rule in the app; 1.1, 1.2 and 2.1 are counts with a fixed limit and learn nothing. An answer counts as
sure exactly when the card would draw it without a "?" (app/observe.py).

Per label: who answered, how often YES and NO matched, how much of the card is sure and how often that
is right, with the lowest share that is still likely (Wilson, 95%).
Group B points come from another pose model than ours, so this says nothing about the webcam itself.
"""

import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "experiments" / "label_check")]
from label_check_retrain import learn  # noqa: E402

from app import knees, one_leg, stops  # noqa: E402
from app.observe import RULES, SURE_FROM  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try  # noqa: E402
from features.clues import compute  # noqa: E402

FIXED = {"2.1": "hops"}  # clues of features.clues
COUNTED = {"1.1": one_leg.foot_up_s, "1.2": one_leg.foot_downs}
# one number and one limit, learned on camera 2 like the limits in app/observe.py
LIMIT = {
    "1.4": one_leg.arm_travel,
    "1.5": one_leg.lean_off,
}
# numbers and weights; the settings are those of the scripts that learned the app's weights
MODEL = {"2.3": dict(class_weight="balanced"), "3.1a": dict(C=0.3)}
ASKED = ("1.1", "1.2", "1.4", "1.5", "2.1", "2.3", "3.1a")
RULE = {r.item: r for rules in RULES.values() for r in rules if r.item in ASKED}
SAME = {"B245": "B249"}  # these two children hop the same recording
PARTS, SPLITS = 10, 3


def numbers(task: int, points, t) -> dict[str, float]:
    """Everything the rules of this task look at, in one camera."""
    clues = compute(task, points, t)
    row = {q: clues[c] for q, c in FIXED.items() if c in clues}
    row |= {q: f(points, t) for q, f in (LIMIT | COUNTED).items() if q[0] == str(task)}
    if task == 2:
        row |= {f"stops {k}": v for k, v in (stops.measure(points, t) or {}).items()}
    if task == 3:
        row |= {f"knee {i}": v for i, v in enumerate(knees.measure(points, t) or ())}
    return row


def columns(q: str) -> list[str]:
    return [f"stops {n}" for n in stops.NEEDS[q]] if q == "2.3" else ["knee 0", "knee 1", "knee 2"]


def look(attempt: str) -> list[dict]:
    task, rows = int(attempt.split("_")[2]), []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for camera in (1, 2, 3) if task == 3 else (1, 2):
            name = NAMES.get(f"{attempt}_{camera}")
            if name:
                try:
                    tr = load_try(z, name)
                except ValueError:  # under 30 frames
                    continue
                rows.append({"attempt": attempt, "camera": camera} | numbers(task, tr.points, tr.t))
    return rows


NAMES = {Path(n).stem: n for n in list_files()}


def chances(q: str, front: pd.DataFrame, teach: pd.DataFrame) -> np.ndarray:
    """The chance of YES for every front view, never from answers about the same child. For a rule with
    a limit it is 1 or 0. The mean of SPLITS ways to divide the children."""
    if q in FIXED or q in COUNTED:
        return (front[q] >= RULE[q].limit).to_numpy(float)
    total = np.zeros(len(front))
    for seed in range(SPLITS):
        kids = np.unique(front.child)
        np.random.default_rng(seed).shuffle(kids)
        for part in np.array_split(kids, min(PARTS, len(kids))):
            out, use = front.child.isin(part).to_numpy(), teach[~teach.child.isin(part)]
            yes = use.yes.to_numpy(bool)
            if q in MODEL:
                cols = columns(q)
                m = make_pipeline(StandardScaler(), LogisticRegression(**MODEL[q]))
                m.fit(use[cols], yes)
                total[out] += m.predict_proba(front.loc[out, cols])[:, 1]
            else:
                x = use[q].to_numpy(float)
                cut = learn(list(zip(x, yes, strict=True)), True)
                total[out] += front.loc[out, q] >= cut
    return total / SPLITS


def lowest(right: int, n: int) -> float:
    """The lowest share that is still likely with this many right out of n (Wilson, 95%)."""
    if not n:
        return float("nan")
    z, p = 1.96, right / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
        1 + z * z / n
    )


def share(hit: np.ndarray) -> str:
    return f"{hit.sum():3d}/{len(hit):3d} {hit.mean():4.0%}" if len(hit) else "      -     "


def main(people: str, key: str) -> None:
    answers = pd.read_csv(people, dtype={"q": str})
    keys = pd.read_csv(key, dtype={"q": str})
    hops = keys[(keys.q == "2.1") & (keys.chance != 0.5)].assign(
        yes=lambda d: d.chance >= 0.5, who="key"
    )
    answers = pd.concat([answers[answers.q != "2.1"], hops[["q", "attempt", "yes", "who"]]])
    answers = answers[answers.q.isin(RULE)]
    answers["yes"] = answers.yes.astype(str) == "True"
    attempts = sorted(set(answers.attempt))
    with ProcessPoolExecutor() as pool:
        seen = pd.DataFrame([r for rows in pool.map(look, attempts, chunksize=8) for r in rows])
    seen["child"] = seen.attempt.str[:4].replace(SAME)
    print(
        "label    tested by        clips  yes  not seen |  its YES right   its NO right | on the card "
        "without '?'  right (at least)  YES           NO"
    )
    out = []
    for q, rule in RULE.items():
        mine = answers[answers.q == q][["attempt", "yes", "who"]]
        d = seen.merge(mine, on="attempt")
        need = columns(q) if q in MODEL else [q]
        d = d[d[need].notna().all(axis=1)] if set(need) <= set(d) else d[:0]
        front = d[d.camera == 1].reset_index(drop=True)
        teach = d[d.camera == (2 if q in LIMIT else 1)]
        if q == "3.1a":
            teach = d  # every camera that sees the jump teaches
        person = ~mine.who.str.startswith("Claude")
        for who, part in [("people" if person.any() else "Claude", front)]:
            p = chances(q, part, teach)
            keep = ~part.who.str.startswith("Claude").to_numpy(bool) | (who == "Claude")
            p, yes = p[keep], part.yes.to_numpy(bool)[keep]
            said = p >= 0.5
            right = said == yes
            ok = np.where(said, rule.yes_right, rule.no_right)
            sure = ok >= SURE_FROM
            if rule.chance:
                sure = (np.maximum(p, 1 - p) >= SURE_FROM) & sure
            asked = mine[person] if who == "people" else mine
            names = "+".join(asked.who.value_counts().index[:2])[:16]
            print(
                f"{q:8s} {names:16s} {len(yes):4d} {yes.mean():4.0%} {len(asked) - len(yes):6d}    | "
                f"{share(right[said])}   {share(right[~said])} | {sure.mean():4.0%}      {share(right[sure])} "
                f"({lowest(right[sure].sum(), sure.sum()):.0%})   {share(right[sure & said])}  {share(right[sure & ~said])}"
            )
            out.append(dict(q=q, who=names, n=len(yes), yes=yes.mean(), sure=sure.mean()))


if __name__ == "__main__":
    main(*sys.argv[1:3])
