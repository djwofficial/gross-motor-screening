"""Learns the numbers of app/one_leg.py (questions 1.3 and 1.5) from Louise's answers and says how
often the app then gives her answer.

    python scripts/experiments/questions/one_leg_rule.py <result_louise.json>          learn and check
    python scripts/experiments/questions/one_leg_rule.py <result_louise.json> --now    the app as it is now

The file (not in git) is what her label pages gave back (reports/label_tasks): answers such as
"1.3|B031_GMS_1_3_2" -> {"a": "Y", "d": "slide"}, and her rounds. 1.3: Stays in place = NO, Slides
or shuffles and Hops = YES. 1.5: Stays upright and Small wobble = NO, Clearly tips = YES. C (can't
tell) is left out. The app's own measures run on camera 2 (at 45 degrees) of each clip.

Checks: every child answered by a fit that did not see that child (all answers), and for 1.3 also
the test of rounds 8-10 by a fit on rounds 1-7 only, like the locked test made with the research
measures (research_notes, slide_rule.py, 2026-12-21). The 1.3 measures were chosen while looking at
rounds 1-7, so the first check is a little too good. 1.5 gets one limit (learn() of the label pages:
yes and no count the same) and the shares of its YES and NO that matched, for app/observe.py.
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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "experiments" / "label_check")]
from label_check_retrain import learn, reliable  # noqa: E402

from app.observe import RULES  # noqa: E402
from app.one_leg import (  # noqa: E402
    AFTER_S,
    BIG_MOVE,
    BIG_MOVE_CHANCE,
    FLOOR,
    foot_moved,
    lean_off,
    measure_foot,
    stand,
)
from common.geometry import normalize  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try  # noqa: E402
from features.clues import timeline  # noqa: E402

FOOT = ["moved", "turned", "wobble_s"]
LEAN_LIMIT = next(r.limit for r in RULES[1] if r.item == "1.5")  # the limit the app uses now


def read(path: str) -> pd.DataFrame:
    """One row per question and attempt: yes, kind (her button), round."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for q in ("1.3", "1.5"):
        rounds = {c: i for i, r in enumerate(d["questions"][q]["rounds"], 1) for c in r["clips"]}
        for key, v in d["answers"].items():
            item, clip = key.split("|")
            if item == q and v["a"] in ("Y", "N"):
                a = clip.rsplit("_", 1)[0]
                rows.append((q, a, a[:4], v["a"] == "Y", v["d"], rounds.get(a, 0)))
    return pd.DataFrame(rows, columns=["q", "attempt", "child", "yes", "kind", "round"])


def measures(attempts: set[str]) -> pd.DataFrame:
    """The app's measures on camera 2 of every attempt, and the end after the last lift."""
    names = {Path(n).stem: n for n in list_files()}
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for a in sorted(attempts):
            tr = load_try(z, names[f"{a}_2"])
            foot = measure_foot(tr.points, tr.t) or (np.nan,) * 3
            found = stand(normalize(tr.points), tr.t, timeline(1, tr.points, tr.t))
            after = tr.t[-1] - found[1] if found else np.nan
            rows.append((a, *foot, lean_off(tr.points, tr.t), after))
    return pd.DataFrame(rows, columns=["attempt", *FOOT, "lean_off", "after_s"]).set_index(
        "attempt"
    )


def fit(x: pd.DataFrame, yes: pd.Series):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced"))
    return model.fit(np.log(np.maximum(x[FOOT], FLOOR)), yes)


def odds(model, x: pd.DataFrame) -> np.ndarray:
    return model.decision_function(np.log(np.maximum(x[FOOT], FLOOR)))


def tell(name: str, said: np.ndarray, yes: np.ndarray, score: np.ndarray, kind=None) -> None:
    right = said == yes
    line = (
        f"  {name}: {right.sum()}/{len(yes)} her answer, AUC {roc_auc_score(yes, score):.2f}, "
        f"its yes {right[said].sum()}/{said.sum()}, its no {right[~said].sum()}/{(~said).sum()}"
    )
    if kind is not None:
        line += " | " + " ".join(
            f"{k} {int((said[kind == k] == (k != 'still')).sum())}/{int((kind == k).sum())}"
            for k in ("still", "slide", "hop")
        )
    print(
        line
        + f" | the bar of the label pages: {reliable(list(zip(said, yes, score, strict=True)), True)}"
    )


def chances(score: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """What the app says: the weights, and a foot that got BIG_MOVE far moved (app.one_leg)."""
    p = 1 / (1 + np.exp(-score))
    return np.where(moved >= BIG_MOVE, np.maximum(p, BIG_MOVE_CHANCE), p)


def foot(d: pd.DataFrame) -> None:
    yes, kind, child = d.yes.to_numpy(), d.kind.to_numpy(), d.child.to_numpy()
    moved = d.moved.to_numpy()
    big = moved >= BIG_MOVE
    print(
        f"1.3 standing foot: {len(d)} answers, {yes.sum()} yes; the foot got {BIG_MOVE} or more in {big.sum()}, her yes {yes[big].sum()}"
    )
    score = np.zeros(len(d))
    for c in set(child):
        k = child == c
        score[k] = odds(fit(d[~k], yes[~k]), d[k])
    tell("every child left out, weights only", score > 0, yes, score, kind)
    p = chances(score, moved)
    tell("every child left out, as in the app", p >= 0.5, yes, p, kind)
    early, late = d["round"].between(1, 7).to_numpy(), d["round"].between(8, 10).to_numpy()
    p = chances(odds(fit(d[early], yes[early]), d[late]), moved[late])
    tell(
        f"rounds 8-10 by a fit on rounds 1-7 ({early.sum()} answers), as in the app",
        p >= 0.5,
        yes[late],
        p,
        kind[late],
    )
    model = fit(d, yes)
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    print("  for app/one_leg.py, from all answers:")
    print(f"    MEAN = {tuple(np.round(scaler.mean_, 4).tolist())}")
    print(f"    SCALE = {tuple(np.round(scaler.scale_, 4).tolist())}")
    print(f"    WEIGHTS = {tuple(np.round(lr.coef_[0], 4).tolist())}")
    print(f"    SHIFT = {round(float(lr.intercept_[0]), 4)}")


def lean(d: pd.DataFrame) -> None:
    yes, child, x = d.yes.to_numpy(), d.child.to_numpy(), d.lean_off.to_numpy(float)
    print(f"1.5 body lean: {len(d)} answers, {yes.sum()} yes")
    said = np.array(
        [
            x[i]
            >= learn(list(zip(x[child != child[i]], yes[child != child[i]], strict=True)), True)
            for i in range(len(x))
        ]
    )
    tell("every child left out", said, yes, x)
    right = said == yes
    limit = learn(list(zip(x, yes, strict=True)), True)
    print(
        f"  for app/observe.py: limit {limit:.1f} degrees, yes_right {right[said].mean():.2f}, "
        f"no_right {right[~said].mean():.2f}"
    )


def as_it_is(answers: pd.DataFrame) -> None:
    """The app with the numbers it has now, on every answered clip (fitted on these answers), and
    how many of its answers stay the same when the webcam gives fewer frames per second."""
    names = {Path(n).stem: n for n in list_files()}
    got = {}
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for a in sorted(set(answers.attempt)):
            tr = load_try(z, names[f"{a}_2"])
            got[a] = {
                k: (foot_moved(tr.points[::k], tr.t[::k]), lean_off(tr.points[::k], tr.t[::k]))
                for k in (1, 2, 3)
            }
    for q, i, limit in (("1.3", 0, 0.5), ("1.5", 1, LEAN_LIMIT)):
        d = answers[answers.q == q]
        said = {k: d.attempt.map(lambda a, k=k: got[a][k][i]) for k in (1, 2, 3)}  # noqa: B023
        ok = said[1].notna()
        same = (said[1][ok] >= limit) == d.yes[ok]
        print(
            f"{q} with the numbers now in the app: {same.sum()}/{ok.sum()} her answer (fitted on them)",
            end="",
        )
        for k, fps in ((2, 15), (3, 10)):
            both = ok & said[k].notna()
            kept = ((said[k][both] >= limit) == (said[1][both] >= limit)).mean()
            print(f" | at {fps} fps {kept:.0%} of its answers stay the same", end="")
        print()


def main(path: str) -> None:
    answers = read(path)
    m = measures(set(answers.attempt))
    d = answers.join(m, on="attempt")
    if "--now" in sys.argv:
        as_it_is(answers)
        return
    print(
        f"{len(m)} clips; the try goes on more than AFTER_S = {AFTER_S} s after the last lift in "
        f"{int((m.after_s > AFTER_S).sum())}, there the end is cut off"
    )
    for q, part in d.groupby("q"):
        gone = part[FOOT if q == "1.3" else ["lean_off"]].isna().any(axis=1)
        if gone.any():
            print(f"{q}: not measured in {', '.join(part.attempt[gone])}")
        (foot if q == "1.3" else lean)(part[~gone].reset_index(drop=True))


if __name__ == "__main__":
    main(sys.argv[1])
