"""Learns the limit of question 1.4 (app/one_leg.arm_travel) from Theresia's answers, and says how often
the app then gives her answer. (2.4, 2.5 and 3.swing: key_rules.py.)

    python scripts/experiments/questions/arms_legs_rule.py <result_theresia.json>

The file (not in git) is what the label pages gave back (reports/label_tasks): answers such as
"1.4|B031_GMS_1_3_2" -> {"a": "Y", "d": "big"}. C (can't tell) is left out. The app's own measures
run on camera 2 of each clip, which stands at 45 degrees; front_rules.py checks the front camera.

Per question: every child answered by a limit learned without that child (learn() of the label
pages: yes and no count the same), with the bar of the label pages; then the limit from all answers
and the shares of its YES and NO that matched on children left out (yes_right, no_right), for
app/observe.py; how many answers stay the same at 15 and 10 frames per second; for 1.4 also the rule
the app had before (wrist_speed). The measures were chosen with the answers in view (research_notes,
enhance_v2.py and enhance_final2.py, 2026-12-22), so these numbers are a little too good.
"""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "experiments" / "label_check")]
from label_check_retrain import learn, reliable  # noqa: E402

from app.one_leg import arm_travel  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try  # noqa: E402
from features.clues import compute  # noqa: E402

MEASURE = {"1.4": arm_travel}
BEFORE = ("wrist_speed", 1.25)  # the 1.4 rule of app/observe.py before 2026-12-22


def read(path: str) -> pd.DataFrame:
    """One row per question and attempt: yes, kind (her button)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for key, v in d["answers"].items():
        item, clip = key.split("|")
        if item in MEASURE and v["a"] in ("Y", "N"):
            a = clip.rsplit("_", 1)[0]
            rows.append((item, a, a[:4], v["a"] == "Y", v["d"]))
    return pd.DataFrame(rows, columns=["q", "attempt", "child", "yes", "kind"])


def measures(answers: pd.DataFrame) -> pd.DataFrame:
    """The app's measure of each answer on camera 2, at 30, 15 and 10 frames per second."""
    names = {Path(n).stem: n for n in list_files()}
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for q, a in sorted(set(zip(answers.q, answers.attempt, strict=True))):
            tr = load_try(z, names[f"{a}_2"])
            got = {f"x{k}": MEASURE[q](tr.points[::k], tr.t[::k]) for k in (1, 2, 3)}
            if q == "1.4":
                got["before"] = compute(1, tr.points, tr.t)[BEFORE[0]]
            rows.append({"q": q, "attempt": a} | got)
    return pd.DataFrame(rows).set_index(["q", "attempt"])


def tell(name: str, said: np.ndarray, yes: np.ndarray, score: np.ndarray) -> None:
    right = said == yes
    bar = reliable(list(zip(said, yes, score, strict=True)), True)
    print(
        f"  {name}: {right.sum()}/{len(yes)} her answer, AUC {roc_auc_score(yes, score):.2f}, "
        f"its yes {right[said].sum()}/{said.sum()}, its no {right[~said].sum()}/{(~said).sum()}, "
        f"the bar of the label pages: {bar}"
    )


def question(q: str, d: pd.DataFrame) -> None:
    gone = d.x1.isna()
    if gone.any():
        print(f"  not measured in {', '.join(d.attempt[gone])}")
    d = d[~gone].reset_index(drop=True)
    x, yes, child = d.x1.to_numpy(float), d.yes.to_numpy(), d.child.to_numpy()
    most = max(yes.sum(), (~yes).sum())
    print(f"  {len(d)} answers, {yes.sum()} yes; always the most common answer {most}/{len(d)}")
    said = np.array(
        [
            x[i] >= learn(list(zip(x[child != c], yes[child != c], strict=True)), True)
            for i, c in enumerate(child)
        ]
    )
    tell("every child left out", said, yes, x)
    right = said == yes
    limit = learn(list(zip(x, yes, strict=True)), True)
    print(
        f"  for app/observe.py: limit {limit:.3f}, yes_right {right[said].mean():.2f}, "
        f"no_right {right[~said].mean():.2f}"
    )
    for k, fps in ((2, 15), (3, 10)):
        x2 = d[f"x{k}"].to_numpy(float)
        ok = np.isfinite(x2)
        kept = ((x2[ok] >= limit) == (x[ok] >= limit)).mean()
        print(f"  at {fps} fps: {kept:.0%} of its answers stay the same ({ok.sum()} measured)")
    if q == "1.4":
        b = d.before.to_numpy(float)
        tell(f"the app before ({BEFORE[0]} >= {BEFORE[1]})", b >= BEFORE[1], yes, b)


def main(path: str) -> None:
    answers = read(path)
    m = measures(answers)
    d = answers.join(m, on=["q", "attempt"])
    for q, part in d.groupby("q"):
        print(f"{q}:")
        question(q, part)


if __name__ == "__main__":
    main(sys.argv[1])
