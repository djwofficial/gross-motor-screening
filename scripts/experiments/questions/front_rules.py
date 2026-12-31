"""How often is the result card right, question by question, seen from the FRONT camera?

    python scripts/experiments/questions/front_rules.py runs/labels/people_answers.csv [runs/labels/key_2026-12-23.csv]

Neither file is in git. people_answers.csv has one row per question and attempt: q, attempt, yes, who. Who:
Daryn 3.1a, Louise 1.5, Theresia 1.4, 2.4, 2.5, Freya 3.swing, Marty 3.3 and Revallo 3.4, 3.6, 3.7 where
they looked, Marty also 1.2, 2.2, 2.3, else the majority of the team's sheet (11 people); "Claude" for the other
clips of tasks 1 and 2, for 1.1 from three cameras (foot_up_rule.py). The key: see key_rules.py.

Group B camera 1 stands in front of the child, as our webcam does; 2 and 3 stand at 45 degrees (the
shoulders look 0.68 torso lengths wide from 1 and 0.55 and 0.53 from 2 and 3, and a jump goes sideways
only in 2 and 3). This runs the card as it is now, so the rules that were learned from these answers look a
little too good; key_rules.py and label_scoreboard.py leave the children out.
"""

import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from app.demo import _measured  # noqa: E402
from app.observe import RULES, observe  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try  # noqa: E402
from features.clues import compute  # noqa: E402

FRONT = 1
NAMES = {Path(n).stem: n for n in list_files()}
ITEMS = [r.item for rules in RULES.values() for r in rules]


def look(attempt: str) -> dict:
    """The card's answers for one attempt."""
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        tr = load_try(z, NAMES[f"{attempt}_{FRONT}"])
    task = int(attempt.split("_")[2])
    clues = compute(task, tr.points, tr.t) | _measured(task, tr.points, tr.t, 1920)
    row = {"attempt": attempt}
    for o in observe(task, clues):
        row |= {f"said {o.item}": o.answer, f"sure {o.item}": o.sure}
    return row


def of(hit: np.ndarray) -> str:
    return f"{hit.sum():3d}/{len(hit):3d} {hit.mean():4.0%}" if len(hit) else "      -     "


def main(people: str, key: str | None = None) -> None:
    answers = pd.read_csv(people, dtype={"q": str})
    answers["who"] = np.where(answers.who.str.startswith("Claude"), "Claude", "people")
    if key:
        k = pd.read_csv(key, dtype={"q": str})
        k = k[k.clear].assign(yes=lambda d: d.chance >= 0.5, who="key")
        answers = pd.concat([answers, k[["q", "attempt", "yes", "who"]]])
    answers = answers[answers.q.isin(ITEMS)]
    with ProcessPoolExecutor() as pool:
        seen = pd.DataFrame(pool.map(look, sorted(set(answers.attempt)), chunksize=8))
    d = answers.merge(seen, on="attempt")
    print("against         clips   its YES right  its NO right | without '?'   YES           NO")
    for q in ITEMS:
        for who in ("people", "key", "Claude"):
            a = d[(d.q == q) & (d.who == who) & d[f"said {q}"].notna()]
            if len(a) < 10 or (who == "Claude" and key and q[0] != "1"):
                continue
            yes = a.yes.astype(str).eq("True").to_numpy()
            said, sure = (a[f"{x} {q}"].to_numpy(bool) for x in ("said", "sure"))
            print(
                f"{q:8s}{who:7s} {len(a):4d}   {of(yes[said])}   {of(~yes[~said])} | {sure.mean():4.0%}   "
                f"{of(yes[said & sure])}   {of(~yes[~said & sure])}"
            )


if __name__ == "__main__":
    main(*sys.argv[1:3])
