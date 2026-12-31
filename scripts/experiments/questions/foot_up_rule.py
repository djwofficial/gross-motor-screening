"""How often are 1.1 (foot up for 3 s or more) and 1.2 (raised foot touched the floor) right? The numbers
of app/observe.py for the two, from app.one_leg.foot_up_s and foot_downs. Nothing is learned here.

    python scripts/experiments/questions/foot_up_rule.py runs/labels/stand_3s.csv runs/labels/people_answers.csv

Neither file is in git. stand_3s.csv: attempt, three_s (1 yes, 0 no, 0.5 can't tell), how, looked_s. It says
for 399 stands of group B whether one foot really was up for 3 s: the three cameras together (the middle
one of the three ankle height differences, over 0.15 torso lengths), and Claude's reading of stick
figures from all three cameras where they disagreed with the front camera and for 64 more clips in a
mixed order (2026-12-23; research_notes, stand_11). On touches that reading gave Marty's answer in 26 of 30
clips. The first labels of 1.1 (Claude, one camera) were too quick to say YES and are no longer used.
people_answers.csv holds Marty's answers for 1.2.

Everything is measured on camera 1, which stands in front of the child as our webcam does. The score
of task 1 uses the same stretches (features.clues.one_foot). Until 2026-12-23 a hidden foot counted as down: 1.1
was then right in 84% of its YES and 97% of its NO. Last come the team's own
adult clips (docs/task_cards/team_clips_27_try.zip, a real camera and our own pose model), where a foot
behind the standing leg gets lost; the time read from the figures stands next to them.
"""

import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from app.one_leg import foot_downs, foot_up_s  # noqa: E402
from common.format import load  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try  # noqa: E402

FRONT, LIMIT = 1, 3.0
TEAM = ROOT / "docs" / "task_cards" / "team_clips_27_try.zip"
READ = {"1_1": 4.3, "1_2": 3.2, "1_3": 3.4, "2_1": 3.9, "2_2": 4.0, "2_3": 4.6}
READ |= {"3_1": 4.8, "3_2": 4.3, "3_3": 2.8}  # person_clip: seconds on one foot
NAMES = {Path(n).stem: n for n in list_files()}


def look(attempt: str) -> dict:
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        tr = load_try(z, NAMES[f"{attempt}_{FRONT}"])
    row = {"attempt": attempt, "touch": foot_downs(tr.points, tr.t)}
    return row | {f"now{k}": foot_up_s(tr.points[::k], tr.t[::k]) for k in (1, 2, 3)}


def tell(name: str, said: np.ndarray, truth: np.ndarray) -> None:
    yes, no = truth[said], 1 - truth[~said]
    print(
        f"  {name}: its YES right {yes.sum():.1f}/{len(yes)} {yes.mean():.0%}, its NO "
        f"{no.sum():.1f}/{len(no)} {no.mean():.0%}, together {(yes.sum() + no.sum()) / len(truth):.1%}"
    )


def main(stands: str, people: str) -> None:
    truth = pd.read_csv(stands)
    marty = pd.read_csv(people, dtype={"q": str})
    marty = marty[(marty.q == "1.2") & (marty.who == "Marty")]
    with ProcessPoolExecutor() as pool:
        seen = pd.DataFrame(pool.map(look, sorted({*truth.attempt, *marty.attempt}), chunksize=8))
    d, m = truth.merge(seen, on="attempt"), marty.merge(seen, on="attempt")
    print(f"1.1 on {len(d)} stands, {(d.three_s == 1).sum()} yes (can't tell counts half)")
    tell("now", (d.now1 >= LIMIT).to_numpy(), d.three_s.to_numpy(float))
    for k, fps in ((2, 15), (3, 10)):
        print(
            f"  at {fps} fps: {((d[f'now{k}'] >= LIMIT) == (d.now1 >= LIMIT)).mean():.0%} the same"
        )
    print(f"1.2 on Marty's {len(m)} answers")
    tell("now", (m.touch >= 1).to_numpy(), m.yes.to_numpy(float))
    print("the team's own clips (a real camera): seconds read from the figures, now")
    with zipfile.ZipFile(TEAM) as z, tempfile.TemporaryDirectory() as folder:
        for clip, read in READ.items():
            person, number = clip.split("_")
            tr = load(z.extract(f"points/folder{person}_Move_1_clip{number}.npz", folder))
            t = tr.t - tr.t[0]
            print(f"  person {person} clip {number}: {read} | {foot_up_s(tr.points, t):.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
