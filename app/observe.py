"""The questions of the team's observation sheet, answered by the app from its own clues.

    observe(task, clues) -> list[Observation]   every question of the sheet for that task, in order

One rule per question: one clue and one limit, or a chance from one of the app's own measures. yes_right
and no_right say how often a YES and a NO were right on children the rule did not see, always from the FRONT
camera of group B (camera 1), like the webcam; for a chance they count only the answers that are sure.
An answer is drawn as unsure when its chance is below SURE_FROM, or when answers like it were right less often
than that. An observation says what was seen. It is not a score and never says that a child failed.

Where the answers come from, and what they were checked against. The shares of 1.2, 1.4, 1.5, 2.1, 2.3 and 3.1a are
printed by `scripts/experiments/label_scoreboard.py`:
    1.1, 1.2       a time and a count, app.one_leg.lifts, which also sees a foot that is hidden behind the
                   standing leg. 1.1 against three cameras and a careful look at 399 stands, 1.2 against Marty's
                   answers (`scripts/experiments/foot_up_rule.py`, 2026-12-23)
    1.4            app.one_leg.arm_travel, Theresia's answers (`arms_legs_rule.py`)
    1.5            app.one_leg.lean_off, Louise's answers (`one_leg_rule.py`): only "Clearly tips" is a YES
    2.1            the hops that features.clues counts, against the key
    2.3            app.stops, Marty's answers (`stops_rule.py`)
    3.1a           app.knees, Daryn's answers (`knee_rule.py`)
    all others     app.stops (2.2), app.hop (2.4, 2.5), app.landing (3.3, 3.4, 3.6, 3.7, 3.8) and app.swing
                   (3.swing), learned from the key (`key_rules.py`, 2026-12-23)
The key is one answer per question for all 718 hop and jump clips of group B: the team's answers, Claude's blind
look at stick figures made from three cameras, and the same movement measured in 3D. It was made because
single answers often disagreed. Against the team's own answers alone the shares are lower (a NO of 2.5
was Theresia's answer in only 10 of 16 clips); key_rules.py prints both. The three arm questions of the jump (3.1b, 3.2, 3.5) are one row, 3.swing: do both arms
swing, in any direction (Daryn, 2026-12-21). A NO of 3.3 is rare and was too often wrong to be called
sure. A NO of 3.7 is mostly right on group B (63 of 83), but on testing day it still came
for 34 of 41 jumps: there the children stood about 1.4 times as far from the camera for their size, and from
further away the same jump looks shorter. features.distance corrects a part of that. Nobody has measured
a jump in front of our webcam yet, so a NO stays unsure.
1.3 (standing foot moved) is left out: Daryn took it off the card (2026-12-22); its measure is still in
app.one_leg.foot_moved.
"""

from __future__ import annotations

from dataclasses import dataclass

SURE_FROM = 0.70  # a choice (Daryn can change it): below this an answer is drawn as unsure
NOT_CHECKED = (
    0.0  # right on group B, but there is a reason to doubt it on our webcam: always unsure
)
NOT_MEASURED = -9.0  # features.clues puts this where a task 3 clue could not be measured
KNEE_BEND = "knee_bend"  # app.knees.chance; the caller adds it to the clues of a jump
FOOT_UP = "foot_up_s"  # app.one_leg.foot_up_s, seconds; the caller adds it to the clues of a stand
FOOT_DOWNS = "foot_downs"  # app.one_leg.foot_downs, a count; the same
LEAN_OFF = "lean_off"  # app.one_leg.lean_off, degrees; the caller adds it to the clues of a stand
ARM_TRAVEL = "arm_travel"  # app.one_leg.arm_travel, torso lengths per second; the same
ARMS_FORWARD = "arms_forward"  # app.hop.chances, 2.4; the caller adds the two for hops
LEG_SWUNG = "leg_swung"  # the same, 2.5
TOOK_OFF = "took_off_together"  # app.landing.chances, 3.3; the caller adds the five for a jump
LANDED = "landed_together"  # the same, 3.4
BALANCED = "stayed_balanced"  # the same, 3.6
FAR = "jumped_far"  # the same, 3.7
MORE_JUMPS = "more_jumps"  # the same, 3.8
ARM_SWING = "arm_swing"  # app.swing.chance; the caller adds it for a jump
TOUCHED = "foot_touched"  # app.stops.chances, 2.2; the caller adds the two for hops
STOPPED = "stopped_between"  # the same, 2.3
EXTRA = {  # clues the caller adds per task
    1: (FOOT_UP, FOOT_DOWNS, ARM_TRAVEL, LEAN_OFF),
    2: (TOUCHED, STOPPED, ARMS_FORWARD, LEG_SWUNG),
    3: (KNEE_BEND, ARM_SWING, TOOK_OFF, LANDED, BALANCED, FAR, MORE_JUMPS),
}


@dataclass(frozen=True)
class Rule:
    item: str  # the number on the sheet
    question: str
    clue: str | None = None  # None: the app has no measure for it
    limit: float = 0.0
    at_least: bool = True  # YES when clue >= limit, else YES when clue <= limit
    yes_right: float = 0.0
    no_right: float = 0.0
    unit: str = ""  # with a unit the measured number is shown next to the answer
    decimals: int = 0
    chance: bool = False  # True: the clue is the chance of YES, no limit


@dataclass(frozen=True)
class Observation:
    item: str
    question: str
    answer: bool | None  # None: not measured
    sure: bool
    value: float | None = None  # only for the rules that show their number
    unit: str = ""
    decimals: int = 0


def learned(item: str, question: str, clue: str, yes_right: float, no_right: float) -> Rule:
    """A rule whose clue is the chance of YES."""
    return Rule(item, question, clue, yes_right=yes_right, no_right=no_right, chance=True)


RULES: dict[int, tuple[Rule, ...]] = {
    1: (
        Rule("1.1", "Foot up for 3 s or more", FOOT_UP, 3.0, True, 0.91, 0.99, " s", 1),
        Rule("1.2", "Raised foot touched the floor", FOOT_DOWNS, 1, True, 0.90, 0.90, " times"),
        Rule("1.4", "Arms waved to keep balance", ARM_TRAVEL, 1.206, True, 0.76, 0.91),
        Rule("1.5", "Body clearly tipped", LEAN_OFF, 22.8, True, 0.71, 0.90),
    ),
    2: (
        Rule("2.1", "3 or more hops", "hops", 3, True, 0.99, 0.75, " hops"),
        learned("2.2", "Raised foot touched the floor", TOUCHED, 0.96, 0.89),
        learned("2.3", "Stopped between hops", STOPPED, 0.92, 0.84),
        learned("2.4", "Arms swung forward to help", ARMS_FORWARD, 0.84, 0.86),
        learned("2.5", "Free leg swung to help", LEG_SWUNG, 0.84, 0.82),
    ),
    3: (
        learned("3.1a", "Both knees bent before the jump", KNEE_BEND, 0.91, 1.0),
        learned("3.swing", "Both arms swung during the jump", ARM_SWING, 0.93, 0.88),
        learned("3.3", "Both feet took off together", TOOK_OFF, 0.98, 0.27),
        learned("3.4", "Both feet landed together", LANDED, 0.95, 0.73),
        learned("3.6", "Stayed balanced after landing", BALANCED, 0.88, 0.91),
        learned("3.7", "Jumped half a body or more", FAR, 0.93, NOT_CHECKED),
        learned("3.8", "More than one jump", MORE_JUMPS, 0.88, 0.95),
    ),
}


def observe(task: int, clues: dict[str, float] | None) -> list[Observation]:
    """Every sheet question of the task with the app's answer, in the order of the sheet."""
    if task not in RULES:
        raise ValueError("task must be 1, 2 or 3")
    clues = clues or {}
    out = []
    for r in RULES[task]:
        value = clues.get(r.clue) if r.clue else None
        if value is None or value != value or value == NOT_MEASURED:
            out.append(Observation(r.item, r.question, None, False, None, r.unit, r.decimals))
            continue
        if r.chance:
            answer = value >= 0.5
            sure = max(value, 1 - value) >= SURE_FROM
        else:
            answer = value >= r.limit if r.at_least else value <= r.limit
            sure = True
        sure = sure and (r.yes_right if answer else r.no_right) >= SURE_FROM
        shown = float(value) if r.unit else None
        out.append(Observation(r.item, r.question, bool(answer), sure, shown, r.unit, r.decimals))
    return out
