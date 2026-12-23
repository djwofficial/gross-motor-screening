"""app/observe.py: every question of the observation sheet gets a row, and unsure stays unsure."""

import pytest

from app.observe import (
    ARM_SWING,
    EXTRA,
    FAR,
    FOOT_DOWNS,
    FOOT_UP,
    KNEE_BEND,
    LANDED,
    MORE_JUMPS,
    NOT_MEASURED,
    RULES,
    STOPPED,
    SURE_FROM,
    TOOK_OFF,
    TOUCHED,
    observe,
)
from common.format import make_fake_try
from features.clues import CLUE_NAMES, compute


def by_item(task, clues):
    return {o.item: o for o in observe(task, clues)}


def test_every_sheet_question_is_there_in_sheet_order():
    assert [r.item for r in RULES[1]] == ["1.1", "1.2", "1.4", "1.5"]  # 1.3 is off the card
    assert [r.item for r in RULES[2]] == [f"2.{i}" for i in range(1, 6)]
    assert [r.item for r in RULES[3]] == ["3.1a", "3.swing", "3.3", "3.4", "3.6", "3.7", "3.8"]
    for task in (1, 2, 3):
        assert [o.item for o in observe(task, {})] == [r.item for r in RULES[task]]


@pytest.mark.parametrize("task", [1, 2, 3])
def test_rules_only_use_clues_the_app_computes(task):
    for rule in RULES[task]:
        assert rule.clue in (None, *EXTRA[task], *CLUE_NAMES[task])
        assert rule.clue != "duration_s"  # live, our own start and end set the length of a try


@pytest.mark.parametrize("task", [1, 2, 3])
def test_a_real_try_gets_an_answer_or_not_measured_for_every_question(task):
    tr = make_fake_try(task, "L")
    rows = observe(task, compute(task, tr.points, tr.t))
    assert len(rows) == len(RULES[task])
    assert all(o.answer in (True, False, None) for o in rows)


@pytest.mark.parametrize(
    "task,item,clue,value,answer",
    [
        (1, "1.1", FOOT_UP, 3.0, True),
        (1, "1.1", FOOT_UP, 2.9, False),
        (1, "1.2", FOOT_DOWNS, 0, False),
        (2, "2.1", "hops", 3, True),
        (2, "2.3", STOPPED, 0.1, False),
        (3, "3.4", LANDED, 0.8, True),
        (3, "3.4", LANDED, 0.2, False),
        (3, "3.8", MORE_JUMPS, 0.1, False),
        (3, "3.8", MORE_JUMPS, 0.9, True),
    ],
)
def test_the_answer_follows_the_limit(task, item, clue, value, answer):
    assert by_item(task, {clue: value})[item].answer is answer


def test_an_answer_is_sure_only_when_it_matched_the_labels_often_enough():
    for task, rules in RULES.items():
        for rule in rules:
            if rule.clue is None or rule.chance:
                continue
            for value in (rule.limit - 1, rule.limit + 1):
                o = by_item(task, {rule.clue: value})[rule.item]
                right = rule.yes_right if o.answer else rule.no_right
                assert o.sure == (right >= SURE_FROM)


@pytest.mark.parametrize(
    "chance,answer,sure",
    [(0.95, True, True), (0.7, True, True), (0.6, True, False), (0.4, False, False)]
    + [(0.3, False, True), (0.02, False, True)],
)
def test_the_knee_row_is_as_sure_as_the_chance_says(chance, answer, sure):
    knees = by_item(3, {KNEE_BEND: chance})["3.1a"]
    assert (knees.answer, knees.sure) == (answer, sure)


@pytest.mark.parametrize("item,clue", [("3.3", TOOK_OFF), ("3.7", FAR)])
def test_two_questions_are_never_sure_of_a_no(item, clue):
    """3.3: it was too often wrong. 3.7: not checked on our webcam."""
    assert by_item(3, {clue: 0.95})[item].sure is True
    assert (by_item(3, {clue: 0.02})[item].answer, by_item(3, {clue: 0.02})[item].sure) == (
        False,
        False,
    )


def test_a_touch_and_a_stop_between_hops_are_sure_both_ways():
    rows = by_item(2, {TOUCHED: 0.9, STOPPED: 0.9})
    assert rows["2.2"].sure and rows["2.3"].sure
    rows = by_item(2, {TOUCHED: 0.05, STOPPED: 0.05})
    assert (rows["2.2"].answer, rows["2.2"].sure) == (False, True)
    assert (rows["2.3"].answer, rows["2.3"].sure) == (False, True)
    assert by_item(2, {STOPPED: 0.6})["2.3"].sure is False


def test_the_arms_of_the_jump_are_one_row():
    for swing, answer, sure in ((0.95, True, True), (0.6, True, False), (0.02, False, True)):
        arms = by_item(3, {ARM_SWING: swing})["3.swing"]
        assert (arms.answer, arms.sure) == (answer, sure)
    clues = dict.fromkeys(CLUE_NAMES[3], 1.0)
    assert by_item(3, clues)["3.swing"].answer is None  # the other clues say nothing of the arms
    assert by_item(3, {KNEE_BEND: None})["3.1a"].answer is None  # no jump to look at


def test_no_measure_means_no_answer():
    assert by_item(2, {"hops": 5})["2.4"].answer is None  # the hops alone say nothing of the arms
    assert by_item(2, {"hops": 5})["2.5"].answer is None  # or of the free leg
    assert by_item(3, {"jump_size": 1.0})["3.3"].answer is None  # its size says nothing of the feet
    assert by_item(2, {"hops": NOT_MEASURED})["2.1"].answer is None
    assert by_item(1, {})["1.1"].answer is None
    assert by_item(1, {FOOT_UP: float("nan")})["1.1"].answer is None


def test_only_counted_rules_show_their_number():
    shown = {
        o.item for t in (1, 2, 3) for o in observe(t, dict.fromkeys(CLUE_NAMES[t], 1.0)) if o.unit
    }
    assert shown == {"1.1", "1.2", "2.1"}


def test_wording_never_judges_the_child():
    text = " ".join(r.question.lower() for rules in RULES.values() for r in rules)
    for word in ("fail", "abnormal", "wrong", "bad", "poor", "delay"):
        assert word not in text
    assert observe(1, {}) and pytest.raises(ValueError, observe, 4, {})
