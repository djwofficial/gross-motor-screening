"""app/swing.py: do both arms swing in the long jump? Made-up stick figures."""

from types import SimpleNamespace

import numpy as np
import pytest

from app import screen
from app.demo import DemoRunner
from app.swing import chance, jump, measure, reach_late
from common import body25 as b
from common.format import make_fake_try

LEFT = (b.L_SHOULDER, b.L_ELBOW, b.L_WRIST)
RIGHT = (b.R_SHOULDER, b.R_ELBOW, b.R_WRIST)


def jump_with(*sides, way=(1.0, 0.0), start=-0.7, end=0.2):
    """The fake long jump; the arms in `sides` go out in the direction `way` and back, in seconds from
    take-off."""
    tr = make_fake_try(3, seconds=4.0, idle_before=1.0)
    points = tr.points.copy()
    off = jump(points, tr.t)[0]
    part = np.clip((tr.t - off - start) / (end - start), 0, 1)
    out = np.sin(np.pi * part)[:, None] * np.array(way) * 80.0  # pixels
    for _, elbow, wrist in sides:
        points[:, elbow, :2] += out / 2
        points[:, wrist, :2] += out
    return points, tr.t


@pytest.mark.parametrize("way", [(1, 0), (-1, 0), (0, -1), (0.7, -0.7)])
def test_both_arms_count_in_any_direction(way):
    still = measure(*jump_with())
    both = measure(*jump_with(LEFT, RIGHT, way=way))
    assert both["far"] > still["far"] + 0.4
    assert both["quick"] > still["quick"] + 0.2


def test_the_arms_may_go_different_ways():
    points, t = jump_with(LEFT)
    other, _ = jump_with(RIGHT, way=(0, -1))
    points[:, RIGHT] = other[:, RIGHT]
    assert measure(points, t)["far"] > measure(*jump_with())["far"] + 0.4


def test_one_arm_is_not_enough():
    still = measure(*jump_with())
    for side in (LEFT, RIGHT):
        assert measure(*jump_with(side))["far"] == pytest.approx(still["far"], abs=0.05)


def test_a_swing_after_the_landing_does_not_count():
    still = measure(*jump_with())
    late = measure(*jump_with(LEFT, RIGHT, start=0.8, end=1.6))
    assert late["far"] == pytest.approx(still["far"], abs=0.05)


@pytest.mark.parametrize("way", [(1.5, 0), (-1.5, 0), (0, -1.5)])
def test_the_chance_needs_both_arms_and_not_a_direction(way):
    assert chance(*jump_with(LEFT, RIGHT, way=way)) > 0.7
    for sides in ((), (LEFT,), (RIGHT,)):
        assert chance(*jump_with(*sides, way=way)) < 0.3


def test_a_small_move_of_both_arms_is_no_swing():
    assert chance(*jump_with(LEFT, RIGHT, way=(0.3, 0))) < 0.3


def test_a_swing_long_before_the_jump_counts_less():
    early = reach_late(*jump_with(LEFT, RIGHT, way=(1.5, 0), start=-1.1, end=-0.5))
    now = reach_late(*jump_with(LEFT, RIGHT, way=(1.5, 0)))
    assert early[0] == pytest.approx(now[0], abs=0.1)
    assert early[1] < now[1] - 0.5


def test_the_size_of_the_picture_does_not_matter():
    points, t = jump_with(LEFT, RIGHT)
    small = points * np.array([0.5, 0.5, 1], np.float32)
    assert chance(small, t) == pytest.approx(chance(points, t), abs=0.01)


def test_no_answer_without_a_jump_or_without_an_arm():
    stand = make_fake_try(1)
    assert measure(stand.points, stand.t) is None
    assert chance(stand.points, stand.t) is None
    points, t = jump_with(LEFT, RIGHT)
    points[:, b.L_WRIST] = 0  # never found
    assert measure(points, t) is None
    assert chance(points, t) is None
    assert chance(np.zeros_like(points), t) is None


def test_the_result_card_has_one_arm_row_for_the_jump(tmp_path):
    runner = DemoRunner(tmp_path, mode="gesture")
    runner.ctrl.preset_task = 3
    for sides, answer in (((LEFT, RIGHT), True), ((LEFT,), False), ((), False)):
        points, t = jump_with(*sides, way=(1.5, 0))
        assert (chance(points, t) >= 0.5) is answer
        r = runner._judge(SimpleNamespace(points=points, t=t, duration_s=float(t[-1])))
        rows = {s.label: s for s in screen._result_stats(r)}
        arms = [label for label in rows if "arms" in label.lower()]
        assert arms == ["Both arms swung during the jump"]
        assert rows[arms[0]].answer is answer
        assert rows[arms[0]].sure
