"""app/one_leg.py: how long was the foot up (1.1), did it touch the floor (1.2), did the standing foot move (1.3), did the arms wave (1.4), did the body clearly
tip (1.5)? Made-up stands."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import screen
from app.demo import DemoRunner, _saved_result
from app.observe import ARM_TRAVEL, LEAN_OFF, RULES, SURE_FROM, observe
from app.one_leg import (
    BIG_MOVE,
    arm_travel,
    foot_downs,
    foot_moved,
    foot_up_s,
    lean_off,
    lifts,
    measure_foot,
)
from app.one_leg import stand as standing
from common import body25 as b
from common.format import make_fake_try
from common.geometry import normalize, torso_length
from features.clues import compute, explain, timeline

STANDING = [b.L_ANKLE, b.L_BIG_TOE, b.L_SMALL_TOE, b.L_HEEL]  # make_fake_try(1, "L") stands on L
UPPER = [b.NOSE, b.NECK, b.R_SHOULDER, b.R_ELBOW, b.R_WRIST, b.L_SHOULDER, b.L_ELBOW, b.L_WRIST]
UPPER += [b.R_EYE, b.L_EYE, b.R_EAR, b.L_EAR]
LEAN_LIMIT = next(r.limit for r in RULES[1] if r.item == "1.5")
ARM_LIMIT = next(r.limit for r in RULES[1] if r.item == "1.4")


def stand(fps=30.0, *, slide=0.0, turn=0.0, sway=0.0, hop=0.0, tip=0.0, wave=0.0, feet_down=False):
    """A child standing on the left leg for 4 s; from 2 s on the left foot slides `slide` or its
    toes swing out `turn` torso lengths, the body sways `sway` torso lengths from 1.5 to 3.5 s (the
    standing foot stays), hops `hop` torso lengths sideways at 2 s, or tips `tip` degrees from 2 to
    3 s; the hands circle `wave` torso lengths (1.5 times a second) from 1 to 4 s. feet_down: the
    other foot never goes up."""
    tr = make_fake_try(1, "L", seconds=5, fps=fps)
    p, t = tr.points.copy(), tr.t
    torso = torso_length(p)
    waving = np.flatnonzero((t >= 1.0) & (t <= 4.0))
    turn_of = 2 * np.pi * 1.5 * t[waving]
    for joint, share in ((b.R_WRIST, 1.0), (b.L_WRIST, 1.0), (b.R_ELBOW, 0.5), (b.L_ELBOW, 0.5)):
        p[waving, joint, 0] += share * wave * torso * np.cos(turn_of)
        p[waving, joint, 1] += share * wave * torso * np.sin(turn_of)
    later = np.flatnonzero(t >= 2.0)
    p[np.ix_(later, STANDING, [0])] += slide * torso
    p[np.ix_(later, [b.L_BIG_TOE, b.L_SMALL_TOE], [0])] += turn * torso
    swaying = np.flatnonzero((t >= 1.5) & (t <= 3.5))
    rest = [i for i in range(b.N_POINTS) if i not in [*STANDING, b.L_KNEE]]
    p[np.ix_(swaying, rest, [0])] += (sway * torso * np.sin(2 * np.pi * t[swaying]))[:, None, None]
    if hop:
        air = np.flatnonzero((t >= 2.0) & (t <= 2.3))
        p[np.ix_(air, range(b.N_POINTS), [1])] -= (
            0.3 * torso * np.sin(np.pi * (t[air] - 2.0) / 0.3)
        )[:, None, None]
        p[np.ix_(np.flatnonzero(t > 2.15), range(b.N_POINTS), [0])] += hop * torso
    if tip:
        c, s = np.cos(np.radians(tip)), np.sin(np.radians(tip))
        for i in np.flatnonzero((t >= 2.0) & (t <= 3.0)):
            hip = p[i, b.MID_HIP, :2]
            p[i, UPPER, :2] = hip + (p[i, UPPER, :2] - hip) @ np.array([[c, s], [-s, c]])
    if feet_down:
        for right, left in ((b.R_KNEE, b.L_KNEE), (b.R_ANKLE, b.L_ANKLE), (b.R_HEEL, b.L_HEEL)):
            p[:, right, 1] = p[:, left, 1]
        p[:, [b.R_BIG_TOE, b.R_SMALL_TOE], 1] = p[:, [b.L_BIG_TOE, b.L_SMALL_TOE], 1]
    return p, t


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_a_still_stand_is_a_sure_no(fps):
    chance = foot_moved(*stand(fps))
    assert chance <= 1 - SURE_FROM
    assert lean_off(*stand(fps)) < 5


@pytest.mark.parametrize("fps", [30.0, 15.0])
@pytest.mark.parametrize(
    "move",
    [dict(slide=0.3), dict(turn=0.25), dict(hop=0.4), dict(turn=0.1, sway=0.15)],
    ids=["slides", "turns", "hops", "small turn while wobbling"],
)
def test_a_foot_that_slides_turns_or_hops_is_a_sure_yes(fps, move):
    assert foot_moved(*stand(fps, **move)) >= SURE_FROM


def test_a_far_slide_is_yes_even_without_a_turn_or_a_wobble():
    moved, turned, wobble = measure_foot(*stand(slide=0.3))
    assert moved >= BIG_MOVE and turned < 0.05 and wobble == 0
    assert foot_moved(*stand(slide=0.3)) >= SURE_FROM


def test_a_wobble_alone_does_not_move_the_foot():
    assert foot_moved(*stand(sway=0.15)) < 0.5


def test_no_stand_on_one_foot_means_no_answer():
    points, t = stand(feet_down=True)
    assert foot_moved(points, t) is None and lean_off(points, t) is None
    assert arm_travel(points, t) is None


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_waving_arms_travel_further_than_still_ones(fps):
    still, waving = arm_travel(*stand(fps)), arm_travel(*stand(fps, wave=0.3))
    assert still < 0.5 < ARM_LIMIT < waving
    rows = {o.item: o for o in observe(1, {ARM_TRAVEL: still})}
    assert (rows["1.4"].answer, rows["1.4"].sure) == (False, True)  # a NO matched her in 89%
    rows = {o.item: o for o in observe(1, {ARM_TRAVEL: waving})}
    assert (rows["1.4"].answer, rows["1.4"].sure) == (True, True)  # a YES in 80%


def test_the_arms_count_against_their_shoulders_not_the_sway_of_the_body():
    assert arm_travel(*stand(sway=0.15)) < 0.5  # the whole body sways, the hands go along


def test_a_hand_that_is_never_found_leaves_the_other_one():
    points, t = stand(wave=0.3)
    points[:, b.R_WRIST] = 0  # missing, like the dataset
    assert arm_travel(points, t) > ARM_LIMIT
    points[:, b.L_WRIST] = 0
    assert arm_travel(points, t) is None


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_the_lean_is_the_tip_of_the_trunk_in_degrees(fps):
    assert lean_off(*stand(fps, tip=35)) == pytest.approx(35, abs=2)
    assert lean_off(*stand(fps, tip=10)) < LEAN_LIMIT <= lean_off(*stand(fps, tip=35))


def test_the_lean_row_follows_the_limit():
    rows = {o.item: o for o in observe(1, {LEAN_OFF: LEAN_LIMIT + 5})}
    assert rows["1.5"].answer is True
    rows = {o.item: o for o in observe(1, {LEAN_OFF: LEAN_LIMIT - 5})}
    assert rows["1.5"].answer is False
    rows = {o.item: o for o in observe(1, {LEAN_OFF: None})}
    assert "1.3" not in rows and rows["1.5"].answer is None


def test_the_result_card_says_whether_the_arms_waved_and_the_body_tipped(tmp_path):
    runner = DemoRunner(tmp_path, mode="gesture")
    runner.ctrl.preset_task = 1
    for name, move, tipped, waved in (
        ("still", {}, False, False),
        ("turn", dict(turn=0.25, sway=0.15), False, False),
        ("tip", dict(tip=35), True, False),
        ("wave", dict(wave=0.3), False, True),
    ):
        points, t = stand(**move)
        live = runner._judge(SimpleNamespace(points=points, t=t, duration_s=float(t[-1])))
        saved = tmp_path / f"{name}.json"
        record = {"meta": {}, "points25": points.tolist(), "t": t.tolist(), "clues": live["clues"]}
        saved.write_text(json.dumps(record), encoding="utf-8")
        for r in (live, _saved_result(saved, 0, 1, "L")):
            rows = {s.label: s for s in screen._result_stats(r)}
            assert "Standing foot moved" not in rows  # off the card since 2026-12-22
            assert rows["Body clearly tipped"].answer is tipped, name
            assert rows["Arms waved to keep balance"].answer is waved, name


RIGHT, LEFT = [b.R_KNEE, *b.RIGHT_FOOT], [b.L_KNEE, *b.LEFT_FOOT]


def balance(fps=30.0, seconds=6.0, *, up=(1.0, 5.0), hidden=(), down=(), beside=(), change=None):
    """Both feet on the floor, then the right foot up half a torso length from up[0] to up[1] s.
    hidden: from-to in which the pose model draws it on top of the left ankle and is less sure of it;
    down: from-to in which it is back in its place on the floor; beside: from-to in which it stands
    close to the left foot; change: from this second on the left foot is up instead."""
    tr = make_fake_try(1, "L", seconds=2, fps=30.0)
    both = tr.points[0].copy()
    torso = float(np.linalg.norm(both[b.NECK, :2] - both[b.MID_HIP, :2]))
    middle = both[b.MID_HIP, 0]
    for foot, x in ((b.RIGHT_FOOT, -0.16), (b.LEFT_FOOT, 0.16)):
        both[foot, 0] += middle + x * torso - both[foot[0], 0]
    both[list(b.RIGHT_FOOT), 1] = both[list(b.LEFT_FOOT), 1]
    both[:, 2] = 0.9
    t = np.arange(0, seconds, 1 / fps)
    p = np.repeat(both[None], len(t), axis=0).astype(np.float32)

    def during(part):
        return (t >= part[0]) & (t < part[1]) if part else np.zeros(len(t), bool)

    lost, placed, close = during(hidden), during(down), during(beside)
    raised = during(up) & ~placed & ~close & ~lost
    side = raised & (t >= change) if change else np.zeros(len(t), bool)
    for frames, foot in ((raised & ~side, b.RIGHT_FOOT), (side, b.LEFT_FOOT)):
        p[np.ix_(np.flatnonzero(frames), foot, [1])] -= 0.5 * torso
    for i in np.flatnonzero(lost):
        p[i, b.RIGHT_FOOT, :2] = p[i, b.LEFT_FOOT, :2] + 0.03 * torso
        p[i, b.RIGHT_FOOT, 2] = 0.68
    p[np.ix_(np.flatnonzero(close), b.RIGHT_FOOT, [0])] += 0.12 * torso
    return p, t


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_a_foot_hidden_behind_the_standing_leg_is_still_up(fps):
    points, t = balance(fps, hidden=(2.0, 5.0))
    assert foot_up_s(points, t) == pytest.approx(4.0, abs=0.15)
    assert foot_downs(points, t) == 0
    clues = compute(1, points, t)  # and the score of task 1 uses the same time
    assert clues["one_foot_s"] == pytest.approx(4.0, abs=0.15) and clues["touchdowns"] == 0
    assert explain(1, clues, timeline(1, points, t)).endswith(
        "foot up at 1.0 s, foot down at 5.0 s"
    )


def test_a_touch_ends_the_time_and_is_counted():
    points, t = balance(down=(2.0, 2.4))
    assert foot_up_s(points, t) == pytest.approx(2.6, abs=0.15)
    assert foot_downs(points, t) == 1


def test_a_foot_put_down_close_to_the_other_one_is_down():
    points, t = balance(beside=(2.5, 5.0))  # 0.2 torso lengths apart: two real feet
    assert foot_up_s(points, t) == pytest.approx(1.5, abs=0.15)


def test_changing_feet_starts_the_time_again_but_is_no_touch():
    points, t = balance(change=3.5)
    assert [foot for _, _, foot in lifts(points, t)] == ["R", "L"]
    assert foot_up_s(points, t) == pytest.approx(2.5, abs=0.15)
    assert foot_downs(points, t) == 0


@pytest.mark.parametrize(
    "case",
    [dict(hidden=(2.0, 5.0)), dict(down=(2.0, 2.4)), dict(beside=(2.5, 5.0)), dict(change=3.5)],
    ids=["hidden", "touch", "beside", "other foot"],
)
def test_the_score_and_the_card_use_one_time_and_one_count(case):
    points, t = balance(**case)
    clues = compute(1, points, t)
    assert clues["one_foot_s"] == foot_up_s(points, t)
    assert clues["touchdowns"] == foot_downs(points, t)


def test_the_reason_text_names_a_change_of_feet():
    points, t = balance(change=3.5)
    text = explain(1, compute(1, points, t), timeline(1, points, t))
    assert text.startswith("2.5 s on one foot, 0 touch-downs")
    assert text.endswith("foot up at 1.0 s, changed feet at 3.5 s, foot down at 5.0 s")


def test_a_hidden_foot_does_not_look_like_a_foot_that_goes_up_and_down():
    still, hidden = compute(1, *balance()), compute(1, *balance(hidden=(2.0, 4.0)))
    assert hidden["lift_std"] == pytest.approx(still["lift_std"], abs=0.02)


def test_the_standing_foot_is_the_right_one_while_the_other_is_hidden():
    points, t = balance(hidden=(1.5, 5.0))  # drawn a little lower than the standing foot
    assert standing(normalize(points), t, timeline(1, points, t))[2] == "L"


def test_a_child_that_turns_away_has_no_hidden_foot():
    points, t = balance(up=(1.0, 2.5))
    middle = points[:, b.MID_HIP, 0][:, None]
    away = t >= 2.5  # seen from the side everything lies behind each other
    points[away, :, 0] = (middle + 0.1 * (points[..., 0] - middle))[away]
    assert foot_up_s(points, t) == pytest.approx(1.5, abs=0.15)


def test_the_size_of_the_picture_does_not_change_the_time():
    points, t = balance(hidden=(2.0, 5.0), down=(1.6, 1.9))
    small = points * np.array([0.5, 0.5, 1], np.float32)
    assert foot_up_s(small, t) == pytest.approx(foot_up_s(points, t), abs=0.01)


def test_no_lift_is_zero_seconds_and_no_feet_is_no_answer():
    points, t = balance(up=(9.0, 9.5))
    assert (foot_up_s(points, t), foot_downs(points, t)) == (0.0, 0.0)
    for gone in ([b.R_ANKLE, b.R_HEEL], range(b.N_POINTS)):
        without = points.copy()
        without[:, list(gone)] = 0  # missing, like the dataset
        assert foot_up_s(without, t) is None and foot_downs(without, t) is None


def test_the_card_and_the_list_show_the_time_with_the_hidden_foot(tmp_path):
    runner = DemoRunner(tmp_path, mode="gesture")
    runner.ctrl.preset_task = 1
    points, t = balance(hidden=(2.0, 5.0))
    live = runner._judge(SimpleNamespace(points=points, t=t, duration_s=float(t[-1])))
    saved = tmp_path / "try.json"
    record = {"meta": {}, "points25": points.tolist(), "t": t.tolist(), "clues": live["clues"]}
    saved.write_text(json.dumps(record), encoding="utf-8")
    for r in (live, _saved_result(saved, 0, 1, "L")):
        rows = {s.label: s for s in screen._result_stats(r)}
        time = rows["Foot up for 3 s or more"]
        assert (time.answer, time.sure, time.text()) == (True, True, "4.0 s")
        touch = rows["Raised foot touched the floor"]
        assert (touch.answer, touch.sure, touch.text()) == (False, True, "0 times")
        assert screen._result_time(r) == "4.0 s"  # the list shows the same time
