"""app/knees.py: do both knees bend before the jump? Made-up stick figures, seen from side or front."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import screen
from app.demo import DemoRunner, _saved_result
from app.knees import RISE_LEAST, STILL_MOST, _steady_legs, chance, measure, standing_jump
from common import body25 as b
from common.format import make_fake_try

THIGH = SHANK = 60.0  # pixels; the trunk is 100
TAKE_OFF_S, LAND_S = 1.5, 1.9


def jump(bend_deg, *, side=True, fps=30.0, bend_at=(0.9, 1.4), jumps=True, seconds=3.2, hop=None):
    """A child who stands, bends both knees by bend_deg during bend_at, jumps and lands.
    hop: the second at which a longer jump follows."""
    t = np.arange(0, seconds, 1 / fps)
    points = np.zeros((len(t), 25, 3), np.float32)
    start, end = bend_at
    for i, now in enumerate(t):
        down = np.sin(np.pi * np.clip((now - start) / (end - start), 0, 1))
        half = np.radians(bend_deg * down / 2)  # thigh forward and shank back by the same angle
        air = np.clip((now - TAKE_OFF_S) / (LAND_S - TAKE_OFF_S), 0, 1) if jumps else 0.0
        more = np.clip((now - hop) / 0.5, 0, 1) if hop else 0.0
        floor = 600.0 - 45.0 * np.sin(np.pi * air) - 45.0 * np.sin(np.pi * more)
        x = 400.0 + (150.0 if side else 0.0) * air + 250.0 * more
        out = THIGH * np.sin(half) if side else 0.0  # from the front the knee comes at the camera
        for dx, hip, knee, ankle, heel, toe in (
            (-12, b.R_HIP, b.R_KNEE, b.R_ANKLE, b.R_HEEL, b.R_BIG_TOE),
            (12, b.L_HIP, b.L_KNEE, b.L_ANKLE, b.L_HEEL, b.L_BIG_TOE),
        ):
            points[i, ankle, :2] = x + dx, floor
            points[i, heel, :2] = x + dx - 5, floor + 8
            points[i, toe, :2] = x + dx + 15, floor + 8
            points[i, knee, :2] = x + dx + out, floor - SHANK * np.cos(half)
            points[i, hip, :2] = x + dx, floor - (SHANK + THIGH) * np.cos(half)
        points[i, b.MID_HIP, :2] = points[i, [b.R_HIP, b.L_HIP], :2].mean(axis=0)
        points[i, b.NECK, :2] = points[i, b.MID_HIP, :2] - (0, 100)
    points[..., 2] = (points[..., 0] > 0).astype(np.float32)
    return points, t


@pytest.mark.parametrize("side", [True, False])
def test_deep_knee_bend_before_the_jump_is_yes_from_the_side_and_the_front(side):
    assert chance(*jump(110, side=side)) > 0.9


@pytest.mark.parametrize("side", [True, False])
def test_straight_legs_before_the_jump_is_no(side):
    assert chance(*jump(5, side=side)) < 0.3


def test_only_a_bend_before_the_jump_counts():
    assert chance(*jump(110, bend_at=(2.0, 2.6))) < 0.3  # the landing
    assert chance(*jump(110, bend_at=(0.0, 0.3))) < 0.3  # more than a second earlier


def test_no_jump_or_no_legs_means_no_answer():
    assert chance(*jump(110, jumps=False)) is None
    points, t = jump(110)
    hidden = points.copy()
    hidden[:, [b.R_KNEE, b.L_KNEE]] = 0
    assert chance(hidden, t) is None
    assert chance(np.zeros_like(points), t) is None


def test_a_run_up_is_not_a_standing_jump():
    points, t = jump(110)
    walked = 120 * np.clip((t - 0.9) / 0.5, 0, 1)  # pixels, until just before take-off
    points[..., 0] += walked[:, None] * (points[..., 2] > 0)
    assert chance(points, t) is None


def test_the_hop_after_the_landing_is_not_the_jump_that_is_judged():
    """Straight legs before the jump, a deep bend at the landing, and at once a longer hop."""
    assert chance(*jump(110, bend_at=(1.9, 2.12), hop=2.15)) < 0.3


def test_feet_that_walk_and_hips_that_stay_down_are_seen():
    points, t = jump(110)
    a = int(np.searchsorted(t, TAKE_OFF_S))
    moved, rise = standing_jump(_steady_legs(points, t), t, a)
    assert moved < STILL_MOST / 4 and rise > RISE_LEAST * 2
    seat = [b.R_HIP, b.L_HIP, b.MID_HIP, b.NECK]
    points[:, seat] = points[0, seat]  # sits, only the feet go up
    assert standing_jump(_steady_legs(points, t), t, a)[1] < RISE_LEAST / 4
    assert np.isnan(standing_jump(_steady_legs(points, t), t, 1)).all()  # nothing before it


def test_the_answer_does_not_depend_on_the_camera():
    points, t = jump(70)
    here = chance(points, t)
    far = points * np.array([0.5, 0.5, 1], np.float32)
    mirrored = points.copy()
    mirrored[..., 0] = np.where(points[..., 2] > 0, 1280 - points[..., 0], 0)
    assert chance(far, t) == pytest.approx(here, abs=0.01)
    assert chance(mirrored, t) == pytest.approx(here, abs=0.01)
    for fps in (12, 15, 20):  # a slow laptop
        assert chance(*jump(70, fps=fps)) == pytest.approx(here, abs=0.15)


def test_one_bad_frame_or_a_short_gap_changes_nothing():
    points, t = jump(5)
    here = measure(points, t)
    points[30, [b.R_KNEE, b.R_HIP], :2] += 200  # one frame of a wrong leg, 0.5 s before take-off
    points[38:41, [b.L_HIP, b.L_KNEE, b.L_ANKLE]] = 0  # 0.1 s without the left leg
    assert measure(points, t) == pytest.approx(here, abs=0.05, rel=0.05)


def test_the_fake_jump_of_the_app_gets_an_answer():
    tr = make_fake_try(3, "L")
    value = chance(tr.points, tr.t)
    assert value is None or 0 <= value <= 1


def test_the_result_card_says_whether_both_knees_bent(tmp_path):
    runner = DemoRunner(tmp_path, mode="gesture")
    runner.ctrl.preset_task = 3
    for bend, answer in ((110, True), (5, False)):
        points, t = jump(bend)
        live = runner._judge(SimpleNamespace(points=points, t=t, duration_s=float(t[-1])))
        saved = tmp_path / f"{bend}.json"
        record = {"meta": {}, "points25": points.tolist(), "t": t.tolist(), "clues": live["clues"]}
        saved.write_text(json.dumps(record), encoding="utf-8")
        for r in (live, _saved_result(saved, 0, 3, "L")):
            rows = {s.label: s for s in screen._result_stats(r)}
            assert rows["Both knees bent before the jump"].answer is answer
            assert rows["Both arms swung during the jump"].answer is None  # no arms drawn here
