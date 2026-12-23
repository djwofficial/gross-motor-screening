"""app/hop.py: do the arms go forward (2.4), does the raised leg swing (2.5) during the hops? Made-up hops."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import screen
from app.demo import DemoRunner, _saved_result
from app.hop import ARMS, LEGS, NEEDS, chances, measure
from common import body25 as b
from common.geometry import torso_length
from tests.test_app_stops import hops as run_of_hops


def hops(fps=30.0, *, forward=False, swing=False):
    """Six hops on the left leg, seen from the front. forward: the hands come up in front of the chest and
    stay there, forearms pointing at the camera. swing: the raised right leg goes forward and back with
    every hop, so its thigh and lower leg get shorter and longer in the picture and the foot moves."""
    p, t = run_of_hops(fps=fps)
    torso = torso_length(p)
    for shoulder, elbow, wrist in ARMS:
        side = np.sign(p[0, shoulder, 0] - p[0, b.NECK, 0])
        if forward:
            p[:, elbow, :2] = p[:, shoulder, :2] + np.array([0.1 * side, 0.35]) * torso
            p[:, wrist, :2] = p[:, shoulder, :2] + np.array([-0.05 * side, 0.15]) * torso
        else:
            p[:, elbow, :2] = p[:, shoulder, :2] + np.array([0.05 * side, 0.4]) * torso
            p[:, wrist, :2] = p[:, shoulder, :2] + np.array([0.08 * side, 0.8]) * torso
    if swing:
        beat = np.sin(2 * np.pi * (t - 0.5) / 0.4)[:, None] * torso
        knee = LEGS[0][1]
        p[:, [knee, *b.RIGHT_FOOT], 1] -= 0.25 * beat
        p[:, b.RIGHT_FOOT, 1] -= 0.15 * beat
        p[:, b.RIGHT_FOOT, 0] += 0.25 * beat
    return p.astype(np.float32), t


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_hands_in_front_are_a_yes_and_hanging_arms_a_no(fps):
    assert chances(*hops(fps, forward=True))["2.4"] > 0.7
    assert chances(*hops(fps))["2.4"] < 0.3


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_a_raised_leg_that_swings_with_the_hops_is_a_yes(fps):
    assert chances(*hops(fps, swing=True))["2.5"] > 0.7
    assert chances(*hops(fps))["2.5"] < 0.3


def test_a_child_that_drifts_through_the_picture_does_not_swing():
    p, t = hops()
    here = measure(p, t)
    p[:, :, 0] += 0.5 * torso_length(p) * np.sin(2 * np.pi * 0.5 * t)[:, None]
    there = measure(p, t)
    for name in NEEDS["2.5"]:
        assert there[name] == pytest.approx(here[name], abs=0.02)


def test_the_size_of_the_picture_does_not_matter():
    p, t = hops(forward=True, swing=True)
    small = chances(p * np.array([0.5, 0.5, 1], np.float32), t)
    assert list(small.values()) == pytest.approx(list(chances(p, t).values()), abs=0.02)


def test_missing_arms_or_feet_mean_no_answer():
    p, t = hops(forward=True, swing=True)
    p[:, [b.R_WRIST, b.L_WRIST]] = 0  # missing, like the dataset
    assert chances(p, t)["2.4"] is None and chances(p, t)["2.5"] is not None
    p[:, [b.R_ANKLE, b.R_HEEL]] = 0
    assert chances(p, t)["2.5"] is None
    assert chances(np.zeros_like(p), t) == dict.fromkeys(NEEDS)


def test_the_result_card_says_what_the_arms_and_the_free_leg_did(tmp_path):
    runner = DemoRunner(tmp_path, mode="gesture")
    runner.ctrl.preset_task = 2
    for name, move in (("still", {}), ("arms", {"forward": True}), ("leg", {"swing": True})):
        points, t = hops(**move)
        live = runner._judge(SimpleNamespace(points=points, t=t, duration_s=float(t[-1])))
        saved = tmp_path / f"{name}.json"
        record = {"meta": {}, "points25": points.tolist(), "t": t.tolist(), "clues": live["clues"]}
        saved.write_text(json.dumps(record), encoding="utf-8")
        for r in (live, _saved_result(saved, 0, 2, "L")):
            rows = {s.label: s for s in screen._result_stats(r)}
            assert rows["Arms swung forward to help"].answer is (name == "arms"), name
            assert rows["Free leg swung to help"].answer is (name == "leg"), name
