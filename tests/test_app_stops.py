"""app/stops.py: did the raised foot touch the floor (2.2), did the child stop (2.3)? Made-up hops."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import screen
from app.demo import DemoRunner, _saved_result
from app.stops import NEEDS, chances, measure
from common import body25 as b
from common.format import make_fake_try

LEG = (b.L_ANKLE, b.L_HEEL, b.L_BIG_TOE, b.L_SMALL_TOE)
FREE = (b.R_ANKLE, b.R_HEEL, b.R_BIG_TOE, b.R_SMALL_TOE)


def hops(*, stop_s=0.0, touch=False, fps=30.0, n=6):
    """n hops on the left leg, 0.4 s each, the right foot up. stop_s: the child stands still this long
    after half of them; touch: and puts the right foot down meanwhile."""
    tr = make_fake_try(1, "L", fps=30.0)
    pose = tr.points[len(tr.t) // 2].copy()  # a standing child, the right foot up
    torso = float(np.linalg.norm(pose[b.NECK, :2] - pose[b.MID_HIP, :2]))
    pose[list(FREE), 1] = pose[list(LEG), 1] - 0.6 * torso
    half, before = n // 2 * 0.4, 0.5
    end = before + n * 0.4 + stop_s + 0.5
    t = np.arange(0, end, 1 / fps)
    p = np.repeat(pose[None], len(t), axis=0)
    s = t - before
    still = (s >= half) & (s < half + stop_s)
    phase = np.where(s >= half + stop_s, s - stop_s, s)
    going = (s >= 0) & (phase < n * 0.4) & ~still
    height = np.where(going, 0.35 * torso * np.sin(np.pi * (phase % 0.4) / 0.4), 0)
    p[..., 1] -= height[:, None]  # the picture's y points down
    if touch:
        p[np.ix_(still, FREE, [1])] = pose[list(LEG), 1][None, :, None]
    return p.astype(np.float32), t


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_one_smooth_run_is_a_no_and_a_stop_with_a_touch_a_yes(fps):
    smooth, stopped = chances(*hops(fps=fps)), chances(*hops(stop_s=1.0, touch=True, fps=fps))
    assert smooth["2.2"] < 0.5 and smooth["2.3"] < 0.5
    assert stopped["2.2"] > 0.6 and stopped["2.3"] > 0.7


def test_going_on_with_the_other_leg_puts_the_raised_foot_down():
    points, t = hops(n=6)
    middle = t >= 0.5 + 3 * 0.4
    other = points.copy()
    for a, b_ in zip(LEG, FREE, strict=True):
        other[:, [a, b_], 1] = points[:, [b_, a], 1]
    points[middle] = other[middle]
    assert measure(points, t)["switch"] == 1 and measure(*hops())["switch"] == 0
    assert chances(points, t)["2.2"] > chances(*hops())["2.2"] + 0.2


def test_the_numbers_are_seconds_and_torso_lengths():
    m = measure(*hops(stop_s=1.0))
    assert m["calm_s"] == pytest.approx(1.0, abs=0.35)
    assert measure(*hops())["calm_s"] < 0.2
    assert m["foot_up"] > 0.4 and measure(*hops(stop_s=1.0, touch=True))["foot_up"] < 0.1


def test_the_size_of_the_picture_does_not_matter():
    points, t = hops(stop_s=0.5, touch=True)
    here, small = chances(points, t), chances(points * np.array([0.5, 0.5, 1], np.float32), t)
    assert [small[q] for q in NEEDS] == pytest.approx([here[q] for q in NEEDS], abs=0.02)


def test_fewer_than_two_hops_or_nobody_means_no_answer():
    stand = make_fake_try(1)
    assert chances(stand.points, stand.t) == dict.fromkeys(NEEDS)
    assert chances(np.zeros_like(stand.points), stand.t) == dict.fromkeys(NEEDS)


def test_the_result_card_says_it_live_and_from_the_saved_try(tmp_path):
    runner = DemoRunner(tmp_path, mode="gesture")
    runner.ctrl.preset_task = 2
    for name, move, yes in (("smooth", {}, False), ("stop", dict(stop_s=1.0, touch=True), True)):
        points, t = hops(**move)
        live = runner._judge(SimpleNamespace(points=points, t=t, duration_s=float(t[-1])))
        saved = tmp_path / f"{name}.json"
        record = {"meta": {}, "points25": points.tolist(), "t": t.tolist(), "clues": live["clues"]}
        saved.write_text(json.dumps(record), encoding="utf-8")
        for r in (live, _saved_result(saved, 0, 2, "L")):
            rows = {s.label: s for s in screen._result_stats(r)}
            assert rows["Raised foot touched the floor"].answer is yes, name
            assert rows["Stopped between hops"].answer is yes, name
