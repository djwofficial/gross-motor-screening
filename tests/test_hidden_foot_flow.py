"""A foot hidden behind the standing leg looks like both feet down. The stand is not over yet
(live.segment.foot_still_up), but an attempt never stays open for good."""

import numpy as np
import pytest

from app.one_leg import foot_up_s
from common import body25 as b
from live.bouts import BoutSplitter, split_stand_then_hop
from live.segment import HOLD_S, Segmenter
from tests.test_app_one_leg import balance
from tests.test_gesture_flow import hop_points


def attempts(points, t):
    """[(attempt, second it ended)] of the gesture flow."""
    sp = BoutSplitter()
    return [(x, ti) for p, ti in zip(points, t, strict=True) for x in sp.update(float(ti), p)]


@pytest.mark.parametrize("fps", [30.0, 15.0, 10.0])
def test_a_still_stand_with_a_hidden_foot_is_one_attempt_and_ends_after_the_foot_is_down(fps):
    points, t = balance(fps, 9.0, up=(1.5, 6.0), hidden=(2.5, 6.0))
    done = attempts(points, t)
    assert len(done) == 1
    bout, ended = done[0]
    assert foot_up_s(bout.points, bout.t - bout.t[0]) == pytest.approx(4.5, abs=0.15)
    assert 7.0 <= ended <= 7.6  # still on both feet for 1 s


@pytest.mark.parametrize("fps", [30.0, 15.0])
def test_the_automatic_mode_waits_for_the_hidden_foot_too(fps):
    points, t = balance(fps, 9.0, up=(1.5, 6.0), hidden=(2.5, 6.0))
    seen = np.flatnonzero((t < 2.5) | (t >= 6.0))
    # feet close together at rest, so the hidden foot stays within pose_tol of the ready pose
    points[np.ix_(seen, b.RIGHT_FOOT, [0])] += 0.12 * 110
    seg = Segmenter()
    ends = [float(ti) for p, ti in zip(points, t, strict=True) if seg.update(p, float(ti)) == "end"]
    assert len(ends) == 1 and ends[0] >= 6.0


def test_an_attempt_ends_even_if_the_foot_seems_hidden_for_good():
    points, t = balance(30.0, HOLD_S + 8.0, up=(1.5, HOLD_S + 8.0), hidden=(2.5, HOLD_S + 8.0))
    done = attempts(points, t)
    assert len(done) == 1 and 2.5 + HOLD_S <= done[0][1] <= 3.5 + HOLD_S


def test_a_foot_put_down_next_to_the_other_one_ends_the_attempt_as_before():
    points, t = balance(30.0, 9.0, up=(1.5, 5.0), beside=(5.0, 9.0))  # 0.2 torso lengths apart
    done = attempts(points, t)
    assert len(done) == 1 and 6.0 <= done[0][1] <= 6.6


def test_a_hidden_stand_that_runs_into_hops_is_cut_only_when_the_child_stood_still():
    """A child that only finds its balance before the first hop keeps one attempt."""
    stand, _ = balance(30.0, 4.0, up=(1.0, 4.0), hidden=(1.5, 4.0))
    hops = hop_points(lead_s=0.0)[0]
    hops[:, :, :2] += stand[-1, b.MID_HIP, :2] - hops[0, b.MID_HIP, :2]
    points = np.concatenate([stand, hops]).astype(np.float32)
    t = np.arange(len(points)) / 30.0
    assert split_stand_then_hop(points, t) == [(0, len(t))]
    parts = split_stand_then_hop(points, t, held=True)
    assert len(parts) == 2 and t[parts[0][1]] == pytest.approx(4.0, abs=0.1)
