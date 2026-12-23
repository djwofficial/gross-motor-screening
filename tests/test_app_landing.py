"""app/landing.py: the landing and the length of the jump, seen from the front. Made-up figures."""

import numpy as np
import pytest

from app.landing import FEET, NEEDS, chances, measure
from common.format import make_fake_try
from features.clues import timeline


def jump(*, late=0.0, first=0.0, step=0.0, nearer=0.0):
    """The fake long jump. late: the left foot comes to rest this many seconds after the right one.
    first: the left foot leaves the floor this many seconds before the right one.
    step: a step to the side after the landing. nearer: pixels the child lands lower in the picture."""
    tr = make_fake_try(3, seconds=4.0, idle_before=1.0)
    p, t = tr.points.copy(), tr.t
    air = next(e for e in timeline(3, p, t) if e["state"] == "air")
    p[..., 1] += (
        nearer * np.clip((t - air["start_s"]) / (air["end_s"] - air["start_s"]), 0, 1)[:, None]
    )
    part = np.clip((t - air["end_s"] + 0.05) / max(late, 1e-6), 0, 1)
    if late:
        p[:, FEET[3:], 0] += 40 * np.sin(np.pi * part)[:, None]
    if first:  # up and to the side, and there until the jump
        up = np.clip((t - air["start_s"] + first) / 0.1, 0, 1) * (t < air["end_s"])
        p[:, FEET[3:], 0] += 40 * up[:, None]
        p[:, FEET[3:], 1] -= 90 * (up * (t < air["start_s"]))[:, None]
    p[..., 0] += step * np.clip((t - air["end_s"] - 0.7) / 0.3, 0, 1)[:, None]
    return p, t


def test_a_foot_that_comes_later_makes_landing_together_less_likely():
    together, later = jump(), jump(late=0.3)
    assert measure(*later)["on_uneven"] > measure(*together)["on_uneven"] + 0.1
    assert chances(*later)["3.4"] < chances(*together)["3.4"]


def test_a_foot_that_leaves_first_makes_taking_off_together_less_likely():
    together, first = jump(), jump(first=0.3)
    assert measure(*first)["off_gap_s"] > measure(*together)["off_gap_s"] + 0.1
    assert chances(*first)["3.3"] < chances(*together)["3.3"] - 0.3


def test_a_second_jump_is_counted():
    points, t = jump()
    twice = np.concatenate([points, points])
    s = np.arange(len(twice)) / 30.0
    assert measure(points, t)["jumps"] == 1 and measure(twice, s)["jumps"] == 2
    assert chances(points, t)["3.8"] < 0.3 and chances(twice, s)["3.8"] > 0.35


def test_moving_on_after_the_landing_is_less_balanced():
    assert chances(*jump(step=150))["3.6"] < chances(*jump())["3.6"]


def test_a_jump_toward_the_camera_counts_as_far():
    near, far = measure(*jump()), measure(*jump(nearer=90))
    assert far["nearer"] > near["nearer"] + 0.3
    assert chances(*jump(nearer=90))["3.7"] > chances(*jump())["3.7"]


def test_the_size_of_the_picture_does_not_matter():
    points, t = jump(nearer=60)
    here, small = chances(points, t), chances(points * np.array([0.5, 0.5, 1], np.float32), t)
    assert [small[q] for q in NEEDS] == pytest.approx([here[q] for q in NEEDS], abs=0.02)


def test_no_jump_or_no_feet_means_no_answer():
    stand = make_fake_try(1)
    nothing = dict.fromkeys(NEEDS)
    assert chances(stand.points, stand.t) == nothing
    assert chances(np.zeros_like(stand.points), stand.t) == nothing


def test_a_hidden_toe_changes_little():
    points, t = jump()
    hidden = points.copy()
    hidden[:, FEET[2]] = 0
    assert chances(hidden, t)["3.4"] == pytest.approx(chances(points, t)["3.4"], abs=0.2)
