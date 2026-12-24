"""features/distance.py: the same jump, seen from further away, gets the same size. Made-up jumps through a
pinhole camera."""

import json

import numpy as np
import pytest

from app import landing
from app.demo import DemoRunner, _measured, _saved_result
from app.main import picture_side, score_try
from app.observe import BALANCED
from common import body25 as b
from common.format import Try, make_fake_try
from features.clues import compute, timeline
from features.distance import MOST, USUAL, factor, seen_from_usual

WIDTH = 1280
BODY = 1.0  # neck to ankles; every length below is in these


def jump(away: float, way: float = 0.8, picture: int = WIDTH, camera: float = 1.0):
    """The fake long jump of a child who stands `away` body lengths from a level camera, `camera` body lengths
    above the floor, and lands `way` body lengths nearer to it. The lens is as wide as the picture is far."""
    tr = make_fake_try(3, seconds=4.0, idle_before=1.0)
    q, t = tr.points.astype(np.float64), tr.t
    stand = q[0]
    floor = stand[[b.L_ANKLE, b.R_ANKLE], 1].mean()
    body = floor - stand[b.NECK, 1]
    air = next(e for e in timeline(3, tr.points, t) if e["state"] == "air")
    x = (q[..., 0] - q[:, b.MID_HIP, 0][:, None]) / body  # straight at the camera
    height = (floor - q[..., 1]) / body
    gone = way * np.clip((t - air["start_s"]) / (air["end_s"] - air["start_s"]), 0, 1)
    z = (away - gone)[:, None]
    out = q.copy()
    out[..., 0] = picture / 2 + picture * x / z
    out[..., 1] = picture / 4 + picture * (camera - height) / z
    return out.astype(np.float32), t


def test_the_same_jump_gets_nearly_the_same_size_from_everywhere():
    seen, fixed = [], []
    for away in (USUAL, 1.15 * USUAL, 1.3 * USUAL):
        points, t = jump(away)
        clues = compute(3, points, t)
        seen.append(clues["jump_size"])
        fixed.append(seen_from_usual(clues, points, t, WIDTH)["jump_size"])
    assert seen[2] < 0.8 * seen[0]  # further away it looks much smaller
    assert fixed == pytest.approx([seen[0]] * 3, rel=0.08)


def test_a_child_at_the_usual_distance_or_closer_keeps_every_clue():
    for away in (USUAL, 0.8 * USUAL):
        points, t = jump(away)
        clues = compute(3, points, t)
        assert seen_from_usual(clues, points, t, WIDTH) == pytest.approx(clues, rel=0.03)
    points, t = jump(0.8 * USUAL)
    assert factor(points, t, WIDTH) == 1.0


def test_only_the_way_toward_the_camera_is_stretched():
    points, t = jump(1.4 * USUAL)
    clues = compute(3, points, t)
    fixed = seen_from_usual(clues, points, t, WIDTH)
    changed = {k for k in clues if fixed[k] != clues[k]}
    assert changed == {"jump_size", "best_jump_size", "dy", "scale_gain"}
    assert clues == compute(3, points, t)  # the clues that came in are left alone


def test_the_stretch_has_a_limit_and_needs_a_jump_and_a_picture_size():
    assert 1 < factor(*jump(5 * USUAL), WIDTH) <= factor(*jump(1.3 * USUAL), WIDTH) <= MOST
    points, t = jump(USUAL)
    assert factor(points, t, None) == factor(points, t, 0) == 1.0
    stand = make_fake_try(1)
    assert factor(stand.points, stand.t, WIDTH) == 1.0
    assert factor(np.zeros_like(stand.points), stand.t, WIDTH) == 1.0


def test_the_score_uses_the_picture_size_of_the_try():
    points, t = jump(1.4 * USUAL)
    small = score_try(Try(points=points, t=t, meta={}), 3)[0]["jump_size"]
    meta = {"width": WIDTH, "height": 720}
    clues, _score, _confidence, reasons = score_try(Try(points=points, t=t, meta=meta), 3)
    assert clues["jump_size"] > 1.2 * small
    assert f"jump size {clues['jump_size']:.2f}" in reasons  # one number everywhere
    assert picture_side(meta) == picture_side({"width": 720, "height": WIDTH}) == WIDTH
    for task in (1, 2):
        tr = make_fake_try(task)
        a, b_ = (score_try(Try(points=tr.points, t=tr.t, meta=m), task) for m in ({}, meta))
        assert (a[0], a[1], a[3]) == (b_[0], b_[1], b_[3]) and a[2] == pytest.approx(b_[2])


def test_the_label_uses_it_too_live_and_from_a_saved_try(tmp_path):
    points, t = jump(1.4 * USUAL)
    plain, fixed = landing.measure(points, t), landing.measure(points, t, WIDTH)
    assert fixed["nearer"] == pytest.approx(plain["nearer"] * factor(points, t, WIDTH))
    assert {k for k in plain if plain[k] != fixed[k]} == {"nearer"}
    runner = DemoRunner(tmp_path, mode="gesture")
    assert max(runner.frame_size) == WIDTH
    path = tmp_path / "x.json"
    meta = {"width": WIDTH, "height": 720}
    path.write_text(json.dumps({"meta": meta, "points25": points.tolist(), "t": t.tolist()}))
    want = _measured(3, points, t, WIDTH)[BALANCED]
    assert _saved_result(path, 0, 3, "L")[BALANCED] == pytest.approx(want, abs=1e-3)
