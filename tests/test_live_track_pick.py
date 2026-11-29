"""Pick the child by hand (2026-11-29): a click on a person locks the tracker on them, auto-detect
never takes it back, a right-click returns to auto. Synthetic points only (no child data)."""

import numpy as np

from app import screen
from app.demo import DemoRunner
from common.format import make_fake_try
from live.track import ChildTracker

W, H = 1280, 720


def person(x, seed=0):
    p = make_fake_try(task=1, seconds=0.1, width=W, height=H, seed=seed).points[0].copy()
    p[:, 0] += x - W / 2
    return p.astype(np.float32)


def test_person_at_finds_the_one_under_the_point_and_nobody_on_empty_floor():
    people = np.stack([person(0.3 * W), person(0.7 * W, seed=5)])
    neck_y = float(people[0][1, 1])
    assert ChildTracker.person_at(people, 0.3 * W, neck_y + 40) == 0
    assert ChildTracker.person_at(people, 0.7 * W, neck_y + 40) == 1
    assert ChildTracker.person_at(people, 0.5 * W, neck_y + 40) is None
    assert ChildTracker.person_at(np.zeros((0, 25, 3), np.float32), 10, 10) is None


def test_pinned_person_is_kept_against_a_better_start_candidate_and_after_a_long_loss():
    child, other = person(0.85 * W), person(0.5 * W, seed=5)  # the other one is centred
    people = np.stack([child, other])
    tr = ChildTracker((W, H))
    assert tr.update(people, 0.0) == 1  # auto picks the centred person: wrong
    tr.pin(child, 0.0)
    assert tr.update(people, 0.1) == 0
    assert tr.update(np.zeros((0, 25, 3), np.float32), 3.0) is None  # gone > lost_s
    assert tr.update(people, 3.1) == 0  # still the picked child, not the better candidate
    tr.reset(keep_pin=True)  # readiness accepted
    assert tr.update(people, 3.2) == 0
    tr.unpin()
    assert tr.update(people, 3.3) == 1  # auto again


def _feed(r, people, t):
    from live.convert import HALPE_TO_BODY25

    kp = np.zeros((len(people), 26, 2), np.float32)
    sc = np.zeros((len(people), 26), np.float32)
    kp[:, HALPE_TO_BODY25] = people[:, :, :2]
    sc[:, HALPE_TO_BODY25] = people[:, :, 2]
    r.feed((t, kp, sc, None))


def test_runner_click_focuses_the_person_and_right_click_goes_back_to_auto(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture")
    for k in ["K", "0", "1", "ENTER", "4", "5", "ENTER", "2", "ENTER", "ENTER"]:
        r.press(k)
    child, other = person(0.85 * W), person(0.5 * W, seed=5)
    people = np.stack([child, other])
    _feed(r, people, 0.0)
    assert r.last_index == 1  # auto: the wrong person
    assert r.select_person(0.85 * W, float(child[1, 1]) + 40)
    assert r.last_index == 0 and r.tracker.pinned
    for k in range(1, 40):
        _feed(r, people, k / 30)
    assert r.last_index == 0
    assert not r.select_person(0.05 * W, 5.0)  # empty floor: nothing changes
    assert r.last_index == 0 and "No person" in r.ctrl.message
    r.unselect_person()
    _feed(r, people, 2.0)
    assert not r.tracker.pinned and r.last_index == 1


def test_window_click_on_the_video_queues_a_pick_at_the_frame_point(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture", frame_size=(W, H))
    for k in ["K", "0", "1", "ENTER", "4", "5", "ENTER", "2", "ENTER", "ENTER"]:
        r.press(k)
    clicks = []

    class CV2:
        EVENT_LBUTTONDOWN, EVENT_LBUTTONUP, EVENT_RBUTTONUP = 1, 4, 5

    on_mouse = screen._mouse_handler(r, clicks, CV2)
    fx, fy = 0.85 * W, 0.5 * H
    cx, cy = screen._to_canvas(r, fx, fy)
    assert screen.hit(screen.buttons(r), cx, cy) is None
    on_mouse(1, int(cx), int(cy), 0, None)
    on_mouse(4, int(cx), int(cy), 0, None)
    on_mouse(5, int(cx), int(cy), 0, None)
    assert clicks[0][0] == "PICK" and clicks[1] == ("UNPICK",)
    assert abs(clicks[0][1] - fx) < 3 and abs(clicks[0][2] - fy) < 3
