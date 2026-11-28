"""Presentation timing, measured statistics, and startup; synthetic poses only."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app import screen, ui
from app.demo import DemoRunner
from common.format import make_fake_try
from live.pose import FakePoseStream


@pytest.fixture
def scene(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(screen, "_clock", lambda: now[0])
    runner = DemoRunner(tmp_path, mode="gesture")
    for key in [*"T01", "ENTER", "4", "5", "ENTER", "2", "ENTER", "ENTER"]:
        runner.press(key)
    runner.last_points = make_fake_try(1).points[0]
    return runner, now


def result(task=1, score=2, check=False):
    clues = {
        "duration_s": 6.0,
        "one_foot_s": 3.2,
        "wobble_s": 0.4,
        "touchdowns": 1.0,
        "hops": 6.0,
        "longest_pause_s": 0.7,
        "air_s": 0.31,
        "jump_size": 0.84,
    }
    return {
        "task": task,
        "score": score,
        "check": check,
        "confidence": 0.88,
        "task_confidence": 0.99,
        "duration_s": 6.0,
        "clues": clues,
        "recorded": True,
        "bout": object(),
        "reasons": "Unrelated text 999.0 s",
    }


def shown(runner):
    return screen.render(runner, "camera", show_score=True).texts


@pytest.mark.parametrize(
    "score,check,words",
    [
        (0, False, ["BAD"]),
        (1, False, ["GOOD"]),
        (2, False, ["PERFECT"]),
        (2, True, ["CHECK", "BY", "TEACHER"]),
    ],
)
def test_verdict_fills_card_then_disappears_before_measured_stats(scene, score, check, words):
    runner, now = scene
    runner.presentation_results.append(result(score=score, check=check))
    shown(runner)
    now[0] += 1.0
    hero = shown(runner)
    assert set(words) <= set(hero)
    assert "MODEL CONFIDENCE" not in hero
    now[0] += 1.2
    stats = shown(runner)
    assert not any(word in stats for word in words)
    assert {
        "ONE-LEG TIME",
        "3.2 s",
        "MODEL CONFIDENCE",
        "88%",
        "WOBBLE",
        "Observed · 0.4 s",
        "TOUCH-DOWNS",
        "1",
    } <= set(stats)
    assert "99%" not in stats and "999.0 s" not in stats
    assert not any("Try #" in text for text in stats)


@pytest.mark.parametrize(
    "task,expected",
    [
        (2, {"SEGMENT DURATION", "6.0 s", "HOPS", "6", "LONGEST PAUSE", "0.7 s"}),
        (3, {"SEGMENT DURATION", "6.0 s", "AIR TIME", "0.31 s", "JUMP SIZE", "0.84 torso lengths"}),
    ],
)
def test_stats_are_specific_to_the_task(scene, task, expected):
    runner, now = scene
    runner.presentation_results.append(result(task=task))
    shown(runner)
    now[0] += 2.2
    texts = shown(runner)
    assert expected <= set(texts)
    assert "WOBBLE" not in texts


def test_missing_wobble_is_unavailable_and_zero_is_not_observed(scene):
    runner, _now = scene
    row = result()
    row["clues"].pop("wobble_s")
    runner.presentation_results.append(row)
    stats = screen._result_stats(row)
    assert stats[2].text() == "Not available"
    row["clues"]["wobble_s"] = 0.0
    assert screen._result_stats(row)[2].text() == "Not observed · 0.0 s"


def test_cards_queue_and_use_wall_time_even_when_stream_time_jumps(scene):
    runner, now = scene
    runner.presentation_results.append(result())
    shown(runner)
    now[0] += 0.2
    runner.presentation_results.append(result(task=2))
    runner.now = 100_000.0
    assert "TASK 1" in shown(runner) and "TASK 2" not in shown(runner)
    now[0] = 104.1
    texts = shown(runner)
    assert {"T1 STAND", "TASK 2"} <= set(texts) and "T2 HOP" not in texts
    now[0] = 106.2
    assert "HOPS" in shown(runner)
    now[0] = 108.2
    texts = shown(runner)
    assert {"T1 STAND", "T2 HOP", "3.2 s", "6.0 s", "88%"} <= set(texts)
    before = screen.render(runner, "camera", show_score=True).img
    after = screen.render(runner, "camera", show_score=True).img
    assert np.array_equal(before, after)


def test_a_result_arriving_after_a_long_gap_still_gets_a_full_card(scene):
    runner, now = scene
    runner.presentation_results.append(result())
    shown(runner)
    now[0] = 120.0
    runner.presentation_results.append(result(task=3))
    assert "TASK 3" in shown(runner)
    now[0] += 2.2
    assert "AIR TIME" in shown(runner)


def test_summary_waits_for_cards_and_a_new_recording_clears_them(scene):
    runner, now = scene
    rows = [result(), result(task=2)]
    runner.presentation_results.extend(rows)
    runner.summary = {"rows": rows, "since": 0.0, "until": 1.0}
    runner.now = 100_000.0
    assert "Recording saved" not in shown(runner)
    now[0] += 8.1
    shown(runner)
    now[0] += 0.3
    assert "Recording saved" in shown(runner)
    runner.press("SPACE", now[0])
    assert runner.ctrl.state == "recording"
    texts = shown(runner)
    assert not any(t in texts for t in ("Recording saved", "T1 STAND", "T2 HOP", "PERFECT"))


def test_idle_hides_stale_task_and_eval_while_recording(scene):
    runner, _now = scene
    runner.press("SPACE", 10.0)
    stream = FakePoseStream(task=1, idle_before=5.0)
    for _ in range(60):
        runner.feed(stream.read())
    assert runner.ctrl.state == "recording" and runner.splitter.current() is None
    runner.detect = {"task": 3, "confidence": 0.99}
    runner.live = {"task": 3, "score": 2, "proba": (0.0, 0.0, 1.0)}
    screen._anim(runner).bar = np.array([0.0, 0.0, 1.0])
    texts = shown(runner)
    assert {"IDLE", "WAITING FOR MOVEMENT"} <= set(texts)
    assert "TASK 3" not in texts and "EVAL" not in texts
    assert screen._anim(runner).bar is None
    runner.last_points = None
    texts = shown(runner)
    assert "TRACKING LOST" in texts and "IDLE" not in texts


def test_grounded_frame_inside_active_bout_does_not_force_idle(scene):
    runner, _now = scene
    runner.ctrl.state = "recording"
    runner.splitter.cur = [(0.0, runner.last_points, None)]
    runner.detect = {"task": 3, "confidence": 0.9}
    runner.live = {"task": 3, "score": 2, "proba": (0.0, 0.1, 0.9)}
    texts = shown(runner)
    assert "TASK 3" in texts and "IDLE" not in texts and "EVAL" in texts


def test_consent_clicks_select_without_submitting_and_validate_all_fields(tmp_path):
    runner = DemoRunner(tmp_path, mode="gesture")
    assert runner.ctrl.form[2] == ""
    clicks = []
    mouse = screen._mouse_handler(runner, clicks, cv2)
    for level in (1, 3, 2):
        x, y, w, h = screen._consent_boxes(runner.ctrl)[level - 1]
        mouse(cv2.EVENT_LBUTTONDOWN, x + w / 2, y + h / 2, 0, None)
        mouse(cv2.EVENT_LBUTTONUP, x + w / 2, y + h / 2, 0, None)
        runner.press(clicks.pop())
        assert runner.ctrl.form[2] == str(level) and runner.ctrl.state == "setup"
    runner.press("ENTER")
    assert runner.ctrl.field == 0 and "empty" in runner.ctrl.message
    for key in [*"T01", "ENTER", "4", "5", "ENTER", "ENTER"]:
        runner.press(key)
    assert runner.ctrl.state == "readiness" and runner.ctrl.consent == 2
    assert not runner.ctrl.video
    runner.press("ENTER", 10.0)
    runner.press("N", 20.0)
    assert runner.ctrl.form == ["", "", ""]


def test_splash_mouse_skip_does_not_select_consent(scene):
    runner, now = scene
    runner.press("N", 10.0)
    splash = screen._Splash(now[0])
    clicks = []
    mouse = screen._mouse_handler(runner, clicks, cv2, splash)
    x, y, _w, _h = screen._consent_boxes(runner.ctrl)[2]
    mouse(cv2.EVENT_LBUTTONDOWN, x + 10, y + 10, 0, None)
    mouse(cv2.EVENT_LBUTTONUP, x + 10, y + 10, 0, None)
    assert splash.consume(clicks.pop(), now[0])
    assert not splash.active(now[0]) and runner.ctrl.form == ["", "", ""]


def test_splash_timeout_and_escape(scene):
    _runner, now = scene
    splash = screen._Splash(now[0])
    assert splash.active(now[0])
    assert not splash.consume("ESC", now[0])
    assert splash.consume("A", now[0])
    assert not splash.active(now[0] + screen.SPLASH_S)
    assert not splash.consume("ENTER", now[0] + screen.SPLASH_S)


def test_window_shows_splash_once_and_consumes_skip_key(tmp_path, monkeypatch):
    now = [0.0]
    pictures = []
    states = []
    runner = DemoRunner(tmp_path, mode="manual")
    keys = iter([13, *map(ord, "T01"), 13, ord("4"), ord("5"), 13, ord("2"), 13, 13, ord("n"), 27])

    def wait_key(_ms):
        now[0] += 0.1
        return next(keys)

    monkeypatch.setattr(screen, "_clock", lambda: now[0])
    monkeypatch.setattr(screen, "draw_splash", lambda _t: SimpleNamespace(img="splash"))
    for name in ("namedWindow", "destroyAllWindows", "setMouseCallback", "setWindowProperty"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda _title, pic: pictures.append(pic))
    monkeypatch.setattr(cv2, "waitKeyEx", wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    worker = SimpleNamespace(take=lambda **kwargs: [], error=None, ended=False, stop=lambda: True)
    monkeypatch.setattr(ui, "PoseWorker", lambda *args, **kwargs: worker)

    def draw(r):
        states.append((r.ctrl.state, list(r.ctrl.form)))
        return "form"

    screen.run_window(runner, SimpleNamespace(close=lambda: None), draw, fullscreen=False)
    assert pictures.count("splash") == 1
    assert states[0] == ("setup", ["", "", ""])
    assert ("readiness", ["T01", "45", "2"]) in states
    assert states[-1] == ("setup", ["", "", ""])
