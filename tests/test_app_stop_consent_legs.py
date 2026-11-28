"""Stop confirmation, consent view limits, and anatomical support-leg labels; synthetic data."""

import csv
import json

import cv2
import numpy as np
import pytest

from app import screen
from app.demo import DemoRunner
from app.ui import Controller
from common.format import make_fake_try
from live.pose import FakePoseStream


def setup(runner, consent="3"):
    for key in [*"T01", "ENTER", "4", "5", "ENTER", consent, "ENTER", "ENTER"]:
        runner.press(key)


def click(runner, key, now):
    clicks = []
    handler = screen._mouse_handler(runner, clicks, cv2)
    button = next(b for b in screen.buttons(runner) if b.key == key)
    x, y = button.x + button.w / 2, button.y + button.h / 2
    handler(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
    handler(cv2.EVENT_LBUTTONUP, x, y, 0, None)
    assert clicks == [key]
    runner.press(clicks.pop(), now)


@pytest.mark.parametrize("mode", ["manual", "auto", "gesture"])
def test_stop_needs_yes_capture_continues_and_no_keeps_the_same_recording(tmp_path, mode):
    runner = DemoRunner(tmp_path, mode=mode)
    setup(runner)
    runner.press("1", 10.0)
    runner.press("SPACE", 20.0)
    stream = FakePoseStream(task=1, leg="R", seconds=4.0)
    for _ in range(60):
        runner.feed(stream.read())
    buffer = runner.buf
    n_before = len(buffer)
    runner.press("SPACE", 30.0)
    assert runner.ctrl.state == "recording" and runner.ctrl.stop_requested
    for key in ("SPACE", "ENTER", "BACKSPACE", "Q", "3"):
        runner.press(key, 31.0)
        assert runner.ctrl.stop_requested and runner.ctrl.state == "recording"
        assert runner.ctrl.preset_task == 1 and not runner.quit
    for _ in range(30):
        runner.feed(stream.read())
    assert runner.buf is buffer and len(buffer) == n_before + 30
    assert not runner.saved and not (tmp_path / "log.csv").exists()
    child = runner.ctrl.child
    runner.press("N", 32.0)
    assert not runner.ctrl.stop_requested and runner.ctrl.state == "recording"
    assert runner.ctrl.child == child and runner.buf is buffer
    while (item := stream.read()) is not None:
        runner.feed(item)
    end_t = buffer[-1][0]
    runner.press("SPACE", 40.0)
    runner.press("Y", 41.0)
    assert not runner.ctrl.stop_requested and runner.buf is None
    runner.press("Y", 42.0)
    if mode == "manual":
        assert runner.ctrl.state == "confirm" and not runner.saved
        assert runner.pending["tr"].meta["t0_stream_s"] + runner.pending["tr"].t[
            -1
        ] == pytest.approx(end_t)
        runner.press("ENTER", 43.0)
    assert len(runner.saved) == 1
    assert len(list(csv.DictReader((tmp_path / "log.csv").open()))) == 1


def test_stop_dialog_clicks_and_escape_keep_keyboard_meanings(tmp_path):
    runner = DemoRunner(tmp_path, mode="manual")
    setup(runner)
    click(runner, "SPACE", 10.0)
    stream = FakePoseStream(task=1)
    for _ in range(60):
        runner.feed(stream.read())
    click(runner, "SPACE", 20.0)
    texts = screen.render(runner, "camera", show_score=False).texts
    assert {"Stop recording?", "Stop", "Keep recording"} <= set(texts)
    assert {b.key for b in screen.buttons(runner)} == {"Y", "N"}
    click(runner, "N", 21.0)
    assert runner.ctrl.state == "recording" and runner.ctrl.child == "T01"
    click(runner, "SPACE", 22.0)
    runner.press("ESC", 23.0)
    assert runner.ctrl.state == "recording" and not runner.ctrl.stop_requested
    click(runner, "SPACE", 24.0)
    click(runner, "Y", 25.0)
    assert runner.ctrl.state == "confirm" and not runner.ctrl.stop_requested


@pytest.mark.parametrize("mode,event", [("gesture", "cross"), ("auto", "end")])
def test_natural_end_closes_a_pending_stop_dialog(mode, event):
    controller = Controller(mode, debounce_s=0.0)
    controller.state = "recording"
    controller.key("SPACE", 1.0)
    assert controller.stop_requested
    actions = controller.gesture(event) if mode == "gesture" else controller.segment(event)
    assert actions == [("stop",)] and controller.state == "idle"
    assert not controller.stop_requested
    controller.key("N", 2.0)
    assert controller.state == "setup" and not controller.stop_requested


@pytest.mark.parametrize(
    "consent,requested,effective",
    [
        (None, "camera", "neutral"),
        (1, "camera", "camera"),
        (1, "stick", "stick"),
        (2, "camera", "camera"),
        (2, "neutral", "neutral"),
        (3, "camera", "camera"),
        (3, "stick", "stick"),
        (3, "neutral", "neutral"),
    ],
)
def test_main_camera_view_is_independent_of_the_saved_format(
    tmp_path, monkeypatch, consent, requested, effective
):
    runner = DemoRunner(tmp_path, mode="manual")
    if consent is not None:
        setup(runner, str(consent))
    runner.last_frame = np.full((720, 1280, 3), 150, np.uint8)
    runner.last_points = make_fake_try(1).points[0]
    camera_calls, skeleton_calls = [], []
    flip, skeleton = cv2.flip, screen.draw_skeleton

    def camera(*args, **kwargs):
        camera_calls.append(True)
        return flip(*args, **kwargs)

    def draw_skeleton(*args, **kwargs):
        skeleton_calls.append(True)
        return skeleton(*args, **kwargs)

    monkeypatch.setattr(cv2, "flip", camera)
    monkeypatch.setattr(screen, "draw_skeleton", draw_skeleton)
    screen.render(runner, requested, show_score=True)
    assert bool(camera_calls) == (effective == "camera")
    assert bool(skeleton_calls) == (effective != "neutral")
    if consent is not None:
        camera_calls.clear()
        skeleton_calls.clear()
        runner.press("N", 10.0)
        screen.render(runner, requested, show_score=True)
        assert not camera_calls and not skeleton_calls


@pytest.mark.parametrize("consent", [1, 2, 3])
def test_consent_is_saved_and_video_needs_level_three(tmp_path, consent):
    runner = DemoRunner(tmp_path, mode="manual")
    setup(runner, str(consent))
    runner.press("V", 10.0)
    assert runner.ctrl.video == (consent == 3)
    assert runner.session.video == (consent == 3)
    runner.press("SPACE", 20.0)
    stream = FakePoseStream(task=1)
    while (item := stream.read()) is not None:
        runner.feed(item)
    runner.press("SPACE", 30.0)
    runner.press("Y", 31.0)
    runner.press("ENTER", 32.0)
    record = json.loads(runner.saved[0].read_text())
    assert record["meta"]["consent_level"] == consent
    assert record["points25"]
    # FakePoseStream has no camera pictures: permission alone must not publish a video.
    assert not list(tmp_path.glob("*.avi"))


@pytest.mark.parametrize(
    "task,leg,label,short",
    [
        (1, "L", "STAND ON LEFT LEG", "T1 STAND LEFT"),
        (1, "R", "STAND ON RIGHT LEG", "T1 STAND RIGHT"),
        (2, "L", "HOP ON LEFT LEG", "T2 HOP LEFT"),
        (2, "R", "HOP ON RIGHT LEG", "T2 HOP RIGHT"),
        (3, "L", "STANDING LONG JUMP", "T3 JUMP"),
        (3, "R", "STANDING LONG JUMP", "T3 JUMP"),
        (1, None, "STAND ON ONE LEG", "T1 STAND"),
    ],
)
def test_leg_label_reaches_live_card_sidebar_and_summary_without_mirroring(
    tmp_path, monkeypatch, task, leg, label, short
):
    now = [100.0]
    monkeypatch.setattr(screen, "_clock", lambda: now[0])
    runner = DemoRunner(tmp_path, mode="gesture")
    setup(runner)
    runner.ctrl.state = "recording"
    runner.last_points = make_fake_try(1, "L").points[0]
    before = runner.last_points.copy()
    runner.last_frame = np.full((720, 1280, 3), 100, np.uint8)
    runner.splitter.cur = [(0.0, runner.last_points, None)]
    runner.detect = {"task": task, "leg": leg, "confidence": 0.9}
    assert label in screen.render(runner, "camera", show_score=True).texts
    assert np.array_equal(before, runner.last_points)
    runner.splitter.cur = None
    row = {
        "task": task,
        "leg": leg,
        "score": 2,
        "confidence": 0.88,
        "check": False,
        "clues": {"duration_s": 3.2, "one_foot_s": 3.2},
        "bout": object(),
        "recorded": True,
    }
    runner.presentation_results.append(row)
    assert label in screen.render(runner, "camera", show_score=True).texts
    now[0] += screen.BOX_SHOW_S + 0.1
    assert short in screen.render(runner, "camera", show_score=True).texts
    runner.ctrl.state = "idle"
    runner.summary = {"rows": [row]}
    screen.render(runner, "camera", show_score=True)
    now[0] += 0.3
    assert f"Task {task} · {label}" in screen.render(runner, "camera", show_score=True).texts


@pytest.mark.parametrize("mode", ["manual", "auto", "gesture"])
@pytest.mark.parametrize("task,leg", [(1, "L"), (1, "R"), (2, "L"), (2, "R")])
def test_pinned_task_derives_live_support_leg_and_operator_override_wins(tmp_path, mode, task, leg):
    runner = DemoRunner(tmp_path, mode=mode)
    setup(runner)
    runner.press(str(task), 10.0)
    runner.press("SPACE", 20.0)
    stream = FakePoseStream(task=task, leg=leg, seconds=4.0, idle_before=1.5)
    for _ in range(110):
        runner.feed(stream.read())
    assert runner.live and runner.live["leg"] == leg
    expected = screen._task_name(task, leg)
    assert expected in screen.render(runner, "camera", show_score=True).texts
    other = "R" if leg == "L" else "L"
    runner.press(other, 30.0)
    assert screen._task_name(task, other) in screen.render(runner, "camera", show_score=True).texts
    for _ in range(3):
        runner.feed(stream.read())
    assert runner.live["leg"] == other
