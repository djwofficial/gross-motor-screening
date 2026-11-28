"""Back/edit, main webcam, live output-format preview and consent-specific exports."""

import json

import numpy as np
import pytest

from app import screen
from app.session import Session, save_try_bundle
from app.ui import Runner
from common import body25 as b
from common.format import make_fake_try
from live.pose import FakePoseStream


def setup(runner, consent="1"):
    for key in [*"T01", "ENTER", "4", "5", "ENTER", consent, "ENTER"]:
        runner.press(key)


@pytest.mark.parametrize("state", ["readiness", "idle", "ready"])
def test_back_reopens_prefilled_details_and_applies_corrections(tmp_path, state):
    runner = Runner(tmp_path, mode="manual")
    setup(runner, "2")
    runner.ctrl.state = state
    assert "B" in {btn.key for btn in screen.buttons(runner)}
    runner.press("B", 10.0)
    assert runner.ctrl.state == "setup" and runner.ctrl.form == ["T01", "45", "2"]
    assert "Edit child" in screen.render(runner).texts
    for key in (
        ["BACKSPACE"] * 3
        + [*"T02", "ENTER"]
        + ["BACKSPACE"] * 2
        + ["5", "0", "ENTER", "3", "ENTER"]
    ):
        runner.press(key)
    assert (runner.ctrl.child, runner.ctrl.age, runner.ctrl.consent) == ("T02", 50, 3)
    assert (runner.session.child, runner.session.age_months, runner.session.consent_level) == (
        "T02",
        50,
        3,
    )
    assert runner.ctrl.state == "readiness" and not runner.ctrl.video


def test_edit_preserves_saved_files_and_next_child_still_starts_blank(tmp_path):
    runner = Runner(tmp_path, mode="manual")
    setup(runner)
    runner.press("ENTER", 10.0)
    runner.press("SPACE", 20.0)
    stream = FakePoseStream(task=1)
    while (item := stream.read()) is not None:
        runner.feed(item)
    runner.press("SPACE", 30.0)
    runner.press("B", 31.0)  # modal does not allow editing
    assert runner.ctrl.state == "recording" and runner.ctrl.stop_requested
    runner.press("Y", 32.0)
    runner.press("B", 33.0)  # cannot edit an unconfirmed try
    assert runner.ctrl.state == "confirm"
    runner.press("ENTER", 34.0)
    path = runner.saved[0]
    original = path.read_bytes()
    runner.press("B", 40.0)
    for key in ["ENTER", "BACKSPACE", "BACKSPACE", "4", "8", "ENTER", "ENTER"]:
        runner.press(key)
    assert runner.ctrl.age == 48 and path.read_bytes() == original
    assert json.loads(original)["meta"]["age_months"] == 45
    runner.press("N", 50.0)
    assert runner.ctrl.form == ["", "", ""] and not runner.ctrl.editing


@pytest.mark.parametrize("consent,caption", [(1, "POINTS ONLY · JSON"), (2, "STICK FIGURE · MP4")])
def test_saved_as_preview_is_live_and_independent_of_camera(tmp_path, consent, caption):
    runner = Runner(tmp_path, mode="manual")
    setup(runner, str(consent))
    runner.press("ENTER", 10.0)
    runner.last_points = make_fake_try(1).points[30].copy()
    runner.last_frame = np.full((720, 1280, 3), (30, 80, 190), np.uint8)
    original = runner.last_points.copy()
    first = screen.render(runner, "camera")
    assert {"SAVED AS", "LIVE PREVIEW", caption} <= set(first.texts)
    x, y, w, h = screen._saved_preview_rect()
    inside = (slice(y + 8, y + h - 34), slice(x + 8, x + w - 8))
    runner.last_frame = np.full((720, 1280, 3), (190, 30, 20), np.uint8)
    second = screen.render(runner, "camera")
    assert np.array_equal(first.img[inside], second.img[inside])
    assert not np.array_equal(first.img, second.img)
    assert np.array_equal(original, runner.last_points)
    runner.last_points[b.R_WRIST, 1] -= 100
    moved = screen.render(runner, "camera")
    assert not np.array_equal(second.img[inside], moved.img[inside])
    runner.last_points = None
    assert "WAITING FOR POSE" in screen.render(runner, "camera").texts


@pytest.mark.parametrize("consent,expected", [(1, False), (2, True), (3, False)])
def test_only_consent_two_draws_bones_inside_saved_as(tmp_path, monkeypatch, consent, expected):
    import viz.replay

    runner = Runner(tmp_path, mode="manual")
    setup(runner, str(consent))
    runner.press("ENTER", 10.0)
    runner.last_points = make_fake_try(1).points[30]
    calls = []
    original = viz.replay.draw_figure

    def draw(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(viz.replay, "draw_figure", draw)
    texts = screen.render(runner, "camera").texts
    assert bool(calls) == expected
    assert ("SAVED AS" in texts) == (consent in (1, 2))


@pytest.mark.parametrize("consent", [None, 1, 2, 3])
def test_forced_bundle_export_cannot_bypass_consent(tmp_path, consent):
    session = Session(tmp_path, "T01", 45, consent_level=consent)
    tr = make_fake_try(1, seconds=0.3)
    tr.meta.update(width=160, height=120)
    path = session.save_try(
        tr,
        task=1,
        leg="L",
        guessed_task=1,
        guessed_leg="L",
        task_confidence=0.9,
        corrected=False,
        score=2,
        confidence=0.88,
        clues={"one_foot_s": 0.3},
        reasons="synthetic",
    )
    marker = np.full((120, 160, 3), (200, 30, 100), np.uint8)
    bundle = save_try_bundle(path, [marker] * tr.n_frames, force_videos=True)
    assert bundle.summary_file.exists() and bundle.json_file.exists()
    assert (bundle.raw_video is not None) == (consent == 3)
    assert (bundle.ui_video is not None) == (consent == 3)
    assert (bundle.stick_video is not None) == (consent in (2, 3))
    videos = {p.name for p in bundle.folder.glob("*.mp4")}
    assert videos == (
        {"raw.mp4", "ui.mp4", "stick.mp4"}
        if consent == 3
        else {"stick.mp4"}
        if consent == 2
        else set()
    )
