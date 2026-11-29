"""Actual displayed composites and the offline shared-renderer fallback; synthetic data only."""

from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app import screen, ui
from app.demo import DemoRunner
from app.session import UI_VIDEO_FPS, Session, render_ui_video, save_try_bundle
from app.ui import Runner
from common.format import Try, make_fake_try
from live.pose import FakePoseStream


def setup(runner, consent="3"):
    for key in [*"T01", "ENTER", "4", "5", "ENTER", consent, "ENTER", "ENTER"]:
        runner.press(key)


def encode(image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return data.tobytes()


def pictures(path):
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        return fps, frames
    finally:
        cap.release()


def test_window_capture_gets_the_same_composite_as_imshow(tmp_path, monkeypatch):
    runner = Runner(tmp_path, mode="manual")
    setup(runner)
    runner.feed(FakePoseStream().read())
    runner.press("SPACE", 10.0)
    clock = [100.0]
    displayed, captured = [], []
    images = [np.full((90, 160, 3), c, np.uint8) for c in (20, 80, 160)]
    keys = iter([-1, 8, ord("q")])

    def wait_key(_ms):
        clock[0] += 0.1
        return next(keys)

    original = runner.capture_ui

    def capture(image, now):
        captured.append(image.copy())
        original(image, now)

    monkeypatch.setattr(runner, "capture_ui", capture)
    monkeypatch.setattr(screen, "_clock", lambda: clock[0])
    monkeypatch.setattr(screen, "SPLASH_S", 0)
    for name in ("namedWindow", "setWindowProperty", "setMouseCallback", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "imshow", lambda _title, image: displayed.append(image.copy()))
    monkeypatch.setattr(cv2, "waitKeyEx", wait_key)
    worker = SimpleNamespace(take=lambda **kwargs: [], error=None, ended=False, stop=lambda: True)
    monkeypatch.setattr(ui, "PoseWorker", lambda *args, **kwargs: worker)
    screen.run_window(
        runner,
        SimpleNamespace(close=lambda: None),
        lambda _r: images[len(displayed)],
        fullscreen=False,
    )
    assert len(displayed) == len(captured) == 3
    assert all(np.array_equal(a, b) for a, b in zip(displayed, captured, strict=True))


def test_captured_ui_preserves_layout_orientation_and_wall_time(tmp_path):
    tr = make_fake_try(1, seconds=0.4)
    images = []
    for value in (30, 90, 160):
        image = np.full((180, 320, 3), value, np.uint8)
        image[20:100, :60] = (20, 20, 220)  # left marker must stay on the left
        images.append(image)
    frames = [(100.0, encode(images[0])), (100.1, encode(images[1])), (100.41, encode(images[2]))]
    path = render_ui_video(tr, {}, tmp_path / "ui.mp4", [], 5.0, ui_frames=frames)
    fps, decoded = pictures(path)
    assert fps == UI_VIDEO_FPS
    assert len(decoded) == 13  # rounded to 30 fps, still including the final displayed image
    assert decoded[0].shape == images[0].shape
    for index, expected in ((0, images[0]), (2, images[0]), (4, images[1]), (12, images[2])):
        assert np.abs(decoded[index].astype(float) - expected).mean() < 8


def test_capture_selects_the_saved_task_interval_and_keeps_compressed_frames(tmp_path):
    runner = Runner(tmp_path, mode="manual")
    setup(runner)
    runner.ctrl.state = "recording"
    image = np.full((90, 160, 3), 80, np.uint8)
    pose = make_fake_try(1).points[0]
    for stream, wall in ((0.0, 100.0), (1.0, 100.1), (2.0, 100.4), (3.0, 100.5)):
        runner.pre.append((stream, pose, None))
        runner.capture_ui(image, wall)
    tr = Try(points=np.stack([pose, pose]), t=np.array([0.0, 1.0]), meta={"t0_stream_s": 1.0})
    selected = runner._extract_ui_frames(tr)
    assert [wall for wall, _data in selected] == [100.1, 100.4]
    assert all(isinstance(data, bytes) and len(data) < image.nbytes for _wall, data in selected)


@pytest.mark.parametrize("consent", [1, 2])
def test_low_consent_never_retains_ui_camera_frames(tmp_path, consent):
    runner = Runner(tmp_path, mode="manual")
    setup(runner, str(consent))
    runner.feed(FakePoseStream().read())
    runner.capture_ui(np.full((90, 160, 3), 100, np.uint8), 100.0)
    assert not runner._ui_frame_log


def test_offline_ui_export_calls_the_same_gui_renderer(tmp_path, monkeypatch):
    base = make_fake_try(1, "L")
    tr = Try(points=base.points[:3], t=np.array([0.0, 0.5, 1.0]), meta={})
    rec = {
        "meta": {
            "child": "T01",
            "age_months": 45,
            "task": 1,
            "leg": "L",
            "width": 1280,
            "height": 720,
            "mode": "manual",
        },
        "task_confidence": 0.9,
    }
    texts = []
    original = screen._render_at

    def draw(*args, **kwargs):
        canvas = original(*args, **kwargs)
        texts.extend(canvas.texts)
        return canvas

    monkeypatch.setattr(screen, "_render_at", draw)
    raw = np.full((720, 1280, 3), 80, np.uint8)
    path = render_ui_video(tr, rec, tmp_path / "ui.mp4", [raw] * 3, 5.0, show_score=True)
    _fps, frames = pictures(path)
    assert len(frames) == 3 and frames[0].shape == (screen.H, screen.W, 3)
    assert {"GROSS MOTOR SCREENING", "TASK 1", "STAND ON LEFT LEG", "EVAL", "Stop"} <= set(texts)


def test_bundle_uses_captured_ui_at_window_resolution(tmp_path):
    session = Session(tmp_path, "T01", 45, consent_level=3)
    tr = make_fake_try(1, seconds=0.3)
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
    image = np.full((180, 320, 3), (20, 100, 200), np.uint8)
    bundle = save_try_bundle(
        path,
        raw_frames=[np.zeros((48, 64, 3), np.uint8)] * tr.n_frames,
        ui_frames=[(100.0, encode(image)), (100.3, encode(image))],
    )
    _fps, frames = pictures(bundle.ui_video)
    assert frames[0].shape == image.shape
    assert np.abs(frames[0].astype(float) - image).mean() < 8


def test_saving_a_try_exports_the_live_composites_without_reconstructing_them(
    tmp_path, monkeypatch
):
    runner = DemoRunner(tmp_path, mode="manual", source="fake")
    setup(runner)
    runner.press("1", 10.0)
    runner.press("R", 11.0)
    runner.press("SPACE", 20.0)
    expected = []
    camera = np.full((720, 1280, 3), (30, 80, 120), np.uint8)
    stream = FakePoseStream(task=1, leg="R", seconds=1.2, idle_before=0.2, idle_after=0.2)
    index = 0
    while (item := stream.read()) is not None:
        index += 1
        if index % 6:
            continue
        runner.feed((*item[:3], camera))
        canvas = screen._render_at(runner, "camera", True, item[0])
        expected.append(canvas.img.copy())
        runner.capture_ui(canvas.img, 100.0 + item[0])

    def no_reconstruction(*args, **kwargs):
        raise AssertionError("A real UI capture must not use the reconstructed replay")

    monkeypatch.setattr(screen, "_render_at", no_reconstruction)
    runner.press("SPACE", 30.0)
    runner.press("Y", 31.0)
    runner.press("ENTER", 32.0)
    assert len(runner.saved) == 1 and runner.video_error is None
    _fps, frames = pictures(runner.saved[0].with_suffix("") / "ui.mp4")
    assert frames[0].shape == expected[0].shape
    assert np.abs(frames[0].astype(float) - expected[0]).mean() < 8
    assert np.abs(frames[-1].astype(float) - expected[-1]).mean() < 8


def test_gesture_bundles_keep_each_attempt_ui_after_a_long_gap_and_next_child(
    tmp_path, monkeypatch
):
    runner = DemoRunner(tmp_path, mode="gesture", source="fake")
    setup(runner)
    runner.bundle_videos = True
    runner.capture_result_ui = True
    runner.press("1", 10.0)
    runner.press("R", 11.0)
    runner.press("SPACE", 20.0)
    composites = [np.full((180, 320, 3), c, np.uint8) for c in (40, 180)]
    offset = 0.0
    for composite in composites:
        stream = FakePoseStream(task=1, leg="R", seconds=2.0, idle_before=1.0, idle_after=2.0)
        index = 0
        while (item := stream.read()) is not None:
            now = offset + item[0]
            runner.feed((now, *item[1:]))
            index += 1
            if index % 6 == 0:
                runner.capture_ui(composite, 100.0 + now)
        offset = now + 95.0
    assert len(runner.rec_bouts) == 2
    assert runner._ui_frame_log[0][0] > runner.rec_bouts[0]["bout"].t[-1]

    release = Event()
    original = ui.save_try_bundle

    def delayed_bundle(*args, **kwargs):
        assert release.wait(5.0), "The test must release the background exporter"
        return original(*args, **kwargs)

    monkeypatch.setattr(ui, "save_try_bundle", delayed_bundle)
    try:
        runner.press("SPACE", 30.0)
        runner.press("Y", 31.0)
        assert len(runner.saved) == 2 and all(path.exists() for path in runner.saved)
        paths = list(runner.saved)
        screen._render_at(runner, "camera", True, 220.0)
        card = screen._render_at(runner, "camera", True, 221.0).img
        screen._capture_window_frame(runner, card, 221.0)
        first_tail = cv2.resize(card, (320, 180), interpolation=cv2.INTER_AREA)
        assert all(not path.with_suffix("").exists() for path in paths)
        runner.press("N", 32.0)
        setup(runner, "1")
        assert runner.ctrl.consent == 1 and not runner._ui_frame_log and not runner._ui_tries
    finally:
        release.set()
        runner.close()

    assert runner.video_error is None and runner._bundle_thread is None
    tails = [first_tail, composites[1]]
    for path, expected, tail in zip(paths, composites, tails, strict=True):
        _fps, frames = pictures(path.with_suffix("") / "ui.mp4")
        assert frames[0].shape == expected.shape
        assert np.abs(frames[0].astype(float) - expected).mean() < 8
        assert np.abs(frames[-1].astype(float) - tail).mean() < 8


@pytest.mark.parametrize("mode", ["gesture", "manual"])
def test_live_export_appends_the_displayed_result_after_saving_points(tmp_path, mode):
    runner = DemoRunner(tmp_path, mode=mode, source="fake")
    runner.capture_result_ui = True
    setup(runner)
    runner.press("1", 10.0)
    runner.press("R", 11.0)
    runner.press("SPACE", 20.0)
    stream = FakePoseStream(task=1, leg="R", seconds=2.0, idle_before=1.0, idle_after=0.0)
    first = None
    index = 0
    while (item := stream.read()) is not None:
        runner.feed(item)
        index += 1
        if index % 6 == 0:
            now = 100.0 + item[0]
            canvas = screen._render_at(runner, "camera", True, now)
            if first is None:
                first = canvas.img.copy()
            screen._capture_window_frame(runner, canvas.img, now)

    runner.press("SPACE", 30.0)
    runner.press("Y", 31.0)
    if mode == "manual":
        runner.press("ENTER", 32.0)
    (saved,) = runner.saved
    video = saved.with_suffix("") / "ui.mp4"
    assert saved.exists() and not video.exists()

    # The result may wait for a queued card. Its clip should omit that wait but keep its phases.
    shown = []
    phases = (0.0, screen.BOX_IN_S + 0.15, screen.STATS_START_S + 0.6, screen.BOX_SHOW_S + 0.05)
    for phase in phases:
        canvas = screen._render_at(runner, "camera", True, 130.0 + phase)
        screen._capture_window_frame(runner, canvas.img, 130.0 + phase)
        shown.append((canvas.img.copy(), canvas.texts))
    assert set(shown[1][1]) & {"PERFECT", "GOOD", "BAD"}
    assert any(text.startswith("Confidence rate") for text in shown[2][1])
    assert {"SAVED TASKS", "LAST SAVED TRY"} & set(shown[-1][1])

    fps, frames = pictures(video)
    assert len(frames) / fps < 10.0  # no 26-second freeze before the result
    assert np.abs(frames[0].astype(float) - first).mean() < 8
    for frame, expected in ((frames[-2], shown[2][0]), (frames[-1], shown[-1][0])):
        assert np.abs(frame.astype(float) - expected).mean() < 8
    assert runner.video_error is None and not runner._ui_tries


@pytest.mark.parametrize("consent", [1, 2])
def test_captured_ui_cannot_bypass_export_consent(tmp_path, consent, monkeypatch):
    import app.session as module

    session = Session(tmp_path, "T01", 45, consent_level=consent)
    tr = make_fake_try(1, seconds=0.2)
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
        clues={},
        reasons="synthetic",
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Camera UI must not be written for consent 1 or 2")

    monkeypatch.setattr(module, "render_ui_video", forbidden)
    bundle = save_try_bundle(
        path, force_videos=True, ui_frames=[(0.0, encode(np.zeros((90, 160, 3), np.uint8)))]
    )
    assert bundle.ui_video is None and not (bundle.folder / "ui.mp4").exists()
