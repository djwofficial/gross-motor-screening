"""The GUI must not heat the laptop for nothing (2026-12-22): the models' CPU threads sleep between
frames, pose rests while the camera is not on screen, and large panels are drawn cheaply. None of
it may change a point or a pixel."""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app import screen
from app.demo import DemoRunner
from app.ui import PoseWorker
from live.pose import rest_between_frames

# ---------------------------------------------------------------- model threads


def _fake_onnxruntime(monkeypatch):
    built = []

    class SessionOptions:
        def __init__(self):
            self.entries = {}

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    def session(path, options, providers):
        built.append((path, options.entries, providers))
        return f"quiet {path}"

    fake = SimpleNamespace(SessionOptions=SessionOptions, InferenceSession=session)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    return built


def _tool(path, device, backend="onnxruntime"):
    old = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    return SimpleNamespace(onnx_model=path, device=device, backend=backend, session=old)


def test_cpu_models_are_opened_again_without_spinning_threads(monkeypatch):
    built = _fake_onnxruntime(monkeypatch)
    det, pose = _tool("det.onnx", "cpu"), _tool("pose.onnx", "cpu")
    rest_between_frames(det, pose)
    quiet = {"session.intra_op.allow_spinning": "0"}
    assert built == [
        ("det.onnx", quiet, ["CPUExecutionProvider"]),
        ("pose.onnx", quiet, ["CPUExecutionProvider"]),
    ]
    assert det.session == "quiet det.onnx" and pose.session == "quiet pose.onnx"


def test_cuda_other_backends_and_stubs_are_left_alone(monkeypatch):
    built = _fake_onnxruntime(monkeypatch)
    tools = [_tool("a", "cuda"), _tool("b", "cpu", backend="opencv"), None, lambda frame: None]
    before = [getattr(t, "session", None) for t in tools]
    rest_between_frames(*tools)
    assert not built
    assert [getattr(t, "session", None) for t in tools] == before


# ---------------------------------------------------------------- pose rests


class LiveStream:
    """Answers like a camera: a new item every 5 ms, for as long as it is asked."""

    def __init__(self):
        self.reads = 0

    def read(self):
        time.sleep(0.005)
        self.reads += 1
        return self.reads / 200, np.zeros((0, 26, 2)), np.zeros((0, 26)), None


def _wait(until, timeout=3.0):
    end = time.monotonic() + timeout
    while not until() and time.monotonic() < end:
        time.sleep(0.002)
    assert until()


def test_a_resting_worker_reads_now_and_then_and_wakes_at_once(monkeypatch):
    monkeypatch.setattr(PoseWorker, "REST_S", 30.0)
    stream = LiveStream()
    w = PoseWorker(stream, max_items=10_000)
    try:
        _wait(lambda: stream.reads >= 3)
        w.resting = True
        time.sleep(0.05)  # the read that was going on may still finish
        n = stream.reads
        time.sleep(0.2)
        assert stream.reads == n and w.resting
        w.resting = False
        _wait(lambda: stream.reads >= n + 3)  # long before REST_S
        w.resting = True
    finally:
        assert w.stop(timeout=2.0)  # and stopping does not wait for the rest to end


def test_a_resting_worker_still_notices_a_lost_camera(monkeypatch):
    monkeypatch.setattr(PoseWorker, "REST_S", 0.02)
    stream = LiveStream()
    w = PoseWorker(stream, max_items=10_000)
    w.resting = True

    def lost():
        raise OSError("camera unplugged")

    stream.read = lost
    _wait(lambda: w.error is not None)
    assert w.ended


def test_a_paced_stream_never_rests():
    w = PoseWorker(LiveStream(), paced=True)
    try:
        w.resting = True
        assert not w.resting
    finally:
        w.stop()


def test_pose_rests_only_while_the_camera_is_not_used(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture")
    unseen = lambda splashing=False: screen._camera_unseen(r, splashing)  # noqa: E731
    assert unseen(splashing=True) and unseen()
    for k in [*"T01", "ENTER", "4", "5", "ENTER"]:
        r.press(k)
        assert unseen()
    r.press("3")  # the last field: pose is back before the readiness check opens
    assert r.ctrl.state == "setup" and not unseen()
    r.press("ENTER")
    assert r.ctrl.state == "readiness" and not unseen()
    r.press("ENTER")
    assert r.ctrl.state == "idle" and not unseen()
    r.replay = object()
    assert unseen()
    r.replay = None
    r.press("N")
    assert r.ctrl.state == "setup" and unseen()


def test_the_window_gives_no_frames_to_the_runner_while_pose_rests(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from app import ui

    now, fed, rests = [0.0], [], []
    r = DemoRunner(tmp_path, mode="gesture")
    keys = iter([13, *map(ord, "T01"), 13, ord("4"), ord("5"), 13, ord("2"), -1, 13, -1, 27])

    def wait_key(_ms):
        now[0] += 0.1
        return next(keys, ord("q"))

    class Worker(SimpleNamespace):
        def take(self, **_kwargs):
            rests.append((r.ctrl.state, all(r.ctrl.form), self.resting))
            return ["frame"]

    worker = Worker(error=None, ended=False, stop=lambda **_k: True)
    monkeypatch.setattr(r, "feed", lambda item: fed.append((r.ctrl.state, all(r.ctrl.form))))
    monkeypatch.setattr(screen, "_clock", lambda: now[0])
    monkeypatch.setattr(screen, "draw_splash", lambda _t: SimpleNamespace(img="splash"))
    for name in ("namedWindow", "destroyAllWindows", "setMouseCallback", "setWindowProperty"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(cv2, "waitKeyEx", wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(ui, "PoseWorker", lambda *args, **kwargs: worker)
    screen.run_window(r, SimpleNamespace(close=lambda: None), lambda _r: "form", fullscreen=False)

    assert ("setup", False, True) in rests and ("setup", True, False) in rests
    assert all(resting == (state == "setup" and not full) for state, full, resting in rests)
    assert fed and all(full for _state, full in fed)
    assert "readiness" in {state for state, _full in fed}


# ---------------------------------------------------------------- panels


@pytest.mark.parametrize("at", [(150, 90), (-60, -40), (500, 300)])  # inside, cut off, cut off
@pytest.mark.parametrize("glow", [0.0, 0.5])
def test_a_large_panel_has_the_same_pixels_as_plain_blending(at, glow):
    pytest.importorskip("cv2")
    (x, y), (w, h), cut = at, (640, 420), 18
    fast, plain = screen.Canvas(900, 640), screen.Canvas(900, 640)
    fast.img[:] = np.random.default_rng(0).integers(0, 256, fast.img.shape, np.uint8)
    plain.img[:] = fast.img
    colour, fill = (200, 180, 20), (40, 24, 13)
    fast.frame(x, y, w, h, cut, colour, fill, fill_alpha=0.61, line_alpha=0.83, glow=glow)
    plain.paint(x, y, screen._chamfer_mask(w, h, cut), fill, 0.61)
    if glow:
        halo, pad = screen._chamfer_glow(w, h, cut)
        plain.paint(x - pad, y - pad, halo, colour, glow)
    plain.paint(x, y, screen._chamfer_line(w, h, cut), colour, 0.83)
    np.testing.assert_array_equal(fast.img, plain.img)
