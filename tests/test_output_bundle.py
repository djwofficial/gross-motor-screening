"""Per-try output bundle tests: default Desktop output dir, shared log.csv across children,
and consent-specific camera/stick videos plus summary.txt on each try.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

import app.demo as app_demo
import app.main as app_main
import app.ui as app_ui
import dashboard.__main__ as app_dashboard
import model.task_classifier as tc
from app.demo import DemoRunner
from app.session import DEFAULT_OUT_DIR, Session, TryBundle, save_try_bundle
from app.ui import Runner
from common import body25 as b
from common.format import make_fake_try
from live.convert import HALPE_TO_BODY25
from live.pose import FakePoseStream

FRAME_SIZE = (160, 120)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 10.0
        return self.t


def stream_items_with_frames(task: int = 1, leg: str = "L", seed: int = 0):
    """Yield FakePoseStream items with synthetic BGR camera frames of size FRAME_SIZE."""
    s = FakePoseStream(task=task, leg=leg, seed=seed)
    k = 0
    sx = FRAME_SIZE[0] / 1280.0
    sy = FRAME_SIZE[1] / 720.0
    while (item := s.read()) is not None:
        t, kp, sc, _ = item
        kp_scaled = kp * np.array([sx, sy], dtype=np.float32)
        frame = np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), (30 + k) % 200, dtype=np.uint8)
        # Asymmetric left-side patch so horizontal mirroring in ui.mp4 is observable too.
        frame[:, :20] = (180, 90, 40)
        k += 1
        yield t, kp_scaled, sc, frame


def enter_child(runner: Runner, code: str, age: str, consent: str, clock: Clock) -> None:
    for ch in code:
        runner.press(ch)
    runner.press("ENTER")
    for ch in age:
        runner.press(ch)
    runner.press("ENTER")
    runner.press(consent)
    runner.press("ENTER")
    assert runner.ctrl.state == "readiness"
    runner.press("ENTER", clock())
    assert runner.ctrl.state == "idle"


def read_video_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        assert cap.isOpened(), f"Could not open video {path}"
        while True:
            ok, img = cap.read()
            if not ok or img is None:
                break
            frames.append(img)
    finally:
        cap.release()
    return frames


def test_default_out_dir_points_to_desktop_gross_motor_output(monkeypatch):
    assert DEFAULT_OUT_DIR == Path.home() / "Desktop" / "gross-motor-output"

    captured = {}

    def fake_run_fake(args):
        captured["main_out"] = args.out
        return [args.out / "fake.json"]

    monkeypatch.setattr(app_main, "run_fake", fake_run_fake)
    assert app_main.main(["--fake"]) == 0
    assert captured["main_out"] == DEFAULT_OUT_DIR

    monkeypatch.setattr(
        app_ui,
        "run_gui",
        lambda stream, out_dir, **kw: captured.setdefault("ui_out", out_dir) and [],
    )
    assert app_ui.main(["--fake"]) == 0
    assert captured["ui_out"] == DEFAULT_OUT_DIR

    monkeypatch.setattr(
        app_demo,
        "run_demo",
        lambda stream, out_dir, **kw: captured.setdefault("demo_out", out_dir) and [],
    )
    assert app_demo.main(["--fake"]) == 0
    assert captured["demo_out"] == DEFAULT_OUT_DIR

    assert app_dashboard.DEFAULT_OUT_DIR == DEFAULT_OUT_DIR


def test_runner_creates_per_try_bundle_without_v_key_and_shares_log_across_children(tmp_path):
    clock = Clock()
    runner = Runner(tmp_path, mode="manual", frame_size=FRAME_SIZE, source="webcam")

    # Child 1: consent level 1, V never pressed.
    enter_child(runner, code="C01", age="45", consent="1", clock=clock)
    assert runner.ctrl.video is False
    runner.press("SPACE", clock())
    for item in stream_items_with_frames(task=1, leg="L", seed=0):
        runner.feed(item)
    runner.press("SPACE", clock())
    runner.press("Y", clock())
    runner.press("1", clock())
    runner.press("L", clock())
    runner.press("ENTER", clock())

    # Press N for Next Child -> Child 2: consent level 2, V never pressed.
    runner.press("N", clock())
    assert runner.ctrl.state == "setup"
    enter_child(runner, code="C02", age="50", consent="2", clock=clock)
    runner.press("SPACE", clock())
    for item in stream_items_with_frames(task=2, leg="R", seed=1):
        runner.feed(item)
    runner.press("SPACE", clock())
    runner.press("Y", clock())
    runner.press("2", clock())
    runner.press("R", clock())
    runner.press("ENTER", clock())

    # Single shared log.csv with both children distinguished by child code.
    log_path = tmp_path / "log.csv"
    assert log_path.exists()
    rows = list(csv.DictReader(log_path.open(encoding="utf-8")))
    assert len(rows) == 2
    assert [r["child"] for r in rows] == ["C01", "C02"]
    assert [r["age_months"] for r in rows] == ["45", "50"]
    assert [r["consent_level"] for r in rows] == ["1", "2"]
    assert [r["task"] for r in rows] == ["1", "2"]
    assert [r["leg"] for r in rows] == ["L", "R"]
    # Legacy .avi video flag remains "0" because V was not pressed.
    assert [r["video"] for r in rows] == ["0", "0"]

    for folder_name, child_code, task_label in [
        ("C01_task1_try1_L", "C01", "Task 1 (stand on one leg)"),
        ("C02_task2_try1_R", "C02", "Task 2 (hop on one leg)"),
    ]:
        bundle_dir = tmp_path / folder_name
        assert bundle_dir.is_dir()
        raw_mp4 = bundle_dir / "raw.mp4"
        ui_mp4 = bundle_dir / "ui.mp4"
        stick_mp4 = bundle_dir / "stick.mp4"
        summary_txt = bundle_dir / "summary.txt"
        assert not raw_mp4.exists() and not ui_mp4.exists()
        assert summary_txt.exists()
        if child_code == "C02":
            assert stick_mp4.exists() and read_video_frames(stick_mp4)
        else:
            assert not stick_mp4.exists()

        text = summary_txt.read_text(encoding="utf-8")
        assert f"Child code      : {child_code}" in text
        assert task_label in text
        assert "raw.mp4" not in text and "ui.mp4" not in text
        assert ("stick.mp4" in text) == (child_code == "C02")
        assert "log.csv" in text
        lower = text.lower()
        assert "failed" not in lower
        assert "abnormal development" not in lower


def test_gesture_mode_multi_bout_creates_bundle_for_each_attempt(tmp_path, monkeypatch):
    def fake_predict(points, t):
        hip = points[:, b.MID_HIP, :2]
        if np.ptp(hip[:, 0]) > 10:
            return 3, "R", 0.9
        return 1, "R", 0.9

    monkeypatch.setattr(tc, "predict_task", fake_predict)
    runner = DemoRunner(tmp_path, mode="gesture", frame_size=FRAME_SIZE, source="webcam")
    clock = Clock()
    enter_child(runner, code="G01", age="46", consent="1", clock=clock)

    stand = make_fake_try(1, "R", seconds=0.1, idle_before=1.0).points[0].astype(np.float32)
    palm = stand.copy()
    palm[b.R_ELBOW, :2] = palm[b.R_SHOULDER, :2] + (-25, -45)
    palm[b.R_WRIST, :2] = palm[b.R_SHOULDER, :2] + (-30, -100)

    cross = stand.copy()
    hip = cross[b.MID_HIP, :2].copy()
    cross[b.L_ELBOW, :2], cross[b.L_WRIST, :2] = hip + (45, -60), hip + (-25, -85)
    cross[b.R_ELBOW, :2], cross[b.R_WRIST, :2] = hip + (-45, -60), hip + (25, -85)

    t1_pts = make_fake_try(1, "R", seconds=4.0, idle_before=1.0, idle_after=2.0).points
    t3_pts = make_fake_try(3, "R", seconds=4.0, idle_before=1.0, idle_after=2.0).points

    seq: list[np.ndarray] = []
    rng = np.random.default_rng(0)

    def hold(pose: np.ndarray, seconds: float) -> None:
        n = int(round(seconds * 30.0))
        pts = np.repeat(pose[None], n, axis=0).copy()
        pts[:, :, :2] += rng.normal(0, 0.4, pts[:, :, :2].shape)
        if seq:
            pts[:, :, :2] += seq[-1][b.MID_HIP, :2] - pts[0, b.MID_HIP, :2]
        seq.extend(pts)

    def add(pts: np.ndarray) -> None:
        pts = pts.copy()
        if seq:
            pts[:, :, :2] += seq[-1][b.MID_HIP, :2] - pts[0, b.MID_HIP, :2]
        seq.extend(pts)

    hold(stand, 1.5)
    hold(palm, 1.0)
    hold(stand, 3.5)
    add(t1_pts)
    add(t3_pts)
    hold(cross, 1.5)
    hold(stand, 0.5)

    idx = np.array(HALPE_TO_BODY25)
    for i, p in enumerate(seq):
        kp = np.zeros((1, 26, 2), np.float32)
        sc = np.zeros((1, 26), np.float32)
        kp[0, idx], sc[0, idx] = p[:, :2], p[:, 2]
        kp[0, 17], sc[0, 17] = p[0, :2] + (0, -20), 0.9
        frame = np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), (i * 3) % 220, dtype=np.uint8)
        runner.feed((i / 30.0, kp, sc, frame))

    assert len(runner.saved) == 2
    for json_path in runner.saved:
        bundle_dir = json_path.with_suffix("")
        assert bundle_dir.is_dir()
        assert (bundle_dir / "summary.txt").exists()
        assert not list(bundle_dir.glob("*.mp4"))


def test_save_try_bundle_force_videos_synthesizes_frames_when_none_captured(tmp_path):
    s = Session(tmp_path, child="F01", age_months=44, consent_level=3)
    tr = make_fake_try(task=1, leg="L", seconds=1.0)
    tr.meta.update({"width": FRAME_SIZE[0], "height": FRAME_SIZE[1]})
    json_path = s.save_try(
        tr,
        task=1,
        leg="L",
        guessed_task=1,
        guessed_leg="L",
        task_confidence=0.9,
        corrected=False,
        score=2,
        confidence=0.88,
        clues={"duration_s": tr.duration, "one_foot_s": 0.8},
        reasons="0.8 s on one foot",
        events=[{"start_s": 0.0, "end_s": float(tr.duration), "state": "steady"}],
    )
    bundle = save_try_bundle(json_path, raw_frames=None, force_videos=True)
    assert isinstance(bundle, TryBundle)
    assert bundle.folder == tmp_path / "F01_task1_try1_L"
    assert bundle.raw_video and bundle.raw_video.exists()
    assert bundle.ui_video and bundle.ui_video.exists()
    assert bundle.stick_video and bundle.stick_video.exists()
    assert bundle.summary_file.exists()
    assert len(read_video_frames(bundle.ui_video)) == tr.n_frames
