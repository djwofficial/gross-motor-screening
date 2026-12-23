"""Load video button (Daryn, 2026-12-17): pick a recorded clip inside the window; it replaces the
camera (or the last clip), opens the setup form and plays once the child is entered.
No child data: fake streams only, the file dialog is replaced."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from app import screen, ui
from app.demo import DemoRunner
from app.ui import Controller

SETUP_KEYS = ["K", "0", "1", "ENTER", "4", "5", "ENTER", "2", "ENTER"]


def test_controller_load_video_keys():
    c = Controller("gesture")
    assert c.key("LOAD_VIDEO") == [("load_video",)]  # the button works on the setup form
    c.key("O")
    assert c.form[0] == "O"  # a typed O is part of the child code
    c.key("BACKSPACE")
    for k in SETUP_KEYS:
        c.key(k, now=0.0)
    assert c.state == "readiness"
    assert c.key("O", now=10.0) == [("load_video",)]
    c.state = "recording"
    assert c.key("LOAD_VIDEO", now=20.0) == []
    assert "Finish this try" in c.message


def test_load_video_button_only_when_the_window_can_open_one(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture")
    for st in ("setup", "readiness", "idle"):
        r.ctrl.state = st
        r.can_load_video = False
        assert "LOAD_VIDEO" not in [b.key for b in screen.buttons(r)]
        r.can_load_video = True
        assert "LOAD_VIDEO" in [b.key for b in screen.buttons(r)]
    r.ctrl.state = "recording"
    assert "LOAD_VIDEO" not in [b.key for b in screen.buttons(r)]


def test_use_video_keeps_the_child_already_entered_and_plays_at_once(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture", source="webcam")
    for k in SETUP_KEYS:
        r.press(k)
    assert r.ctrl.state == "readiness" and not r.whole_video
    r.use_video(Path("clip_K02.mp4"), (1080, 1920))
    assert r.source == "video" and r.whole_video and r.frame_size == (1080, 1920)
    assert r.ctrl.state == "readiness" and r.ctrl.child == "K01"  # no form: it plays at once
    assert r.session.out_dir == tmp_path / "clip_K02_new"
    assert "clip_K02_new" in r.ctrl.message


def test_use_video_without_a_known_child_opens_the_form(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture", source="webcam")
    r.use_video(Path("clip.mp4"), (1280, 720))
    assert r.ctrl.state == "setup" and r.ctrl.form == ["", "", ""]


def test_use_video_takes_the_child_from_the_saved_try_next_to_the_clip(tmp_path):
    """<name>/raw.mp4 + <name>.json (an app.session bundle): child, age and consent from it."""
    import json

    from app.ui import child_from_video

    run = tmp_path / "run"
    (run / "Z9_task3_try1_R").mkdir(parents=True)
    meta = {"child": "Z9", "age_months": 48, "consent_level": 3, "task": 3}
    (run / "Z9_task3_try1_R.json").write_text(json.dumps({"meta": meta}), encoding="utf-8")
    clip = run / "Z9_task3_try1_R" / "raw.mp4"
    assert child_from_video(clip) == ("Z9", 48, 3)
    assert child_from_video(run / "other.mp4") is None

    r = DemoRunner(tmp_path / "out", mode="gesture")
    r.use_video(clip, (1280, 720))  # straight from the setup form
    assert r.ctrl.state == "readiness"
    assert (r.ctrl.child, r.ctrl.age, r.ctrl.consent) == ("Z9", 48, 3)
    assert r.session.out_dir == tmp_path / "out" / "Z9_task3_try1_R_new"
    assert "Z9_task3_try1_R" in r.ctrl.message


def test_window_swaps_to_the_picked_video_and_holds_it_until_space(tmp_path, monkeypatch):
    """Load video with a child already entered: no form, the clip holds on its first frame
    (video_waiting) until Space plays it, and its end saves the recording (stream_ended)."""
    now, made, closed, states, ended = [0.0], [], [], [], []
    rewinds = []
    r = DemoRunner(tmp_path, mode="gesture", source="webcam")
    real_end = r.stream_ended
    r.stream_ended = lambda: (ended.append(r.ctrl.state), real_end())
    keys = iter([13, *map(ord, "K01"), 13, ord("4"), ord("5"), 13, ord("2"), 13, ord("o"), -1])
    keys = iter([*keys, -1, 32, -1, ord("q")])  # 32 = Space plays the held clip

    def wait_key(_ms):
        now[0] += 0.1
        return next(keys)

    def worker(stream, **_kwargs):
        made.append(stream.name)
        import numpy as np

        frames = (
            []
            if stream.name == "camera"
            else [(0.0, np.zeros((0, 26, 2)), np.zeros((0, 26)), None)]
        )
        return SimpleNamespace(
            take=lambda **_k: [frames.pop()] if frames else [],
            error=None,
            ended=stream.name != "camera",  # the clip ends after one frame, the camera never does
            items=SimpleNamespace(empty=lambda: True),
            stop=lambda **_k: True,
        )

    def stream(name):
        cap = None
        if name != "camera":  # a video file: first frame readable, then rewound for the hold
            cap = SimpleNamespace(
                read=lambda: (True, "frame0"),
                set=lambda *a: rewinds.append(a),
                get=lambda _prop: 0.0,
            )
        return SimpleNamespace(name=name, close=lambda: closed.append(name), cap=cap)

    monkeypatch.setattr(screen, "_clock", lambda: now[0])
    monkeypatch.setattr(screen, "draw_splash", lambda _t: SimpleNamespace(img="splash"))
    for name in ("namedWindow", "destroyAllWindows", "setMouseCallback", "setWindowProperty"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(cv2, "waitKeyEx", wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(ui, "PoseWorker", worker)
    import app.video_picker as vp

    monkeypatch.setattr(vp, "available", lambda: True)
    monkeypatch.setattr(vp, "pick_video", lambda: Path("/videos/K02.mp4"))

    def draw(runner):
        states.append((runner.ctrl.state, runner.source, runner.video_waiting))
        return "picture"

    screen.run_window(
        r,
        stream("camera"),
        draw,
        fullscreen=False,
        open_video=lambda p: (stream(p.name), (1080, 1920)),
    )
    assert made == ["camera", "K02.mp4"]
    assert closed[0] == "camera" and closed[-1] == "K02.mp4"
    assert not any(st == "setup" for st, src, _w in states if src == "video")  # no form
    assert any(w for _st, src, w in states if src == "video")  # it held on its first frame
    assert rewinds  # the shown first frame was rewound, so Space plays from the start
    assert not r.video_waiting  # Space played it
    assert ended == ["recording"]  # it was recording when the clip ended
    assert r.ctrl.child == "K01" and r.session.out_dir == tmp_path / "K02_new"


def test_focus_runs_pose_only_on_the_locked_child():
    """live.pose focus: once the child is locked, only the child's box goes to the pose model."""
    import numpy as np

    from common.format import make_fake_try
    from live.convert import HALPE_TO_BODY25
    from live.pose import PoseStream, _iou

    person = make_fake_try(1, "R", seconds=0.2).points[0]

    def halpe(dx):
        kp = np.zeros((26, 2), np.float32)
        sc = np.zeros(26, np.float32)
        kp[np.array(HALPE_TO_BODY25)] = person[:, :2] + (dx, 0)
        sc[np.array(HALPE_TO_BODY25)] = person[:, 2]
        return kp, sc

    def box(dx):
        kp, sc = halpe(dx)
        good = kp[sc > 0]
        return [*good.min(axis=0), *good.max(axis=0)]

    offsets = [320.0, 720.0, -80.0]  # the child near the middle (x about 960), two bystanders
    calls = []

    def pose_model(_frame, bboxes):
        calls.append(len(bboxes))
        found = [
            halpe(dx)
            for b in bboxes
            for dx in offsets
            if _iou(np.array(box(dx)), np.array([b]))[0] > 0.9
        ]
        return np.stack([k for k, _ in found]), np.stack([s for _, s in found])

    model = SimpleNamespace(det_model=lambda _f: [box(dx) for dx in offsets], pose_model=pose_model)
    stream = PoseStream.__new__(PoseStream)
    stream._focus_tracker = stream._focus_box = stream._focus_pose_box = None
    stream._focus_frames, stream._detect_every = 0, 1
    frame = np.zeros((1080, 1920, 3), np.uint8)
    first, _ = stream._focused(model, frame, 0.0)
    second, _ = stream._focused(model, frame, 0.03)
    assert calls == [3, 1]  # everyone until the lock, then one box
    assert len(first) == 3 and len(second) == 1
    assert np.allclose(second[0], halpe(320.0)[0])  # the one in the middle

    # a joined video starts its next clip: the lock goes, the child is looked for among everyone
    from live.pose import clip_starts_here

    cuts = [1.0, 2.0]
    assert not clip_starts_here(cuts, 0.5) and clip_starts_here(cuts, 1.0) and cuts == [2.0]
    assert not clip_starts_here(cuts, 1.03) and clip_starts_here(cuts, 9.0) and cuts == []
    video = SimpleNamespace(read=lambda: (True, frame), get=lambda _prop: 1000.0)
    stream.cap, stream._cv2 = video, SimpleNamespace(CAP_PROP_POS_MSEC=0)
    stream._closed, stream._camera, stream._focus = False, False, True
    stream._model, stream._cuts = model, [1.0]
    stream._video_index, stream._media_origin, stream._fps_anchor = 5, 0.0, None
    stream._last_video_t, stream.source_fps = 0.03, 30.0
    calls.clear()
    t, keypoints, _scores, _frame = stream.read()
    assert t == 1.0 and calls == [3] and len(keypoints) == 3 and stream._cuts == []


def test_loading_the_same_clip_again_replaces_its_new_folder(tmp_path, monkeypatch):
    """K03_task3_try2_L/raw.mp4 -> <out>/K03_task3_try2_L_new; a second run replaces it, but only
    once its tries are saved (a run that saves nothing keeps the old result)."""
    import json

    import numpy as np

    import model.task_classifier as tc
    from common.format import make_fake_try
    from live.convert import HALPE_TO_BODY25

    monkeypatch.setattr(tc, "predict_task", lambda points, t: (3, "R", 0.9))
    out, src = tmp_path / "out", tmp_path / "src"
    (src / "K03_task3_try2_L").mkdir(parents=True)
    meta = {"child": "K03", "age_months": 48, "consent_level": 1, "task": 3}
    (src / "K03_task3_try2_L.json").write_text(json.dumps({"meta": meta}), encoding="utf-8")
    clip = src / "K03_task3_try2_L" / "raw.mp4"
    jump = make_fake_try(3, "R", seconds=4.0, idle_before=1.5, idle_after=2.0)
    idx = np.array(HALPE_TO_BODY25)

    def run(frames=True):
        r = DemoRunner(out, mode="gesture")
        r.use_video(clip, (1280, 720))
        for t, p in zip(jump.t, jump.points, strict=True) if frames else ():
            kp, sc = np.zeros((1, 26, 2), np.float32), np.zeros((1, 26), np.float32)
            kp[0, idx], sc[0, idx] = p[:, :2], p[:, 2]
            r.feed((float(t), kp, sc, None))
        r.stream_ended()
        r.close()
        return r

    first = run()
    folder = out / "K03_task3_try2_L_new"
    assert [p.name for p in first.saved] == ["K03_task3_try1_R.json"]
    assert first.saved[0].parent == folder
    (folder / "old_marker.txt").write_text("from the first run")
    run(frames=False)  # nothing saved: the first result stays
    assert (folder / "old_marker.txt").exists()
    second = run()
    assert [p.name for p in second.saved] == ["K03_task3_try1_R.json"]  # try 1 again, not 2
    assert not (folder / "old_marker.txt").exists()
    rows = (folder / "log.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 2  # header + this run's one try
    assert not any(p.name.startswith("K03_task") for p in out.iterdir() if p.is_file())


def test_floor_plate_shows_between_attempts_while_a_video_plays(tmp_path):
    """A video is one long recording: the start-area plate still shows while no attempt is in
    progress (as live between recordings), and hides during an attempt. Live recording: hidden."""
    r = DemoRunner(tmp_path, mode="gesture", source="video")
    for k in SETUP_KEYS:
        r.press(k)
    r.ctrl.state = "recording"
    assert screen._show_floor_plate(r)
    r.splitter.cur = [(0.0, None, None)]  # an attempt in progress
    assert not screen._show_floor_plate(r)
    live = DemoRunner(tmp_path / "live", mode="gesture", source="webcam")
    for k in SETUP_KEYS:
        live.press(k)
    live.ctrl.state = "recording"
    assert not screen._show_floor_plate(live)
    live.ctrl.state = "idle"
    assert screen._show_floor_plate(live)


# ------------------------------------------------------------- when the video is over


def _played(tmp_path, monkeypatch, frames=None):
    """A DemoRunner playing a clip with one jump (frames: only the first so many)."""
    import numpy as np

    import model.task_classifier as tc
    from common.format import make_fake_try
    from live.convert import HALPE_TO_BODY25

    monkeypatch.setattr(tc, "predict_task", lambda points, t: (3, "R", 0.9))
    r = DemoRunner(tmp_path, mode="gesture")
    for k in SETUP_KEYS:
        r.press(k)
    r.can_load_video = True
    r.use_video(tmp_path / "clips" / "walk.mp4", (1280, 720))
    jump = make_fake_try(3, "R", seconds=4.0, idle_before=1.5, idle_after=2.0)
    idx = np.array(HALPE_TO_BODY25)

    def feed(lo, hi):
        for t, p in list(zip(jump.t, jump.points, strict=True))[lo:hi]:
            kp, sc = np.zeros((1, 26, 2), np.float32), np.zeros((1, 26), np.float32)
            kp[0, idx], sc[0, idx] = p[:, :2], p[:, 2]
            r.feed((float(t), kp, sc, None))

    feed(0, frames)
    return r, feed


def _keys(r):
    return [b.key for b in screen.buttons(r) if b.key]


def test_after_the_video_ended_only_load_video_and_quit_are_offered(tmp_path, monkeypatch):
    """The clip is over: no Start, Pause gesture, Back or Next child (they would wait for frames
    that never come); the message says how many attempts were saved and where."""
    r, _feed = _played(tmp_path, monkeypatch)
    r.stream_ended()
    assert r.video_done == "ended" and r.video_saved == 1 and len(r.saved) == 1
    assert r.ctrl.message == (
        "The video ended: 1 attempt saved in walk_new. O loads another video, Q quits."
    )
    assert _keys(r) == ["H", "G", "W", "Q", "LOAD_VIDEO"]  # G, W: look at what was saved
    labels = [b.label for b in screen.buttons(r)]
    assert "VIDEO ENDED · 1 ATTEMPT SAVED" in labels
    assert [b.kind for b in screen.buttons(r) if b.key == "LOAD_VIDEO"] == ["primary"]
    assert screen._task_content(r, True)[:3] == ("done", "ended", "1 ATTEMPT SAVED")
    assert not screen._show_floor_plate(r)
    for k in ("SPACE", "N", "B", "P", "ENTER"):
        r.press(k, now=100.0 + len(k))
        assert r.ctrl.state == "idle" and "O loads another video" in r.ctrl.message, k
    r.press("O", now=200.0)
    assert r.load_video_requested
    screen.render(r, "stick", show_score=True)  # draws without a frame or a plate
    r.use_video(tmp_path / "clips" / "next.mp4", (1280, 720))  # the next clip starts clean
    assert r.video_done is None and r.video_saved == 0
    assert "LOAD_VIDEO" in _keys(r) and "SPACE" not in _keys(r)
    r.close()


def test_cancel_in_the_middle_of_a_video_ends_it_with_nothing_saved(tmp_path, monkeypatch):
    """Backspace while the clip plays: it is over (the rest is not shown as if still analysed),
    nothing is saved and the screen says so."""
    r, feed = _played(tmp_path, monkeypatch, frames=30)
    assert r.ctrl.state == "recording"
    r.press("BACKSPACE")
    assert r.ctrl.state == "idle" and r.video_done == "cancelled"
    assert r.ctrl.message == "Video cancelled: nothing saved. O loads another video, Q quits."
    last = r.now
    feed(30, 60)  # the worker may still hand over frames: ignored
    assert r.now == last and r.ctrl.state == "idle"
    r.stream_ended()
    assert not r.saved and r.video_done == "cancelled"
    assert "VIDEO CANCELLED · NOTHING SAVED" in [b.label for b in screen.buttons(r)]
    r.close()


def test_stopping_a_video_asks_in_video_words_and_saves_what_was_found(tmp_path, monkeypatch):
    r, _feed = _played(tmp_path, monkeypatch)
    r.press("SPACE")
    assert r.ctrl.stop_requested and r.ctrl.message.startswith("Stop the video?")
    assert [b.label for b in screen.buttons(r)] == ["Stop", "Keep playing"]
    r.press("Y", now=50.0)
    assert r.video_done == "stopped" and len(r.saved) == 1
    assert r.ctrl.message.startswith("Video stopped: 1 attempt saved in walk_new.")
    r.close()


def test_a_playing_video_is_not_called_a_recording(tmp_path, monkeypatch):
    """Top bar: 'Playing 1.0 / 7.5 s' in the accent colour while a clip plays; a live recording
    keeps the red 'Recording'."""
    r, _feed = _played(tmp_path, monkeypatch, frames=30)
    r.video_length_s = 7.5
    assert screen._state_colour(r) == screen.ACCENT
    texts = []
    cv = screen.Canvas()
    text = cv.text
    cv.text = lambda x, y, s, *a, **k: (texts.append(s), text(x, y, s, *a, **k))[1]
    screen._top_bar(cv, r, 0.0)
    assert any(s.startswith("Playing") and s.endswith("/ 7.5 s") for s in texts), texts
    assert not any("Recording" in s for s in texts)
    live = DemoRunner(tmp_path / "live", mode="gesture", source="webcam")
    for k in SETUP_KEYS:
        live.press(k)
    live.ctrl.state = "recording"
    assert screen._state_colour(live) == screen.RED
    r.close()
    live.close()


def test_ready_goes_above_the_start_area_label_on_a_narrow_plate(tmp_path, monkeypatch):
    """A portrait clip gives a narrow plate: READY and 'Start area (guide)' do not share a line."""
    import numpy as np

    def ready_y(width):
        r = DemoRunner(tmp_path / str(width), mode="gesture", source="webcam")
        quad = np.array([[600, 700], [600 + width, 700], [620 + width, 900], [580, 900]], float)
        monkeypatch.setattr(screen, "plate_quad", lambda _r: quad)
        monkeypatch.setattr(screen, "ankles_on_plate", lambda _r, _q=None: True)
        cv, at = screen.Canvas(), {}
        text = cv.text
        cv.text = lambda x, y, s, *a, **k: (at.setdefault(s, y), text(x, y, s, *a, **k))[1]
        screen._floor_plate(cv, r, 0.0)
        r.close()
        return at["READY"], at["Start area (guide)"]

    ready, label = ready_y(420)
    assert ready == label  # room for both on one line
    ready, label = ready_y(130)
    assert ready <= label - 20


# ------------------------------------------------------------- nothing recognised in the video


def test_a_clip_without_a_recognised_task_ends_without_a_question(tmp_path, monkeypatch):
    monkeypatch.setattr(DemoRunner, "_judge", lambda self, bout: None)
    r, _feed = _played(tmp_path, monkeypatch)
    r.stream_ended()
    assert r.ctrl.state == "idle" and r.video_done == "ended" and not r.saved
    assert "no attempt found, nothing saved" in r.ctrl.message
    shown = " ".join(screen.render(r, "stick", show_score=True).texts)
    assert "Which task" not in shown and "teacher" not in shown.lower()
    r.close()


def _hops_from_the_first_frame(tmp_path, saved_try):
    """A clip that starts while the child is already on one leg and never stands still."""
    import json

    import numpy as np

    from common.format import make_fake_try
    from live.convert import HALPE_TO_BODY25

    hop = make_fake_try(2, "R", seconds=3.0, idle_before=0.0, idle_after=0.0)
    folder = tmp_path / "clips" / "K01_task2_try1_R"
    folder.mkdir(parents=True)
    if saved_try:
        meta = {"child": "K01", "age_months": 45, "consent_level": 2}
        folder.with_suffix(".json").write_text(json.dumps({"meta": meta, "t": hop.t.tolist()}))
    r = DemoRunner(tmp_path / "out", mode="gesture")
    r.use_video(folder / "raw.mp4", (1280, 720))
    if not saved_try:
        for k in SETUP_KEYS:
            r.press(k)
    r.ctrl.preset_task = 2
    idx = np.array(HALPE_TO_BODY25)
    for t, p in zip(hop.t, hop.points, strict=True):
        kp, sc = np.zeros((1, 26, 2), np.float32), np.zeros((1, 26), np.float32)
        kp[0, idx], sc[0, idx] = p[:, :2], p[:, 2]
        r.feed((float(t), kp, sc, None))
    return r, hop


def test_a_saved_try_that_starts_in_the_movement_is_judged_as_a_whole(tmp_path, monkeypatch):
    from live.bouts import BoutSplitter

    monkeypatch.setattr(BoutSplitter, "update", lambda *a, **k: [])  # no still child: no start
    r, hop = _hops_from_the_first_frame(tmp_path, saved_try=True)
    r.stream_ended()
    assert r.video_saved == 1 and r.presentation_results[-1]["task"] == 2
    assert r.presentation_results[-1]["duration_s"] == float(hop.t[-1] - hop.t[0])
    r.close()


def test_other_clips_and_stopped_ones_are_not_judged_as_a_whole(tmp_path, monkeypatch):
    from live.bouts import BoutSplitter

    monkeypatch.setattr(BoutSplitter, "update", lambda *a, **k: [])
    r, _hop = _hops_from_the_first_frame(tmp_path / "a", saved_try=False)
    r.stream_ended()
    assert r.video_saved == 0
    r.close()
    r, _hop = _hops_from_the_first_frame(tmp_path / "b", saved_try=True)
    r._do_stop()  # the operator stops it before the end
    assert r.video_saved == 0
    r.close()


def test_a_held_video_waits_for_space_and_nothing_else_starts_it(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture", source="webcam")
    for k in SETUP_KEYS:
        r.press(k)
    r.use_video(Path("clip_K05.mp4"), (1280, 720))
    assert not r.video_waiting  # use_video resets it; the window sets it once the clip is open
    frame0 = np.zeros((720, 1280, 3), np.uint8)
    stream = SimpleNamespace(
        cap=SimpleNamespace(read=lambda: (True, frame0), set=lambda *a: None, get=lambda p: 0.0)
    )
    screen._hold_video_at_start(r, stream)
    assert r.video_waiting and r.last_frame is frame0 and r.last_points is None
    labels = {(b.key, b.label) for b in screen.buttons(r)}
    assert ("SPACE", "Play video") in labels
    texts = screen.render(r, "camera", show_score=True).texts
    assert "VIDEO READY" in texts and "SPACE · PLAY FROM THE START" in texts
    state = r.ctrl.state
    r.press("B")  # any other key does not play it
    assert r.video_waiting
    r.ctrl.state = state
    r.press("SPACE")
    assert not r.video_waiting and r.ctrl.state == state  # no manual recording was started
    assert "VIDEO READY" not in screen.render(r, "camera", show_score=True).texts


def test_a_camera_or_fake_stream_is_never_held(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture", source="webcam")
    screen._hold_video_at_start(r, SimpleNamespace())  # no cap: nothing happens
    assert not r.video_waiting
