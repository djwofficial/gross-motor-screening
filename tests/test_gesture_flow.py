"""Gesture flow of the score window (Daryn, 2026-11-25): live.bouts cuts one recording into task
attempts; app.demo starts on an open palm (3-2-1), shows a card per attempt, stops on an X and saves
each attempt as its own try. Synthetic points only (no child data)."""

import csv
import json

import numpy as np
import pytest

import model.task_classifier as tc
from app import screen
from app.demo import COUNTDOWN_S, DemoRunner
from app.ui import Controller
from app.ui import main as ui_main
from common import body25 as b
from common.format import make_fake_try
from live.bouts import BoutSplitter, split_stand_then_hop
from live.convert import HALPE_TO_BODY25

FPS = 30.0
SCORE_WORDS = ("score", "bad", "good", "perfect", "check by teacher")


def _stand():
    return make_fake_try(1, "R", seconds=0.1, idle_before=1.0).points[0].astype(np.float32)


def raised(pose):
    p = pose.copy()
    p[b.R_ELBOW, :2] = p[b.R_SHOULDER, :2] + (-25, -45)
    p[b.R_WRIST, :2] = p[b.R_SHOULDER, :2] + (-30, -100)
    return p


def crossed(pose):
    p = pose.copy()
    hip = p[b.MID_HIP, :2].copy()
    p[b.L_ELBOW, :2], p[b.L_WRIST, :2] = hip + (45, -60), hip + (-25, -85)
    p[b.R_ELBOW, :2], p[b.R_WRIST, :2] = hip + (-45, -60), hip + (25, -85)
    return p


def hop_points(seconds=3.0, lead_s=0.3):
    """Stand on the right leg (left foot up) for lead_s, then hop every 0.5 s, then both feet down.

    The fake try's own task 2 hops are too slow for features.clues.timeline(2), so these are
    sharper (50 px, 0.5 s)."""
    t1 = make_fake_try(1, "R", seconds=4.0)
    lifted = t1.points[int(2.0 * FPS)].copy()
    stand = _stand()
    n_lead, n_hop = int(lead_s * FPS), int(seconds * FPS)
    s = np.arange(n_hop) / FPS
    hop = np.repeat(lifted[None], n_hop, axis=0).copy()
    hop[:, :, 1] -= (50 * np.abs(np.sin(np.pi * s / 0.5)))[:, None]
    hop[:, :, 0] += (10 * s)[:, None]
    lead = np.repeat(lifted[None], n_lead, axis=0)
    return np.concatenate([lead, hop]), stand


class Script:
    """BODY_25 frames in a row; each piece is moved so it starts where the last one ended."""

    def __init__(self):
        self.frames: list[np.ndarray] = []
        self.marks: dict[str, float] = {}
        self.rng = np.random.default_rng(0)

    @property
    def t(self) -> float:
        return len(self.frames) / FPS

    def add(self, pts, mark=None):
        pts = np.asarray(pts, np.float32).copy()
        if self.frames:
            pts[:, :, :2] += self.frames[-1][b.MID_HIP, :2] - pts[0, b.MID_HIP, :2]
        if mark:
            self.marks[mark] = self.t
        self.frames.extend(pts)
        return self

    def hold(self, pose, seconds, mark=None):
        n = int(round(seconds * FPS))
        pts = np.repeat(pose[None], n, axis=0).copy()
        pts[:, :, :2] += self.rng.normal(0, 0.5, pts[:, :, :2].shape)
        return self.add(pts, mark)

    def last(self):
        return self.frames[-1].copy()

    def items(self):
        idx = np.array(HALPE_TO_BODY25)
        for i, p in enumerate(self.frames):
            kp = np.zeros((1, 26, 2), np.float32)
            sc = np.zeros((1, 26), np.float32)
            kp[0, idx], sc[0, idx] = p[:, :2], p[:, 2]
            kp[0, 17], sc[0, 17] = p[0, :2] + (0, -20), 0.9
            yield i / FPS, kp, sc, None


def three_tasks(sc: Script) -> Script:
    sc.add(make_fake_try(1, "R", seconds=4.0, idle_before=1.0, idle_after=2.0).points, "task1")
    hop, stand = hop_points()
    sc.hold(sc.last(), 1.0).add(hop, "task2").hold(stand, 2.0)
    sc.add(make_fake_try(3, "R", seconds=4.0, idle_before=1.0, idle_after=2.0).points, "task3")
    return sc


def fake_predict(points, t):
    """Task from the shape of the movement (the real classifier is trained on group B tries)."""
    hip = points[:, b.MID_HIP, :2]
    if np.ptp(hip[:, 0]) > 80:
        return 3, "R", 0.9
    if np.ptp(hip[:, 1]) > 30:
        return 2, "R", 0.9
    return 1, "R", 0.9


def test_live_jump_panel_requires_airborne_evidence(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture")
    to_idle(r)
    r.press("SPACE", 20.0)
    stand = _stand()
    torso = np.linalg.norm(stand[b.NECK, :2] - stand[b.MID_HIP, :2])
    crouch = np.repeat(stand[None], 2 * int(FPS), axis=0)
    ramp = np.clip(np.arange(len(crouch)) / (0.4 * FPS), 0, 1)
    for idx in (b.NOSE, b.NECK, b.MID_HIP, b.L_HIP, b.R_HIP, b.L_SHOULDER, b.R_SHOULDER):
        crouch[:, idx, 1] += 0.45 * torso * ramp

    for i, item in enumerate(Script().hold(stand, 1.5).add(crouch).items()):
        r.feed(item)
        if i % 3 == 0:
            assert "STANDING LONG JUMP" not in screen._render_at(r, "camera", True, item[0]).texts
    assert "IDLE" in screen._render_at(r, "camera", True, 4.0).texts
    assert not r.presentation_results

    stream = make_fake_try(3, seconds=4.0, idle_before=1.0, idle_after=2.0)
    jump_seen = False
    for i, (t, kp, conf, frame) in enumerate(Script().add(stream.points).items()):
        r.feed((4.0 + t, kp, conf, frame))
        if i % 3 == 0:
            jump_seen |= "STANDING LONG JUMP" in screen._render_at(r, "camera", True, 4.0 + t).texts
    assert jump_seen
    assert [result["task"] for result in r.presentation_results] == [3]
    assert screen._task_content(r, True)[0] == "idle"


def test_gesture_captures_quick_jump_before_ready_timer(tmp_path):
    r = DemoRunner(tmp_path, mode="gesture")
    to_idle(r)
    r.press("SPACE", 20.0)
    fake = make_fake_try(3, seconds=4.0, idle_after=2.0)
    # Keep only the last 0.3 seconds of the synthetic pose before take-off.
    script = Script().add(fake.points[fake.t >= 0.7])
    for item in script.items():
        r.feed(item)
    assert [result["task"] for result in r.presentation_results] == [3]
    r.press("SPACE", 30.0)
    r.press("Y", 31.0)
    assert len(r.saved) == 1


@pytest.fixture
def guess(monkeypatch):
    monkeypatch.setattr(tc, "predict_task", fake_predict)


def to_idle(r):
    now = [0.0]

    def clock():
        now[0] += 10.0
        return now[0]

    for k in ["K", "0", "1", "ENTER", "4", "5", "ENTER", "2", "ENTER"]:
        r.press(k)
    r.press("ENTER", clock())
    assert r.ctrl.state == "idle"
    return clock


def texts(r):
    return " ".join(screen.render(r, "camera", show_score=True).texts)


# ------------------------------------------------------------------ live.bouts


def test_splitter_finds_each_task_of_a_long_recording():
    sc = three_tasks(Script().hold(_stand(), 1.5))
    sp = BoutSplitter()
    bouts = []
    for t, kp, s_, _ in sc.items():
        p = np.zeros((25, 3), np.float32)
        p[:, :2], p[:, 2] = kp[0, HALPE_TO_BODY25], s_[0, HALPE_TO_BODY25]
        bouts += sp.update(t, p)
    assert len(bouts) == 3
    # first movement: the lift after idle_before; the hops; the jump 1 s into the fake task 3
    starts = [sc.marks["task1"] + 1.0, sc.marks["task2"], sc.marks["task3"] + 2.0]
    for bout, move in zip(bouts, starts, strict=True):
        assert bout.t[0] <= move + 0.5 and bout.t[-1] > move + 1.0


def test_start_after_a_pose_dropout_does_not_end_at_once():
    """Live (2026-11-29 video): the small child's legs fall under min_score for a few frames, so
    the speed window is empty and the start comes from the pose change alone (a crouch before a
    jump, both feet down). The stillness before it used to count toward the end, so the bout
    ended one frame after it started and the panel fell back to IDLE."""
    from live.bouts import BoutSegmenter

    stand = _stand()
    torso = float(np.linalg.norm(stand[b.NECK, :2] - stand[b.MID_HIP, :2]))
    crouch = stand.copy()
    feet = [b.L_ANKLE, b.R_ANKLE, *b.LEFT_FOOT, *b.RIGHT_FOOT]
    body = [j for j in range(25) if j not in feet]
    crouch[body, 1] += 0.4 * torso  # hips and everything above go down, feet stay
    frames = [stand] * int(1.5 * FPS) + [None] * int(0.5 * FPS) + [crouch] * int(0.6 * FPS)
    seg = BoutSegmenter(start_area=None, ready_still_s=0.6, end_still_s=1.0)
    ev = [seg.update(p, i / FPS) for i, p in enumerate(frames)]
    assert ev.count("start") == 1
    assert "end" not in ev  # 0.6 s of crouch is not 1.0 s of calm


def test_stand_straight_into_hops_is_two_attempts():
    t1 = make_fake_try(1, "R", seconds=4.0)
    lift = t1.points[(t1.t > 0.5) & (t1.t < 3.0)]
    hop, _ = hop_points(lead_s=0.0)
    pts = np.concatenate([lift, hop]).astype(np.float32)
    t = np.arange(len(pts)) / FPS
    assert split_stand_then_hop(pts, t) == [(0, len(lift)), (len(lift), len(pts))]
    assert split_stand_then_hop(hop, np.arange(len(hop)) / FPS) == [(0, len(hop))]


def test_flush_cuts_the_frames_after_the_x():
    sp = BoutSplitter()
    sc = Script().hold(_stand(), 1.5).add(make_fake_try(1, "R", seconds=4.0).points)
    for t, kp, s_, _ in sc.items():
        p = np.zeros((25, 3), np.float32)
        p[:, :2], p[:, 2] = kp[0, HALPE_TO_BODY25], s_[0, HALPE_TO_BODY25]
        assert sp.update(t, p) == []
    assert sp.current() is not None
    (bout,) = sp.flush(until_t=4.0)
    assert bout.t[-1] < 4.0 and sp.current() is None


# ------------------------------------------------------------------ controller


def test_controller_gesture_events():
    c = Controller("gesture")
    c.state = "idle"
    assert c.gesture("cross") == []
    assert c.gesture("palm") == [("countdown",)] and c.state == "countdown"
    assert c.key("BACKSPACE", 1.0) == [("cancel_countdown",)] and c.state == "idle"
    c.gesture("palm")
    assert c.countdown_done() == [("start", "gesture")] and c.state == "recording"
    assert c.gesture("palm") == []
    assert c.gesture("cross") == [("stop",)] and c.state == "idle"
    auto = Controller("auto")
    auto.state = "idle"
    assert auto.gesture("palm") == [] and auto.state == "idle"


def test_gesture_mode_needs_show_score():
    with pytest.raises(SystemExit):
        ui_main(["--fake", "--mode", "gesture"])


# ------------------------------------------------------------------ app.demo


def test_palm_countdown_three_tasks_x_saves_three_tries(tmp_path, guess, monkeypatch):
    r = DemoRunner(tmp_path, mode="gesture")
    monkeypatch.setattr(screen, "_clock", lambda: r.now)
    to_idle(r)
    sc = Script().hold(_stand(), 1.5).hold(raised(_stand()), 1.0, "palm").hold(_stand(), 3.5)
    three_tasks(sc)
    sc.hold(crossed(sc.last()), 1.5, "x").hold(sc.last(), 1.0)

    states, cards, countdown_text = [], [], None
    for item in sc.items():
        r.feed(item)
        st = r.ctrl.state
        if not states or states[-1] != st:
            states.append(st)
            if st == "countdown":
                countdown_text = texts(r)
        card = r.card()
        if card is not None and (not cards or cards[-1] != (card["task"], card["recorded"])):
            cards.append((card["task"], card["recorded"]))
        if card is not None and abs(r.now - card["since"] - 0.5) < 0.02:  # faded in by now
            shown = texts(r)
            active = screen._anim(r).active_result
            assert active is not None and f"TASK {active['task']}" in shown

    assert states[:4] == ["idle", "countdown", "recording", "idle"]
    assert countdown_text is not None and "3" in countdown_text and "Get ready" in countdown_text
    start = sc.marks["palm"] + 0.7 + COUNTDOWN_S
    assert cards == [(1, True), (2, True), (3, True)]
    assert len(r.saved) == 3
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in r.saved]
    assert [d["meta"]["task"] for d in docs] == [1, 2, 3]
    assert [r2["clues"] for r2 in r.presentation_results] == [d["clues"] for d in docs]
    assert all("bout" not in r2 for r2 in r.presentation_results)
    assert all(d["meta"]["mode"] == "gesture" for d in docs)
    assert all(d["meta"]["t0_stream_s"] >= start - 0.6 for d in docs)
    assert docs[-1]["meta"]["t0_stream_s"] < sc.marks["x"]
    rows = list(csv.DictReader((tmp_path / "log.csv").open(encoding="utf-8")))
    assert len(rows) == 3
    assert [row["task"] for row in r.summary["rows"]] == [1, 2, 3]
    r.now += 3 * screen.BOX_SHOW_S
    texts(r)  # finish queued cards; the summary starts now
    r.now += 0.3
    shown = texts(r)
    assert "Recording saved" in shown and "TASK RESULTS" in shown
    assert "3 tries" not in shown


def test_without_palm_attempts_are_shown_but_not_saved(tmp_path, guess):
    r = DemoRunner(tmp_path, mode="gesture")
    to_idle(r)
    sc = Script().hold(_stand(), 1.5)
    sc.add(make_fake_try(1, "R", seconds=4.0, idle_before=1.0, idle_after=2.0).points)
    seen = False
    for item in sc.items():
        r.feed(item)
        if r.card() is not None:
            seen = seen or "Not recorded" in texts(r)
    assert r.ctrl.state == "idle" and not r.saved
    assert seen and [x["task"] for x in r.preview_bouts] == [1]
    assert r.preview_bouts[0]["recorded"] is False
    assert "DETECTED · NOT RECORDED" in texts(r)


def test_backspace_cancels_the_countdown(tmp_path, guess):
    r = DemoRunner(tmp_path, mode="gesture")
    clock = to_idle(r)
    sc = Script().hold(_stand(), 1.0).hold(raised(_stand()), 1.0)
    for item in sc.items():
        r.feed(item)
    assert r.ctrl.state == "countdown"
    r.press("BACKSPACE", clock())
    assert r.ctrl.state == "idle"
    for item in Script().hold(_stand(), 4.0).items():
        r.feed((item[0] + sc.t, *item[1:]))
    assert r.ctrl.state == "idle" and r.buf is None


def test_space_records_at_once_and_an_empty_recording_saves_nothing(tmp_path, guess, monkeypatch):
    r = DemoRunner(tmp_path, mode="gesture")
    monkeypatch.setattr(screen, "_clock", lambda: r.now)
    clock = to_idle(r)
    r.press("SPACE", clock())
    assert r.ctrl.state == "recording"
    for item in Script().hold(_stand(), 2.0).items():
        r.feed(item)
    r.press("SPACE", clock())
    r.press("Y", clock())
    assert r.ctrl.state == "idle" and not r.saved
    assert "No task found" in r.ctrl.message
    texts(r)  # start the summary's presentation clock
    for item in Script().hold(_stand(), 0.5).items():  # the summary fades in
        r.feed((item[0] + 2.0, *item[1:]))
    assert "No task found in this recording" in texts(r)


def test_testing_mode_screen_never_shows_a_score_in_gesture_states(tmp_path, guess):
    r = DemoRunner(tmp_path, mode="gesture")
    to_idle(r)
    sc = Script().hold(_stand(), 1.5).hold(raised(_stand()), 1.0).hold(_stand(), 3.5)
    sc.add(make_fake_try(1, "R", seconds=4.0, idle_before=1.0, idle_after=2.0).points)
    for item in sc.items():
        r.feed(item)
        shown = " ".join(screen.render(r, "camera", show_score=False).texts).lower()
        assert not any(w in shown for w in SCORE_WORDS)


def test_palm_on_the_readiness_screen_starts_the_countdown(tmp_path, guess):
    r = DemoRunner(tmp_path, mode="gesture")
    for k in ["K", "0", "1", "ENTER", "4", "5", "ENTER", "2", "ENTER"]:
        r.press(k)
    assert r.ctrl.state == "readiness"
    assert "Show an open hand" in texts(r)
    sc = Script().hold(_stand(), 1.0).hold(raised(_stand()), 1.0).hold(_stand(), 3.5)
    states = []
    for item in sc.items():
        r.feed(item)
        if not states or states[-1] != r.ctrl.state:
            states.append(r.ctrl.state)
    assert states == ["readiness", "countdown", "recording"]


def test_gesture_done_clue_keeps_short_bad_attempts_and_pinned_zero_hops(tmp_path, monkeypatch):
    r = DemoRunner(tmp_path, mode="gesture")
    to_idle(r)
    t1 = make_fake_try(1, "R", seconds=2.0)
    # 1 hop in Task 2 passes DONE_CLUE[2] == 1.0 in auto-detect mode.
    hop_one, _ = hop_points(seconds=0.5, lead_s=0.3)
    bout_one_hop = type(
        "B",
        (),
        {
            "t": np.arange(len(hop_one), dtype=np.float64) / FPS,
            "points": hop_one.astype(np.float32),
            "raw26": np.zeros((len(hop_one), 26, 3), np.float32),
            "duration_s": float((len(hop_one) - 1) / FPS),
        },
    )()
    monkeypatch.setattr(tc, "predict_task", lambda _p, _t: (2, "R", 0.9))
    res_auto = r._judge(bout_one_hop)
    assert res_auto is not None and res_auto["task"] == 2 and res_auto["clues"]["hops"] == 1.0
    assert res_auto["score"] == 0

    # Zero-hop attempt is ignored when unpinned, but kept and scored Bad (0) when task 2 is pinned.
    stand_bout = type(
        "B",
        (),
        {
            "t": t1.t,
            "points": t1.points,
            "raw26": np.zeros((len(t1.t), 26, 3), np.float32),
            "duration_s": float(t1.duration),
        },
    )()
    assert r._judge(stand_bout) is None
    r.ctrl.preset_task = 2
    res_pinned = r._judge(stand_bout)
    assert res_pinned is not None and res_pinned["task"] == 2 and res_pinned["clues"]["hops"] == 0.0
    assert res_pinned["score"] == 0

    # Pinned, but both feet stayed down the whole bout (walking back / standing): not saved.
    still = np.repeat(_stand()[None], 60, axis=0)
    still_bout = type(
        "B",
        (),
        {
            "t": np.arange(60, dtype=np.float64) / FPS,
            "points": still,
            "raw26": np.zeros((60, 26, 3), np.float32),
            "duration_s": 59 / FPS,
        },
    )()
    for pinned in (1, 2, 3):
        r.ctrl.preset_task = pinned
        assert r._judge(still_bout) is None, pinned

    # Unpinned bout with low task-classifier confidence (< 0.50) is rejected as ambiguous,
    # while >= 0.50 or a pinned task is kept.
    r.ctrl.preset_task = None
    monkeypatch.setattr(tc, "predict_task", lambda _p, _t: (2, "R", 0.42))
    assert r._judge(bout_one_hop) is None
    monkeypatch.setattr(tc, "predict_task", lambda _p, _t: (2, "R", 0.51))
    assert r._judge(bout_one_hop) is not None
    r.ctrl.preset_task = 2
    monkeypatch.setattr(tc, "predict_task", lambda _p, _t: (2, "R", 0.42))
    assert r._judge(bout_one_hop) is not None


# ------------------------------------------------------------- a recorded video


def test_video_records_the_whole_clip_without_palm_and_saves_at_the_end(tmp_path, guess):
    """--video in gesture mode: after setup the clip is one recording from its first frame (no
    palm, no X); when it ends every attempt is saved (Daryn, 2026-12-17)."""
    r = DemoRunner(tmp_path, mode="gesture", source="video")
    for k in ["K", "0", "1", "ENTER", "4", "5", "ENTER", "2", "ENTER"]:
        r.press(k)
    assert r.ctrl.state == "readiness"
    sc = three_tasks(Script().hold(_stand(), 1.5)).hold(crossed(_stand()), 1.5)
    for i, item in enumerate(sc.items()):
        r.feed(item)
        if i == 0:
            assert r.ctrl.state == "recording"
    assert r.ctrl.state == "recording" and not r.saved  # the X does not stop a video
    r.stream_ended()
    assert r.ctrl.state == "idle"
    assert len(r.saved) == 3
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in r.saved]
    assert [d["meta"]["task"] for d in docs] == [1, 2, 3]
    assert all(d["meta"]["source"] == "video" for d in docs)
    assert "The video ended" in r.ctrl.message


def test_video_waits_for_setup_before_reading_frames(tmp_path, monkeypatch):
    """hold_in_setup: no PoseWorker (so no frame is read) until the splash and setup are done;
    when the clip ends the runner saves it once."""
    from types import SimpleNamespace

    import cv2

    from app import ui

    now, made, states, ended = [0.0], [], [], []
    r = DemoRunner(tmp_path, mode="gesture", source="video")
    r.stream_ended = lambda: ended.append(r.ctrl.state)
    keys = iter([13, *map(ord, "K01"), 13, ord("4"), ord("5"), 13, ord("2"), 13, -1, -1, ord("q")])

    def wait_key(_ms):
        now[0] += 0.1
        return next(keys)

    def worker(*_args, **_kwargs):
        made.append(1)
        return SimpleNamespace(
            take=lambda **_k: [],
            error=None,
            ended=True,
            items=SimpleNamespace(empty=lambda: True),
            stop=lambda **_k: True,
        )

    monkeypatch.setattr(screen, "_clock", lambda: now[0])
    monkeypatch.setattr(screen, "draw_splash", lambda _t: SimpleNamespace(img="splash"))
    for name in ("namedWindow", "destroyAllWindows", "setMouseCallback", "setWindowProperty"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(cv2, "waitKeyEx", wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(ui, "PoseWorker", worker)

    def draw(runner):
        states.append((runner.ctrl.state, len(made)))
        return "picture"

    screen.run_window(
        r, SimpleNamespace(close=lambda: None), draw, fullscreen=False, hold_in_setup=True
    )
    assert all(n == 0 for st, n in states if st == "setup")
    assert len(made) == 1 and len(ended) == 1


def crouch(pose, seconds=0.8, depth=60.0):
    """Bend down and come back up with both feet on the floor (the swing before a jump)."""
    n = int(seconds * FPS)
    pts = np.repeat(pose[None], n, axis=0).copy()
    feet = [b.L_ANKLE, b.R_ANKLE, *range(19, 25)]
    body = [i for i in range(25) if i not in feet]
    drop = depth * np.sin(np.pi * np.arange(n) / n)
    pts[:, body, 1] += drop[:, None]
    return pts


def _splitter_bouts(sc, prime: bool):
    sp = BoutSplitter()
    if prime:
        sp.prime()
    out = [bt for i, p in enumerate(sc.frames) for bt in sp.update(i / FPS, p)]
    return out + sp.flush()


def test_video_that_starts_at_the_movement_is_still_detected(tmp_path, guess):
    """A saved try clip (raw.mp4) has only its short pre-roll of standing before the child bends
    for the jump: less than READY_STILL_S. In video mode the first calm frame is the ready pose
    (BoutSplitter.prime), so the jump is found; the live splitter still waits for the pause."""
    sc = Script().hold(_stand(), 0.3).add(crouch(_stand()))
    sc.add(make_fake_try(3, "R", seconds=4.0, idle_before=0.0, idle_after=2.0).points, "jump")

    def has_jump(bouts):
        return any(bt.t[0] <= sc.marks["jump"] + 0.2 < bt.t[-1] for bt in bouts)

    assert not has_jump(_splitter_bouts(sc, prime=False))
    assert has_jump(_splitter_bouts(sc, prime=True))

    r = DemoRunner(tmp_path, mode="gesture", source="video")
    for k in ["K", "0", "1", "ENTER", "4", "5", "ENTER", "2", "ENTER"]:
        r.press(k)
    for item in sc.items():
        r.feed(item)
    r.stream_ended()
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in r.saved]
    assert [d["meta"]["task"] for d in docs] == [3]
    assert docs[0]["meta"]["t0_stream_s"] < 0.5


def _joined(first: Script, shift=260.0):
    """first, then a clip of its own with the child somewhere else: 0.3 s standing, the swing and
    a jump. Returns the script and the second the picture jumps at."""
    cut, n = first.t, len(first.frames)
    first.hold(_stand(), 0.3).add(crouch(_stand()))
    first.add(make_fake_try(3, "R", seconds=4.0, idle_before=0.0, idle_after=2.0).points, "jump")
    for frame in first.frames[n:]:
        frame[frame[:, 2] > 0, 0] += shift
    return first, cut


def _play_joined(tmp_path, sc, cuts):
    r = DemoRunner(tmp_path, mode="gesture", source="video")
    for k in ["K", "0", "1", "ENTER", "4", "5", "ENTER", "2", "ENTER"]:
        r.press(k)
    r.video_cuts = list(cuts)
    for item in sc.items():
        r.feed(item)
    r.stream_ended()
    return r


def test_a_joined_video_starts_afresh_where_its_next_clip_begins(tmp_path, guess):
    """scripts.join_child_videos puts a child's clips back to back. Where the next clip begins the
    picture jumps and nobody stood still in between: the hops that were going on end there, and
    the jump of the next clip is found like the jump of a clip played alone."""
    hop, _stand_after = hop_points()
    sc, cut = _joined(Script().hold(_stand(), 0.3).add(hop))  # the first clip ends while hopping

    r = _play_joined(tmp_path / "cut", sc, [cut])
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in r.saved]
    assert [d["meta"]["task"] for d in docs] == [2, 3]
    hops, jump = (d["meta"]["t0_stream_s"] + np.array(d["t"])[[0, -1]] for d in docs)
    assert hops[1] < cut <= jump[0] < sc.marks["jump"]  # no attempt runs across the cut
    assert r.video_cuts == []

    plain = _play_joined(tmp_path / "plain", sc, [])
    tasks = [json.loads(p.read_text(encoding="utf-8"))["meta"]["task"] for p in plain.saved]
    assert tasks != [2, 3]  # played as one clip, the two run into each other


def test_a_movement_that_is_not_recognised_is_skipped_without_a_question(tmp_path, monkeypatch):
    """No page that asks the teacher (Daryn, 2026-12-21): the recording ends as usual."""
    monkeypatch.setattr(DemoRunner, "_judge", lambda self, bout: None)
    r = DemoRunner(tmp_path, mode="gesture")
    to_idle(r)
    r.press("SPACE", 200.0)
    sc = Script().hold(_stand(), 1.5)
    sc.add(make_fake_try(1, "R", seconds=4.0, idle_before=1.0, idle_after=2.0).points)
    for item in sc.items():
        r.feed(item)
    r.press("SPACE", 300.0)
    r.press("Y", 310.0)
    assert r.ctrl.state == "idle" and not r.saved and r.summary["rows"] == []
    assert r.ctrl.message == "No task found in this recording (nothing saved)."
    assert "teacher" not in texts(r).lower() and "Which task" not in texts(r)


def test_a_clip_of_a_joined_video_with_nothing_found_does_not_stop_the_rest(tmp_path, guess):
    sc, cut = _joined(Script().hold(_stand(), 2.0))
    r = _play_joined(tmp_path, sc, [cut])
    assert r.ctrl.state == "idle" and r.video_done == "ended"
    assert [json.loads(p.read_text(encoding="utf-8"))["meta"]["task"] for p in r.saved] == [3]
