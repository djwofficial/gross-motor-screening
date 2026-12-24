"""The label videos (app.evidence, app.label_clips, app.label_screen): one slow-motion video per question
of the result card, with heat on what was measured. Made-up poses and made-up pictures only."""

import warnings

import cv2
import numpy as np
import pytest

from app import evidence as ev
from app import label_clips, label_screen, screen
from app.demo import DemoRunner, _measured, _saved_result
from app.observe import RULES, observe
from common import body25 as b
from common.format import make_fake_try
from features.clues import compute, lifts

NOW = [100.0]
FPS = 30.0


def crouch_jump(leg="L"):
    """Two quiet seconds, a deep knee bend, and the jump of the fake try."""
    tr = make_fake_try(3, leg, idle_before=2.0)
    first = tr.points[0].copy()
    n = 24
    bend = np.repeat(first[None], n, axis=0)
    feet = [*b.LEFT_FOOT, *b.RIGHT_FOOT]
    down = 90 * np.sin(np.pi * np.arange(n) / n)
    above = [i for i in range(25) if i not in feet and i not in (b.L_KNEE, b.R_KNEE)]
    bend[:, above, 1] += down[:, None]
    bend[:, [b.L_KNEE, b.R_KNEE], 1] += 0.4 * down[:, None]
    air = next(e for e in _air(tr.points, tr.t))
    k = int(np.searchsorted(tr.t, air["start_s"])) - 3
    points = np.concatenate([tr.points[:k], bend, tr.points[k:]]).astype(np.float32)
    return points, np.arange(len(points)) / FPS


def _air(points, t):
    from features.clues import timeline

    return [e for e in timeline(3, points, t) if e["state"] == "air"]


def hops(n=5):
    """Standing on the right leg, hopping n times (0.5 s each), then both feet down."""
    one = make_fake_try(1, "R", seconds=4.0)
    lifted, stand = one.points[int(2.0 * FPS)].copy(), one.points[0].copy()
    s = np.arange(int(n * 0.5 * FPS)) / FPS
    hop = np.repeat(lifted[None], len(s), axis=0)
    hop[:, :, 1] -= (50 * np.abs(np.sin(np.pi * s / 0.5)))[:, None]
    points = np.concatenate(
        [np.repeat(lifted[None], 15, axis=0), hop, np.repeat(stand[None], 20, 0)]
    )
    return points.astype(np.float32), np.arange(len(points)) / FPS


def attempt(task):
    if task == 1:
        tr = make_fake_try(1, "R", seconds=5.0)
        return tr.points, tr.t
    return hops() if task == 2 else crouch_jump()


def card(task, points, t):
    return {**compute(task, points, t), **_measured(task, points, t, 1920)}


def videos(task, points, t):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return {e.seen.item: e for e in ev.evidence(task, points, t, card(task, points, t))}


# ---------------------------------------------------------------------- the moment and the heat


@pytest.mark.parametrize("task", [1, 2, 3])
def test_every_question_of_the_card_gets_its_moment_and_its_heat(task):
    points, t = attempt(task)
    found = videos(task, points, t)
    assert list(found) == [r.item for r in RULES[task]]
    answers = {o.item: o for o in observe(task, card(task, points, t))}
    for item, e in found.items():
        assert e.seen == answers[item]  # the video never says something else than the card
        assert 0 <= e.start_s < e.end_s <= t[-1] + 1e-9 and e.about if e.glows else True
        for values in [g.heat for g in e.glows] + ([e.gauge] if e.gauge is not None else []):
            assert values.shape == t.shape and np.isfinite(values).all()
            assert values.min() >= 0 and values.max() <= 1
        assert e.said is None or len(e.said) == len(t)
        if e.seen.answer is None:
            assert not e.glows and e.gauge is None  # nothing was measured, so nothing glows


def test_the_last_number_of_a_video_is_the_number_on_the_card():
    points, t = attempt(1)
    e = videos(1, points, t)["1.1"]
    assert e.said[-1] == f"{e.seen.value:.1f} s" and e.seen.answer
    assert e.gauge.max() >= e.tick  # past the mark: YES
    short = make_fake_try(1, "R", seconds=2.0)
    e = videos(1, short.points, short.t)["1.1"]
    assert not e.seen.answer and e.gauge.max() < e.tick
    points, t = attempt(2)
    e = videos(2, points, t)["2.1"]
    assert e.said[-1] == f"{e.seen.value:.0f} hops" and len(e.places) == e.seen.value


def test_the_raised_leg_glows_and_only_while_it_is_up():
    points, t = attempt(1)
    s0, s1, foot = lifts(points, t)[0]
    e = videos(1, points, t)["1.1"]
    ankle = {"R": b.R_ANKLE, "L": b.L_ANKLE}[foot]
    assert all(ankle in g.joints for g in e.glows)
    heat = np.max([g.heat for g in e.glows], axis=0)
    assert heat[t < s0].max() == 0 and heat[t > s1 + 0.05].max() == 0
    assert np.all(np.diff(heat[(t > s0) & (t < s1)]) > 0)  # the longer, the hotter


def test_the_knees_glow_before_the_jump_and_not_in_the_air():
    points, t = crouch_jump()
    e = videos(3, points, t)["3.1a"]
    assert e.seen.answer
    off = _air(points, t)[0]["start_s"]
    knees = [g for g in e.glows if g.joints in ((b.R_KNEE,), (b.L_KNEE,))]
    assert len(knees) == 2
    for g in knees:
        assert g.heat[(t > off - 0.7) & (t < off)].max() > 0.4
        assert g.heat[t > off + 0.05].max() == 0
    assert e.start_s < off < e.end_s


def test_the_feet_of_a_jump_get_a_time_strip_and_the_jumps_a_ghost():
    points, t = crouch_jump()
    found = videos(3, points, t)
    flight = _air(points, t)[0]
    for item, moment in (("3.3", flight["start_s"]), ("3.4", flight["end_s"])):
        e = found[item]
        assert [lane.name for lane in e.lanes] == ["Right", "Left"] and e.gauge is None
        assert e.start_s < e.gap[0] <= e.gap[1] < e.end_s and abs(e.gap[1] - moment) < 0.3
        for lane in e.lanes:  # on the floor before the take-off, and again after the landing
            changes = np.flatnonzero(np.diff(lane.on.astype(int)))
            assert len(changes) == 1 and bool(lane.on[0]) == (item == "3.3")
    e = found["3.8"]
    (air,) = e.lanes
    in_air = t[air.on]
    assert flight["start_s"] <= in_air[0] and in_air[-1] <= flight["end_s"] + 1e-6
    (ghost,) = e.ghosts  # the highest moment of the one jump, with its number
    assert ghost.name == "1" and air.on[ghost.frame] and ghost.joints is None
    knees = found["3.1a"]
    (level,) = knees.levels  # the hips against where they were while standing
    assert knees.ghosts[0].frame == level.frame and t[level.frame] < flight["start_s"]
    hips = points[:, [b.R_HIP, b.L_HIP], 1].mean(axis=1)
    assert hips[level.frame] < hips[int(np.argmax(knees.gauge))]  # y grows downwards: they sank


def test_the_heat_does_not_depend_on_the_size_or_the_place_on_the_picture():
    for task in (1, 2, 3):
        points, t = attempt(task)
        other = points.copy()
        other[..., :2] = other[..., :2] * 0.6 + np.array([40, 25], np.float32)
        here, there = videos(task, points, t), videos(task, other, t)
        for item, e in here.items():
            assert there[item].start_s == pytest.approx(e.start_s, abs=0.05), item
            for g, h in zip(e.glows, there[item].glows, strict=True):
                assert np.mean(np.abs(g.heat - h.heat)) < 0.02, item  # an event may shift a frame


def test_a_try_without_a_body_shows_the_whole_try_without_heat():
    t = np.arange(30) / FPS
    empty = np.zeros((30, 25, 3), np.float32)
    for task in (1, 2, 3):
        found = ev.evidence(task, empty, t, {})
        assert [e.seen.item for e in found] == [r.item for r in RULES[task]]
        assert all(not e.glows and (e.start_s, e.end_s) == (0.0, t[-1]) for e in found)
        clip = label_clips.Clip(found[0], empty, t, None, (200, 240))
        assert clip.draw(0, None).shape == (240, 200, 3)


# ---------------------------------------------------------------------- the pictures


def clip_of(task, item, size=(300, 360)):
    points, t = attempt(task)
    return label_clips.Clip(videos(task, points, t)[item], points, t, ev.Body(points, t), size)


def test_a_clip_holds_only_real_frames_of_its_moment():
    clip = clip_of(3, "3.1a")
    label_clips.fill([clip], len(clip.t), None, lambda: False)
    assert clip.ready and len(clip.pictures) == len(clip.index) == len(set(clip.index))
    assert all(p.shape == (360, 300, 3) for p in clip.pictures)
    seconds = clip.t[clip.index]
    assert seconds[0] >= clip.ev.start_s - 1e-6 and seconds[-1] <= clip.ev.end_s + 1e-6
    assert np.allclose(clip.times, seconds - seconds[0])


def test_the_picture_is_mirrored_and_the_heat_is_on_the_joint():
    clip = clip_of(1, "1.1")
    glow = clip.ev.glows[0]  # the line along the raised leg
    warm = int(np.argmax(glow.heat[clip.index]))
    i, foot = clip.index[warm], glow.joints[1]
    x, y = clip.place(clip.body.xy[i, foot])
    heat = label_clips.Heat(*clip.size, 3.0)
    clip._part(heat, glow, i)
    assert (
        heat.value[int(y), int(x)] >= 0.9 * 255 * glow.heat[i] > 100
        and heat.cover[int(y), int(x)] > 200
    )
    right, left = clip.place(clip.body.xy[i, [b.R_SHOULDER, b.L_SHOULDER]])[:, 0]
    raw = clip.body.xy[i, [b.R_SHOULDER, b.L_SHOULDER], 0]
    assert (right < left) != (raw[0] < raw[1])  # as in a mirror
    picture = clip.draw(warm, None)
    cold = clip.draw(0, None)
    assert picture[int(y), int(x)].astype(int).sum() > cold[int(y), int(x)].astype(int).sum() + 100


def test_the_heat_colours_get_lighter_all_the_way():
    table = label_clips.heat_colours().astype(float)
    light = table @ (0.0722, 0.7152, 0.2126)
    assert light[-1] > 200 and np.all(np.diff(light) > -1.0) and light[128] > light[0] + 40


def write_video(path, frames):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, frames[0].shape[1::-1])
    for f in frames:
        out.write(f)
    out.release()


def test_the_camera_picture_is_used_when_there_is_one(tmp_path):
    clip, plain = clip_of(3, "3.8"), clip_of(3, "3.8")
    n = len(clip.t)
    write_video(tmp_path / "green.mp4", [np.full((1080, 1920, 3), (40, 200, 40), np.uint8)] * n)
    label_clips.fill([clip], n, tmp_path / "green.mp4", lambda: False)
    middle = clip.pictures[0][100:250].reshape(-1, 3).astype(float).mean(axis=0)
    assert clip.ready and middle[1] > 1.5 * middle[0]  # the green room is there
    write_video(tmp_path / "black.mp4", [np.zeros((1080, 1920, 3), np.uint8)] * n)
    label_clips.fill([plain], n, tmp_path / "black.mp4", lambda: False)
    figure = clip_of(3, "3.8")
    label_clips.fill([figure], n, None, lambda: False)
    assert all(np.array_equal(p, q) for p, q in zip(plain.pictures, figure.pictures, strict=True))


def test_no_side_of_the_video_stays_empty_beside_the_camera_picture():
    clip = clip_of(3, "3.8")
    wide = clip.size[0] / clip.scale
    clip.x0 = -300.0
    clip.fit(int(wide) + 500)
    assert clip.x0 == 0
    clip.x0 = 1e4
    clip.fit(int(wide) + 500)
    assert clip.x0 + wide == pytest.approx(int(wide) + 500)
    clip.fit(100)  # a narrow picture stands in the middle
    assert clip.x0 + wide / 2 == pytest.approx(50)


# ---------------------------------------------------------------------- the screen


@pytest.fixture
def runner(tmp_path, monkeypatch):
    NOW[0] = 100.0
    monkeypatch.setattr(screen, "_clock", lambda: NOW[0])
    r = DemoRunner(tmp_path, mode="gesture", clock=lambda: NOW[0])
    for key in [*"T01", "ENTER", "4", "5", "ENTER", "2", "ENTER", "ENTER"]:
        r.press(key)
        NOW[0] += 1
    yield r
    r.close()


def save(r, task):
    from common.format import Try

    points, t = attempt(task)
    tr = Try(points=points, t=t, meta={"t0_stream_s": 0.0, "width": 1920, "height": 1080})
    raw = np.zeros((tr.n_frames, 26, 3), np.float32)
    return r._write_try({"tr": tr, "raw26": raw, "guess": (task, "R", 0.9)}, task, "R", False, None)


def press(r, key):
    NOW[0] += 1
    r.press(key)


def draw(r, ready=True):
    if ready and r.label_view is not None:
        r.label_view.attempt.wait()
    return screen.render(r, "camera", show_score=True)


def labels(r):
    return [b.label for b in screen.buttons(r)]


def test_g_shows_every_question_of_the_newest_attempt_with_its_answer(runner):
    assert "Label videos" not in labels(runner)
    press(runner, "G")
    assert runner.label_view is None and "No saved attempt" in runner.ctrl.message
    save(runner, 1)
    path = save(runner, 3)
    assert "Label videos" in labels(runner)
    press(runner, "G")
    texts = draw(runner).texts
    result = _saved_result(path, -1, 3, "R")
    for o in observe(3, {**result["clues"], **result}):
        assert o.question in texts
    assert "TASK 3" in texts and screen.SCORE_NAMES[result["score"]].upper() in texts
    assert "YES" in texts and "LABEL VIDEOS · 2 OF 2" in labels(runner)
    press(runner, "A")
    assert "TASK 1" in draw(runner).texts and "Foot up for 3 s or more" in draw(runner).texts
    press(runner, "G")
    assert runner.label_view is None and runner.ctrl.state == "idle"


def test_they_play_slowly_over_and_over_until_paused(runner):
    save(runner, 3)
    press(runner, "G")
    draw(runner)
    view = runner.label_view
    clip = view.attempt.clips[0]
    assert view.speed_of(clip) < 0.5  # about a second of movement in about four
    seen = []
    for _ in range(300):
        NOW[0] += 1 / 30
        draw(runner)
        seen.append(view.picture_of(clip))
    assert set(seen) == set(range(len(clip.index)))  # every picture, no other
    assert sum(b < a for a, b in zip(seen, seen[1:], strict=False)) >= 1  # it started again
    press(runner, "SPACE")
    draw(runner)
    still = view.picture_of(clip)
    NOW[0] += 1.234
    draw(runner)
    assert view.picture_of(clip) == still and "Play" in labels(runner)
    press(runner, "S")
    press(runner, "S")
    assert "Real speed" in labels(runner) and view.speed_of(clip) == 1.0


def test_one_video_big_by_key_and_by_click_and_back(runner):
    save(runner, 3)
    press(runner, "G")
    draw(runner)
    view = runner.label_view
    press(runner, "6")
    texts = draw(runner).texts
    assert view.big == 5 and any(x.startswith("Both feet glow") for x in texts)
    assert "VIDEO 6 OF 6" in labels(runner)
    assert view.attempt.large[1].size == label_screen.stage()[2:]
    press(runner, "D")
    assert view.big == 0  # round and round
    press(runner, "D")
    assert view.big == 1
    press(runner, "ESC")
    assert view.big is None and runner.label_view is view

    clicks = []
    mouse = screen._mouse_handler(runner, clicks, cv2)

    def click(box):
        x, y = box[0] + box[2] // 2, box[1] + box[3] // 2
        mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        mouse(cv2.EVENT_LBUTTONUP, x, y, 0, None)
        assert len(clicks) == 1
        screen._dispatch_click(runner, clicks.pop())

    click(label_screen.grid(6)[2])
    assert view.big == 2
    click(label_screen._list_rows(6)[4])  # the list next to the big video
    assert view.big == 4
    click(label_screen.stage())
    assert view.big is None
    mouse(cv2.EVENT_RBUTTONUP, 300, 300, 0, None)
    assert not clicks  # nobody is picked or unpicked behind the videos


@pytest.mark.parametrize("size", [(1280, 720), (1504, 944), (1920, 1080)])
@pytest.mark.parametrize("n", [4, 5, 6])
def test_the_videos_fill_the_window_without_touching(size, n):
    old = screen.W, screen.H
    screen.set_size(*size)
    try:
        boxes = label_screen.grid(n)
        assert len(boxes) == n
        for i, (x, y, w, h) in enumerate(boxes):
            assert x >= screen.PAD and x + w <= screen.VW - screen.PAD
            assert y >= 60 and y + h <= screen.BAR_Y and w >= 220 and h >= 240
            for x2, y2, w2, h2 in boxes[i + 1 :]:
                assert x + w < x2 or x2 + w2 < x or y + h < y2 or y2 + h2 < y
        rows = label_screen._list_rows(n)
        assert rows[-1][1] + rows[-1][3] <= screen.BAR_Y
    finally:
        screen.set_size(*old)


def test_w_and_g_switch_between_the_replay_and_the_label_videos(runner):
    save(runner, 1)
    save(runner, 2)
    press(runner, "W")
    press(runner, "A")
    assert "Label videos" in labels(runner)
    press(runner, "G")
    assert runner.replay is None and runner.label_view.index == 0
    press(runner, "W")
    assert runner.label_view is None and runner.replay.index == 0


def test_a_key_of_the_main_window_closes_them_and_does_its_work(runner):
    save(runner, 1)
    press(runner, "G")
    press(runner, "X")  # means nothing
    assert runner.label_view is not None
    press(runner, "N")
    assert runner.label_view is None and runner.ctrl.state == "setup"


def test_the_popup_of_a_saved_attempt_opens_them(runner):
    path = save(runner, 1)
    save(runner, 2)
    screen._dispatch_click(runner, ("POPUP_LABELS", str(path)))
    assert runner.label_view.path == path


def test_testing_mode_never_shows_them(runner):
    save(runner, 1)
    press(runner, "G")
    draw(runner)
    texts = " ".join(screen.render(runner, "camera", show_score=False).texts)
    assert "Foot up for 3 s" not in texts and "PERFECT" not in texts and "GOOD" not in texts


def test_a_broken_file_is_said_and_can_be_closed(runner):
    path = save(runner, 1)
    path.write_text("{", encoding="utf-8")
    press(runner, "G")
    assert any(x.startswith("Cannot show") for x in draw(runner).texts)
    press(runner, "3")
    press(runner, "D")
    press(runner, "G")
    assert runner.label_view is None


def test_they_are_made_again_for_a_window_of_another_shape(runner):
    save(runner, 1)
    press(runner, "G")
    draw(runner)
    old = screen.W, screen.H
    screen.set_size(1920, 1080)
    try:
        screen.render(runner, "camera", show_score=True)
        draw(runner)
        sizes = [c.size for c in runner.label_view.attempt.clips]
        assert sizes == [box[2:] for box in label_screen.grid(4)]
    finally:
        screen.set_size(*old)


# ---------------------------------------------------------------------- which picture may be shown


def test_the_saved_video_is_only_opened_with_consent_and_when_it_is_complete(tmp_path):
    def found(consent, wait=0.0):
        return label_screen._saved_video(tmp_path / "T01.json", consent, lambda: False, wait)

    folder = tmp_path / "T01"
    folder.mkdir()
    (folder / "raw.mp4").write_bytes(b"x")
    assert found(3) is None  # still being written
    (folder / "ui.mp4").write_bytes(b"x")  # the next file has begun, so raw.mp4 is complete
    assert found(3) == folder / "raw.mp4"
    assert found(2) is None and found(1) is None and found(None) is None
    (folder / "raw.mp4").unlink()
    (folder / "summary.txt").write_text("done", encoding="utf-8")
    assert found(3, wait=60) is None  # everything is written and there is no video: no waiting


def test_the_label_videos_wait_for_a_video_that_is_still_being_written(tmp_path):
    import threading

    folder = tmp_path / "T01"
    folder.mkdir()

    def write():
        (folder / "raw.mp4").write_bytes(b"x")
        (folder / "ui.mp4").write_bytes(b"x")

    late = threading.Timer(0.2, write)
    late.start()
    found = label_screen._saved_video(tmp_path / "T01.json", 3, lambda: False, 30.0)
    late.join()
    assert found == folder / "raw.mp4"


def test_consent_level_2_never_reads_a_video(runner, monkeypatch):
    path = save(runner, 1)
    folder = path.with_suffix("")
    folder.mkdir(exist_ok=True)
    (folder / "raw.mp4").write_bytes(b"x")
    (folder / "summary.txt").write_text("done", encoding="utf-8")

    def never(*_args):
        raise AssertionError("a video was opened")

    monkeypatch.setattr(cv2, "VideoCapture", never)
    press(runner, "G")
    draw(runner)
    assert runner.label_view.attempt.error is None
    assert all(c.ready for c in runner.label_view.attempt.clips)


# ---------------------------------------------------------------------- when they open by themselves


def recording(r, tasks):
    """What _finish_recording leaves behind: the cards in the queue and the summary."""
    rows = []
    for task in tasks:
        path = save(r, task)
        row = _saved_result(path, len(r.presentation_results), task, "R")
        r.presentation_results.append(row)
        rows.append(row)
    r.summary = {"rows": rows, "since": r.now, "until": r.now + 6.0}
    return rows


def play_until_over(r, seconds, step=0.5):
    """The window loop: draw, then look whether the label videos should open."""
    for _ in range(int(seconds / step)):
        NOW[0] += step
        draw(r, ready=False)
        screen._open_label_videos(r, NOW[0])
        if r.label_view is not None:
            return True
    return False


def test_they_open_once_after_the_cards_and_the_summary(runner):
    draw(runner)
    rows = recording(runner, [1, 3])
    cards = 2 * screen.BOX_SHOW_S
    assert not play_until_over(runner, cards + 4)  # the cards, then the summary for six seconds
    assert play_until_over(runner, 8)
    assert str(runner.label_view.path) == rows[0]["saved_path"]  # the first attempt first
    assert "Later" in labels(runner)
    press(runner, "G")
    assert runner.label_view is None
    assert not play_until_over(runner, 20)  # closed is closed


def test_they_stay_away_when_nothing_was_saved_or_somebody_reads_something_else(runner):
    draw(runner)
    runner.summary = {"rows": [], "since": 0.0, "until": 6.0}
    assert not play_until_over(runner, 12)
    recording(runner, [1])
    assert not play_until_over(runner, screen.BOX_SHOW_S + 1)
    press(runner, "W")  # the operator opened the replay during the summary
    assert not play_until_over(runner, 10)
    press(runner, "W")
    assert runner.replay is None and not play_until_over(runner, 10)
    recording(runner, [2])
    runner.ctrl.hide_ui = True
    assert not play_until_over(runner, 30)


def test_an_open_hand_still_starts_the_next_recording(runner, monkeypatch):
    from tests.test_gesture_flow import Script, _stand, raised

    save(runner, 1)
    press(runner, "G")
    done = []
    monkeypatch.setattr(runner, "_attempt_done", lambda bout, recorded: done.append(recorded))
    script = Script().hold(_stand(), 1.0)
    script.add(make_fake_try(1, "R", seconds=3.0, idle_before=1.0, idle_after=2.0).points)
    for item in script.items():
        runner.feed(item)
    assert runner.label_view is not None and not done  # moving in front of them is no attempt
    for t, *rest in Script().hold(_stand(), 0.5).hold(raised(_stand()), 1.2).items():
        runner.feed((script.t + t, *rest))
        if runner.ctrl.state == "countdown":
            break
        if runner.gesture.progress > 0.5:
            assert "Hold to start" in draw(runner, ready=False).texts  # the ring over the videos
    assert runner.ctrl.state == "countdown" and runner.label_view is None


def test_a_loaded_video_and_the_other_modes_detect_nothing_meanwhile(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "_clock", lambda: NOW[0])
    r = DemoRunner(tmp_path, mode="manual", clock=lambda: NOW[0])
    for key in [*"T01", "ENTER", "4", "5", "ENTER", "2", "ENTER", "ENTER"]:
        press(r, key)
    save(r, 1)
    press(r, "G")
    r.feed((0.0, np.zeros((0, 26, 2)), np.zeros((0, 26)), None))
    assert len(r.hist) == 0 and screen._camera_unseen(r, False)  # the camera rests
    r.close()


def test_they_never_get_into_the_video_of_a_try(runner):
    save(runner, 1)
    press(runner, "G")
    caught = []
    runner.capture_ui = lambda *a, **k: caught.append(1)
    screen._capture_window_frame(runner, draw(runner).img, NOW[0])
    assert not caught
