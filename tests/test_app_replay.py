"""Replay of saved attempts inside the window (app.replay); synthetic poses only."""

import json

import cv2
import numpy as np
import pytest

from app import replay as rp
from app import screen
from app.demo import DemoRunner
from common.format import make_fake_try

NOW = [100.0]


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


def save(r, task, leg="L"):
    tr = make_fake_try(task, leg)
    tr.meta["t0_stream_s"] = 0.0
    raw = np.zeros((tr.n_frames, 26, 3), np.float32)
    return r._write_try({"tr": tr, "raw26": raw, "guess": (task, leg, 0.9)}, task, leg, False, None)


def press(r, key):
    NOW[0] += 1
    r.press(key)


def draw(r):
    return screen.render(r, "camera", show_score=True)


def labels(r):
    return [b.label for b in screen.buttons(r)]


def test_w_replays_the_newest_saved_attempt(runner):
    assert "Replay" not in labels(runner)
    press(runner, "W")
    assert runner.replay is None and "No saved attempt" in runner.ctrl.message
    save(runner, 1)
    save(runner, 3)
    assert "Replay" in labels(runner)
    press(runner, "W")
    texts = draw(runner).texts
    assert "REPLAY · 2 OF 2" in labels(runner) and "TASK 3" in texts and "Jump size" in texts
    press(runner, "A")
    assert "TASK 1" in draw(runner).texts
    press(runner, "A")  # already at the first one
    assert runner.replay.index == 0
    press(runner, "W")
    assert runner.replay is None and runner.ctrl.state == "idle"


def test_it_plays_at_the_chosen_speed_pauses_and_stops_at_the_end(runner):
    save(runner, 1)
    press(runner, "W")
    draw(runner)
    NOW[0] += 1.0
    draw(runner)
    r = runner.replay
    assert r.pos == pytest.approx(1.0)
    runner.press("S")
    NOW[0] += 1.0
    draw(runner)
    assert r.pos == pytest.approx(1.5)
    runner.press("SPACE")
    NOW[0] += 5.0
    draw(runner)
    assert r.pos == pytest.approx(1.5) and not r.playing
    r.seek(1.0)
    assert "Play again" in labels(runner)
    runner.press("SPACE")
    assert r.playing and r.pos == 0.0
    NOW[0] += 1000
    draw(runner)
    assert r.pos == r.duration and not r.playing
    assert r.frame_index() == r.tr.n_frames - 1


def test_the_figure_moves_with_the_time(runner):
    save(runner, 3)
    press(runner, "W")
    (x, y, w, h), _, _ = rp._geometry()
    first = draw(runner).img[y : y + h, x : x + w].copy()
    runner.replay.seek(0.5)
    assert not np.array_equal(first, draw(runner).img[y : y + h, x : x + w])


def test_no_frame_is_used_while_a_replay_is_open(runner):
    save(runner, 1)
    press(runner, "W")
    tr = make_fake_try(1)
    kp = np.zeros((1, 26, 2), np.float32)
    runner.feed((float(tr.t[0]) + 50.0, kp, np.zeros((1, 26), np.float32), None))
    assert not runner.pre and runner.ctrl.state == "idle"
    for key in ("SPACE", "N", "O", "1"):  # none of them reaches the normal window
        press(runner, key)
    assert runner.ctrl.state == "idle" and runner.ctrl.child == "T01"
    assert not runner.load_video_requested


def test_only_the_tries_of_the_child_on_screen(runner):
    save(runner, 1)
    press(runner, "N")
    assert runner.replay_paths() == []
    for key in [*"T02", "ENTER", "4", "5", "ENTER", "2", "ENTER", "ENTER"]:
        press(runner, key)
    assert runner.ctrl.state == "idle" and runner.replay_paths() == []


def test_it_waits_for_the_result_cards(runner):
    path = save(runner, 1)
    from app.demo import _saved_result

    runner.presentation_results.append(_saved_result(path, 0, 1, "L"))
    draw(runner)
    press(runner, "W")
    assert runner.replay is None and "result cards" in runner.ctrl.message
    assert "Replay" not in labels(runner)
    NOW[0] += screen.BOX_SHOW_S + 1
    draw(runner)
    press(runner, "W")
    assert runner.replay is not None


def test_clicks_open_a_saved_row_as_a_popup_then_replay_and_seek(runner):
    from app.demo import _saved_result

    first, second = save(runner, 1), save(runner, 2)
    for k, (p, task) in enumerate(((first, 1), (second, 2))):
        runner.presentation_results.append(_saved_result(p, k, task, "L"))
    for _ in range(3):
        draw(runner)
        NOW[0] += screen.BOX_SHOW_S + 1
    draw(runner)
    rects = screen._anim(runner).row_rects
    assert [r[4]["saved_path"] for r in rects] == [str(second), str(first)]
    clicks = []
    mouse = screen._mouse_handler(runner, clicks, cv2)

    def click(x, y):
        mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        mouse(cv2.EVENT_LBUTTONUP, x, y, 0, None)
        while clicks:
            screen._dispatch_click(runner, clicks.pop(0))

    click(rects[1][0] + 5, rects[1][1] + 5)  # the older row: its card pops up again
    a = screen._anim(runner)
    assert a.popup is not None and a.popup["saved_path"] == str(first)
    NOW[0] += 1
    texts = draw(runner).texts
    assert "TASK 1" in texts and "REPLAY" in texts and "CLOSE" in texts
    bx, by, bw, bh, key = a.popup_buttons[0]
    assert key[0] == "POPUP_REPLAY"
    click(bx + 5, by + 5)  # REPLAY on the popup plays that attempt
    assert a.popup is None and runner.replay is not None and runner.replay.index == 0
    _, (tx, ty, tw, th), _ = rp._geometry()
    click(tx + tw // 2, ty + th // 2)
    assert runner.replay.pos == pytest.approx(runner.replay.duration / 2, rel=0.02)
    click(tx + 20, ty - 200)  # a click on the figure does nothing
    assert runner.replay is not None and not clicks


def test_a_popup_closes_on_a_click_beside_it(runner):
    from app.demo import _saved_result

    path = save(runner, 2)
    runner.presentation_results.append(_saved_result(path, 0, 2, "L"))
    draw(runner)
    NOW[0] += screen.BOX_SHOW_S + 1
    draw(runner)
    rects = screen._anim(runner).row_rects
    clicks = []
    mouse = screen._mouse_handler(runner, clicks, cv2)

    def click(x, y):
        mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        mouse(cv2.EVENT_LBUTTONUP, x, y, 0, None)
        while clicks:
            screen._dispatch_click(runner, clicks.pop(0))

    click(rects[0][0] + 5, rects[0][1] + 5)
    a = screen._anim(runner)
    assert a.popup is not None
    NOW[0] += 1
    draw(runner)
    px, py, pw, ph = a.popup_rect
    click(int(px + pw / 2), int(py + ph / 2))  # a click on the card keeps it open
    assert a.popup is not None
    click(screen.VX + 40, screen.VY + screen.VH // 2)  # a click beside it closes it, picks nobody
    assert a.popup is None and runner.replay is None


def test_the_camera_picture_only_with_consent_3(runner):
    path = save(runner, 1)
    folder = path.with_suffix("")
    folder.mkdir(exist_ok=True)
    tr = make_fake_try(1)
    out = cv2.VideoWriter(str(folder / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for k in range(tr.n_frames):
        out.write(np.full((180, 320, 3), 40 + 150 * k // tr.n_frames, np.uint8))
    out.release()
    assert rp.Replay([path]).picture() is None  # consent 2: never
    d = json.loads(path.read_text())
    d["meta"]["consent_level"] = 3
    path.write_text(json.dumps(d))
    r = rp.Replay([path])
    start = r.picture().mean()
    r.seek(1.0)
    end = r.picture().mean()
    r.seek(0.0)
    assert end > start + 100 and abs(r.picture().mean() - start) < 5
    r.close()


def test_a_file_that_cannot_be_read_says_so(runner):
    path = save(runner, 1)
    path.write_text("{")
    press(runner, "W")
    assert any("Cannot open" in t for t in draw(runner).texts)
    press(runner, "W")
    assert runner.replay is None


def test_an_attempt_that_was_not_recorded_opens_again_without_a_replay(runner):
    """Before 2026-12-23 only saved rows could be clicked (Daryn: every row should open)."""
    from app.demo import _saved_result

    result = {**_saved_result(save(runner, 1), 0, 1, "L"), "saved_path": None, "recorded": False}
    runner.saved.clear()
    runner.presentation_results.append(result)
    draw(runner)
    NOW[0] += screen.BOX_SHOW_S + 1
    texts = draw(runner).texts
    assert "DETECTED · NOT RECORDED" in texts and "CLICK TO OPEN" in texts
    (row,) = screen._anim(runner).row_rects
    x, y = row[0] + 5, row[1] + 5
    key = screen._mouse_handler(runner, clicks := [], cv2)
    key(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
    key(cv2.EVENT_LBUTTONUP, x, y, 0, None)
    screen._dispatch_click(runner, clicks.pop())
    a = screen._anim(runner)
    assert a.popup is not None
    NOW[0] += 2
    texts = draw(runner).texts
    assert "TASK 1" in texts and "Foot up for 3 s or more" in texts and "Not recorded" in texts
    assert [b[4][0] for b in a.popup_buttons] == ["POPUP_CLOSE"]
    runner.ctrl.state = "recording"  # the card would cover the child
    assert "CLICK TO OPEN" not in draw(runner).texts
    assert a.popup is None and screen._row_hit(runner, x, y) is None
