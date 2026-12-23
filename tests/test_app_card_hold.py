"""A click on the visible result card holds it; another click lets it fly on. Daryn, 2026-12-21."""

import cv2
import numpy as np
import pytest

from app import screen
from app.demo import DemoRunner, _saved_result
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


def draw(r):
    return screen.render(r, "camera", show_score=True)


def clicker(r):
    clicks = []
    mouse = screen._mouse_handler(r, clicks, cv2)

    def click(x, y):
        mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        mouse(cv2.EVENT_LBUTTONUP, x, y, 0, None)
        while clicks:
            screen._dispatch_click(r, clicks.pop(0))

    return click


def test_a_click_on_the_card_holds_it_until_the_next_click(runner):
    path = save(runner, 1)
    runner.presentation_results.append(_saved_result(path, 0, 1, "L"))
    draw(runner)
    NOW[0] += screen.STATS_START_S + 1  # the card is open and shows its rows
    texts = draw(runner).texts
    assert "CLICK THE CARD TO HOLD IT" in texts
    a = screen._anim(runner)
    click = clicker(runner)
    bx, by, bw, bh = a.card_rect
    click(int(bx + bw / 2), int(by + bh / 2))
    assert a.hold
    NOW[0] += screen.BOX_SHOW_S + 5  # far past its normal time: the held card stays
    texts = draw(runner).texts
    assert a.active_result is not None and "HELD" in texts and not a.history
    NOW[0] += 1
    draw(runner)
    click(int(bx + bw / 2), int(by + bh / 2))  # the next click lets it fly to the sidebar
    assert not a.hold
    NOW[0] += screen.BOX_SHOW_S + 1
    draw(runner)
    assert a.active_result is None and len(a.history) == 1


def test_the_hold_does_not_reach_testing_mode(runner):
    path = save(runner, 1)
    runner.presentation_results.append(_saved_result(path, 0, 1, "L"))
    screen.render(runner, "camera", show_score=False)
    NOW[0] += 2
    texts = screen.render(runner, "camera", show_score=False).texts
    assert not any("HOLD" in t or "HELD" in t for t in texts)
    assert screen._anim(runner).card_rect is None
