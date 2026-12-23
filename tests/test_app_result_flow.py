"""Presentation timing, measured statistics, and startup; synthetic poses only."""

import csv
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app import screen, ui
from app.demo import DemoRunner
from app.observe import KNEE_BEND, RULES, STOPPED
from app.session import save_try_bundle
from common.format import make_fake_try
from live.pose import FakePoseStream


@pytest.fixture
def scene(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(screen, "_clock", lambda: now[0])
    runner = DemoRunner(tmp_path, mode="gesture")
    for key in [*"T01", "ENTER", "4", "5", "ENTER", "2", "ENTER", "ENTER"]:
        runner.press(key)
    runner.last_points = make_fake_try(1).points[0]
    return runner, now


def result(task=1, score=2, check=False):
    clues = {
        "duration_s": 6.0,
        "one_foot_s": 3.2,
        "wobble_s": 0.4,
        "touchdowns": 1.0,
        "hops": 6.0,
        "longest_pause_s": 0.7,
        "air_s": 0.31,
        "jump_size": 0.84,
    }
    return {
        "task": task,
        "score": score,
        "check": check,
        "confidence": 0.5496 if check else 0.88,
        "proba": (0.138, 0.3124, 0.5496)
        if check
        else tuple(0.88 if i == score else 0.06 for i in range(3)),
        "task_confidence": 0.99,
        "duration_s": 6.0,
        "clues": clues,
        "foot_touched": 0.6,  # app.stops, next to the clues: a chance under 70% is a "?"
        "foot_up_s": 3.2,  # app.one_leg, the same
        "foot_downs": 1.0,
        "recorded": True,
        "bout": object(),
        "reasons": "Unrelated text 999.0 s",
    }


def shown(runner):
    return screen.render(runner, "camera", show_score=True).texts


@pytest.mark.parametrize(
    "score,check,words",
    [
        (0, False, ["BAD"]),
        (1, False, ["GOOD"]),
        (2, False, ["PERFECT"]),
        (2, True, ["PERFECT"]),
    ],
)
def test_verdict_stays_visible_above_measured_stats(scene, score, check, words):
    runner, now = scene
    runner.presentation_results.append(result(score=score, check=check))
    shown(runner)
    now[0] += 1.0
    hero = shown(runner)
    assert set(words) <= set(hero)
    assert "Foot up for 3 s or more" not in hero
    assert not any("teacher" in x.lower() for x in hero)
    now[0] += 1.2
    stats = shown(runner)
    assert set(words) <= set(stats)
    assert {
        "Foot up for 3 s or more",
        "3.2 s",
        "YES",
        "Confidence rate  54,96%  !" if check else "Confidence rate  88,00%",
        "Raised foot touched the floor",
        "1 time",
    } <= set(stats)
    assert "99%" not in stats and "999.0 s" not in stats
    assert not any("Try #" in text for text in stats)


@pytest.mark.parametrize(
    "task,expected",
    [
        (2, {"3 or more hops", "6 hops", "YES"}),
        (3, {"Time in the air", "0.31 s", "Jump size", "0.84 torso lengths"}),
    ],
)
def test_stats_are_specific_to_the_task(scene, task, expected):
    runner, now = scene
    unsure = {STOPPED: 0.4, KNEE_BEND: 0.6}
    runner.presentation_results.append(result(task=task) | unsure)
    shown(runner)
    now[0] += screen.STATS_START_S + 1.5
    texts = shown(runner)
    assert expected <= set(texts)
    assert {rule.question for rule in RULES[task]} <= set(texts)  # every question of the sheet
    assert not {"Wobble", "Movement length", "Longest pause", "WHAT THE APP SAW"} & set(texts)
    assert "Not measured" in texts  # task 2: arms and free leg; task 3: clues this result lacks
    assert screen.UNSURE_NOTE in texts


@pytest.mark.parametrize(
    "task,clue,value,text,answer",
    [
        (1, "foot_up_s", 2.9, "2.9 s", False),
        (1, "foot_up_s", 3.0, "3.0 s", True),
        (1, "foot_downs", 0.0, "0 times", False),
        (1, "foot_downs", 1.0, "1 time", True),
        (2, "hops", 2.0, "2 hops", False),
        (2, "hops", 3.0, "3 hops", True),
        (1, "foot_up_s", None, "Not available", None),
    ],
)
def test_answers_follow_the_measurement(task, clue, value, text, answer):
    row = result(task=task)
    (row if clue in row else row["clues"])[clue] = value
    assert (text, answer) in [(s.text(), s.answer) for s in screen._result_stats(row)]


@pytest.mark.parametrize(
    "confidence,percent,check,score_text",
    [
        (0.5496, "54,96%", True, "2 Perfect"),
        (0.55, "55,00%", False, "2 Perfect"),
        (0.54999, "<55,00%", True, "2 Perfect"),
        (0.0, "", True, "Model unavailable"),
    ],
)
def test_demo_prediction_and_review_agree_in_gui_and_export(
    scene, confidence, percent, check, score_text
):
    runner, now = scene
    row = result(check=check)
    row["confidence"] = confidence
    row["proba"] = (
        ((1 - confidence) / 2, (1 - confidence) / 2, confidence) if confidence else (0, 0, 0)
    )
    runner.presentation_results.append(row)
    shown(runner)
    now[0] += 2.2
    texts = shown(runner)
    review = check and bool(confidence)
    warning = "  !" if review else ""
    if percent:
        assert {
            "PERFECT",
            "Confidence rate  " + percent + warning,
            "Perfect",
            "Good",
            "Bad",
        } <= set(texts)
    else:
        assert "MODEL UNAVAILABLE" in texts and "Perfect" not in texts
    assert not any("teacher" in x.lower() for x in texts)
    now[0] += screen.BOX_SHOW_S
    history = shown(runner)
    if percent:
        assert percent + warning in history
    assert not any("teacher" in x.lower() for x in history)
    runner.summary = {"rows": [row]}
    shown(runner)
    now[0] += 0.5
    summary = shown(runner)
    if percent:
        assert "Confidence rate  " + percent + warning in summary
    assert not any("teacher" in x.lower() for x in summary)

    path = runner.session.save_try(
        make_fake_try(1),
        task=1,
        leg="R",
        guessed_task=1,
        guessed_leg="R",
        task_confidence=0.99,
        corrected=False,
        score=2 if confidence else 1,
        confidence=confidence,
        clues={},
        reasons="Synthetic",
    )
    with runner.session.log_path.open(newline="") as f:
        (entry,) = list(csv.DictReader(f))
    assert entry["score"] == ("2" if confidence else "")
    assert float(entry["confidence"]) == confidence
    assert entry["check_by_teacher"] == str(int(check))
    bundle = save_try_bundle(path, show_score=True)
    report = bundle.summary_file.read_text()
    assert f"Score           : {score_text}" in report
    assert f"Confidence      : {percent or 'Not available'}" in report
    assert f"Check by teacher: {'yes' if check else 'no'}" in report


def test_rows_come_in_one_by_one_from_the_top_question_first(scene):
    runner, now = scene
    runner.presentation_results.append(result())
    shown(runner)
    top, bottom = "Foot up for 3 s or more", "Raised foot touched the floor"
    seen = []
    for step in range(60):
        now[0] = 100.0 + screen.STATS_START_S + step * 0.01
        seen.append(set(shown(runner)) & {top, bottom, "3.2 s", "1 time", "YES"})
    assert seen[0] == set()
    first = next(s for s in seen if s)
    assert first == {top}  # the top row first, and its question before its number
    assert seen.index({top, "3.2 s", "YES"}) < next(i for i, s in enumerate(seen) if bottom in s)
    assert seen[-1] == {top, bottom, "3.2 s", "1 time", "YES"}
    assert next(i for i, s in enumerate(seen) if s == seen[-1]) <= 45  # all there within 0.45 s


def test_cards_queue_and_use_wall_time_even_when_stream_time_jumps(scene):
    runner, now = scene
    runner.presentation_results.append(result())
    shown(runner)
    now[0] += 0.2
    runner.presentation_results.append(result(task=2))
    runner.now = 100_000.0
    assert "TASK 1" in shown(runner) and "TASK 2" not in shown(runner)
    now[0] = 100.0 + screen.BOX_SHOW_S + 0.6
    texts = shown(runner)
    assert {"T1 STAND", "TASK 2"} <= set(texts) and "T2 HOP" not in texts
    now[0] = 100.0 + screen.BOX_SHOW_S + screen.STATS_START_S + 1.2
    assert "3 or more hops" in shown(runner)
    now[0] = 100.0 + 2 * screen.BOX_SHOW_S + 1.2
    texts = shown(runner)
    assert {"T1 STAND", "T2 HOP", "3.2 s", "6.0 s", "88,00%"} <= set(texts)
    before = screen.render(runner, "camera", show_score=True).img
    after = screen.render(runner, "camera", show_score=True).img
    assert np.array_equal(before, after)


def test_a_result_arriving_after_a_long_gap_still_gets_a_full_card(scene):
    runner, now = scene
    runner.presentation_results.append(result())
    shown(runner)
    now[0] = 120.0
    runner.presentation_results.append(result(task=3))
    assert "TASK 3" in shown(runner)
    now[0] += screen.STATS_START_S + 1.5
    assert "Time in the air" in shown(runner)


def test_summary_waits_for_cards_and_a_new_recording_clears_them(scene):
    runner, now = scene
    rows = [result(), result(task=2)]
    runner.presentation_results.extend(rows)
    runner.summary = {"rows": rows, "since": 0.0, "until": 1.0}
    runner.now = 100_000.0
    assert "Recording saved" not in shown(runner)
    now[0] += 2 * screen.BOX_SHOW_S + 1.1
    shown(runner)
    now[0] += 0.3
    assert "Recording saved" in shown(runner)
    runner.press("SPACE", now[0])
    assert runner.ctrl.state == "recording"
    texts = shown(runner)
    assert not any(t in texts for t in ("Recording saved", "T1 STAND", "T2 HOP", "PERFECT"))


def test_idle_hides_stale_task_and_eval_while_recording(scene):
    runner, _now = scene
    runner.press("SPACE", 10.0)
    stream = FakePoseStream(task=1, idle_before=5.0)
    for _ in range(60):
        runner.feed(stream.read())
    assert runner.ctrl.state == "recording" and runner.splitter.current() is None
    runner.detect = {"task": 3, "confidence": 0.99}
    runner.live = {"task": 3, "score": 2, "proba": (0.0, 0.0, 1.0)}
    screen._anim(runner).bar = np.array([0.0, 0.0, 1.0])
    texts = shown(runner)
    assert {"IDLE", "WAITING FOR MOVEMENT"} <= set(texts)
    assert "TASK 3" not in texts and "EVAL" not in texts
    assert screen._anim(runner).bar is None
    runner.last_points = None
    texts = shown(runner)
    assert "TRACKING LOST" in texts and "IDLE" not in texts


def test_grounded_frame_inside_active_bout_does_not_force_idle(scene):
    runner, _now = scene
    runner.ctrl.state = "recording"
    runner.splitter.cur = [(0.0, runner.last_points, None)]
    runner.detect = {"task": 3, "confidence": 0.9}
    runner.live = {"task": 3, "score": 2, "proba": (0.0, 0.1, 0.9)}
    texts = shown(runner)
    assert "TASK 3" in texts and "IDLE" not in texts and "EVAL" in texts


def test_consent_clicks_select_without_submitting_and_validate_all_fields(tmp_path):
    runner = DemoRunner(tmp_path, mode="gesture")
    assert runner.ctrl.form[2] == ""
    clicks = []
    mouse = screen._mouse_handler(runner, clicks, cv2)
    for level in (1, 3, 2):
        x, y, w, h = screen._consent_boxes(runner.ctrl)[level - 1]
        mouse(cv2.EVENT_LBUTTONDOWN, x + w / 2, y + h / 2, 0, None)
        mouse(cv2.EVENT_LBUTTONUP, x + w / 2, y + h / 2, 0, None)
        runner.press(clicks.pop())
        assert runner.ctrl.form[2] == str(level) and runner.ctrl.state == "setup"
    runner.press("ENTER")
    assert runner.ctrl.field == 0 and "empty" in runner.ctrl.message
    for key in [*"T01", "ENTER", "4", "5", "ENTER", "ENTER"]:
        runner.press(key)
    assert runner.ctrl.state == "readiness" and runner.ctrl.consent == 2
    assert not runner.ctrl.video
    runner.press("ENTER", 10.0)
    runner.press("N", 20.0)
    assert runner.ctrl.form == ["", "", ""]


def test_splash_mouse_skip_does_not_select_consent(scene):
    runner, now = scene
    runner.press("N", 10.0)
    splash = screen._Splash(now[0])
    clicks = []
    mouse = screen._mouse_handler(runner, clicks, cv2, splash)
    x, y, _w, _h = screen._consent_boxes(runner.ctrl)[2]
    mouse(cv2.EVENT_LBUTTONDOWN, x + 10, y + 10, 0, None)
    mouse(cv2.EVENT_LBUTTONUP, x + 10, y + 10, 0, None)
    assert splash.consume(clicks.pop(), now[0])
    assert not splash.active(now[0]) and runner.ctrl.form == ["", "", ""]


def test_splash_timeout_and_escape(scene):
    _runner, now = scene
    splash = screen._Splash(now[0])
    assert splash.active(now[0])
    assert not splash.consume("ESC", now[0])
    assert splash.consume("A", now[0])
    assert not splash.active(now[0] + screen.SPLASH_S)
    assert not splash.consume("ENTER", now[0] + screen.SPLASH_S)


def test_window_shows_splash_once_and_consumes_skip_key(tmp_path, monkeypatch):
    now = [0.0]
    pictures = []
    states = []
    runner = DemoRunner(tmp_path, mode="manual")
    keys = iter([13, *map(ord, "T01"), 13, ord("4"), ord("5"), 13, ord("2"), 13, 13, ord("n"), 27])

    def wait_key(_ms):
        now[0] += 0.1
        return next(keys)

    monkeypatch.setattr(screen, "_clock", lambda: now[0])
    monkeypatch.setattr(screen, "draw_splash", lambda _t: SimpleNamespace(img="splash"))
    for name in ("namedWindow", "destroyAllWindows", "setMouseCallback", "setWindowProperty"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda _title, pic: pictures.append(pic))
    monkeypatch.setattr(cv2, "waitKeyEx", wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    worker = SimpleNamespace(take=lambda **kwargs: [], error=None, ended=False, stop=lambda: True)
    monkeypatch.setattr(ui, "PoseWorker", lambda *args, **kwargs: worker)

    def draw(r):
        states.append((r.ctrl.state, list(r.ctrl.form)))
        return "form"

    screen.run_window(runner, SimpleNamespace(close=lambda: None), draw, fullscreen=False)
    assert pictures.count("splash") == 1
    assert states[0] == ("setup", ["", "", ""])
    assert ("readiness", ["T01", "45", "2"]) in states
    assert states[-1] == ("setup", ["", "", ""])


@pytest.mark.parametrize("task", [1, 2, 3])
def test_every_card_fits_a_small_window(task):
    box = screen._box_from_result(result(task=task), show_score=True)
    assert screen._box_size(box)[1] <= 640  # of 720: the bars above and below stay readable


@pytest.mark.parametrize("size", [(1366, 768), (1504, 944), (1920, 1080)])
def test_the_buttons_under_the_biggest_popup_stay_above_the_bar(monkeypatch, size):
    for name, value in (("VW", size[0]), ("VH", size[1]), ("BAR_Y", size[1] - screen.BAR_H - 6)):
        monkeypatch.setattr(screen, name, value)
    _, y, _, h = screen._box_rect(screen._box_from_result(result(task=3), show_score=True))
    assert y > 0 and y + h + 14 + 36 <= screen.BAR_Y  # REPLAY and CLOSE: _popup_box


def test_a_row_shows_only_its_answer_and_fills_only_a_sure_one():
    rows = [
        screen._Stat("sure yes", None, answer=True, number=False),
        screen._Stat("sure no", None, answer=False, number=False),
        screen._Stat("unsure no", None, answer=False, sure=False, number=False),
        screen._Stat("no measure", None, number=False),
    ]
    cv = screen.Canvas(600, 260)
    screen._stat_rows(cv, rows, 40, 20, 500, 1.0, 60.0)
    h = screen._stat_row_h(rows)

    def lit(row, colour):  # x of every pixel of this colour in the right half of a row
        part = cv.img[20 + row * h : 20 + (row + 1) * h, 300:]
        return np.where((part == colour).all(axis=-1))[1]

    yes, no = lit(0, screen.ACCENT), lit(1, screen.TEXT)
    assert min(yes.size, no.size) > 500  # a filled side
    assert (
        abs(int(yes.min()) - int(no.min())) <= 2 and abs(int(yes.max()) - int(no.max())) <= 2
    )  # one place
    assert lit(1, screen.ACCENT).size == lit(2, screen.ACCENT).size == lit(2, screen.TEXT).size == 0
    outline = lit(2, screen.DIM)
    assert 0 < outline.size < 500 and outline.min() >= no.min() - 2  # not filled
    assert (
        lit(0, screen.FAINT).size == lit(1, screen.FAINT).size == 0
    )  # the other word is not there
    assert cv.texts == [
        *("sure yes", "YES", "sure no", "NO", "unsure no", "NO ?"),
        *("no measure", "Not measured", screen.UNSURE_NOTE),
    ]


@pytest.mark.parametrize("task", [1, 2, 3])
@pytest.mark.parametrize("width", [504, 416])  # the result card, and the replay card at 1280x720
def test_the_text_of_a_row_never_reaches_its_answer(task, width):
    row = result(task=task)
    row["clues"].update(hops=12.0, n_air=12.0, jump_size=12.88)
    row.update(foot_up_s=28.8, foot_downs=12.0)
    stats = screen._result_stats(row)
    spans = {}

    class Spy(screen.Canvas):
        def text(self, x, y, s, size=16, weight="regular", colour=None, anchor="lt", *a, **k):
            wide = screen.measure(s, size, weight)
            start = x - {"l": 0, "c": wide / 2, "r": wide}[anchor[0]]
            spans.setdefault(round(y), []).append((start, start + wide, size))
            return wide

    screen._stat_rows(Spy(700, 400), stats, 20, 20, width, 1.0, 60.0)
    assert len(spans) == len(stats) + screen._unsure(stats)  # and the note under the rows
    for parts in spans.values():
        assert parts[0][2] >= 14  # readable
        for (_, end, _), (start, _, _) in zip(parts, parts[1:], strict=False):
            assert end + 8 <= start
        assert parts[0][0] >= 20 and parts[-1][1] <= 20 + width + screen.STAT_SIDE
