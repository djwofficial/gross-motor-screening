"""scripts.join_child_videos: one video per child that Load video can play; synthetic clips only."""

import csv
import json
import shutil

import numpy as np
import pytest

from app import ui
from app.demo import DemoRunner
from app.session import LOG_FIELDS
from scripts import join_child_videos as jcv

cv2 = pytest.importorskip("cv2")


def clip(run, name, fps, greys):
    """<run>/<name>/raw.mp4 with one plain grey picture per frame."""
    folder = run / name
    folder.mkdir(parents=True)
    writer = cv2.VideoWriter(
        str(folder / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (64, 48)
    )
    if not writer.isOpened():
        pytest.skip("This OpenCV installation cannot encode mp4v")
    for grey in greys:
        writer.write(np.full((48, 64, 3), grey, np.uint8))
    writer.release()


def make_run(folder, tries):
    """A run folder: log.csv and one clip per (time, child, name, fps, greys); no greys, no clip."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "log.csv").open("w", newline="", encoding="utf-8") as f:
        log = csv.DictWriter(f, LOG_FIELDS)
        log.writeheader()
        for time, child, name, fps, greys in tries:
            if greys:
                clip(folder, name, fps, greys)
            row = {"time": time, "child": child, "age_months": 45, "consent_level": 2}
            log.writerow({**row, "json_file": f"{name}.json"})
    return folder


@pytest.fixture
def run(tmp_path):
    """K01: 0.5 s at 20 fps (dark), then 1.0 s at 10 fps (light); K02: one clip; one try without."""
    tries = [
        ("2026-01-01T10:00:02", "K01", "K01_task2_try1_R", 10, [200] * 10),
        ("2026-01-01T10:00:01", "K01", "K01_task1_try1_L", 20, [40] * 10),
        ("2026-01-02T09:00:00", "K02", "K02_task3_try1_L", 25, [120] * 5),
        ("2026-01-01T10:00:03", "K01", "K01_task3_try1_L", 0, []),  # saved without a video
    ]
    return make_run(tmp_path, tries)


def greys_of(video):
    cap = cv2.VideoCapture(str(video))
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(float(frame.mean()))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return out, fps


def test_clips_follow_each_other_in_time_order_and_keep_their_length(run, capsys):
    assert jcv.main([str(run), "--reencode"]) == 0
    video = run / "joined" / "K01_all" / "raw.mp4"
    greys, fps = greys_of(video)
    assert fps == jcv.FPS and len(greys) == 45  # 0.5 s + 1.0 s at 30 fps
    assert max(greys[:15]) < 80 and min(greys[15:]) > 160  # the earlier try first, 0.5 s long
    meta = json.loads((run / "joined" / "K01_all.json").read_text(encoding="utf-8"))["meta"]
    assert meta["joined_from"] == ["K01_task1_try1_L", "K01_task2_try1_R"]
    assert meta["starts_s"] == [0.0, 0.5]
    assert (run / "joined" / "K02_all" / "raw.mp4").is_file()
    said = capsys.readouterr().out
    assert "2 children, 3 clips" in said and "K01" not in said  # counts only


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


@needs_ffmpeg
def test_with_ffmpeg_every_frame_is_copied_once_at_its_own_time(tmp_path):
    """Like testing day: clips at 20 and 25 fps. Nothing is encoded again."""
    tries = [
        ("2026-01-01T10:00:01", "K01", "K01_task1_try1_L", 20, [40] * 10),
        ("2026-01-01T10:00:02", "K01", "K01_task2_try1_R", 25, [200] * 10),
    ]
    run = make_run(tmp_path, tries)
    assert jcv.main([str(run)]) == 0
    cap = cv2.VideoCapture(str(run / "joined" / "K01_all" / "raw.mp4"))
    times, greys = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        greys.append(float(frame.mean()))
    cap.release()
    assert len(times) == 20  # 10 frames of each clip, none twice
    assert np.allclose(times[:10], np.arange(10) / 20, atol=2e-3)  # 20 fps
    assert np.allclose(times[10:], 0.5 + np.arange(10) / 25, atol=2e-3)  # then 25 fps
    assert max(greys[:10]) < 80 and min(greys[10:]) > 160
    meta = json.loads((run / "joined" / "K01_all.json").read_text(encoding="utf-8"))["meta"]
    assert meta["starts_s"] == [0.0, 0.5] and meta["frames_copied"] is True


@needs_ffmpeg
def test_clips_that_do_not_decode_after_a_copy_are_written_again(run):
    """20 and 10 fps: a copy shows only some frames of the second clip (mpeg4 time headers)."""
    assert jcv.main([str(run), "--only", "K01"]) == 0
    greys, fps = greys_of(run / "joined" / "K01_all" / "raw.mp4")
    assert fps == jcv.FPS and len(greys) == 45
    meta = json.loads((run / "joined" / "K01_all.json").read_text(encoding="utf-8"))["meta"]
    assert meta["starts_s"] == [0.0, 0.5] and meta["frames_copied"] is False
    assert not [p.name for p in (run / "joined" / "K01_all").iterdir() if p.name != "raw.mp4"]


@pytest.mark.parametrize("how", [[], ["--reencode"]])
def test_the_window_knows_the_child_of_a_joined_video(run, how):
    jcv.main([str(run), "--only", "K01", "--out", str(run / "elsewhere"), *how])
    video = run / "elsewhere" / "K01_all" / "raw.mp4"
    assert ui.child_from_video(video) == ("K01", 45, 2)
    assert ui.video_name(video) == "K01_all"
    assert ui.video_cuts(video) == [0.5]  # where the second clip begins
    assert ui.video_cuts(run / "K01_task1_try1_L" / "raw.mp4") == []  # a clip of one try
    r = DemoRunner(run / "out", mode="gesture")
    r.use_video(video, (64, 48))
    assert r.video_cuts == [0.5] and r.ctrl.child == "K01"
    assert r.session.out_dir == run / "out" / "K01_all_new"
    r.close()
    assert not (run / "elsewhere" / "K02_all").exists()


def test_date_picks_the_day_and_no_clip_is_an_error(run, capsys):
    assert jcv.main([str(run), "--date", "2026-01-02", "--verbose", "--reencode"]) == 0
    assert "K02: 1 clips" in capsys.readouterr().out
    assert not (run / "joined" / "K01_all").exists()
    assert jcv.main([str(run), "--only", "K09"]) == 1


def test_since_leaves_out_the_tries_before_it(run):
    args = ["--only", "K01", "--since", "2026-01-01T10:00:02", "--reencode"]
    assert jcv.main([str(run), *args]) == 0
    meta = json.loads((run / "joined" / "K01_all.json").read_text(encoding="utf-8"))["meta"]
    assert meta["joined_from"] == ["K01_task2_try1_R"] and meta["starts_s"] == [0.0]


@pytest.mark.parametrize("how", [[], ["--reencode"]])
def test_a_clip_of_another_size_is_refused_and_leaves_no_half_video(run, how):
    folder = run / "K01_task2_try1_R"
    writer = cv2.VideoWriter(
        str(folder / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24)
    )
    writer.write(np.zeros((24, 32, 3), np.uint8))
    writer.release()
    assert jcv.main([str(run), "--only", "K01", *how]) == 1
    assert not list((run / "joined").rglob("*.mp4"))
