"""A saved try's raw.mp4 plays with the webcam's real frame times (live.pose.PoseStream, times).
No child data: a small video of grey frames and a stand-in for the pose model."""

import json

import cv2
import numpy as np
import pytest

from app.ui import video_opener, video_times
from live.pose import PoseStream

FPS = 25.0
REAL = [0.0, 0.033, 0.1, 0.133, 0.2, 0.233]  # a webcam that drops frames


def _bundle(tmp_path, t, frames=6):
    """<name>/raw.mp4 and <name>.json, as app.session saves a try."""
    folder = tmp_path / "K01_task2_try1_R"
    folder.mkdir()
    clip = folder / "raw.mp4"
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
    for k in range(frames):
        out.write(np.full((48, 64, 3), 20 * k, np.uint8))
    out.release()
    if t is not None:
        folder.with_suffix(".json").write_text(json.dumps({"meta": {}, "t": t}), encoding="utf-8")
    return clip


def _seconds(stream):
    stream._model, stream._focus = lambda _f: (np.zeros((0, 26, 2)), np.zeros((0, 26))), False
    out = []
    while (item := stream.read()) is not None:
        out.append(item[0])
    return out


def _opened(clip):
    return video_opener("lightweight", "cpu")(clip)[0]


def test_a_saved_try_plays_with_its_real_times(tmp_path):
    clip = _bundle(tmp_path, [s + 7.5 for s in REAL])  # any start; the clip starts at 0
    assert _seconds(_opened(clip)) == pytest.approx(REAL)


@pytest.mark.parametrize(
    "t",
    [
        None,  # no saved try next to it
        REAL[:-1],  # not one time per frame
        [0.0, 0.1, 0.1, 0.2, 0.3, 0.4],  # does not move forward
        [0.0, 0.1, float("nan"), 0.2, 0.3, 0.4],
        "text",
    ],
)
def test_without_usable_times_the_clock_of_the_file_counts(tmp_path, t):
    clip = _bundle(tmp_path, t)
    assert _seconds(_opened(clip)) == pytest.approx(np.arange(6) / FPS, abs=1e-3)


def test_only_raw_mp4_takes_the_times(tmp_path):
    clip = _bundle(tmp_path, REAL)
    assert video_times(clip) == pytest.approx(REAL)
    assert video_times(clip.with_name("ui.mp4")) == []  # it has frames of its own


def test_more_frames_than_the_file_says_keep_moving_forward(tmp_path):
    stream = PoseStream(source=str(_bundle(tmp_path, None)), times=REAL)
    stream._times = REAL[:4]
    t = _seconds(stream)
    assert len(t) == 6 and np.all(np.diff(t) > 0)


# --- the child of the saved try is the one that is followed ------------------------------------


def _crowd():
    """Two people as the pose model gives them: `child` in the middle, `other` with better points."""
    from common.format import make_fake_try
    from live.convert import HALPE_TO_BODY25

    body = make_fake_try(1, "R", seconds=0.2).points[0]
    x0 = body[:, 0][body[:, 2] > 0].mean()

    def halpe(x, score):
        kp, sc = np.zeros((26, 2), np.float32), np.zeros(26, np.float32)
        kp[np.array(HALPE_TO_BODY25)] = body[:, :2] + (x - x0, 0)
        sc[np.array(HALPE_TO_BODY25)] = np.where(body[:, 2] > 0, score, 0)
        return kp, sc

    return halpe(640, 0.5), halpe(1000, 0.95)


def _locked_x(clip, crowd):
    """The mean x of whoever the first frame gives, and how many people that are."""
    from types import SimpleNamespace

    boxes = [[*k[s > 0].min(axis=0), *k[s > 0].max(axis=0)] for k, s in crowd]

    def pose_model(_frame, bboxes):
        got = [crowd[int(np.argmin([abs(b[0] - o[0]) for o in boxes]))] for b in bboxes]
        return np.stack([k for k, _ in got]), np.stack([s for _, s in got])

    stream = _opened(clip)
    stream._model = SimpleNamespace(det_model=lambda _f: boxes, pose_model=pose_model)
    first, second = stream.read(), stream.read()
    stream.close()
    people = len(first[1])
    kp, sc = second[1][0], second[2][0]
    return people, float(kp[sc > 0, 0].mean())


def _big_bundle(tmp_path, points25):
    folder = tmp_path / "K01_task2_try1_R"
    folder.mkdir()
    out = cv2.VideoWriter(
        str(folder / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1280, 1080)
    )
    for _ in REAL:
        out.write(np.zeros((1080, 1280, 3), np.uint8))
    out.release()
    rec = {"meta": {}, "t": REAL, "points25": points25}
    folder.with_suffix(".json").write_text(json.dumps(rec), encoding="utf-8")
    return folder / "raw.mp4"


def test_the_child_of_the_saved_try_is_followed_not_a_bystander_with_better_points(tmp_path):
    from live.convert import halpe_to_body25

    child, other = _crowd()
    saved = halpe_to_body25(child[0][None], child[1][None])[0].tolist()
    people, x = _locked_x(_big_bundle(tmp_path, [saved] * len(REAL)), [child, other])
    assert people == 1 and x == pytest.approx(640, abs=5)


def test_a_saved_child_who_is_not_there_leaves_the_usual_choice(tmp_path):
    from live.convert import halpe_to_body25

    child, other = _crowd()
    far = halpe_to_body25(child[0][None] - (600, 0), child[1][None])[0].tolist()
    people, x = _locked_x(_big_bundle(tmp_path, [far] * len(REAL)), [child, other])
    assert people == 2 and x == pytest.approx(1000, abs=5)


@pytest.mark.parametrize("points", [None, [], "text", [[0, 0, 0]], [[[0, 0, 0]] * 25]])
def test_a_try_without_usable_points_names_no_child(tmp_path, points):
    from app.ui import saved_child

    assert saved_child(_big_bundle(tmp_path, points)) is None


def test_start_on_lets_go_of_a_lost_child():
    from live.convert import halpe_to_body25
    from live.track import ChildTracker

    child, other = (halpe_to_body25(k[None], s[None])[0] for k, s in _crowd())
    tracker = ChildTracker((1280, 1080))
    assert tracker.start_on(child, 0.0) and not tracker.pinned
    assert tracker.update(np.stack([other, child]), 0.03) == 1
    assert tracker.update(other[None], 0.1) is None
    assert tracker.update(other[None], 3.0) == 0  # gone for over lost_s: chosen again
