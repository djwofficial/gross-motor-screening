"""Score visibility when exporting UI without a live capture."""

import numpy as np
import pytest

from app import main, screen
from app.session import Session, save_try_bundle
from common.format import Try, make_fake_try


@pytest.mark.parametrize("show_score", [None, False, True])
def test_reconstructed_bundle_only_scores_when_requested(tmp_path, monkeypatch, show_score):
    fake = make_fake_try(1, "L")
    tr = Try(points=fake.points[:3], t=np.array([0.0, 0.5, 1.0]), meta=fake.meta.copy())
    path = Session(tmp_path, "T01", 45, consent_level=3).save_try(
        tr,
        task=1,
        leg="L",
        guessed_task=1,
        guessed_leg="L",
        task_confidence=0.9,
        corrected=False,
        score=2,
        confidence=0.88,
        clues={},
        reasons="synthetic",
    )

    texts, score_times = [], []
    render, score = screen._render_at, main.score_try

    def record_render(*args, **kwargs):
        canvas = render(*args, **kwargs)
        texts.extend(canvas.texts)
        return canvas

    def record_score(prefix, task):
        score_times.append(prefix.duration)
        return score(prefix, task)

    monkeypatch.setattr(screen, "_render_at", record_render)
    monkeypatch.setattr(main, "score_try", record_score)
    raw = np.full((720, 1280, 3), 80, np.uint8)
    options = {} if show_score is None else {"show_score": show_score}
    bundle = save_try_bundle(path, raw_frames=[raw] * tr.n_frames, **options)

    assert bundle.ui_video is not None and bundle.ui_video.stat().st_size > 0
    assert ("TASK 1" if show_score else "TASK ?") in texts
    assert ("EVAL" in texts) is bool(show_score)
    assert score_times == ([1.0] if show_score else [])
