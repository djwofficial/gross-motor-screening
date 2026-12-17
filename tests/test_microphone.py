"""Check microphone state and timestamp alignment without accessing a real device."""

import wave
from unittest.mock import Mock

import numpy as np
import pytest

from app import screen
from app.demo import DemoRunner
from app.microphone import Recording
from app.session import Session, save_try_bundle
from common.format import make_fake_try
from live.pose import FakePoseStream


def test_audio_slice_uses_capture_time_and_pads_late_start(tmp_path):
    rate = 8000
    first = np.full(rate, 0.5, dtype="<f4")
    second = np.full(rate, -0.5, dtype="<f4")
    recording = Recording(rate, [(10.0, first.tobytes()), (12.0, second.tobytes())])
    path = tmp_path / "mic.wav"
    assert recording.write_wav(path, 9.5, 10.5)
    with wave.open(str(path), "rb") as audio:
        assert audio.getnframes() == rate
        pcm = np.frombuffer(audio.readframes(rate), dtype="<i2")
    assert (pcm[: rate // 2] == 0).all()
    assert (pcm[rate // 2 :] == 16384).all()
    assert not recording.write_wav(tmp_path / "outside.wav", 11.0, 12.0)


@pytest.mark.parametrize("consent", [1, 2, 3])
def test_mic_requires_explicit_enable_and_stops_on_cancel_or_stop(tmp_path, monkeypatch, consent):
    runner = DemoRunner(tmp_path, mode="manual")
    saved = Mock()
    monkeypatch.setattr(runner, "_dispatch_bundle", saved)
    recording = Recording(8000, [])
    mic = Mock(stream_origin=100.0, helper=tmp_path / "helper")
    runner.microphone = mic
    for key in [*"SYNTH", "ENTER", "4", "5", "ENTER", str(consent), "ENTER", "ENTER"]:
        runner.press(key)
    assert any(b.key == "M" for b in screen.buttons(runner)) == (consent == 3)
    runner.press("SPACE", 10.0)
    mic.start.assert_not_called()
    runner.press("BACKSPACE", 11.0)

    runner.press("M", 20.0)
    runner.press("SPACE", 21.0)
    assert mic.start.call_count == (1 if consent == 3 else 0)
    runner.press("BACKSPACE", 22.0)
    assert runner._recorded_audio is None
    saved.assert_not_called()

    mic.stop.return_value = recording if consent == 3 else None
    runner.press("SPACE", 30.0)
    stream = FakePoseStream(task=1)
    while (item := stream.read()) is not None:
        end = item[0]
        runner.feed(item)
    runner.press("SPACE", 40.0)
    runner.press("Y", 41.0)
    assert runner.ctrl.state == "confirm" and not runner.saved
    runner.press("ENTER", 42.0)
    audio = saved.call_args.args[-1]
    if consent == 3:
        assert audio.recording is recording
        assert audio.start == 100.0
        assert audio.end == pytest.approx(100.0 + end)
    else:
        assert audio is None
    runner.press("N", 50.0)
    assert not runner.mic_enabled


@pytest.mark.parametrize("consent", [1, 2])
def test_bundle_rechecks_consent_before_writing_mic_audio(tmp_path, consent):
    session = Session(tmp_path, "SYNTH", 45, consent_level=consent)
    path = session.save_try(
        make_fake_try(1, "L"),
        task=1,
        leg="L",
        guessed_task=1,
        guessed_leg="L",
        task_confidence=1.0,
        corrected=False,
        score=1,
        confidence=1.0,
        clues={},
        reasons="",
    )
    audio = Mock()
    save_try_bundle(path, audio=audio)
    audio.mux.assert_not_called()
