"""Opt-in Mac microphone capture and audio tracks for saved webcam attempts."""

from __future__ import annotations

import os
import plistlib
import struct
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Recording:
    rate: int
    chunks: list[tuple[float, bytes]]

    def write_wav(self, path: Path, start: float, end: float) -> bool:
        """Write samples in [start, end), padding any missing input with silence."""
        length = round((end - start) * self.rate)
        if length <= 0:
            return False
        pcm = np.zeros(length, dtype="<i2")
        found = False
        for timestamp, data in self.chunks:
            offset = round((timestamp - start) * self.rate)
            samples = np.frombuffer(data, dtype="<f4")
            lo, hi = max(0, offset), min(length, offset + len(samples))
            if lo < hi:
                block = samples[lo - offset : hi - offset]
                pcm[lo:hi] = np.rint(np.clip(block, -1, 1) * 32767)
                found = True
        if found:
            with wave.open(os.fspath(path), "wb") as wav:
                wav.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
                wav.writeframes(pcm.tobytes())
        return found


@dataclass(frozen=True)
class TryAudio:
    helper: Path
    recording: Recording
    start: float
    end: float

    def mux(self, video: Path, *, start: float | None = None) -> bool:
        """Add the attempt's audio in place after a successful export."""
        start = self.start if start is None else start
        with tempfile.TemporaryDirectory(dir=video.parent, prefix=".audio-") as work:
            wav, output = Path(work) / "mic.wav", Path(work) / "video.mp4"
            if not self.recording.write_wav(wav, start, self.end):
                return False
            try:
                result = subprocess.run(
                    [self.helper, "mux", video, wav, output],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("MP4 audio export timed out.") from exc
            if result.returncode:
                raise OSError(result.stderr.strip() or "Could not add microphone audio.")
            output.replace(video)
        return True


class MacMicrophone:
    """One native helper per opted-in window. Unsaved audio stays in memory."""

    def __init__(self, stream_origin: float):
        self.stream_origin = stream_origin
        self._work = None
        self._permission = None
        self._process = None
        self._reader = None
        self._recording: Recording | None = None

    def prepare(self) -> None:
        if self._work is None:
            self._work = tempfile.TemporaryDirectory(prefix="gross-motor-mic-")
            work = Path(self._work.name)
            self.helper = work / "microphone"
            info = work / "Info.plist"
            info.write_bytes(
                plistlib.dumps(
                    {
                        "NSMicrophoneUsageDescription": "Include microphone audio in saved practice videos."
                    }
                )
            )
            try:
                result = subprocess.run(
                    [
                        "/usr/bin/swiftc",
                        Path(__file__).with_name("microphone_mac.swift"),
                        "-module-cache-path",
                        work / "modules",
                        "-Xlinker",
                        "-sectcreate",
                        "-Xlinker",
                        "__TEXT",
                        "-Xlinker",
                        "__info_plist",
                        "-Xlinker",
                        info,
                        "-o",
                        self.helper,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if result.returncode:
                    raise OSError("Could not build the microphone helper with Apple's Swift tools.")
            except (OSError, subprocess.TimeoutExpired) as exc:
                self._work.cleanup()
                self._work = None
                raise OSError(str(exc)) from exc
        if self._permission is None:
            self._permission = subprocess.Popen([self.helper, "authorize"], stderr=subprocess.PIPE)

    def start(self) -> None:
        assert self._permission is not None
        status = self._permission.poll()
        if status is None:
            raise OSError("Waiting for macOS microphone permission.")
        if status != 0:
            message = self._permission.stderr.read().decode(errors="replace").strip()
            self._permission.stderr.close()
            self._permission = None
            raise OSError(message or "Microphone permission is unavailable.")
        self._process = subprocess.Popen(
            [self.helper, "capture"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._reader = threading.Thread(target=self._read, daemon=True, name="microphone-input")
        self._reader.start()

    @property
    def active(self) -> bool:
        return (
            self._process is not None
            and self._process.poll() is None
            and self._recording is not None
            and bool(self._recording.chunks)
        )

    def _read(self) -> None:
        stream = self._process.stdout
        header = stream.read(4)
        if len(header) != 4:
            return
        recording = Recording(struct.unpack("<I", header)[0], [])
        self._recording = recording
        while len(header := stream.read(12)) == 12:
            timestamp, count = struct.unpack("<dI", header)
            data = stream.read(count * 4)
            if len(data) != count * 4:
                break
            recording.chunks.append((timestamp, data))

    def stop(self) -> Recording | None:
        process = self._process
        if process is None:
            return None
        process.stdin.close()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        self._reader.join()
        message = process.stderr.read().decode(errors="replace").strip()
        process.stderr.close()
        process.stdout.close()
        self._process = self._reader = None
        recording, self._recording = self._recording, None
        if recording is None or not recording.chunks:
            raise OSError(message or "The microphone returned no audio samples.")
        return recording

    def close(self) -> None:
        if self._permission is not None:
            if self._permission.poll() is None:
                self._permission.kill()
            self._permission.wait()
            self._permission.stderr.close()
            self._permission = None
        if self._work is not None:
            self._work.cleanup()
            self._work = None
