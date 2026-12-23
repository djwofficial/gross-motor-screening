"""One testing session: one JSON file per try and one row per try in log.csv. Owner: Freya.

Shared interface (final, change only through Daryn):

    s = Session(out_dir, child="K03", age_months=47, video=False, consent_level=None)
    path = s.save_try(tr, raw26=None, task=2, leg="L", guessed_task=2, guessed_leg="L",
                      task_confidence=0.8, corrected=False, score=1, confidence=0.71,
                      clues={...}, reasons="3 hops, ...", events=[...])
    record = load_record(path)       # dict with "try" (common.format.Try) and everything saved

Files:  {out_dir}/{child}_task{task}_try{n}_{leg}.json  (n counts per child and task, from 1)
        {out_dir}/log.csv  (LOG_FIELDS)
Every try is written as soon as it ends, so a crash never loses earlier tries.
events is the moment timeline (features.clues.timeline); it goes in the JSON file only.
Video saving (only when the parent ticked level 3 and V is on) is Revallo's Nov 15 task.

Added 2026-11-14 (Freya, #40; optional, so old calls still work; needs Daryn's OK):
    consent_level  1 / 2 / 3 from the consent form, written to the log and the JSON meta.
    age_in_range   1 if age_months is inside the training range 36-53 months, else 0 (flag).
Files and the log are flushed to disk (fsync) before save_try returns (#42 crash-safe).
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from app.microphone import TryAudio
from common.body25 import LABELS, TASKS
from common.format import Try, validate
from model.predict import CHECK_BY_TEACHER_BELOW

DEFAULT_OUT_DIR = Path.home() / "Desktop" / "gross-motor-output"
UI_VIDEO_FPS = 30.0  # presentation-video cadence, matching the existing video default


@dataclass(frozen=True)
class TryBundle:
    folder: Path
    raw_video: Path | None
    ui_video: Path | None
    stick_video: Path | None
    summary_file: Path
    json_file: Path
    log_file: Path


LOG_FIELDS = [
    "time",
    "child",
    "age_months",
    "age_in_range",
    "consent_level",
    "task",
    "try",
    "leg",
    "guessed_task",
    "guessed_leg",
    "task_confidence",
    "corrected",
    "score",
    "confidence",
    "check_by_teacher",
    "reasons",
    "n_frames",
    "duration_s",
    "video",
    "json_file",
]


AGE_RANGE_MONTHS = (36, 53)  # group B, the model's training range


def age_in_range(age_months: int) -> bool:
    return AGE_RANGE_MONTHS[0] <= int(age_months) <= AGE_RANGE_MONTHS[1]


def prediction_confidence_text(value: float) -> str:
    """Format confidence without making a value below the review boundary appear to pass."""
    text = f"{value:.2%}"
    if value < CHECK_BY_TEACHER_BELOW and text == f"{CHECK_BY_TEACHER_BELOW:.2%}":
        text = "<" + text
    return text.replace(".", ",")


def _write_durable(path: Path, text: str) -> None:
    """Write text to path atomically and make sure it is on the disk before returning."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)  # atomic: a half-written file never appears


class Session:
    def __init__(
        self,
        out_dir,
        child: str,
        age_months: int,
        video: bool = False,
        consent_level: int | None = None,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.child, self.age_months, self.video = child, int(age_months), bool(video)
        if consent_level not in (None, 1, 2, 3):
            raise ValueError("consent_level must be 1, 2 or 3")
        self.consent_level = consent_level
        self.export_predictions = False
        self.log_path = self.out_dir / "log.csv"
        if self.log_path.exists() and self.log_path.stat().st_size > 0:
            with self.log_path.open(newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            if header != LOG_FIELDS:  # rows would land under the wrong columns
                raise ValueError(
                    f"{self.log_path} has other columns than LOG_FIELDS (made by an older "
                    "version?). Use a new output folder."
                )
        self._counts: dict[int, int] = {}
        for p in self.out_dir.glob(
            f"{child}_task*_try*_*.json"
        ):  # continue numbering after a restart
            task, n = int(p.name.split("_task")[1][0]), int(p.name.split("_try")[1].split("_")[0])
            self._counts[task] = max(self._counts.get(task, 0), n)

    def save_try(
        self,
        tr: Try,
        *,
        task: int,
        leg: str,
        guessed_task: int,
        guessed_leg: str,
        task_confidence: float,
        corrected: bool,
        score: int,
        confidence: float,
        clues: dict,
        reasons: str,
        raw26: np.ndarray | None = None,
        events: list[dict] | None = None,
    ) -> Path:
        validate(tr)
        n = self._counts.get(task, 0) + 1
        self._counts[task] = n
        check = confidence < CHECK_BY_TEACHER_BELOW
        name = f"{self.child}_task{task}_try{n}_{leg}.json"
        rec = {
            "meta": {
                **tr.meta,
                "child": self.child,
                "age_months": self.age_months,
                "task": task,
                "try": n,
                "leg": leg,
                "consent_level": self.consent_level,
                "video": self.video,
            },
            "t": tr.t.tolist(),
            "points25": tr.points.tolist(),
            "points26": None if raw26 is None else np.asarray(raw26, dtype=np.float32).tolist(),
            "guessed_task": guessed_task,
            "guessed_leg": guessed_leg,
            "task_confidence": task_confidence,
            "corrected": corrected,
            "clues": clues,
            "score": score,
            "confidence": confidence,
            "check_by_teacher": check,
            "reasons": reasons,
            "events": events,
        }
        path = self.out_dir / name
        _write_durable(path, json.dumps(rec))

        new = not self.log_path.exists()
        with self.log_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow(
                {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "child": self.child,
                    "age_months": self.age_months,
                    "age_in_range": int(age_in_range(self.age_months)),
                    "consent_level": "" if self.consent_level is None else self.consent_level,
                    "task": task,
                    "try": n,
                    "leg": leg,
                    "guessed_task": guessed_task,
                    "guessed_leg": guessed_leg,
                    "task_confidence": f"{task_confidence:.2f}",
                    "corrected": int(corrected),
                    "score": score
                    if not check or (self.export_predictions and confidence > 0)
                    else "",
                    "confidence": str(float(confidence))
                    if self.export_predictions
                    else f"{confidence:.2f}",
                    "check_by_teacher": int(check),
                    "reasons": reasons,
                    "n_frames": tr.n_frames,
                    "duration_s": f"{tr.duration:.2f}",
                    "video": int(self.video),
                    "json_file": name,
                }
            )
            f.flush()
            os.fsync(f.fileno())
        return path


def load_record(path) -> dict:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    rec["try"] = validate(
        Try(
            points=np.asarray(rec["points25"], dtype=np.float32),
            t=np.asarray(rec["t"], dtype=np.float64),
            meta=rec["meta"],
        )
    )
    return rec


def format_try_summary(
    rec: dict,
    bundle_dir: Path,
    log_path: Path,
    *,
    has_raw: bool,
    has_ui: bool,
    has_stick: bool,
    show_score: bool = False,
    audio_files: tuple[str, ...] = (),
    audio_error: str | None = None,
) -> str:
    """Build a human-readable text report for summary.txt in the per-try folder."""
    from features.clues import CLUE_NAMES

    meta = rec.get("meta") or {}
    tr: Try | None = rec.get("try")
    t_arr = tr.t if tr is not None else np.asarray(rec.get("t") or [0.0], dtype=np.float64)
    n_frames = tr.n_frames if tr is not None else int(len(t_arr))
    duration_s = (
        float(tr.duration)
        if tr is not None
        else (float(t_arr[-1] - t_arr[0]) if len(t_arr) >= 2 else 0.0)
    )

    child = str(meta.get("child", ""))
    age_months = int(meta.get("age_months", 0))
    in_range = age_in_range(age_months)
    lo, hi = AGE_RANGE_MONTHS
    range_note = f"1 (within {lo}-{hi} months)" if in_range else f"0 (outside {lo}-{hi} months)"
    consent = meta.get("consent_level")
    consent_str = "not set" if consent is None else str(consent)

    task = int(meta.get("task", 1))
    task_name = TASKS.get(task, f"task {task}")
    try_n = int(meta.get("try", 1))
    leg = str(meta.get("leg", ""))
    leg_str = "both feet (jump)" if task == 3 else f"{leg} (support leg)"

    g_task = int(rec.get("guessed_task", task))
    g_task_name = TASKS.get(g_task, f"task {g_task}")
    g_leg = str(rec.get("guessed_leg", leg))
    g_conf = float(rec.get("task_confidence", 0.0))
    corrected = bool(rec.get("corrected", False))

    check = bool(rec.get("check_by_teacher", False))
    score = rec.get("score")
    confidence = float(rec.get("confidence", 0.0))
    if show_score and (confidence <= 0 or score is None or score == ""):
        verdict = "Model unavailable"
    elif not show_score and (check or score is None or score == ""):
        verdict = "Check by teacher"
    else:
        s_int = int(score)
        verdict = f"{s_int} {LABELS.get(s_int, '')}".strip()
    if show_score:
        confidence_label = (
            f"{prediction_confidence_text(confidence)} ({confidence})"
            if confidence > 0
            else "Not available"
        )
    else:
        confidence_label = f"{confidence:.0%} ({confidence:.2f})"
    reasons = str(rec.get("reasons") or "")

    clues = rec.get("clues") or {}
    ordered_keys = list(CLUE_NAMES.get(task, []))
    for k in sorted(clues):
        if k not in ordered_keys:
            ordered_keys.append(k)

    events = rec.get("events") or []

    lines = [
        "GROSS MOTOR SCREENING AID - TRY SUMMARY",
        "Note: Screening aid for preschool teachers (36-53 months), never a clinical diagnosis.",
        "=" * 72,
        f"Child code      : {child}",
        f"Age (months)    : {age_months}",
        f"Age in range    : {range_note}",
        f"Consent level   : {consent_str}",
        f"Task            : Task {task} ({task_name})",
        f"Try number      : {try_n}",
        f"Support leg     : {leg_str}",
        f"Guessed task    : Task {g_task} ({g_task_name}), leg {g_leg} ({g_conf:.0%})",
        f"Operator edited : {'yes' if corrected else 'no'}",
        "-" * 72,
        f"Score           : {verdict}",
        f"Confidence      : {confidence_label}",
        f"Check by teacher: {'yes' if check else 'no'}",
        f"Summary reasons : {reasons}",
        f"Duration        : {duration_s:.2f} s ({n_frames} frames)",
        "-" * 72,
        "Movement clues:",
    ]
    if ordered_keys and clues:
        for k in ordered_keys:
            if k in clues:
                val = clues[k]
                if isinstance(val, (int, float, np.floating, np.integer)):
                    lines.append(f"  {k:<20}: {float(val):.3f}")
                else:
                    lines.append(f"  {k:<20}: {val}")
    else:
        lines.append("  (none)")

    lines.append("-" * 72)
    lines.append("Moment timeline:")
    if events:
        for e in events:
            lines.append(
                f"  {float(e['start_s']):5.2f} s .. {float(e['end_s']):5.2f} s : {e['state']}"
            )
    else:
        lines.append("  (none)")

    lines.append("-" * 72)
    lines.append("Saved files:")
    lines.append(f"  Bundle folder : {bundle_dir}")
    lines.append("  Summary text  : summary.txt")
    if has_raw:
        lines.append("  Raw camera    : raw.mp4")
    if has_ui:
        lines.append("  UI + skeleton : ui.mp4")
    if has_stick:
        lines.append("  Stick replay  : stick.mp4")
    if audio_files:
        lines.append(f"  Microphone    : {', '.join(audio_files)}")
    if audio_error:
        lines.append(f"  {audio_error}")
    lines.append(f"  Points JSON   : {bundle_dir.with_suffix('.json').name}")
    lines.append(f"  Shared CSV log: {log_path}")
    return "\n".join(lines) + "\n"


def _even_frame_size(frame: np.ndarray) -> tuple[int, int]:
    h0, w0 = frame.shape[:2]
    return max(2, (int(w0) // 2) * 2), max(2, (int(h0) // 2) * 2)


def _fit_frame(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2

    if frame.shape[1] == w and frame.shape[0] == h:
        return frame
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)


def render_raw_video(out_path: Path, raw_frames: list[np.ndarray], fps: float) -> Path:
    """Write raw.mp4 directly from the unmirrored camera frames (no UI, no skeleton)."""
    import cv2

    if not raw_frames:
        raise ValueError("raw_frames must not be empty")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = _even_frame_size(raw_frames[0])
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open a video writer for {out_path}")
    try:
        for frame in raw_frames:
            writer.write(_fit_frame(frame, w, h))
    finally:
        writer.release()
    return out_path


def render_ui_video(
    tr: Try,
    rec: dict,
    out_path: Path,
    raw_frames: list[np.ndarray],
    fps: float,
    *,
    ui_frames: list[tuple[float, bytes]] | None = None,
    show_score: bool = False,
) -> Path:
    """Write displayed window composites, or replay through the same GUI renderer.

    Captured composites already include mirroring, fonts, meters and overlays. They must
    never be decorated or mirrored again. Their wall timestamps determine playback pace.
    Old recordings have no live UI history, so their fallback is a reconstructed replay.
    The reconstructed replay only displays scores when the caller requests them.
    """
    import cv2

    if ui_frames:
        stamps = np.asarray([frame[0] for frame in ui_frames], dtype=np.float64)
        if not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
            raise ValueError("UI frame timestamps must be finite and strictly increasing")
        first = cv2.imdecode(np.frombuffer(ui_frames[0][1], np.uint8), cv2.IMREAD_COLOR)
        if first is None:
            raise ValueError("Captured UI frame could not be decoded")
        w, h = _even_frame_size(first)
        fps = UI_VIDEO_FPS
        span = float(stamps[-1] - stamps[0]) if len(stamps) > 1 else float(tr.duration)
        count = max(1, int(round(span * fps)) + 1)
        indices = np.maximum(
            0, np.searchsorted(stamps, stamps[0] + np.arange(count) / fps, side="right") - 1
        )
        # Rounding the clip length can put the last sample just before its final snapshot.
        indices[-1] = len(ui_frames) - 1

        def pictures():
            previous, picture = 0, first
            for index in indices:
                if int(index) != previous:
                    picture = cv2.imdecode(
                        np.frombuffer(ui_frames[int(index)][1], np.uint8), cv2.IMREAD_COLOR
                    )
                    if picture is None:
                        raise ValueError("Captured UI frame could not be decoded")
                    previous = int(index)
                yield _fit_frame(picture, w, h)
    else:
        if not raw_frames:
            raise ValueError("No camera frames or captured UI frames to export")
        from app import screen
        from app.demo import LIVE_EVERY_S, LIVE_MIN_S, DemoRunner
        from app.main import score_try
        from model.predict import predict_proba

        meta = rec.get("meta") or {}
        size = (
            int(meta.get("width") or raw_frames[0].shape[1]),
            int(meta.get("height") or raw_frames[0].shape[0]),
        )
        mode = meta.get("mode", "manual")
        runner = DemoRunner(
            Path(out_path).parent,
            mode=mode if mode in ("gesture", "auto", "manual") else "manual",
            frame_size=size,
            source="fake",
        )
        c = runner.ctrl
        c.child, c.age, c.consent = str(meta.get("child", "")), int(meta.get("age_months") or 0), 3
        c.state = "recording"
        c.manual = c.mode == "manual"
        c.video = bool(meta.get("video"))
        task, leg = int(meta.get("task", 1)), meta.get("leg")
        runner.detect = {
            "task": task,
            "leg": leg,
            "confidence": float(rec.get("task_confidence") or 0),
        }
        w, h = screen.W, screen.H

        def pictures():
            last_score = -float("inf")
            runner.buf = []
            for i, raw in enumerate(raw_frames):
                j = min(i, len(tr.t) - 1)
                elapsed = float(tr.t[j] - tr.t[0])
                runner.now = elapsed
                runner.last_frame, runner.last_points = raw, tr.points[j]
                runner.buf.append((elapsed, tr.points[j], None))
                if runner.splitter is not None:
                    runner.splitter.cur = runner.buf
                if show_score and elapsed >= LIVE_MIN_S and elapsed - last_score >= LIVE_EVERY_S:
                    last_score = elapsed
                    prefix = Try(points=tr.points[: j + 1], t=tr.t[: j + 1] - tr.t[0], meta=meta)
                    try:
                        clues, score, confidence, reasons = score_try(prefix, task)
                        runner.live = {
                            "task": task,
                            "leg": leg,
                            "score": score,
                            "confidence": confidence,
                            "reasons": reasons,
                            "proba": predict_proba(task, clues),
                        }
                    except ValueError:
                        runner.live = None
                yield _fit_frame(screen._render_at(runner, "camera", show_score, elapsed).img, w, h)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open a video writer for {out_path}")
    try:
        for picture in pictures():
            writer.write(picture)
    finally:
        writer.release()
    return out_path


def save_try_bundle(
    json_path: Path,
    raw_frames: list[np.ndarray] | None = None,
    *,
    force_videos: bool = False,
    ui_frames: list[tuple[float, bytes]] | None = None,
    show_score: bool = False,
    audio: TryAudio | None = None,
) -> TryBundle:
    """Create a summary and consent-permitted videos alongside the saved points JSON."""
    json_path = Path(json_path)
    rec = load_record(json_path)
    tr: Try = rec["try"]
    folder = json_path.with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    log_file = json_path.parent / "log.csv"

    if tr.n_frames >= 2 and tr.duration > 0:
        fps = float(np.clip(round((tr.n_frames - 1) / tr.duration), 5.0, 60.0))
    else:
        fps = float(tr.meta.get("fps") or 30.0)

    consent = rec["meta"].get("consent_level")
    want_video = bool(raw_frames) or force_videos
    frames_to_write = list(raw_frames) if raw_frames and consent == 3 else []
    if not frames_to_write and force_videos and consent == 3:
        w = max(2, (int(tr.meta.get("width") or 1280) // 2) * 2)
        h = max(2, (int(tr.meta.get("height") or 720) // 2) * 2)
        blank = np.full((h, w, 3), (15, 7, 5), dtype=np.uint8)
        frames_to_write = [blank] * tr.n_frames

    raw_video: Path | None = None
    ui_video: Path | None = None
    stick_video: Path | None = None
    audio_files = []
    audio_error = None
    summary_file = folder / "summary.txt"
    try:
        if frames_to_write and consent == 3:
            raw_video = render_raw_video(folder / "raw.mp4", frames_to_write, fps)
        if consent == 3 and (ui_frames or frames_to_write):
            ui_video = render_ui_video(
                tr,
                rec,
                folder / "ui.mp4",
                frames_to_write,
                fps,
                ui_frames=ui_frames,
                show_score=show_score,
            )
        if want_video and consent in (2, 3):
            from viz.replay import render as render_stick_video

            stick_video = render_stick_video(
                tr, folder / "stick.mp4", fps=fps, events=rec.get("events")
            )
        if consent == 3 and audio is not None:
            for video, start in (
                (raw_video, None),
                (ui_video, ui_frames[0][0] if ui_frames else None),
            ):
                if video is None:
                    continue
                try:
                    if audio.mux(video, start=start):
                        audio_files.append(video.name)
                    else:
                        audio_error = (
                            f"Mic audio unavailable for {video.name}: no samples in the clip."
                        )
                except OSError as exc:
                    audio_error = f"Mic audio unavailable for {video.name}: {exc}"
    finally:
        summary_text = format_try_summary(
            rec,
            folder,
            log_file,
            has_raw=raw_video is not None,
            has_ui=ui_video is not None,
            has_stick=stick_video is not None,
            show_score=show_score,
            audio_files=tuple(audio_files),
            audio_error=audio_error,
        )
        _write_durable(summary_file, summary_text)

    return TryBundle(
        folder=folder,
        raw_video=raw_video,
        ui_video=ui_video,
        stick_video=stick_video,
        summary_file=summary_file,
        json_file=json_path,
        log_file=log_file,
    )
