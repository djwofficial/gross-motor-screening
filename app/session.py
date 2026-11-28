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

from common.body25 import LABELS, TASKS
from common.format import Try, validate
from model.predict import CHECK_BY_TEACHER_BELOW

DEFAULT_OUT_DIR = Path.home() / "Desktop" / "gross-motor-output"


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
                    "score": "" if check else score,
                    "confidence": f"{confidence:.2f}",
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
    if check or score is None or score == "":
        verdict = "Check by teacher"
    else:
        s_int = int(score)
        verdict = f"{s_int} {LABELS.get(s_int, '')}".strip()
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
        f"Confidence      : {confidence:.0%} ({confidence:.2f})",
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
) -> Path:
    """Write ui.mp4: mirrored camera frame + mirrored BODY_25 skeleton + Cyber HUD overlay."""
    import cv2

    from app.screen import draw_skeleton
    from viz.replay import state_at

    if not raw_frames:
        raise ValueError("raw_frames must not be empty")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = _even_frame_size(raw_frames[0])

    meta = rec.get("meta") or {}
    meta_w = float(meta.get("width") or w)
    meta_h = float(meta.get("height") or h)
    sx, sy = w / max(meta_w, 1.0), h / max(meta_h, 1.0)

    child = str(meta.get("child", ""))
    age_months = int(meta.get("age_months", 0))
    task = int(meta.get("task", 1))
    task_name = TASKS.get(task, f"task {task}")
    try_n = int(meta.get("try", 1))
    leg = str(meta.get("leg", ""))
    leg_part = "" if task == 3 or not leg else f" (Leg {leg})"

    check = bool(rec.get("check_by_teacher", False))
    score = rec.get("score")
    confidence = float(rec.get("confidence", 0.0))
    if check or score is None or score == "":
        verdict = "Check by teacher"
        verdict_bgr = (255, 140, 197)  # purple
    else:
        s_int = int(score)
        verdict = f"{s_int} {LABELS.get(s_int, '')}".strip()
        verdict_bgr = {0: (85, 51, 255), 1: (61, 255, 198), 2: (106, 255, 0)}.get(
            s_int, (255, 229, 0)
        )
    reasons = str(rec.get("reasons") or "")
    events = rec.get("events")
    duration = float(tr.duration)

    top_h = max(12, min(48, h // 6))
    bot_h = max(12, min(52, h // 6))
    cyan_bgr = (255, 229, 0)
    text_bgr = (255, 248, 232)
    surface_bgr = np.array([36, 17, 10], dtype=np.float32)
    font_scale = max(0.32, min(0.62, w / 1600.0))
    thick = 1 if w < 900 else 2

    top_left = f"GROSS MOTOR SCREENING | Child {child} ({age_months}m) | Task {task}: {task_name}{leg_part}"
    bottom_line = f"Try #{try_n} | {verdict} | Confidence {confidence:.0%} | {reasons}"

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open a video writer for {out_path}")
    try:
        for i, raw in enumerate(raw_frames):
            base = _fit_frame(raw, w, h)
            img = cv2.flip(base, 1).copy()

            p_idx = min(i, len(tr.points) - 1)
            pts = tr.points[p_idx].copy()
            ok = pts[:, 2] > 0
            pts[:, 0] = np.where(ok, w - pts[:, 0] * sx, 0.0)
            pts[:, 1] = np.where(ok, pts[:, 1] * sy, 0.0)
            draw_skeleton(img, pts, 1.0, 0.0, 0.0)

            img[:top_h] = (img[:top_h].astype(np.float32) * 0.22 + surface_bgr * 0.78).astype(
                np.uint8
            )
            cv2.line(img, (0, top_h - 1), (w - 1, top_h - 1), cyan_bgr, 1)

            img[h - bot_h :] = (
                img[h - bot_h :].astype(np.float32) * 0.18 + surface_bgr * 0.82
            ).astype(np.uint8)
            cv2.line(img, (0, h - bot_h), (w - 1, h - bot_h), verdict_bgr, 2)

            t_i = float(tr.t[min(i, len(tr.t) - 1)])
            st = state_at(events, t_i)
            top_right = f"t = {t_i:.2f}s / {duration:.2f}s" + (f" [{st}]" if st else "")

            ty_top = max(10, int(top_h * 0.68))
            cv2.putText(
                img,
                top_left,
                (10, ty_top),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_bgr,
                thick,
                cv2.LINE_AA,
            )
            (tw, _), _ = cv2.getTextSize(top_right, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            if w - tw - 12 > w // 2:
                cv2.putText(
                    img,
                    top_right,
                    (w - tw - 10, ty_top),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    cyan_bgr,
                    1,
                    cv2.LINE_AA,
                )

            ty_bot = h - bot_h + max(10, int(bot_h * 0.66))
            cv2.putText(
                img,
                bottom_line,
                (10, ty_bot),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                verdict_bgr,
                thick,
                cv2.LINE_AA,
            )
            writer.write(img)
    finally:
        writer.release()
    return out_path


def save_try_bundle(
    json_path: Path,
    raw_frames: list[np.ndarray] | None = None,
    *,
    force_videos: bool = False,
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
    summary_file = folder / "summary.txt"
    try:
        if frames_to_write and consent == 3:
            raw_video = render_raw_video(folder / "raw.mp4", frames_to_write, fps)
            ui_video = render_ui_video(tr, rec, folder / "ui.mp4", frames_to_write, fps)
        if want_video and consent in (2, 3):
            from viz.replay import render as render_stick_video

            stick_video = render_stick_video(
                tr, folder / "stick.mp4", fps=fps, events=rec.get("events")
            )
    finally:
        summary_text = format_try_summary(
            rec,
            folder,
            log_file,
            has_raw=raw_video is not None,
            has_ui=ui_video is not None,
            has_stick=stick_video is not None,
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
