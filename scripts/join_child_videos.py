"""Join every saved clip of a child into one video that the Load video button can play.

A run keeps one clip per try (`<name>/raw.mp4` next to `<name>.json`). For each child this writes

    <out>/<child>_all/raw.mp4    the child's clips back to back, in the order of log.csv
    <out>/<child>_all.json       child, age and consent, so the window does not ask for them

    python -m scripts.join_child_videos ~/Desktop/gross-motor-output
    python -m scripts.join_child_videos <run> --only K03 K04 --date 2026-11-29 --out <folder>
    python -m scripts.join_child_videos <run> --date 2026-11-29 --since 2026-11-29T13:54

Then click Load video in the window and pick `<child>_all/raw.mp4`, or
`python -m app.ui --video <out>/<child>_all/raw.mp4 --show-score`.

The picture jumps where one clip ends and the next begins. The .json lists those seconds
(`starts_s`), and the window starts afresh there: the attempt in progress ends, the child is looked
for again (app.ui.video_cuts). Without that, attempts ran on across the jump: 79 instead of 91 of
the testing-day attempts were found (2026-12-20).

With ffmpeg on the PATH the frames are copied as they are: the same pictures at the same times
as in the clips. Without it (or with --reencode) OpenCV writes the video again at one rate (FPS);
the clips were recorded at different rates (17 to 25 fps on testing day), so every frame then
stays on screen as long as it did in its own clip. Checked on the 98 testing-day clips,
2026-12-20, against each clip played alone (91 attempts found): copied, all 91 were found with
the same task and 88 with the same score; written again, 89 were found and 11 of the 88 shared
ones got another score. `ffmpeg -c copy` alone puts the frames of
clips with different rates at wrong times; giving every clip the same time scale first fixes it.
A copy is checked frame by frame against the clips, because clips whose rates are far apart (10
and 20 fps) do not decode after a copy; such a child's video is written again instead.

Children's videos stay where the run is: the default <out> is `<run>/joined`. The terminal gets
counts only unless --verbose.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

FPS = 30.0  # written again: above every live frame rate, so no frame of a clip is dropped
TIME_SCALE = "90000"  # copied: one clock for every clip, fine enough for any frame rate
SUFFIX = "_all"


def clips_by_child(run: Path, only=None, date=None, since=None) -> dict[str, list[dict]]:
    """log.csv rows that have a clip, per child, in time order. only: child codes; date: the
    start of the log's time, e.g. "2026-11-29"; since: the earliest time, "2026-11-29T13:54"."""
    with (run / "log.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r.get("time") or "")
    out: dict[str, list[dict]] = {}
    for row in rows:
        child = (row.get("child") or "").strip()
        if not child or (only and child not in only):
            continue
        time = row.get("time") or ""
        if (date and not time.startswith(date)) or (since and time < since):
            continue
        clip = run / Path(row["json_file"]).stem / "raw.mp4"
        if clip.is_file():
            out.setdefault(child, []).append({**row, "clip": clip})
    return out


def join(clips: list[Path], out_path: Path, reencode: bool = False) -> tuple[list[float], bool]:
    """Write the clips back to back to out_path. Returns the second each clip starts at, and
    whether the frames were copied as they are (False: written again)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(f".{out_path.stem}.part{out_path.suffix}")
    try:
        starts = None
        if not reencode and shutil.which("ffmpeg") is not None:
            starts = _copy(clips, part)
        copied = starts is not None
        if not copied:
            starts = _write_again(clips, part)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, out_path)
    return starts, copied


def _frames_and_fps(clip: Path) -> tuple[int, float, tuple[int, int]]:
    import cv2

    cap = cv2.VideoCapture(str(clip))
    try:
        frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not cap.isOpened() or frames <= 0 or not fps > 0:
            raise ValueError(f"cannot read {clip.parent.name}/{clip.name}")
        return frames, fps, size
    finally:
        cap.release()


def _copy(clips: list[Path], part: Path) -> list[float] | None:
    """ffmpeg, no new encoding: every frame as it is, at the time it had in its clip. None if
    the copy does not show the frames of the clips (it is then written again)."""
    facts = [_frames_and_fps(clip) for clip in clips]
    if len({size for _n, _fps, size in facts}) > 1:
        raise ValueError("the clips do not all have the same picture size")
    starts, start = [], 0.0
    for frames, fps, _size in facts:
        starts.append(round(start, 4))
        start += frames / fps
    ffmpeg = ["ffmpeg", "-v", "error", "-y"]
    same_clock = ["-an", "-c", "copy", "-video_track_timescale", TIME_SCALE]
    with tempfile.TemporaryDirectory(dir=part.parent, prefix=".join_") as tmp:  # same drive
        names = []
        for i, clip in enumerate(clips):
            names.append(f"{i}.mp4")
            _run([*ffmpeg, "-i", str(clip), *same_clock, str(Path(tmp) / names[-1])])
        (Path(tmp) / "list.txt").write_text("".join(f"file '{n}'\n" for n in names), "utf-8")
        listed = ["-f", "concat", "-safe", "0", "-i", str(Path(tmp) / "list.txt")]
        _run([*ffmpeg, *listed, *same_clock, "-f", "mp4", str(part)])
    return starts if _same_frames(clips, part) else None


def _same_frames(clips: list[Path], joined: Path) -> bool:
    import cv2
    import numpy as np

    both = cv2.VideoCapture(str(joined))
    try:
        for clip in clips:
            cap = cv2.VideoCapture(str(clip))
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    ok, copy = both.read()
                    if not ok or not np.array_equal(frame, copy):
                        return False
            finally:
                cap.release()
        return not both.read()[0]  # and nothing more
    finally:
        both.release()


def _run(command: list[str]) -> None:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise ValueError(f"ffmpeg stopped: {done.stderr.strip()[-200:]}")


def _write_again(clips: list[Path], part: Path, fps: float = FPS) -> list[float]:
    """OpenCV only: one frame rate, every frame held as long as it lasted in its clip."""
    import cv2

    writer, size, written, start, starts = None, None, 0, 0.0, []
    try:
        for clip in clips:
            cap = cv2.VideoCapture(str(clip))
            clip_fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not clip_fps > 0:
                cap.release()
                raise ValueError(f"cannot read {clip.parent.name}/{clip.name}")
            starts.append(round(written / fps, 4))  # the time of its first joined frame
            frames = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(part), fourcc, float(fps), size)
                elif (frame.shape[1], frame.shape[0]) != size:
                    raise ValueError("the clips do not all have the same picture size")
                frames += 1
                end = start + frames / clip_fps  # this frame is on screen until then
                while written / fps < end - 1e-9:
                    writer.write(frame)
                    written += 1
            cap.release()
            start += frames / clip_fps
        if writer is None:
            raise ValueError("no frames in these clips")
    finally:
        if writer is not None:
            writer.release()
    return starts


def join_child(child: str, rows: list[dict], out_dir: Path, reencode: bool = False) -> Path:
    """<out_dir>/<child>_all/raw.mp4 and the <child>_all.json that names the child."""
    video = out_dir / f"{child}{SUFFIX}" / "raw.mp4"
    starts, copied = join([r["clip"] for r in rows], video, reencode)
    meta = {
        "child": child,
        "age_months": int(rows[0]["age_months"]),
        "consent_level": int(rows[0].get("consent_level") or 1),
        "source": "joined",
        "frames_copied": copied,  # False: written again at FPS, pictures and times differ a little
        "joined_from": [r["clip"].parent.name for r in rows],
        "starts_s": starts,
    }
    record = video.parent.with_suffix(".json")
    record.write_text(json.dumps({"meta": meta}, indent=1), encoding="utf-8")
    return video


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="folder with log.csv, <name>/raw.mp4 and <name>.json")
    ap.add_argument("--only", nargs="*", help="only these child codes")
    ap.add_argument("--date", help="only tries of this day, e.g. 2026-11-29")
    ap.add_argument("--since", help="only tries from this time on, e.g. 2026-11-29T13:54")
    ap.add_argument("--out", type=Path, help="where the joined videos go (default: <run>/joined)")
    ap.add_argument("--reencode", action="store_true", help="write with OpenCV, not ffmpeg")
    ap.add_argument("--verbose", action="store_true", help="print one line per child")
    args = ap.parse_args(argv)
    run = args.run.expanduser()
    out_dir = (args.out or run / "joined").expanduser()
    children = clips_by_child(run, set(args.only or ()), args.date, args.since)
    if not children:
        print("No clips found.")
        return 1
    failed = 0
    for child, rows in children.items():
        try:
            video = join_child(child, rows, out_dir, args.reencode)
        except (OSError, ValueError) as exc:
            failed += 1
            print(f"A child was skipped: {exc}" if not args.verbose else f"{child}: {exc}")
            continue
        if args.verbose:
            print(f"{child}: {len(rows)} clips -> {video}")
    clips = sum(len(rows) for rows in children.values())
    print(f"{len(children) - failed} children, {clips} clips joined into {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
