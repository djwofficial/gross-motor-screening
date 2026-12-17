"""Play every saved raw.mp4 of a run through the Load video path and compare with its saved try.

For each `<name>/raw.mp4` that has a `<name>.json` next to it (app.session bundles), the clip goes
through the same code as the Load video button (PoseStream on the file -> app.demo.DemoRunner with
source="video", no window), and the attempt it finds is compared with the try saved live: task,
leg, score and the main clue.

    python -m scripts.check_raw_videos ~/Desktop/gross-motor-output --only K03 K04
    python -m scripts.check_raw_videos <run> --report <encrypted drive>/raw_check.csv

Everything stays on this computer: the report is a CSV you choose the place of (for children's
runs: the encrypted drive), the terminal only gets counts unless --verbose. The pose model may
differ from the live session's (--pose-mode, --device), so small clue differences are expected.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

MAIN_CLUE = {1: "one_foot_s", 2: "hops", 3: "jump_size"}
FIELDS = [
    "name",
    "saved_task",
    "saved_leg",
    "saved_score",
    "attempts_found",
    "video_task",
    "video_leg",
    "video_score",
    "task_match",
    "leg_match",
    "score_match",
    "main_clue",
    "saved_clue",
    "video_clue",
    "frames",
    "seconds_to_process",
    "note",
]


def play(video: Path, pose_mode: str, device: str, detect_every: int | None = None):
    """The saved tries (as dicts) the Load video path makes of one clip, and its frame count."""
    from app.demo import DemoRunner
    from app.ui import video_opener

    opener = (
        video_opener(pose_mode, device)
        if detect_every is None
        else video_opener(pose_mode, device, detect_every)
    )
    stream, size = opener(video)
    with tempfile.TemporaryDirectory() as tmp:
        runner = DemoRunner(tmp, mode="gesture", frame_size=size, source="video")
        try:
            for key in ["X", "ENTER", "4", "8", "ENTER", "1", "ENTER"]:  # dummy child, consent 1
                runner.press(key)
            frames = 0
            while (item := stream.read()) is not None:
                runner.feed(item)
                frames += 1
            runner.stream_ended()
            docs = [json.loads(p.read_text(encoding="utf-8")) for p in runner.saved]
        finally:
            stream.close()
            runner.close()
    return docs, frames


def best(docs: list[dict], task: int) -> dict | None:
    """The attempt to compare: the first one of the saved task, else the first one."""
    same = [d for d in docs if d["meta"]["task"] == task]
    return (same or docs or [None])[0]


def check(folder: Path, pose_mode: str, device: str) -> dict:
    saved = json.loads(folder.with_suffix(".json").read_text(encoding="utf-8"))
    task, leg = int(saved["meta"]["task"]), saved["meta"].get("leg")
    key = MAIN_CLUE[task]
    row = dict.fromkeys(FIELDS, "")
    row.update(
        name=folder.name,
        saved_task=task,
        saved_leg=leg,
        saved_score=saved.get("score"),
        main_clue=key,
        saved_clue=round(float(saved["clues"].get(key, 0.0)), 3),
    )
    t0 = time.monotonic()
    try:
        docs, frames = play(folder / "raw.mp4", pose_mode, device)
    except (OSError, RuntimeError, ValueError) as exc:
        row["note"] = f"error: {exc}"
        return row
    row.update(frames=frames, seconds_to_process=round(time.monotonic() - t0, 1))
    row["attempts_found"] = len(docs)
    got = best(docs, task)
    if got is None:
        row.update(task_match=False, leg_match=False, score_match=False, note="no attempt found")
        return row
    row.update(
        video_task=got["meta"]["task"],
        video_leg=got["meta"].get("leg"),
        video_score=got.get("score"),
        video_clue=round(float(got["clues"].get(key, 0.0)), 3),
    )
    row["task_match"] = row["video_task"] == task
    row["leg_match"] = task == 3 or row["video_leg"] == leg
    row["score_match"] = bool(row["task_match"]) and row["video_score"] == row["saved_score"]
    if len(docs) > 1:
        row["note"] = f"{len(docs)} attempts in one clip"
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="folder with <name>/raw.mp4 and <name>.json")
    ap.add_argument("--only", nargs="*", help="only tries whose name starts with one of these")
    ap.add_argument("--skip", nargs="*", default=[], help="skip names that start with these")
    ap.add_argument("--report", type=Path, help="CSV with one row per clip")
    ap.add_argument("--device", default="cpu" if sys.platform == "darwin" else "cuda")
    ap.add_argument(
        "--pose-mode",
        default="lightweight" if sys.platform == "darwin" else "balanced",
        choices=["balanced", "lightweight", "performance"],
    )
    ap.add_argument("--verbose", action="store_true", help="print one line per clip")
    args = ap.parse_args(argv)

    def wanted(name: str) -> bool:
        prefix = name.split("_task")[0]
        if args.only and prefix not in args.only:
            return False
        return prefix not in args.skip

    folders = sorted(
        p.parent
        for p in args.run.glob("*/raw.mp4")
        if p.parent.with_suffix(".json").exists() and wanted(p.parent.name)
    )
    if not folders:
        print("No <name>/raw.mp4 with a <name>.json found.")
        return 1
    rows = []
    for i, folder in enumerate(folders, 1):
        row = check(folder, args.pose_mode, args.device)
        rows.append(row)
        if args.verbose:
            print(
                f"[{i}/{len(folders)}] {row['name']}: found {row['attempts_found'] or 0}, "
                f"task {row['saved_task']}->{row['video_task']}, "
                f"score {row['saved_score']}->{row['video_score']}, "
                f"{row['main_clue']} {row['saved_clue']}->{row['video_clue']} {row['note']}"
            )
        else:
            print(f"\r{i}/{len(folders)} clips", end="", flush=True)
    if not args.verbose:
        print()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Report: {args.report}")
    n = len(rows)
    found = sum(1 for r in rows if r["attempts_found"])
    print(f"Clips: {n}")
    print(f"Attempt found:      {found}/{n}")
    for label, key in (("Same task", "task_match"), ("Same leg", "leg_match")):
        print(f"{label + ':':<19} {sum(1 for r in rows if r[key] is True)}/{n}")
    print(f"Same score:         {sum(1 for r in rows if r['score_match'] is True)}/{n}")
    for task in (1, 2, 3):
        sub = [r for r in rows if r["saved_task"] == task]
        if sub:
            ok = sum(1 for r in sub if r["task_match"] is True)
            same = sum(1 for r in sub if r["score_match"] is True)
            print(f"  task {task}: {len(sub)} clips, same task {ok}, same score {same}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
