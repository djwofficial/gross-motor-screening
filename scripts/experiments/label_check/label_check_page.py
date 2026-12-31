"""One offline web page on which a person answers doubtful sheet questions again (group B, CC0).

    PYTHONPATH=. python scripts/experiments/label_check/label_check_page.py LIST.csv OUT.html \
        [3.1a,3.1b] [marty] ["Marty: count touches and stops"]

LIST.csv has the columns q (1.2 .. 3.7, or a new one such as 3.1a) and file (e.g. B031_GMS_3_5_2), in
the order to show them; the third argument picks the questions and their order (without it: all).
A fourth argument (one word, e.g. the person's name) makes a file to send: that person opens it,
answers, and sends back the downloaded label_answers_<word>_<code>.csv; label_check_merge.py joins
them. The fifth argument is the title on the page.
The page draws the skeleton from the dataset's points, so nobody needs the videos, and adds measuring
help (label_check_marks.py): a line on the floor in body heights, the moment of take-off or landing,
where the standing foot was. It never shows or contains the earlier answer or what a model says, so
the new answers are not influenced by them.
Answers stay in the browser and are downloaded as a CSV: q, file, answer, detail, seconds, time,
camera. answer has the sheet's codes: Y / N, for 3.7 U / H / O (under half, half to one, over one body
height), C = can't tell. detail is the button that was pressed, e.g. "2" touches or "slide".
"""

import base64
import csv
import gzip
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from common.pick import pick_child
from data.load_b import DEFAULT_ZIP, FPS, list_files, read_file
from scripts.experiments.label_check.label_check_marks import foot_start, in_step, jump_frames, tape

PAGE = Path(__file__).with_name("label_check_page.html")


def child(frames) -> np.ndarray:
    if max(map(len, frames)) > 1:
        return pick_child(frames)
    return np.stack([f[0] if len(f) else np.zeros((25, 3), np.float32) for f in frames])


def packed(pts: np.ndarray) -> str:
    """Little-endian int16 x, y per frame and point (0, 0 = not found)."""
    xy = np.where(pts[..., 2:3] > 0.05, np.round(pts[..., :2]), 0).astype("<i2")
    return base64.b64encode(gzip.compress(xy.tobytes(), mtime=0)).decode()


def marks(questions: set[str], views: list[np.ndarray]) -> dict:
    """Measuring help for the questions asked about one attempt, from its three camera views."""
    out = {}
    if "1.3" in questions and (foot := foot_start(views)):
        out["foot"] = {"frame": foot["frame"], "spots": foot["spots"]}
    if any(q[0] == "3" for q in questions) and (jump := jump_frames(views)):
        out["jump"] = jump
        if "3.7" in questions and (line := tape(views, jump)):
            out["tape"] = line["marks"]
    return out


def main(list_csv: str, out: str, questions: str = "", share: str = "", title: str = "") -> None:
    with open(list_csv, encoding="utf-8") as f:
        todo = [(r["q"], r["file"]) for r in csv.DictReader(f)]
    if questions:
        todo = [(q, f) for pick in questions.split(",") for q, f in todo if q == pick]
    asked: dict[str, set[str]] = {}
    for q, name in todo:
        asked.setdefault(name.rsplit("_", 1)[0], set()).add(q)
    points = {}
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name in list_files():
            stem = Path(name).stem
            if stem.rsplit("_", 1)[0] in asked:
                frames = read_file(z, name)[0]
                if frames and max(map(len, frames)):
                    points[stem] = child(frames)
    missing = [name for _, name in todo if name not in points]
    if missing:
        raise SystemExit(f"not in the dataset: {missing[:5]}")
    help_lines = {}
    for attempt, qs in asked.items():
        names = [f"{attempt}_{camera}" for camera in (1, 2, 3)]
        if all(name in points for name in names):
            views = in_step([points[name] for name in names])
            points.update(zip(names, views, strict=True))
            help_lines[attempt] = marks(qs, views)
    clips = {name: packed(pts) for name, pts in points.items()}
    data = {"fps": FPS, "todo": todo, "clips": clips, "share": share, "title": title}
    data["marks"] = help_lines
    html = PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data))
    Path(out).write_text(html, encoding="utf-8")
    print(len(todo), "answers,", len({n for _, n in todo}), "clips,", len(clips), "camera views,")
    print(f"{Path(out).stat().st_size / 1e6:.1f} MB", out)


if __name__ == "__main__":
    main(*sys.argv[1:6])
