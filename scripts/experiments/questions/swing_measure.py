"""Long jump: do both arms swing? The body measures from which the computer learns the answer.

The measure itself is in app/swing.py, which says what far, quick, up and elbow mean.

    PYTHONPATH=. python scripts/experiments/questions/swing_measure.py OUT.csv

writes the numbers for every group B jump of runs/labels/T3h.csv and every camera. hops_before counts
other jumps in the 1.2 s before take-off; such a clip confuses a person who has to judge the swing.
upright is the middle trunk length as a share of the longest: low when the child is bent over most of the
time, which makes the torso length, and with it every number, wrong.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np

from app.swing import BEFORE_S, jump, measure
from common import body25 as b
from common.geometry import normalize
from features.clues import timeline


def main(out: str) -> None:
    import pandas as pd

    from data.load_b import DEFAULT_ZIP, FPS, list_files, read_file
    from scripts.experiments.label_check.label_check_page import child

    want = {f.rsplit("_", 1)[0] for f in pd.read_csv("runs/labels/T3h.csv").file}
    rows = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name in list_files():
            attempt, camera = Path(name).stem.rsplit("_", 1)
            if attempt not in want:
                continue
            frames = read_file(z, name)[0]
            if not frames or not max(map(len, frames)):
                continue
            points = child(frames)
            t = np.arange(len(points)) / FPS
            try:
                when = jump(points, t)
            except ValueError:
                when = None
            row = {"attempt": attempt, "camera": int(camera)}
            if when:
                row |= {"takeoff_s": when[0], "landing_s": when[1]} | (measure(points, t) or {})
                air = [e["start_s"] for e in timeline(3, points, t) if e["state"] == "air"]
                row["hops_before"] = sum(when[0] - BEFORE_S <= s < when[0] for s in air)
                trunk = normalize(points)[:, [b.NECK, b.MID_HIP], :2]
                trunk = np.linalg.norm(trunk[:, 0] - trunk[:, 1], axis=1)
                row["upright"] = 1 / np.nanpercentile(trunk, 95)  # the middle value is 1
            rows.append(row)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(out, index=False)
    for camera, d in table.groupby("camera"):
        print(
            f"camera {camera}: {len(d)} clips, {int(d.takeoff_s.notna().sum())} with a standing jump, "
            f"{int(d.far.notna().sum())} with both arms in sight"
        )


if __name__ == "__main__":
    main(sys.argv[1])
