"""How hot the label videos get (app.evidence) for a YES and for a NO, on the front camera of group B.

    python -m scripts.experiments.heat_scales

The heat scales are a choice. This prints, per question, the highest value of the bar in the video: the
10%, 50% and 90% point of the clips with a YES and with a NO. A scale is useful when the two differ. It
also prints the jump sizes, for the scale of the distance. Nothing is learned here and nothing is saved."""

from __future__ import annotations

import os
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from app.demo import _measured
from app.evidence import evidence
from data.load_b import DEFAULT_ZIP, list_files, load_try, parse_name
from features.clues import compute


def _bars(names: list[str]) -> list[tuple[str, str, float]]:
    out = []
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name in names:
            task = parse_name(name)["task"]
            try:
                tr = load_try(z, name)
                clues = compute(task, tr.points, tr.t)
            except ValueError:  # no torso in the clip
                continue
            clues |= _measured(task, tr.points, tr.t, tr.meta["width"])
            if task == 3:
                out.append(("jump size", "all", clues["jump_size"]))
            for e in evidence(task, tr.points, tr.t, clues):
                if e.gauge is not None:
                    part = (tr.t >= e.start_s) & (tr.t <= e.end_s)
                    answer = "YES" if e.seen.answer else "NO"
                    out.append((e.seen.item, answer, float(e.gauge[part].max())))
    return out


def main() -> None:
    names = [n for n in list_files() if parse_name(n)["camera"] == 1 and parse_name(n)["task"] < 4]
    n = max((os.cpu_count() or 4) - 2, 1)
    with ProcessPoolExecutor(n) as pool:
        rows = [r for part in pool.map(_bars, [names[k::n] for k in range(n)]) for r in part]
    values = defaultdict(list)
    for item, answer, value in rows:
        values[item, answer].append(value)
    print(f"{len(names)} clips\n{'':10}{'':5}{'clips':>6}{'10%':>8}{'50%':>8}{'90%':>8}")
    for (item, answer), v in sorted(values.items()):
        low, middle, high = np.percentile(v, [10, 50, 90])
        print(f"{item:10}{answer:5}{len(v):6}{low:8.2f}{middle:8.2f}{high:8.2f}")


if __name__ == "__main__":
    main()
