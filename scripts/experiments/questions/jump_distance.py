"""Are long jumps of children who stand far from the camera scored too low, and does features/distance.py help?

    python scripts/experiments/questions/jump_distance.py

Group B, task 3. The forest is made like models/task3_rf.joblib (model.train_rf, clues as they are) and scores
children it did not see (GroupKFold by child, 5 folds, 5 forest seeds). Distances are in body lengths (neck to
ankles), compared with features.distance.USUAL. Printed for the front camera, like our webcam:
macro-F1 and kappa with and without the correction; how far the score is from the expert's (score minus
expert, and the share that is too low) for children who stand far, in the middle and close; how many of the
expert's Bad are found and how many are called Perfect; and with --usual the number USUAL itself. The forest is
not trained with corrected clues: that gave the same result (2026-12-23).
"""

import sys
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common import body25 as b  # noqa: E402
from data.load_b import DEFAULT_ZIP, list_files, load_try, parse_name  # noqa: E402
from features.clues import timeline_and_compute  # noqa: E402
from features.distance import STAND_S, USUAL, seen_from_usual  # noqa: E402
from model.train_rf import _kappa, _macro_f1, features_for, make_forest  # noqa: E402

FRONT, WIDTH, FAR, CLOSE = 1, 1920, 1.15, 0.87
SEEDS, FOLDS = 5, 5
CLUES = features_for(3)


def away(points: np.ndarray, t: np.ndarray, events: list[dict]) -> float:
    """Picture widths per standing body, without the limits of features.distance."""
    air = next((e["start_s"] for e in events if e["state"] == "air"), None)
    if air is None:
        return np.nan
    p = np.where(points[..., 2:] > 0.1, points[..., :2], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without a foot
        body = np.nanmean(p[:, [b.R_ANKLE, b.L_ANKLE], 1], axis=1) - p[:, b.NECK, 1]
    body = body[(t <= max(air - STAND_S, t[0] + 0.2)) & np.isfinite(body)]
    return WIDTH / np.percentile(body, 75) if len(body) >= 3 else np.nan


def look(name: str) -> dict | None:
    try:
        with zipfile.ZipFile(DEFAULT_ZIP) as z:
            tr = load_try(z, name)
    except ValueError:  # under 30 frames
        return None
    events, clues = timeline_and_compute(3, tr.points, tr.t)
    after = seen_from_usual(clues, tr.points, tr.t, WIDTH)
    row = {k: tr.meta[k] for k in ("child", "camera", "label_index")}
    row["away"] = away(tr.points, tr.t, events)
    return row | clues | {f"far {k}": v for k, v in after.items()}


def fold(job: tuple) -> tuple:
    seed, x, far, y, train, test = job
    forest = make_forest(seed).fit(x[train], y[train])
    return seed, test, forest.predict(x[test]), forest.predict(far[test])


def main() -> None:
    names = [n for n in list_files() if parse_name(n)["task"] == 3]
    with ProcessPoolExecutor() as pool:
        d = pd.DataFrame([r for r in pool.map(look, names, chunksize=8) if r])
    front = (d.camera == FRONT).to_numpy()
    print(f"USUAL = {d.away[front].median():.2f} (in the code {USUAL})")
    if "--usual" in sys.argv:
        return
    x, far = d[CLUES].to_numpy(), d[[f"far {c}" for c in CLUES]].to_numpy()
    y, kid = d.label_index.to_numpy(int), d.child.to_numpy(str)
    said = np.zeros((2, SEEDS, len(d)), int)
    jobs = [
        (s, x, far, y, a, b_) for s in range(SEEDS) for a, b_ in GroupKFold(FOLDS).split(x, y, kid)
    ]
    with ProcessPoolExecutor(5) as pool:
        for s, test, *answers in pool.map(fold, jobs):
            said[0, s, test], said[1, s, test] = answers
    z = (d.away / USUAL).to_numpy()
    where = {
        "far": front & (z >= FAR),
        "middle": front & (z > CLOSE) & (z < FAR),
        "close": front & (z <= CLOSE),
    }
    for name, runs in zip(("as it was", "corrected"), said, strict=True):

        def mean(part, fn, runs=runs) -> float:
            return float(np.mean([fn(r[part], y[part]) for r in runs]))

        f1, kappa = (mean(front, lambda r, e, m=m: m(e, r)) for m in (_macro_f1, _kappa))
        all_f1 = mean(front | True, lambda r, e: _macro_f1(e, r))
        print(f"{name}: front macro-F1 {f1:.3f} kappa {kappa:.3f} (all cameras F1 {all_f1:.3f})")
        for k, part in where.items():
            print(
                f"   {k:7s}{part.sum():4d} jumps: score minus expert "
                f"{mean(part, lambda r, e: (r - e).mean()):+.2f}, too low "
                f"{mean(part, lambda r, e: (r < e).mean()):.0%}, too high "
                f"{mean(part, lambda r, e: (r > e).mean()):.0%}"
            )
        bad = front & (y == 0)
        print(
            f"   {bad.sum()} Bad: found {mean(bad, lambda r, e: (r == 0).mean()):.0%}, called Perfect "
            f"{mean(bad, lambda r, e: (r == 2).mean()):.0%}"
        )


if __name__ == "__main__":
    main()
