"""EXPERIMENT (2026-12-20), task 3, group B. Changes no model, no app code and no data.

A  Does the clue feet_visible help the score forest? feet_visible = share of the jump window's frames
   with both ankles at score > 0.1 and not within 2% of the bottom or side edges. Window = the
   hip-only jump of t3_repair.py (first full jump) -0.5 / +0.5 s, the whole clip without one.
   Same forest, rows, splits and noise range as t3_filter_compare.py; both models train on all views.
B  feet_out_detector.py against the outframe list of filter 1 v2 (reasons outframe and both).

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/feet_out_test.py
"""

from __future__ import annotations

import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

import feet_out_detector as fo  # noqa: E402
from t3_filter_compare import (  # noqa: E402
    FOLDS,
    LABELS,
    REPEATS,
    SEED,
    WORKERS,
    load,
    measures,  # noqa: E402
    noise_range,
)
from t3_repair import PAD, read_views  # noqa: E402

from common.pick import pick_child  # noqa: E402
from data.load_b import DEFAULT_ZIP, HEIGHT, WIDTH, list_files, parse_name  # noqa: E402
from live.convert import HALPE_TO_BODY25  # noqa: E402
from model.train_rf import features_for, make_forest  # noqa: E402

REPORTS = ROOT / "reports"
DATE = "2026-12-20"
SIZE, S_B = (WIDTH, HEIGHT), 0.1
S_ABOVE = float(np.nextafter(np.float32(S_B), np.float32(1)))  # ">= this" is "> 0.1"
NEW, CONTROL = "M0 + feet_visible", "M0 other seed"
RUNS = ("M0", NEW, CONTROL)


def view_shares(names: list[str]) -> list[dict]:
    """Per view: the clue, the detector, and the detector with the list's own window."""
    rows = []
    views = {v["file"]: v for v in read_views(names)}
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        for name in names:
            v = views.get(Path(name).stem)
            if v is None:
                continue  # under 30 frames
            ankles, t = fo.from_body25_json(json.loads(z.read(name)), pick_child), v["t"]
            same = fo.from_body25(v["points"])
            assert np.array_equal(ankles[..., :2], same[..., :2])  # load_try only clips scores

            def window(jump: tuple | None) -> tuple[float, float] | None:
                return None if jump is None else (jump[0] - PAD, jump[1] + PAD)

            hip, ankle = window(v["hip_jump"]), window(v["jump"])
            new = fo.check(ankles, SIZE, S_B, t, hip)
            # the same points in the live layout must give the same answer
            halpe = np.zeros((len(t), 26, 3), np.float32)
            halpe[:, HALPE_TO_BODY25] = v["points"]
            assert (
                fo.check(fo.from_rtmpose(halpe[..., :2], halpe[..., 2]), SIZE, S_B, t, hip) == new
            )

            # the clue: no margin at the top edge
            a = ankles.copy()
            a[..., 1] = np.maximum(a[..., 1], HEIGHT / 2)
            rows.append(
                {
                    "view": v["file"],
                    "hip_jump": v["hip_jump"] is not None,
                    "jump": v["jump"] is not None,
                    "apart_s": abs(hip[0] - ankle[0]) if hip and ankle else np.nan,
                    "feet_visible": fo.check(a, SIZE, S_ABOVE, t, hip).visible_share,
                    "share": new.visible_share,
                    "flag": new.status == fo.FEET_OUT,
                    "share_no_margin": fo.check(ankles, SIZE, S_B, t, hip, margin=-9).visible_share,
                    "list_window": fo.check(ankles, SIZE, S_B, t, ankle).visible_share,
                    "list_rule": fo.check(ankles, SIZE, S_ABOVE, t, ankle, margin=-9).visible_share,
                }
            )
    return rows


def predict_fold(job: tuple) -> dict[str, np.ndarray]:
    x, y, train, test = job
    out = {}
    for run in RUNS:
        use = x if run == NEW else x[:, :-1]
        forest = make_forest(1 if run == CONTROL else 0).set_params(n_jobs=1)
        out[run] = forest.fit(use[train], y[train]).predict(use[test])
    return out


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    m, bad, said = measures(y, p), y == 0, p == 0
    return {
        "macro-F1": m["macro_f1"],
        "kappa": m["kappa"],
        "Bad sens.": float(said[bad].mean()) if bad.any() else np.nan,
        "specificity": float((~said[~bad]).mean()) if (~bad).any() else np.nan,
        "wrong Bad": int((said & ~bad).sum()),
        "Bad caught": int((said & bad).sum()),
    }


def part_a(d: pd.DataFrame, pool: ProcessPoolExecutor) -> list[str]:
    cols = features_for(3)
    x, y = d[[*cols, "feet_visible"]].to_numpy(float), d["label"].to_numpy(int)
    child = d["child"].to_numpy()
    splits = [
        (r, f, train, test)
        for r in range(REPEATS)
        for f, (train, test) in enumerate(
            GroupKFold(FOLDS, shuffle=True, random_state=SEED + r).split(d, y, child)
        )
    ]
    found = list(pool.map(predict_fold, [(x, y, train, test) for _, _, train, test in splits]))
    pred = {run: np.full((REPEATS, len(d)), -1) for run in RUNS}
    for (r, _, _, test), got in zip(splits, found, strict=True):
        for run in RUNS:
            pred[run][r, test] = got[run]

    # M0 must be the M0 of t3_filter_compare
    old = pd.read_csv(REPORTS / f"t3_filter_compare_{DATE}.csv")
    old = old[(old["run"] == "M0") & ~old["filter2"] & (old["test"] == "same")]
    clean = (d["reason"] == "").to_numpy()
    now = [measures(y[te[clean[te]]], pred["M0"][r, te[clean[te]]])["macro_f1"] for r, _, te, _ in
           [(r, f, te, tr) for r, f, tr, te in splits]]  # fmt: skip
    assert np.allclose(old["macro_f1"], now, atol=1e-5), "M0 differs from t3_filter_compare"

    sets = {
        "ALL VIEWS": np.ones(len(d), bool),
        "CLEAN VIEWS (not in the filter 1 v2 list)": clean,
        "FEET-OUT VIEWS (reason outframe or both)": d["feet_out"].to_numpy(),
    }
    out = [
        "A. CLUE feet_visible",
        f"  M0 = the {len(cols)} clues the model uses now. {REPEATS} x GroupKFold({FOLDS}) by child, the "
        "same splits for all; both train",
        "  on all views. Mean +- spread (sd) over the repeats. M0 reproduces t3_filter_compare exactly.",
        f"  Window from the hip-only jump in {int(d['hip_jump'].sum())} of {len(d)} views, whole clip "
        "in the others.",
        "  median feet_visible, Bad / Good / Perfect:",
    ]
    nj = ~d["jump"].to_numpy()
    for name, m in (
        ("clean", clean),
        ("feet-out", d["feet_out"].to_numpy()),
        ("no jump found by the normal clues", nj),
    ):
        g = d[m].groupby("label")["feet_visible"]
        cells = " / ".join(f"{v:.2f} (n={n})" for v, n in zip(g.median(), g.size(), strict=True))
        out.append(f"    {name:<36}{cells}")
    names = list(scores(y, y))
    for title, m in sets.items():
        n_bad = int((y[m] == 0).sum())
        out += ["", f"  {title}: {int(m.sum())} views, {n_bad} Bad, {int(m.sum()) - n_bad} not Bad"]
        out.append(f"  {'':<20}" + "".join(f"{c:>16}" for c in names))
        for run in RUNS:
            s = pd.DataFrame([scores(y[m], p[m]) for p in pred[run]])
            out.append(
                f"  {run:<20}"
                + "".join(
                    f"{f'{s[c].mean():.1f} +- {s[c].std():.1f}':>16}"
                    if c in names[-2:]
                    else f"{f'{s[c].mean():.3f} +- {s[c].std():.3f}':>16}"
                    for c in names
                )
            )
        out.append("  against M0, paired over the folds: won / lost, mean difference [95% range]")
        for run in RUNS[1:]:
            cells = []
            for c in names[:4]:
                diff = []
                for r, _, _, test in splits:
                    w = test[m[test]]
                    a, b = (scores(y[w], pred[k][r, w])[c] for k in (run, "M0"))
                    diff.append(a - b)
                diff = np.array(diff)
                diff = diff[np.isfinite(diff)]
                mean, lo, hi = noise_range(diff)
                word = "noise" if lo <= 0 <= hi else "BETTER" if mean > 0 else "WORSE"
                cells.append(
                    f"    {run:<20}{c:<13}{int((diff > 0).sum()):>3} / {int((diff < 0).sum()):<4}"
                    f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}] {word}"
                )
            out += cells
    out += ["", "  Called Bad, mean per repeat, M0 -> M0 + feet_visible:"]
    for name, m in (
        ("feet-out, no jump found", d["feet_out"].to_numpy() & nj),
        ("feet-out, jump found", d["feet_out"].to_numpy() & ~nj),
        ("clean, no jump found", clean & nj),
        ("clean, jump found", clean & ~nj),
    ):
        cells = []
        for k, label in enumerate(LABELS):
            w = m & (y == k)
            a, b = (float((pred[run][:, w] == 0).sum() / REPEATS) for run in RUNS[:2])
            cells.append(f"{label} {a:.1f} -> {b:.1f} of {int(w.sum())}")
        out.append(f"    {name:<26}" + "; ".join(cells))
    m = d["feet_out"].to_numpy()

    def bad_calls(run: str, true_bad: bool) -> float:
        return float(((pred[run][:, m] == 0) & ((y[m] == 0) == true_bad)).sum() / REPEATS)

    out += [
        "",
        "  CONCLUSION: don't add feet_visible to the model. On all and on clean views every difference is",
        "  inside the noise. On feet-out views it saves some wrong Bad calls "
        f"({bad_calls('M0', False):.1f} -> {bad_calls(NEW, False):.1f} of {int((m & (y > 0)).sum())}), but",
        f"  loses real Bads ({bad_calls('M0', True):.1f} -> {bad_calls(NEW, True):.1f} of "
        f"{int((m & (y == 0)).sum())}): the wrong trade for a screening aid. 12 Bad views are few, so",
        "  that loss is not proven either. Marty's ankle_missing (exp_t3_feet.py, 2026-11-25) gave the same",
        "  picture: no F1 gain (docs/task_cards/marty_2026-11-23_t3_experiments.md, section 9).",
    ]
    return out


def part_b(d: pd.DataFrame) -> list[str]:
    listed, flag = d["feet_out"], d["flag"]
    assert ((d["list_rule"] < fo.MIN_VISIBLE) == listed).all(), "can't reproduce the list"

    def counts(name: str, f: pd.Series) -> str:
        a, b, c = int((f & listed).sum()), int((f & ~listed).sum()), int((~f & listed).sum())
        same = int((f == listed).sum())
        return (
            f"  {name:<46}{int(f.sum()):>7}{a:>7}{b:>15}{c:>11}{100 * same / len(d):>10.1f}%"
            f"{a / (a + c):>8.2f}{a / (a + b):>11.2f}"
        )

    low = fo.MIN_VISIBLE
    out = [
        "",
        "B. DETECTOR scripts/experiments/task3_cleaning/feet_out_detector.py (a rule, nothing trained)",
        f"  Flag: both ankles (score >= s_min, {100 * fo.MARGIN:.0f}% inside the frame) visible in under "
        f"{100 * low:.0f}% of the jump window.",
        f"  Test: {len(d)} group B views, s_min {S_B}, hip-only jump window. Reference: the "
        f"{int(listed.sum())} views with reason outframe",
        "  or both. That list is the same kind of rule (ankle-based window, no margin), not a human "
        "check.",
        f"  {'':<46}{'flagged':>7}{'both':>7}{'only detector':>15}{'only list':>11}{'agree':>11}"
        f"{'recall':>8}{'precision':>11}",
        counts("detector", flag),
        counts("  without the 2% margin", d["share_no_margin"] < low),
        counts("  with the ankle-based window of the list", d["list_window"] < low),
        "",
        "  flagged by expert label, Bad / Good / Perfect: "
        + " / ".join(
            f"{int((flag & (d['label'] == k)).sum())} of {int((d['label'] == k).sum())}"
            for k in (0, 1, 2)
        ),
        "  flagged by camera 1 / 2 / 3: "
        + " / ".join(
            f"{int((flag & (d['camera'] == k)).sum())} of {int((d['camera'] == k).sum())}"
            for k in (1, 2, 3)
        ),
    ]
    none = ~d["jump"]
    out.append(
        f"  views where the normal clues find no jump ({int(none.sum())}): flagged Bad / Good / Perfect "
        + " / ".join(
            f"{int((flag & none & (d['label'] == k)).sum())} of "
            f"{int((none & (d['label'] == k)).sum())}"
            for k in (0, 1, 2)
        )
    )
    extra, lost = flag & ~listed, ~flag & listed
    by_margin = int((d.loc[extra, "share_no_margin"] >= low).sum())
    moved = d.loc[lost, "apart_s"]
    out += [
        "",
        f"  Why they differ: {by_margin} of the {int(extra.sum())} extra flags come only from the 2% margin "
        "(ankles found, but at the",
        f"  edge). In {int((moved > 0.15).sum())} of the {int(lost.sum())} missed views the hip-only window "
        f"starts elsewhere (more than 0.15 s; median {moved.median():.1f} s",
        "  from the ankle-based one), so it can look at a moment when the feet are still in the picture.",
    ]
    for title, m in (("ONLY THE DETECTOR", flag & ~listed), ("ONLY THE LIST", ~flag & listed)):
        out += [
            "",
            f"  {title} ({int(m.sum())} views): visible share of the detector / without margin / list",
        ]
        items = [
            f"{v.view} {v.share:.2f}/{v.share_no_margin:.2f}/{v.list_rule:.2f}"
            for v in d[m].sort_values("view").itertuples()
        ]
        out += ["    " + "   ".join(items[i : i + 3]) for i in range(0, len(items), 3)]
    out += [
        "",
        "  LIVE FORMAT: the app's pose output is Halpe-26 (rtmlib BodyWithFeet), not COCO-17; the ankles",
        "  are 15 and 16 in both, and from_rtmpose takes either. All views rearranged to Halpe-26 give",
        "  the same result as BODY_25. No real RTMPose points were tested here.",
        "  s_min FOR RTMPOSE IS NOT SET: these scores come from OpenPose. Set it from live webcam clips",
        "  with the feet in and out of the picture, not from this test. (live/quality.py uses 0.3.)",
    ]
    return out


def main() -> None:
    d = load()
    d["feet_out"] = d["reason"].isin(["outframe", "both"])
    names = [n for n in list_files() if parse_name(n)["task"] == 3]
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = pool.map(view_shares, [names[i :: WORKERS * 2] for i in range(WORKERS * 2)])
        shares = pd.DataFrame([r for p in parts for r in p])
        d = d.merge(shares, on="view", validate="1:1", how="left")
        assert d["share"].notna().all() and len(d) == len(shares)
        out = [
            "Task 3: feet out of the picture. Group B only. No model, app code or data was changed.",
            "",
            *part_a(d, pool),
        ]
    out += part_b(d)
    text = "\n".join(out)
    print(text)
    (REPORTS / f"t3_feet_out_{DATE}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
