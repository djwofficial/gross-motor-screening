"""EXPERIMENT (2026-12-20), task 3, group B: final comparison of the cleaned training sets, and the V1
model file. Changes no existing file: writes a report and models/task3_rf_v1.joblib.

Versions (training rows): R0 all views; F4 = R0 minus filter 4 (lifted); V1 = F4 with the time of the
slow clips corrected (B056, B059, B064, B207, as in t3_slow_video.py; also when they are tested);
V1L = V1 minus the 17 confirmed label errors of filters 2 and 3; M1 = R0 minus filter 1 v2.
10 repeats of 5 folds by child, the same for every version, forest seeds 1 to 5. Every child is scored
by forests that never saw that child. Test 1 = all views, original expert labels. Test 2 = views in no
drop list (filter 1, filter 4, the 17 label errors).
Min, max and wins: 10 repeats, each the mean of its 5 seeds. 95% range: the 103 children drawn again
2000 times, on the mean of the 50 runs.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/t3_final_compare.py      (about 5 minutes)
      ... --report   rewrites the report from the saved runs
      ... --out DIR  writes the report and the model file to DIR, not to reports/ and models/
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: far less memory per worker

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from filter4_levitating import read_hops  # noqa: E402
from t3_clean_compare import remove_lists  # noqa: E402
from t3_filter4_compare import FOLDS, LABELS, REPEATS, SEED, load  # noqa: E402
from t3_slow_video import G, read_clues, score  # noqa: E402

from data.load_b import DEFAULT_ZIP  # noqa: E402
from model.train_rf import features_for, make_forest  # noqa: E402

REPORTS, MODEL = ROOT / "reports", ROOT / "models" / "task3_rf_v1.joblib"
NAME = "t3_final_compare_2026-12-20"
TEXT_FILE, SCORE_FILE = REPORTS / f"{NAME}.txt", REPORTS / f"{NAME}.csv"
PROB_FILE = REPORTS / f"{NAME}_probs.csv"
SLOW = ("B056", "B059", "B064", "B207")
VERSIONS = {
    "R0": "all views",
    "F4": "without lifted clips",
    "V1": "F4 + slow clips corrected",
    "V1L": "V1 without 17 label errors",
    "M1": "without filter 1 (reference)",
}
METRICS = {
    "macro_f1": "macro F1",
    "kappa": "kappa",
    "f1_bad": "F1 Bad",
    "f1_good": "F1 Good",
    "f1_perfect": "F1 Perfect",
    "recall_good": "Good recall",
    "auc": "AUC P(Bad)",
    "spec80": "spec. at sens. 0.80",
    "spec90": "spec. at sens. 0.90",
}
SEEDS, WORKERS, DRAWS = range(1, 6), 6, 2000


def corrected(d: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """The clues of the slow children with time / k, by view, and k (rule of t3_slow_video.py)."""
    names = zipfile.ZipFile(DEFAULT_ZIP).namelist()
    hops = pd.DataFrame(
        read_hops([n for n in names if "_GMS_2_" in n and Path(n).name[:4] in SLOW])
    )
    g = pd.read_csv(REPORTS / "filter4_cues.csv").groupby("child")["gravity"].median()
    g = g.loc[list(SLOW)]
    g.update(hops.groupby("child")["hop_g"].median())
    ks = np.sqrt(G / g).to_dict()
    old = pd.read_csv(REPORTS / "t3_slow_video_2026-12-20_children.csv", index_col="child")["k"]
    assert all(abs(old[c] - k) < 1e-3 for c, k in ks.items()), "k is not the one of t3_slow_video"
    want = set(d.loc[d["child"].isin(SLOW), "file"])
    rows = pd.DataFrame(read_clues(([n for n in names if Path(n).name in want], ks)))
    return rows[rows["kind"] == "fixed"].set_index("view")[features_for(3)], ks


def build(d: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Clue matrix and training rows per version."""
    fixed, ks = corrected(d)
    x0 = d[features_for(3)].to_numpy(float)
    x1, slow = x0.copy(), d["child"].isin(SLOW).to_numpy()
    x1[slow] = fixed.loc[d.loc[slow, "view"]].to_numpy(float)
    two, three = remove_lists()
    d["wrong"] = d["id"].isin(two | three)
    assert d.loc[d["wrong"], "id"].nunique() == 17 and not (d["wrong"] & d["f4"]).any()
    f1, f4, wrong = (d[c].to_numpy() for c in ("f1", "f4", "wrong"))
    rows = {"R0": f4 | ~f4, "F4": ~f4, "V1": ~f4, "V1L": ~f4 & ~wrong, "M1": ~f1}
    x = {v: x1 if v in ("V1", "V1L") else x0 for v in VERSIONS}
    return x, rows, ks


def start_worker(x: dict, y: np.ndarray) -> None:
    global _X, _Y
    _X, _Y = x, y


def fit_predict(job: tuple) -> np.ndarray:
    v, train, test, seed = job
    forest = make_forest(seed).set_params(n_jobs=1).fit(_X[v][train], _Y[train])
    return forest.predict_proba(_X[v][test])


def all_scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    good = p[y == 1].argmax(axis=1) == 1
    return {**score(y, p), "recall_good": float(good.mean())}


def tests(d: pd.DataFrame) -> dict[int, np.ndarray]:
    return {1: np.ones(len(d), bool), 2: ~(d["f1"] | d["f4"] | d["wrong"]).to_numpy()}


def model_runs(d: pd.DataFrame, x: dict, rows: dict) -> None:
    y, kid = d["label"].to_numpy(int), d["child"].to_numpy()
    jobs, where, prob = [], [], {}
    for r in range(REPEATS):
        for train, test in GroupKFold(FOLDS, shuffle=True, random_state=SEED + r).split(y, y, kid):
            assert not set(kid[train]) & set(kid[test])
            for v in VERSIONS:
                for s in SEEDS:
                    jobs.append((v, train[rows[v][train]], test, s))
                    where.append((v, r, s, test))
    with ProcessPoolExecutor(WORKERS, initializer=start_worker, initargs=(x, y)) as pool:
        found = pool.map(fit_predict, jobs, chunksize=5)
        for (v, r, s, test), p in zip(where, found, strict=True):
            prob.setdefault((v, r, s), np.full((len(d), 3), np.nan))[test] = p
    assert all(np.isfinite(p).all() for p in prob.values())
    out = [
        {"version": v, "repeat": r, "seed": s, "test": t, "n": int(m.sum())}
        | all_scores(y[m], p[m])
        for (v, r, s), p in prob.items()
        for t, m in tests(d).items()
    ]
    pd.DataFrame(out).round(5).to_csv(SCORE_FILE, index=False)
    mean = d[["view", "label"]].copy()
    for v in VERSIONS:
        p = np.array([q for k, q in prob.items() if k[0] == v])
        mean[f"{v}|P(Bad)"] = p[:, :, 0].mean(axis=0)
        for j, name in enumerate(LABELS):
            mean[f"{v}|{name}"] = (p.argmax(axis=2) == j).mean(axis=0)
    mean.round(6).to_csv(PROB_FILE, index=False)


def save_model(x: dict, y: np.ndarray, rows: dict) -> str:
    """Same format as model.train_rf.fit_and_save, other file name."""
    assert MODEL.name != "task3_rf.joblib"
    m = rows["V1"]
    forest = make_forest().fit(x["V1"][m], y[m])
    joblib.dump({"model": forest, "features": features_for(3)}, MODEL, compress=3)
    new, old = joblib.load(MODEL), joblib.load(ROOT / "models" / "task3_rf.joblib")
    assert new.keys() == old.keys() and new["features"] == old["features"]
    assert new["model"].get_params() == old["model"].get_params()
    assert (new["model"].classes_ == old["model"].classes_).all()
    same = np.allclose(
        new["model"].predict_proba(x["V1"]), forest.predict_proba(x["V1"]), atol=1e-12
    )
    assert same  # not bit for bit: the trees are summed in parallel
    name = MODEL.relative_to(ROOT) if MODEL.is_relative_to(ROOT) else MODEL
    return (
        f"MODEL  {name.as_posix()}: V1 fitted on its {int(m.sum())} training "
        f"views, same keys, clues and forest settings as task3_rf.joblib ({MODEL.stat().st_size:,} "
        "bytes)"
    )


# ---------------------------------------------------------------- report


def weighted(d: pd.DataFrame, p: pd.DataFrame, m: np.ndarray, v: str, w: np.ndarray) -> dict:
    """Every metric per row of w (times each child is drawn), on the mean of the 50 runs."""
    y, ww = d.loc[m, "label"].to_numpy(int), w[:, pd.factorize(d.loc[m, "child"])[0]]
    calls = p.loc[m, [f"{v}|{k}" for k in LABELS]].to_numpy(float)
    c = np.stack([(ww * (y == k)) @ calls for k in range(3)], axis=1)  # draw, true, called
    hit, true, called, n = np.diagonal(c, axis1=1, axis2=2), c.sum(2), c.sum(1), c.sum((1, 2))
    f = 2 * hit / (true + called)
    agree, chance = hit.sum(1) / n, (true * called).sum(1) / n**2
    out = {"macro_f1": f.mean(1), "kappa": (agree - chance) / (1 - chance)}
    out |= dict(zip(("f1_bad", "f1_good", "f1_perfect"), f.T, strict=True))
    out["recall_good"] = hit[:, 1] / true[:, 1]
    pb = p.loc[m, f"{v}|P(Bad)"].to_numpy()
    order = np.argsort(-pb, kind="stable")
    bad, fine = (ww * (y == 0))[:, order], (ww * (y > 0))[:, order]
    cb, cf = bad.cumsum(1), fine.cumsum(1)
    nb, nf = cb[:, -1:], cf[:, -1:]
    out["auc"] = (bad * (nf - cf)).sum(1) / (nb * nf)[:, 0]  # mean P(Bad) has hardly any ties
    for name, sens in (("spec80", 0.8), ("spec90", 0.9)):
        cut = (cb >= sens * nb - 1e-9).argmax(axis=1)
        out[name] = 1 - cf[np.arange(len(w)), cut] / nf[:, 0]
    return out


def match_lines(s: pd.DataFrame) -> list[str]:
    """Run-by-run check against the two earlier reports (test 1 = their test B)."""
    f4 = pd.read_csv(REPORTS / "t3_filter4_compare_2026-12-20_seeds.csv")
    f4 = f4[(f4["test"] == "B") & (f4["draw"] == 1)]
    slow = pd.read_csv(REPORTS / "t3_slow_video_2026-12-20.csv")
    slow = slow[slow["test"] == "B"]
    lines = ["CHECK  against the earlier reports, all views, run by run (10 repeats x 5 seeds)"]
    for v, old, name, src in (
        ("R0", f4, "R0", "t3_filter4_compare"),
        ("F4", f4, "R0 - F4", "t3_filter4_compare"),
        ("F4", slow, "V0", "t3_slow_video"),
        ("V1", slow, "V1", "t3_slow_video"),
        ("M1", f4, "M1", "t3_filter4_compare"),
    ):
        both = s[(s["version"] == v) & (s["test"] == 1)].merge(
            old[old["version"] == name], on=["repeat", "seed"], suffixes=("", "_old")
        )
        cols = [c for c in METRICS if f"{c}_old" in both]
        far = max(float((both[c] - both[f"{c}_old"]).abs().max()) for c in cols)
        ok = len(both) == 50 and far < 2e-5
        lines.append(
            f"  {v:<4}= {name!r} of {src}: {'MATCH' if ok else 'NO MATCH'} "
            f"({len(both)} runs, {len(cols)} metrics, largest difference {far:.5f})"
        )
    return lines


def report(d: pd.DataFrame, rows: dict, ks: dict, saved: str) -> None:
    s, p = pd.read_csv(SCORE_FILE), pd.read_csv(PROB_FILE)
    assert (p["view"] == d["view"]).all()
    n = d["child"].nunique()
    w = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, DRAWS).astype(float)
    lines = [
        "Task 3 (standing long jump), group B: final comparison, 2026-12-20",
        "Method at the top of scripts/experiments/task3_cleaning/t3_final_compare.py.",
        "",
        "VERSIONS",
    ]
    for v, text in VERSIONS.items():
        m = rows[v]
        k = d.loc[m, "label"].value_counts().reindex([0, 1, 2]).tolist()
        lines.append(f"  {v:<4}{text:<32}{int(m.sum()):>5} training views, Bad/Good/Perfect {k}")
    lines.append("  k: " + ", ".join(f"{c} {k:.2f}" for c, k in ks.items()))
    lines += ["", *match_lines(s), "", saved]
    spans = {}
    for t, m in tests(d).items():
        q = s[s["test"] == t].groupby(["version", "repeat"])[list(METRICS)].mean()
        counts = d.loc[m, "label"].value_counts().reindex([0, 1, 2]).tolist()
        title = (
            "all views, original expert labels (HEADLINE)" if t == 1 else "views in no drop list"
        )
        lines += [
            "",
            f"TEST {t}  {title}: {int(m.sum())} views, Bad/Good/Perfect {counts}",
            f"  {'':<21}" + "".join(f"{v:>8}" for v in VERSIONS),
        ]
        for c, name in METRICS.items():
            cells = "".join(f"{q.loc[v, c].mean():>8.3f}" for v in VERSIONS)
            lines.append(f"  {name:<21}{cells}")
        kids = np.zeros((DRAWS, d.loc[m, "child"].nunique()))
        of_all = pd.Index(pd.factorize(d["child"])[1])
        kids = w[:, of_all.get_indexer(pd.factorize(d.loc[m, "child"])[1])]
        base = weighted(d, p, m, "R0", kids)
        lines += [
            "",
            "  change vs R0           mean     min     max   wins   95% range over children",
        ]
        for v in list(VERSIONS)[1:]:
            lines.append(f"  {v}")
            now = weighted(d, p, m, v, kids)
            for c, name in METRICS.items():
                e = q.loc[v, c] - q.loc["R0", c]
                lo, hi = np.quantile(now[c] - base[c], [0.025, 0.975])
                spans[t, v, c] = (e.mean(), lo, hi)
                lines.append(
                    f"    {name:<19}{e.mean():>+8.3f}{e.min():>+8.3f}{e.max():>+8.3f}"
                    f"{f'{(e > 0).sum()}/{len(e)}':>7}   {lo:+.3f} to {hi:+.3f}"
                    f"{'  *' if lo > 0 or hi < 0 else ''}"
                )
    lines.append("  * = the 95% range does not include 0")
    q = s[s["test"] == 1].groupby("version")[list(METRICS)].mean()
    lines += [
        "",
        "TABLE FOR THE REPORT (test 1)",
        "",
        "| Training data | Views | Macro F1 | Change (95% range) | Kappa | Good recall | AUC (Bad) | "
        "Spec. at 80% sens. | Spec. at 90% sens. |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v, text in VERSIONS.items():
        x = q.loc[v]
        e, lo, hi = spans.get((1, v, "macro_f1"), (0, 0, 0))
        change = "–" if v == "R0" else f"{e:+.3f} ({lo:+.3f} to {hi:+.3f})".replace("-", "−")
        lines.append(
            f"| {v}: {text} | {int(rows[v].sum()):,} | {x['macro_f1']:.3f} | {change} | "
            f"{x['kappa']:.3f} | {x['recall_good']:.3f} | {x['auc']:.3f} | {x['spec80']:.3f} | "
            f"{x['spec90']:.3f} |"
        )
    lines += [
        "",
        f"Tested on all {len(d):,} views ({d['id'].nunique()} attempts, {n} children) with the "
        "original expert labels; mean of 10 x 5-fold cross-validation by child and 5 forest seeds. "
        "95% range: bootstrap over children.",
    ]
    TEXT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    global TEXT_FILE, SCORE_FILE, PROB_FILE, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="use the saved runs")
    ap.add_argument("--out", type=Path, help="folder for the report and the model file")
    args = ap.parse_args()
    again = args.report
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=True)
        TEXT_FILE, SCORE_FILE, PROB_FILE, MODEL = (
            out / f.name for f in (TEXT_FILE, SCORE_FILE, PROB_FILE, MODEL)
        )
    d = load()
    x, rows, ks = build(d)
    if not again:
        model_runs(d, x, rows)
    report(d, rows, ks, save_model(x, d["label"].to_numpy(int), rows))


if __name__ == "__main__":
    main()
