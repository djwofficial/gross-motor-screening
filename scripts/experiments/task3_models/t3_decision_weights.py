"""EXPERIMENT (2026-12-20), task 3, group B: decision weights per class on the final model V1, nested.
Changes no existing file, no live code and no model code.

Base: V1 of t3_final_compare.py, same 10 repeats x 5 folds by child, forest seeds 1 to 5.
Plain call = class with the highest probability. Weighted call = highest w x probability, with
w = (w_Bad, w_Good, 1), both from 0.5 to 3.0 in steps of 0.1.
Nested: for every outer training set, a 5-fold by child inside it gives probabilities for each of its
views; the pair with the best macro F1 there (ties: closest to 1, 1) is used on the outer test views.
The test views play no part in the choice.
ORACLE, NOT USABLE: one pair per run, tuned on the test predictions themselves.
"Helps", fixed before the run: mean macro F1 change over 0 and at least 8 of 10 wins on test 1.
Final weights: the same search on all V1 training views, on the out-of-fold probabilities of the 50
runs, taking the pair with the best mean macro F1 (one split alone gives a jumpy choice).

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_models/t3_decision_weights.py     (about 6 minutes)
      ... --report   rewrites the report from the saved probabilities
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: far less memory per worker

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE), str(HERE.parent / "task3_cleaning")]

from t3_filter4_compare import FOLDS, LABELS, REPEATS, SEED, load  # noqa: E402
from t3_final_compare import DRAWS, SEEDS, WORKERS, build, fit_predict, start_worker, tests  # noqa: E402
from t3_slow_video import score  # noqa: E402

REPORTS = ROOT / "reports"
NAME = "t3_decision_weights_2026-12-20"
TEXT_FILE, SCORE_FILE = REPORTS / f"{NAME}.txt", REPORTS / f"{NAME}.csv"
PROB_FILE, PICK_FILE = REPORTS / f"{NAME}_probs.npz", REPORTS / f"{NAME}_chosen.csv"
WEIGHT_FILE = ROOT / "models" / "task3_rf_v1_weights.json"
STEPS = np.arange(5, 31) / 10
GRID = np.array([(a, g, 1.0) for a in STEPS for g in STEPS])
FAR = np.hypot(GRID[:, 0] - 1, GRID[:, 1] - 1)
PLAIN = int(np.argmin(FAR))
METRICS = ["macro_f1", "kappa"] + [
    f"{m}_{k}" for m in ("f1", "recall", "precision") for k in ("bad", "good", "perfect")
]
WAYS = ("plain", "weighted", "oracle")


# ---------------------------------------------------------------- weights


def from_confusion(c: np.ndarray) -> dict[str, np.ndarray]:
    """Every metric from confusion matrices (..., true, called)."""
    hit = np.diagonal(c, axis1=-2, axis2=-1).astype(float)
    true, called, n = c.sum(-1), c.sum(-2), c.sum((-2, -1))
    f = 2 * hit / (true + called)
    agree, chance = hit.sum(-1) / n, (true * called).sum(-1) / n**2
    precision = hit / np.where(called > 0, called, 1)
    out = {"macro_f1": f.mean(-1), "kappa": (agree - chance) / (1 - chance)}
    for name, v in (("f1", f), ("recall", hit / true), ("precision", precision)):
        out |= {f"{name}_{k}": v[..., j] for j, k in enumerate(("bad", "good", "perfect"))}
    return out


def confusion(y: np.ndarray, call: np.ndarray) -> np.ndarray:
    """Confusion matrices of calls (..., n)."""
    one = np.stack([call == j for j in range(3)], axis=-1)
    return np.stack([one[..., y == k, :].sum(axis=-2) for k in range(3)], axis=-2)


def grid_f1(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return from_confusion(confusion(y, (p[None] * GRID[:, None]).argmax(axis=2)))["macro_f1"]


def best(f: np.ndarray) -> int:
    """Grid row with the highest score; ties: closest to (1, 1)."""
    top = np.flatnonzero(f >= f.max() - 1e-12)
    return int(top[np.argmin(FAR[top])])


# ---------------------------------------------------------------- model runs


def model_runs(d: pd.DataFrame, x: np.ndarray, rows: np.ndarray) -> None:
    y, kid = d["label"].to_numpy(int), d["child"].to_numpy()
    jobs, where, outer = [], [], {}
    for r in range(REPEATS):
        cv = GroupKFold(FOLDS, shuffle=True, random_state=SEED + r)
        for f, (train, test) in enumerate(cv.split(y, y, kid)):
            train = train[rows[train]]
            assert not set(kid[train]) & set(kid[test])
            outer[r, f] = (train, test)
            folds = GroupKFold(FOLDS, shuffle=True, random_state=SEED + 100 * (r + 1) + f)
            parts = [(train, test)]
            parts += [(train[a], train[b]) for a, b in folds.split(train, train, kid[train])]
            for a, b in parts[1:]:
                assert not set(kid[a]) & set(kid[b]) and not set(kid[test]) & set(kid[a])
            for s in SEEDS:
                for k, (a, b) in enumerate(parts):
                    jobs.append(("V1", a, b, s))
                    where.append((r, f, s, k, b))
    test_p = np.full((REPEATS, len(SEEDS), len(d), 3), np.nan)
    inner = {}
    with ProcessPoolExecutor(WORKERS, initializer=start_worker, initargs=({"V1": x}, y)) as pool:
        found = pool.map(fit_predict, jobs, chunksize=6)
        for (r, f, s, k, b), p in zip(where, found, strict=True):
            if k == 0:
                test_p[r, s - 1, b] = p
            else:
                inner.setdefault((r, f, s), np.full((len(d), 3), np.nan))[b] = p
    assert np.isfinite(test_p).all()
    picks = []
    for (r, f, s), p in inner.items():
        train = outer[r, f][0]
        assert np.isfinite(p[train]).all() and np.isnan(np.delete(p, train, axis=0)).all()
        g = grid_f1(y[train], p[train])
        i = best(g)
        picks.append((r, f, s, GRID[i, 0], GRID[i, 1], g[PLAIN], g[i]))
    cols = ["repeat", "fold", "seed", "w_bad", "w_good", "inner_f1_plain", "inner_f1_best"]
    pd.DataFrame(picks, columns=cols).round(5).to_csv(PICK_FILE, index=False)
    np.savez_compressed(PROB_FILE, p=test_p, view=d["view"].to_numpy(str))


# ---------------------------------------------------------------- calls and report


def all_calls(d: pd.DataFrame, test_p: np.ndarray, picks: pd.DataFrame) -> tuple[dict, list]:
    """Calls per way and test set (repeat, seed, view), and the oracle's weights on test 1."""
    y, kid = d["label"].to_numpy(int), d["child"].to_numpy()
    w = np.ones((REPEATS, len(SEEDS), len(d), 3))
    chosen = picks.set_index(["repeat", "fold", "seed"])[["w_bad", "w_good"]]
    for r in range(REPEATS):
        cv = GroupKFold(FOLDS, shuffle=True, random_state=SEED + r)
        for f, (_, test) in enumerate(cv.split(y, y, kid)):
            for s in SEEDS:
                w[r, s - 1, test, :2] = chosen.loc[(r, f, s)].to_numpy()
    plain, weighted = test_p.argmax(axis=3), (test_p * w).argmax(axis=3)
    calls, oracle_w = {}, []
    for t, m in tests(d).items():
        oracle = plain.copy()
        for r in range(REPEATS):
            for j in range(len(SEEDS)):
                i = best(grid_f1(y[m], test_p[r, j, m]))
                oracle[r, j] = (test_p[r, j] * GRID[i]).argmax(axis=1)
                if t == 1:
                    oracle_w.append(GRID[i, :2])
        calls |= {(t, "plain"): plain, (t, "weighted"): weighted, (t, "oracle"): oracle}
    return calls, oracle_w


def check_plain(d: pd.DataFrame, test_p: np.ndarray) -> tuple[str, str]:
    """V1 plain against the final compare, run by run; and the threshold-free numbers."""
    y = d["label"].to_numpy(int)
    old = pd.read_csv(REPORTS / "t3_final_compare_2026-12-20.csv")
    old = old[old["version"] == "V1"].set_index(["test", "repeat", "seed"])
    far, screen = 0.0, {}
    for t, m in tests(d).items():
        for r in range(REPEATS):
            for s in SEEDS:
                now = score(y[m], test_p[r, s - 1, m])
                far = max(far, *(abs(now[c] - old.at[(t, r, s), c]) for c in now))
                screen.setdefault(t, []).append([now["auc"], now["spec80"], now["spec90"]])
    text = "; ".join(
        "test {}: {:.3f}, {:.3f}, {:.3f}".format(t, *np.mean(q, axis=0)) for t, q in screen.items()
    )
    return (
        f"V1 plain against t3_final_compare: {'MATCH' if far < 2e-5 else 'NO MATCH'} "
        f"(50 runs, 2 tests, 8 metrics, largest difference {far:.5f})",
        "AUC of P(Bad) and specificity at 0.80 / 0.90 sensitivity are unchanged, since they use P(Bad) "
        f"itself and not the calls ({text}).",
    )


def final_weights(d: pd.DataFrame, rows: np.ndarray, test_p: np.ndarray) -> tuple[int, np.ndarray]:
    y = d["label"].to_numpy(int)
    g = np.array([grid_f1(y[rows], p[rows]) for p in test_p.reshape(-1, len(d), 3)])
    return best(g.mean(axis=0)), GRID[[best(q) for q in g], :2]


def report(d: pd.DataFrame, rows: np.ndarray) -> None:
    saved, picks = np.load(PROB_FILE), pd.read_csv(PICK_FILE)
    assert (saved["view"] == d["view"].to_numpy(str)).all()
    test_p, y = saved["p"], d["label"].to_numpy(int)
    match, screen = check_plain(d, test_p)
    calls, oracle_w = all_calls(d, test_p, picks)
    kid, kids = pd.factorize(d["child"])
    n = len(kids)
    draws = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, DRAWS)
    lines = [
        "Task 3, group B: decision weights per class on V1, nested (2026-12-20)",
        "Method at the top of scripts/experiments/task3_models/t3_decision_weights.py. 10 repeats x 5 seeds.",
        "",
        match,
        screen,
    ]
    out, change = [], {}
    for t, m in tests(d).items():
        conf = {w: confusion(y[m], calls[t, w][..., m]) for w in WAYS}  # repeat, seed, 3, 3
        value = {w: from_confusion(c) for w, c in conf.items()}
        for w in WAYS:
            out.append(
                pd.DataFrame({k: v.ravel() for k, v in value[w].items()}).assign(
                    test=t,
                    way=w,
                    repeat=np.repeat(range(REPEATS), len(SEEDS)),
                    seed=list(SEEDS) * REPEATS,
                )
            )
        boot = {}
        for w in WAYS:  # mean confusion per child over the 50 runs, children drawn again
            each = np.zeros((n, 3, 3))
            for k in range(n):
                i = np.flatnonzero(m & (kid == k))
                if len(i):
                    each[k] = confusion(y[i], calls[t, w][..., i]).mean(axis=(0, 1))
            boot[w] = from_confusion(np.einsum("bk,kij->bij", draws, each))
        title = "all views, original expert labels" if t == 1 else "views in no drop list"
        lines += [
            "",
            f"TEST {t}  {title}: {int(m.sum())} views",
            f"  {'':<19}{'V1 plain':>10}{'weighted':>10}{'oracle':>10}   (oracle: NOT USABLE)",
        ]
        for c in METRICS:
            cells = "".join(f"{value[w][c].mean():>10.3f}" for w in WAYS)
            lines.append(f"  {c.replace('_', ' '):<19}{cells}")
        for w in WAYS[1:]:
            tail = "  NOT USABLE" if w == "oracle" else ""
            lines += [
                "",
                f"  {w} - plain{tail}",
                "  " + " " * 19 + "    mean     min     max   wins   95%",
            ]
            for c in METRICS:
                e = (value[w][c] - value["plain"][c]).mean(axis=1)
                lo, hi = np.quantile(boot[w][c] - boot["plain"][c], [0.025, 0.975])
                change[t, w, c] = (e.mean(), int((e > 0).sum()), lo, hi)
                lines.append(
                    f"  {c.replace('_', ' '):<19}{e.mean():>+8.3f}{e.min():>+8.3f}{e.max():>+8.3f}"
                    f"{f'{(e > 0).sum()}/{len(e)}':>7}   {lo:+.3f} to {hi:+.3f}"
                    f"{'  *' if lo > 0 or hi < 0 else ''}"
                )
        lines += ["", "  confusion matrix, views per run (rows = expert label, columns = call)"]
        lines.append("  " + " " * 9 + "".join(f"{w:^28}" for w in WAYS))
        lines.append("  " + " " * 9 + "".join(f"{k:>9}" for _ in WAYS for k in LABELS))
        for j, name in enumerate(LABELS):
            cells = "".join(f"{x:>9.1f}" for w in WAYS for x in conf[w].mean(axis=(0, 1))[j])
            lines.append(f"  {name:<9}{cells}")
    pd.concat(out).round(5).to_csv(SCORE_FILE, index=False)

    i, alone = final_weights(d, rows, test_p)
    gain = (picks["inner_f1_best"] - picks["inner_f1_plain"]).mean()
    got, wins, lo, hi = change[1, "weighted", "macro_f1"]
    oracle_w, pairs = np.array(oracle_w), picks.groupby(["w_bad", "w_good"]).size()

    def span(v: np.ndarray) -> str:
        q = np.quantile(v, [0.1, 0.9])
        return f"median {np.median(v):.1f}, range {v.min():.1f} to {v.max():.1f} (80%: {q[0]:.1f} to {q[1]:.1f})"

    lines += [
        "",
        "  * = the 95% range over children does not include 0",
        "",
        f"CHOSEN WEIGHTS  {len(picks)} outer training sets, w_Perfect = 1",
        f"  w_Bad:  {span(picks['w_bad'].to_numpy())}",
        f"  w_Good: {span(picks['w_good'].to_numpy())}",
        f"  {len(pairs)} different pairs; the most common one was chosen {pairs.max()} times",
        f"  oracle, test 1: w_Bad {span(oracle_w[:, 0])}; w_Good {span(oracle_w[:, 1])}",
        f"  OPTIMISM  inner gain where the weights were chosen {gain:+.3f}, real gain on the test "
        f"children {got:+.3f}, oracle {change[1, 'oracle', 'macro_f1'][0]:+.3f}",
    ]
    plain, weighted = calls[1, "plain"], calls[1, "weighted"]
    moved, top = plain != weighted, test_p.max(axis=3)
    raw = np.take_along_axis(test_p, weighted[..., None], axis=3)[..., 0]
    sure = top >= 0.55
    lines += [
        "",
        "LIVE  the app writes 'check by teacher' when the probability of the called class is under 0.55",
        f"  the weights change {moved.mean():.1%} of the calls; the probability of the new class is at "
        f"most {raw[moved].max():.2f}",
        f"  calls at 0.55 or more: plain {sure.mean():.1%}, weighted {(raw >= 0.55).mean():.1%}; right "
        f"among them {(plain == y)[sure].mean():.1%} and {(weighted == y)[raw >= 0.55].mean():.1%}",
    ]
    helps = got > 0 and wins >= 8
    if helps:
        f = np.array([grid_f1(y[rows], p[rows]) for p in test_p.reshape(-1, len(d), 3)]).mean(
            axis=0
        )
        WEIGHT_FILE.write_text(
            json.dumps(
                {
                    "model": "task3_rf_v1.joblib",
                    "task": 3,
                    "classes": [0, 1, 2],
                    "weights": [float(v) for v in GRID[i]],
                    "rule": "score = class with the highest weight x probability",
                    "nested_macro_f1_change": round(float(got), 4),
                    "source": "scripts/experiments/task3_models/t3_decision_weights.py",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        lines += [
            "",
            f"FINAL WEIGHTS  Bad {GRID[i, 0]:.1f}, Good {GRID[i, 1]:.1f}, Perfect 1.0, saved in "
            f"{WEIGHT_FILE.relative_to(ROOT).as_posix()}",
            f"  mean macro F1 on all {int(rows.sum())} V1 views, out of fold: {f[PLAIN]:.3f} -> {f[i]:.3f} "
            "(chosen on these views, so too kind; the nested change above is the one to quote)",
            f"  one split at a time: w_Bad {span(alone[:, 0])}; w_Good {span(alone[:, 1])}",
        ]
    lines += [
        "",
        f"HELPS  rule (mean over 0 and 8+ wins on test 1): {'YES' if helps else 'NO, nothing saved'}; "
        f"95% range over children {lo:+.3f} to {hi:+.3f}",
    ]
    if NOTES:
        lines += ["", NOTES]
    TEXT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


NOTES = """IN PLAIN WORDS (written by hand from the tables above)
- The weights do not help: macro F1 -0.006 on all views (1/10 wins), -0.007 on the clean views (2/10).
  They find more Good jumps (recall +0.037) but lose more Bad (-0.031) and Perfect (-0.026) ones, and a
  "Good" call is right less often.
- Why: where the weights are chosen they look good (+0.012), on new children that is gone. The choice
  jumps around (75 different pairs in 250 training sets, w_Bad from 0.5 to 2.1) with medians close to
  1, 1. The forest already balances the classes (class_weight="balanced"), so little is left to gain.
- Even the oracle, which cheats, gains only +0.009. Good and its neighbours overlap in the clues; moving
  the border between them can't fix that.
- Recommendation: keep V1 with the plain highest probability. No weights file was saved.
- In the app they would hardly matter anyway: a call changed by the weights has a probability of 0.50
  at most, which is under the 0.55 limit, so it would become 'check by teacher'."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="use the saved probabilities")
    again = ap.parse_args().report
    d = load()
    x, rows, _ = build(d)
    if not again:
        model_runs(d, x["V1"], rows["V1"])
    report(d, rows["V1"])


if __name__ == "__main__":
    main()
