"""EXPERIMENT (2026-12-20), task 3, group B: does training without the "lifted" attempts (filter 4)
raise macro F1, and why? Changes no data, no model and no app code.

Filter 4 = all task 3 attempts of B113, B214 and B244, plus B120_GMS_3_1 (the one "yes" in
reports/filter4_labels_t3.csv). Filter 1 = reports/filter1_t3_v2_drop_2026-12-20.csv.

Versions differ only in the training rows: R0 (all), R0 - F4, control (R0 minus 12 random Bad attempts
of other children, 3 draws per repeat), noise (R0, other forest seed), M1 (R0 - F1), M1 - F4. Two
diagnostics split F4 into its views with and without a jump found.
10 repeats of 5 folds by child, the splits of t3_clean_compare.py; each repeat pools its 5 test folds.
Test A = views in no drop list and not in that draw's random attempts, the same rows for every version;
there are 3 such sets per repeat (one per draw), averaged per repeat. Test B = all views.

--seeds repeats the main versions with forest seeds 1 to 5 (control: 3 draws x seeds 1 and 2), since
one forest seed can be lucky; it takes a few minutes and saves the mean probabilities per view. The
normal run adds that part to the report when the files are there.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/t3_filter4_compare.py --seeds
      .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/t3_filter4_compare.py
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from t3_clean_compare import WORKERS  # noqa: E402

from model.train_rf import features_for, make_forest  # noqa: E402

REPORTS = ROOT / "reports"
NAME, DATE = "t3_filter4_compare", "2026-12-20"
DROP4 = REPORTS / "filter4_drop_t3.csv"
KNOWN = ("B113", "B214", "B244")
LABELS = ("Bad", "Good", "Perfect")
SEED, REPEATS, FOLDS, DRAWS, N_RANDOM = 113000163, 10, 5, 3, 12
METRICS = ["macro_f1", "kappa", "f1_bad", "f1_good", "f1_perfect"]
SEED_FILE = REPORTS / f"{NAME}_{DATE}_seeds.csv"
SHIFT_FILE = REPORTS / f"{NAME}_{DATE}_probs.csv"
SHOW = ["jump_size", "best_jump_size", "dx", "air_s", "n_air", "arm_range", "crouch"]


CONCLUSION = """c) IN PLAIN WORDS (written by hand from the tables above)
- Does it raise macro F1? Probably, by a little: +0.008 over 5 seeds on test A (+0.004 on all views).
  It beats removing 12 random Bad attempts (-0.006), so it matters WHICH Bad attempts go. But the 95%
  range over children, -0.001 to +0.015, still touches zero: likely, not proven.
- With filter 1 in place it adds nothing (-0.000): filter 1 already drops 28 of the 36 views.
- Which class: mostly Bad (F1 +0.015), then Good (+0.007), hardly Perfect (+0.002). The forest does
  not find more Bad jumps (85.8 -> 86.0 right per run); it raises fewer false alarms (73.3 -> 67.9
  Good and Perfect views called Bad).
- What the lifted views taught: all of the gain comes from the 17 with a jump found (+0.008); the 19
  without one give -0.002. Those 17 look like real jumps in size (best_jump_size 1.82, other Bad 1.14,
  Good 1.87, Perfect 2.26) but with still arms (arm_range 0.42, Good 0.77, Perfect 1.10) and the label
  Bad. So the forest learned "a jump with still arms is Bad". Without them P(Bad) falls most for Good
  and Perfect views with arm_range under 0.5 (-4.6 and -6.0 points) and hardly for those over 1.
- Flips are noisy: another seed alone gives 515 flips on the clean views, this gives 562.
- The earlier quick run (+0.012, -0.005 to +0.027, 9/10) is repeated with one seed (+0.013, -0.005 to
  +0.020, 9/10). Its control was +0.004 and its noise 0.000; here -0.003 and -0.007 with one seed."""


def load() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "runs" / "clue_table.csv")
    d = d[d["task"] == 3].reset_index(drop=True)
    d["view"] = d["file"].str.removesuffix(".json")
    d["id"] = d["view"].str[:-2]
    d["child"] = d["view"].str[:4]
    f1 = set(pd.read_csv(REPORTS / f"filter1_t3_v2_drop_{DATE}.csv")["file"])
    seen = pd.read_csv(REPORTS / "filter4_labels_t3.csv")
    yes = set(seen.loc[seen["lifted"] == "yes", "attempt"])
    d["f1"] = d["view"].isin(f1)
    d["f4"] = d["child"].isin(KNOWN) | d["id"].isin(yes)
    d["jump"] = d["air_s"] > 0  # the normal clues found a full jump
    assert d["f1"].sum() == len(f1) and yes == {"B120_GMS_3_1"}
    return d


def save_drop_list(d: pd.DataFrame) -> pd.DataFrame:
    g = d[d["f4"]].groupby("id").agg(child=("child", "first"), n_views=("view", "size"))
    g = g.rename_axis("attempt").reset_index().assign(reason="lifted")
    assert len(g) == N_RANDOM
    g.to_csv(DROP4, index=False)
    return g


def fit_predict(job: tuple) -> np.ndarray:
    x, y, train, test, seed = job
    forest = make_forest(seed).set_params(n_jobs=1)
    return forest.fit(x[train], y[train]).predict_proba(x[test])


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    each = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    return dict(zip(METRICS, [each.mean(), cohen_kappa_score(y, p), *each], strict=True))


def run(d: pd.DataFrame, seeds: bool = False) -> tuple[dict, list]:
    """Out-of-fold probabilities per (version, repeat[, seed]), random attempts per (repeat, draw)."""
    x, y = d[features_for(3)].to_numpy(float), d["label"].to_numpy(int)
    f1, f4, jump = (d[c].to_numpy() for c in ("f1", "f4", "jump"))
    kids4 = set(d.loc[f4, "child"])
    pool_ids = np.sort(d.loc[(d["label"] == 0) & ~d["child"].isin(kids4), "id"].unique())
    rng = np.random.default_rng(SEED + 5)
    jobs, where, drawn = [], [], []
    for r in range(REPEATS):
        picks = [set(rng.choice(pool_ids, N_RANDOM, replace=False)) for _ in range(DRAWS)]
        random = [d["id"].isin(p).to_numpy() for p in picks]
        drawn.append(random)
        drop = {
            "R0": (~f1 & f1, 0),
            "R0 - F4": (f4, 0),
            **{f"control {k + 1}": (random[k], 0) for k in range(DRAWS)},
            "noise": (~f1 & f1, 1000 + r),
            "M1": (f1, 0),
            "M1 - F4": (f1 | f4, 0),
            "F4 with jump": (f4 & jump, 0),
            "F4 no jump": (f4 & ~jump, 0),
        }
        if seeds:
            drop = {
                (v, k): (out, k)
                for v, (out, _) in drop.items()
                if v != "noise"
                for k in ((1, 2) if v.startswith("control") else range(1, 6))
            }
        else:
            drop = {(v, 0): todo for v, todo in drop.items()}
        cv = GroupKFold(FOLDS, shuffle=True, random_state=SEED + r)
        for train, test in cv.split(x, y, d["child"].to_numpy()):
            assert not set(d["child"].iloc[train]) & set(d["child"].iloc[test])
            for v, (out, seed) in drop.items():
                jobs.append((x, y, train[~out[train]], test, seed))
                where.append((*v, r, test))
    pred: dict = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for (v, k, r, test), p in zip(where, pool.map(fit_predict, jobs, chunksize=5), strict=True):
            key = (v, r, k) if seeds else (v, r)
            pred.setdefault(key, np.full((len(d), 3), np.nan))[test] = p
    assert all(np.isfinite(p).all() for p in pred.values())
    return pred, drawn


def check_r0(d: pd.DataFrame, pred: dict) -> None:
    """The pooled R0 confusion matrix must be the one of t3_clean_compare.py."""
    old = pd.read_csv(REPORTS / f"t3_clean_compare_{DATE}.csv")
    old = old[(old["run"] == "R0") & (old["test"] == "original")]
    names = [f"{a}_as_{z}" for a in ("bad", "good", "perfect") for z in ("bad", "good", "perfect")]
    for r, g in old.groupby("repeat"):
        mine = confusion_matrix(d["label"], pred["R0", r], labels=[0, 1, 2]).ravel()
        assert (g[names].sum().to_numpy() == mine).all(), "R0 is not the R0 of t3_clean_compare"


def all_scores(d: pd.DataFrame, pred: dict, drawn: list) -> pd.DataFrame:
    y, base = d["label"].to_numpy(int), ~(d["f1"] | d["f4"]).to_numpy()
    rows = []
    for (v, r), p in pred.items():
        for k in range(DRAWS):
            if v.startswith("control") and v != f"control {k + 1}":
                continue
            name = "control" if v.startswith("control") else v
            a = base & ~drawn[r][k]
            for test, m in (("A", a), ("B", np.ones(len(d), bool))):
                rows.append(
                    {"version": name, "repeat": r, "draw": k + 1, "test": test, "n": int(m.sum())}
                    | score(y[m], p[m])
                )
    return pd.DataFrame(rows)


def flips(d: pd.DataFrame, pred: dict, v: str) -> pd.DataFrame:
    y, out = d["label"].to_numpy(int), []
    for r in range(REPEATS):
        a, z = pred["R0", r], pred[v, r]
        i = np.flatnonzero(a != z)
        kind = np.select([z[i] == y[i], a[i] == y[i]], ["fixed", "broken"], "wrong both")
        cols = d.loc[i, ["view", "f1", "f4", "jump", "jump_size", "best_jump_size", "air_s"]]
        out.append(cols.assign(repeat=r, label=y[i], before=a[i], after=z[i], kind=kind))
    return pd.concat(out, ignore_index=True)


def run_seeds(d: pd.DataFrame) -> None:
    prob, drawn = run(d, seeds=True)
    parts, total = [], {}
    for k in range(1, 6):
        pred = {(v, r): p.argmax(axis=1) for (v, r, seed), p in prob.items() if seed == k}
        parts.append(all_scores(d, pred, drawn).assign(seed=k))
    for (v, _, _), p in prob.items():
        total.setdefault(v, []).append(p)
    pd.concat(parts).round(5).to_csv(SEED_FILE, index=False)
    out = d[["view"]].copy()
    for v in ("R0", "R0 - F4", "F4 with jump", "F4 no jump", "control"):
        p = np.array(
            [
                q
                for name, qs in total.items()
                if name.startswith(v)
                for q in qs
                if v != "R0" or name == v
            ]
        )
        out[[f"{v}|{c}" for c in LABELS]] = p.mean(axis=0)
        calls = p.argmax(axis=2)
        out[[f"{v}|n {c}" for c in LABELS]] = np.stack([(calls == k).sum(0) for k in range(3)], 1)
    out.round(5).to_csv(SHIFT_FILE, index=False)


def version_table(s: pd.DataFrame, test: str) -> list[str]:
    t = s[s["test"] == test].groupby(["version", "repeat"])[METRICS].mean()
    r0 = t.loc["R0"]
    lines = [
        f"  R0: macro F1 {r0['macro_f1'].mean():.3f}, kappa {r0['kappa'].mean():.3f}, F1 Bad "
        f"{r0['f1_bad'].mean():.3f}, Good {r0['f1_good'].mean():.3f}, "
        f"Perfect {r0['f1_perfect'].mean():.3f}",
        f"  {'change vs R0':<15}{'macro F1':>9}{'min':>8}{'max':>8}{'wins':>7}{'kappa':>9}"
        f"{'F1 Bad':>9}{'F1 Good':>9}{'F1 Perf.':>9}",
    ]
    for v in ("R0 - F4", "control", "noise", "M1", "M1 - F4", "F4 with jump", "F4 no jump"):
        c = t.loc[v] - r0
        f = c["macro_f1"]
        lines.append(
            f"  {v:<15}{f.mean():>+9.3f}{f.min():>+8.3f}{f.max():>+8.3f}"
            f"{f'{(f > 0).sum()}/{len(f)}':>7}"
            + "".join(f"{c[m].mean():>+9.3f}" for m in METRICS[1:])
        )
    c = (t.loc["M1 - F4"] - t.loc["M1"])["macro_f1"]
    lines.append(
        f"  M1 - F4 against M1: {c.mean():+.3f} ({c.min():+.3f} to {c.max():+.3f}), "
        f"{(c > 0).sum()}/{len(c)} wins"
    )
    q = s[s["test"] == test].set_index(["version", "repeat", "draw"])["macro_f1"]
    one = q["control"] - q["R0"]
    lines.append(
        f"  control, single draws: {one.min():+.3f} to {one.max():+.3f}, {(one > 0).sum()}/30 wins"
    )
    for other in ("control", "noise"):
        e = (q["R0 - F4"] - q[other]).groupby("repeat").mean()
        lines.append(
            f"  R0 - F4 against {other}: {e.mean():+.3f} ({e.min():+.3f} to {e.max():+.3f}), "
            f"{(e > 0).sum()}/{len(e)} wins"
        )
    return lines


def seed_table(test: str) -> list[str]:
    s = pd.read_csv(SEED_FILE)
    s = s[s["test"] == test].set_index(["version", "repeat", "draw", "seed"])[METRICS]
    r0 = s.loc["R0"]
    lines = [
        f"  {'change vs R0':<15}{'macro F1':>9}{'min':>8}{'max':>8}{'wins':>7}{'kappa':>9}"
        f"{'F1 Bad':>9}{'F1 Good':>9}{'F1 Perf.':>9}"
    ]

    def row(name: str, c: pd.DataFrame) -> str:
        c = c.dropna().groupby("repeat").mean()
        f = c["macro_f1"]
        return (
            f"  {name:<15}{f.mean():>+9.3f}{f.min():>+8.3f}{f.max():>+8.3f}"
            f"{f'{(f > 0).sum()}/{len(f)}':>7}"
            + "".join(f"{c[m].mean():>+9.3f}" for m in METRICS[1:])
        )

    for v in ("R0 - F4", "control", "M1", "M1 - F4", "F4 with jump", "F4 no jump"):
        lines.append(row(v, s.loc[v] - r0))
    lines += ["  against another version", row("M1-F4 vs M1", s.loc["M1 - F4"] - s.loc["M1"])]
    lines.append(row("R0-F4 vs contr.", s.loc["R0 - F4"] - s.loc["control"]))
    by_seed = (s.loc["R0 - F4"] - r0)["macro_f1"].groupby("seed").mean()
    lines.append("  R0 - F4 per seed: " + ", ".join(f"{k}: {x:+.3f}" for k, x in by_seed.items()))
    return lines


def macro(m: np.ndarray) -> np.ndarray:
    """Macro F1 of confusion matrices (..., true, called)."""
    hit = np.diagonal(m, axis1=-2, axis2=-1)
    return (2 * hit / (m.sum(-1) + m.sum(-2))).mean(-1)


def children_bootstrap(d: pd.DataFrame, p: pd.DataFrame, v: str) -> str:
    """The gain when the 103 children are drawn again with replacement (clean views, all seeds)."""
    ok = ~(d["f1"] | d["f4"])
    kid, kids = pd.factorize(d.loc[ok, "child"])
    both = []
    for name in ("R0", v):
        m, n = (
            np.zeros((len(kids), 3, 3)),
            p.loc[ok, [f"{name}|n {c}" for c in LABELS]].to_numpy(float),
        )
        np.add.at(m, (kid, d.loc[ok, "label"].to_numpy(int)), n / n.sum(axis=1, keepdims=True))
        both.append(m)
    w = np.random.default_rng(SEED).multinomial(len(kids), np.ones(len(kids)) / len(kids), 5000)
    g = macro(np.einsum("bk,kij->bij", w, both[1])) - macro(np.einsum("bk,kij->bij", w, both[0]))
    real = macro(both[1].sum(0)) - macro(both[0].sum(0))
    return (
        f"  {v:<14}{real:+.3f}, 95% range {np.quantile(g, 0.025):+.3f} to "
        f"{np.quantile(g, 0.975):+.3f}, above 0 in {(g > 0).mean():.0%} of 5000 draws"
    )


def shift_table(d: pd.DataFrame, p: pd.DataFrame) -> list[str]:
    ok = ~(d["f1"] | d["f4"])
    c, p = d[ok], p[ok]
    lines = [f"  {'mean change of P(Bad), points':<34}{'Bad':>7}{'Good':>7}{'Perfect':>9}"]

    def row(name: str, m: pd.Series, v: str) -> str:
        x = (p[f"{v}|Bad"] - p["R0|Bad"])[m].groupby(c.loc[m, "label"]).mean() * 100
        n = c.loc[m, "label"].value_counts().reindex([0, 1, 2], fill_value=0).tolist()
        return f"  {name:<34}{x.get(0, np.nan):>7.1f}{x.get(1, np.nan):>7.1f}{x.get(2, np.nan):>9.1f}   views {n}"

    everyone = pd.Series(True, c.index)
    for v in ("R0 - F4", "F4 with jump", "F4 no jump", "control"):
        lines.append(row(v, everyone, v))
    lines.append("  R0 - F4, by arm_range:")
    for lo, hi in ((-99, 0.5), (0.5, 1.0), (1.0, 99)):
        name = f"    {'under 0.5' if hi == 0.5 else '0.5 to 1' if hi == 1 else '1 and over'}"
        lines.append(row(name, (c["arm_range"] >= lo) & (c["arm_range"] < hi), "R0 - F4"))
    lines.append("  R0 - F4, by best_jump_size:")
    for lo, hi in ((-99, 1.0), (1.0, 1.5), (1.5, 99)):
        name = f"    {'under 1' if hi == 1 else '1 to 1.5' if hi == 1.5 else '1.5 and over'}"
        lines.append(row(name, (c["best_jump_size"] >= lo) & (c["best_jump_size"] < hi), "R0 - F4"))
    lines.append(
        "  calls 'Bad' per run on these views (right + false alarms from Good + from Perfect):"
    )
    for v in ("R0", "R0 - F4", "control"):
        n = p[[f"{v}|n {k}" for k in LABELS]].to_numpy(float)
        x = pd.Series(n[:, 0] / n.sum(axis=1), c.index).groupby(c["label"]).sum()
        lines.append(
            f"    {v:<10}{x[0]:>6.1f} + {x[1]:.1f} + {x[2]:.1f} = precision {x[0] / x.sum():.2f}"
        )
    return lines


def clue_table(d: pd.DataFrame) -> list[str]:
    lab = d["label"]
    groups = {
        "lifted": d["f4"],
        "other Bad": ~d["f4"] & (lab == 0),
        "Good": ~d["f4"] & (lab == 1),
        "Perfect": ~d["f4"] & (lab == 2),
    }
    head = "".join(f"{c:>16}" for c in SHOW)
    lines = [f"  {'all views':<12}{'views':>6}{'jump':>7}{head}"]
    for part, m2 in (("all", True), ("jump", d["jump"])):
        if part == "jump":
            lines.append("  only views with a jump found")
        for g, m in groups.items():
            q = d[m & m2]
            lines.append(
                f"  {g:<12}{len(q):>6}{q['jump'].mean():>7.0%}"
                + "".join(f"{q[c].median():>16.2f}" for c in SHOW)
            )
    return lines


def flip_table(f: pd.DataFrame) -> list[str]:
    lines = [
        f"  {'true':<9}{'before':<9}{'after':<9}{'':<12}{'flips':>6}{'views':>7}{'jump_size':>11}"
    ]
    g = f.groupby(["label", "before", "after", "kind"])
    for (y, a, z, kind), q in g:
        lines.append(
            f"  {LABELS[y]:<9}{LABELS[a]:<9}{LABELS[z]:<9}{kind:<12}{len(q):>6}"
            f"{q['view'].nunique():>7}{q['jump_size'].median():>11.2f}"
        )
    return lines


def net(f: pd.DataFrame) -> str:
    out = []
    for y, name in enumerate(LABELS):
        k = f.loc[f["label"] == y, "kind"].value_counts()
        a, z = k.get("fixed", 0), k.get("broken", 0)
        out.append(f"{name} {a} - {z} = {a - z:+d}")
    k = f["kind"].value_counts()
    return ", ".join(out) + f"; all {k.get('fixed', 0) - k.get('broken', 0):+d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", action="store_true", help="only the extra forest seeds")
    if ap.parse_args().seeds:
        return run_seeds(load())
    d = load()
    drop = save_drop_list(d)
    prob, drawn = run(d)
    pred = {key: p.argmax(axis=1) for key, p in prob.items()}
    check_r0(d, pred)
    s = all_scores(d, pred, drawn)
    s.round(5).to_csv(REPORTS / f"{NAME}_{DATE}.csv", index=False)
    f = flips(d, pred, "R0 - F4")
    f.to_csv(REPORTS / f"{NAME}_{DATE}_flips.csv", index=False)
    f4, clean = d[d["f4"]], ~(f["f1"] | f["f4"])
    sizes = [int(m.sum()) for random in drawn for m in random]
    lines = [
        "Task 3, group B: training without the lifted attempts (filter 4), 2026-12-20",
        f"Filter 4: {len(drop)} attempts, {len(f4)} views, labels "
        f"{f4['label'].map(dict(enumerate(LABELS))).value_counts().to_dict()}; "
        f"{int(f4['f1'].sum())} of the views are also in filter 1",
        f"Filter 1: {int(d['f1'].sum())} views. Random control: {min(sizes)} to {max(sizes)} views a draw",
        f"Test A: {s.loc[s['test'] == 'A', 'n'].min()} to {s.loc[s['test'] == 'A', 'n'].max()} views, "
        f"test B: {len(d)} views. R0 equals R0 of t3_clean_compare.py in all 10 repeats.",
        "",
        "TEST A",
        *version_table(s, "A"),
        "",
        "TEST B",
        *version_table(s, "B"),
        "",
        "a) CLUE MEDIANS (no jump found: jump_size, air_s, n_air are 0, the others -9)",
        *clue_table(d),
        "",
        f"b) FLIPS R0 -> R0 - F4, 10 repeats summed: {len(f)} on all views",
        *flip_table(f),
        "  fixes - breaks, all views:       " + net(f),
        "  fixes - breaks, not in F1 or F4: " + net(f[clean]),
        "  fixes - breaks, lifted views:    " + net(f[f["f4"]]),
    ]
    for v in ("noise", "control 1", "control 2", "control 3"):
        o = flips(d, pred, v)
        o = o[~(o["f1"] | o["f4"])]
        lines.append(f"  for comparison, {v}, not in F1 or F4: {len(o)} flips; {net(o)}")
    lines.append(f"  R0 - F4, not in F1 or F4: {int(clean.sum())} flips")
    if SEED_FILE.exists() and SHIFT_FILE.exists():
        p = pd.read_csv(SHIFT_FILE)
        assert (p["view"] == d["view"]).all()
        lines += [
            "",
            "MORE FOREST SEEDS  mean of seeds 1 to 5 (control: 3 draws x seeds 1 and 2, against R0 and",
            "R0 - F4 with the same seeds). This is the number to use.",
            "test A",
            *seed_table("A"),
            "test B",
            *seed_table("B"),
            "children drawn again (views not in F1 or F4):",
            *[children_bootstrap(d, p, v) for v in ("R0 - F4", "control")],
            "",
            "WHERE THE FOREST CHANGES ITS MIND  views not in F1 or F4, mean of 10 repeats x 5 seeds",
            *shift_table(d, p),
        ]
    lines += ["", CONCLUSION]
    text = "\n".join(lines) + "\n"
    (REPORTS / f"{NAME}_{DATE}.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
