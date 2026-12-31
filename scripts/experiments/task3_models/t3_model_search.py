"""EXPERIMENT, task 3, group B: model families x data versions, tuned without leaking. Changes no existing
file and writes no model file.

Data versions as in t3_combo_compare.py: R0, V1, V1L, V1G (training rows; a version's own clues are also
used when a view is tested). The 17 clues of model.train_rf.
Models: RF (current settings), RFt (tuned RF), ET (ExtraTrees), HGB (HistGradientBoosting), LR (logistic
regression), SVM (RBF), VOTE (mean probability of the tuned RFt, HGB and LR). All with balanced classes.
LR and SVM: -9 -> missing, median + missing flags, standard scaling, fitted on the training rows only.
SVM probabilities: a balanced logistic regression on decision values from a 3-fold by child inside the
training rows (sklearn's own option splits by view, which would mix children).
Nested: 20 settings per model, drawn once without looking at the data. In every outer training set an
inner 4-fold by child gives each setting one pooled macro F1; the best is fitted again on the whole outer
training set. Forest seeds 1 to 5 for the test predictions, 0 inside the search.
Stage 1: 3 repeats of 5 folds by child, the first 3 splits of t3_final_compare.py.
Stage 2: the best 2 pairs of stage 1 (macro F1, all views) and RF on V1, 10 split seeds not used before.

Rule, fixed before the run: a finalist replaces RF on V1 only if its mean macro F1 change on all views is
over 0 with at least 8 of 10 wins, the 95% range over children stays above 0, and it does not find fewer
Bad views or lose specificity at 0.90 sensitivity by more than 0.01.
Every search is saved in runs/t3_model_search_parts/ as soon as it is done; a new start continues there.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_models/t3_model_search.py     (about 2.5 hours)
      ... --report   rewrites the report from the saved searches
      ... --smoke DIR   tiny run of everything, written to DIR, to test the code
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # before numpy: one thread per worker
    os.environ[_name] = "1"

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE), str(HERE.parent / "task3_cleaning")]

import t3_final_compare as final  # noqa: E402
from t3_combo_compare import build_all, mean_table  # noqa: E402
from t3_filter4_compare import FOLDS, SEED, load  # noqa: E402

REPORTS = ROOT / "reports"
DATA = ("R0", "V1", "V1L", "V1G")
TUNED = ("RFt", "ET", "HGB", "LR", "SVM")
N_SETTINGS, INNER = 20, 4
STAGES = {1: (3, 0), 2: (10, 5100)}  # repeats, first split seed after SEED
MODELS = ("RF", *TUNED, "VOTE")
VOTERS = ("RFt", "HGB", "LR")
BASE = ("RF", "V1")
COST = ("HGB", "RFt", "ET", "SVM", "LR", "RF")  # slowest first, so that no worker waits at the end
PARTS = ROOT / "runs" / "t3_model_search_parts"
TEXT_FILE, SCORE_FILE = REPORTS / "t3_model_search.txt", REPORTS / "t3_model_search.csv"
METRICS = final.METRICS | {"recall_bad": "Bad recall"}
LIMIT = 0.55  # app: "check by teacher" under this probability


def draw_settings() -> dict[str, list[dict]]:
    rng = np.random.default_rng(SEED + 7000)

    def pick(*options):
        return options[rng.integers(len(options))]

    def log(lo: float, hi: float) -> float:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    def trees() -> dict:
        return {
            "max_depth": pick(None, 4, 6, 8, 12),
            "min_samples_leaf": pick(1, 2, 3, 5, 8, 12, 20),
            "max_features": pick("sqrt", 2, 0.4, 0.6, 0.8),
            "max_samples": pick(None, 0.5, 0.75),
        }

    now = {"max_depth": None, "min_samples_leaf": 3, "max_features": "sqrt", "max_samples": None}
    n = range(N_SETTINGS)
    return {
        "RFt": [now] + [trees() for _ in n[1:]],  # the current settings are one candidate
        "ET": [trees() for _ in n],
        "HGB": [
            {
                "learning_rate": log(0.02, 0.2),
                "max_iter": pick(50, 100, 200, 300),
                "max_leaf_nodes": pick(4, 8, 15, 31),
                "min_samples_leaf": pick(10, 20, 40, 80),
                "l2_regularization": pick(0.0, 1.0, 10.0),
                "max_features": pick(0.3, 0.6, 1.0),
            }
            for _ in n
        ],
        "LR": [{"C": log(1e-3, 1e2)} for _ in n],
        "SVM": [{"C": log(0.1, 100), "gamma": log(1e-3, 1)} for _ in n],
    }


SETTINGS = draw_settings()


def prepare():
    return make_pipeline(
        SimpleImputer(missing_values=-9.0, strategy="median", add_indicator=True), StandardScaler()
    )


def predict(model: str, setting: dict, x, y, kid, train, test, seed: int) -> np.ndarray:
    """Probabilities for the test rows; everything is fitted on the training rows."""
    a, b, ya = x[train], x[test], y[train]
    if model == "SVM":

        def svc():
            return make_pipeline(prepare(), SVC(class_weight="balanced", **setting))

        inside = np.full((len(train), 3), np.nan)
        cv = GroupKFold(3, shuffle=True, random_state=SEED + 8000)
        for i, j in cv.split(a, ya, kid[train]):
            inside[j] = svc().fit(a[i], ya[i]).decision_function(a[j])
        to_prob = LogisticRegression(class_weight="balanced", max_iter=5000).fit(inside, ya)
        m = svc().fit(a, ya)
        assert (to_prob.classes_ == [0, 1, 2]).all()
        return to_prob.predict_proba(m.decision_function(b))
    if model == "LR":
        m = make_pipeline(
            prepare(), LogisticRegression(class_weight="balanced", max_iter=5000, **setting)
        )
    elif model == "HGB":  # no early stopping: its own split is by view, not by child
        m = HistGradientBoostingClassifier(
            class_weight="balanced", early_stopping=False, random_state=seed, **setting
        )
    else:
        kind = RandomForestClassifier if model == "RFt" else ExtraTreesClassifier
        m = kind(
            200, class_weight="balanced", bootstrap=True, random_state=seed, n_jobs=1, **setting
        )
    m.fit(a, ya)
    assert (m.classes_ == [0, 1, 2]).all()
    return m.predict_proba(b)


def outer_folds(y, kid, stage: int):
    """(repeat, fold, train rows before a version's drops, test rows)"""
    repeats, first = STAGES[stage]
    for r in range(repeats):
        cv = GroupKFold(FOLDS, shuffle=True, random_state=SEED + first + r)
        for f, (train, test) in enumerate(cv.split(y, y, kid)):
            assert not set(kid[train]) & set(kid[test])
            yield r, f, train, test


def inner_folds(kid, train, stage: int, r: int, f: int):
    seed = SEED + 10000 * stage + 10 * r + f
    for a, b in GroupKFold(INNER, shuffle=True, random_state=seed).split(train, train, kid[train]):
        assert not set(kid[train[a]]) & set(kid[train[b]])
        yield train[a], train[b]


# ---------------------------------------------------------------- the searches


def start(x: dict, y: np.ndarray, kid: np.ndarray, settings: dict) -> None:
    global _X, _Y, _KID, _SETTINGS
    _X, _Y, _KID, _SETTINGS = x, y, kid, settings
    final.start_worker(x, y)


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_score(y, p.argmax(axis=1), labels=[0, 1, 2], average="macro", zero_division=0))


def search(job: tuple) -> str:
    """One model, one data version, one outer training set. Saves its part, returns a log line."""
    path, mark, model, data, train, test, inner = job
    t, out = time.perf_counter(), {"mark": mark, "train": train, "test": test}
    x, y = _X[data], _Y
    if model == "RF":
        out["test_p"] = np.array([final.fit_predict((data, train, test, s)) for s in final.SEEDS])
    else:
        assert not set(_KID[train]) & set(_KID[test])
        place = np.full(len(y), -1)
        place[train] = np.arange(len(train))
        inner_p = np.full((len(_SETTINGS[model]), len(train), 3), np.nan)
        for i, setting in enumerate(_SETTINGS[model]):
            for a, b in inner:
                inner_p[i, place[b]] = predict(model, setting, x, y, _KID, a, b, 0)
        assert np.isfinite(inner_p).all()
        f1 = np.array([macro_f1(y[train], p) for p in inner_p])
        best = int(f1.argmax())  # ties: the first
        seeds = list(final.SEEDS) if model not in ("LR", "SVM") else [0]  # these two have no seed
        p = [predict(model, _SETTINGS[model][best], x, y, _KID, train, test, s) for s in seeds]
        out["test_p"] = np.array(p if len(p) > 1 else p * len(final.SEEDS))
        out |= {"inner_f1": f1, "best": best, "inner_p": inner_p[best]}
    assert np.isfinite(out["test_p"]).all()
    part = path.with_suffix(f".tmp{os.getpid()}")
    joblib.dump(out, part, compress=3)
    os.replace(part, path)  # whole file or no file
    return f"{path.stem} {time.perf_counter() - t:.0f} s"


def part_path(stage: int, r: int, f: int, model: str, data: str) -> Path:
    return PARTS / f"s{stage}_r{r}_f{f}_{data}_{model}.joblib"


def needed(pairs: list[tuple]) -> list[tuple]:
    """A vote needs the searches of its three models."""
    todo = {(m, v) for name, v in pairs for m in (VOTERS if name == "VOTE" else (name,))}
    return sorted(todo, key=lambda q: (COST.index(q[0]), q[1]))


def run_stage(stage: int, pairs: list, mark: str, x: dict, y, kid, rows: dict, settings: dict):
    jobs = []
    for r, f, train, test in outer_folds(y, kid, stage):
        for m, v in needed(pairs):
            mine = train[rows[v][train]]
            inner = list(inner_folds(kid, mine, stage, r, f))
            jobs.append((part_path(stage, r, f, m, v), mark, m, v, mine, test, inner))
    jobs.sort(key=lambda j: (j[0].name.split("_")[1].zfill(4), COST.index(j[2])))  # by repeat
    for attempt in range(1, 6):
        todo = [j for j in jobs if not (j[0].exists() and joblib.load(j[0])["mark"] == mark)]
        print(f"stage {stage}: {len(todo)} of {len(jobs)} searches to do", flush=True)
        if not todo:
            return
        t = time.perf_counter()
        try:
            with ProcessPoolExecutor(
                final.WORKERS, initializer=start, initargs=(x, y, kid, settings)
            ) as pool:
                for k, line in enumerate(pool.map(search, todo), start=1):
                    gone = (time.perf_counter() - t) / 60
                    print(f"{k}/{len(todo)} {gone:.1f} min  {line}", flush=True)
        except (
            Exception
        ) as e:  # a dead worker or no memory: what is saved stays, try the rest again
            print(f"attempt {attempt} stopped: {e!r}", flush=True)
            time.sleep(20)
    raise RuntimeError(f"stage {stage} did not finish")


def collect(stage: int, pairs: list, mark: str, y, kid) -> tuple[dict, dict]:
    """Test probabilities (repeat, seed, view, class) and the inner results per pair."""
    repeats = STAGES[stage][0]
    prob = {q: np.full((repeats, len(final.SEEDS), len(y), 3), np.nan) for q in pairs}
    inner = {q: [] for q in pairs}
    for r, f, _, test in outer_folds(y, kid, stage):
        for m, v in pairs:
            names = VOTERS if m == "VOTE" else (m,)
            got = [joblib.load(part_path(stage, r, f, n, v)) for n in names]
            for g in got:
                assert g["mark"] == mark and (g["test"] == test).all()
                assert (g["train"] == got[0]["train"]).all()
            prob[m, v][r][:, test] = np.mean([g["test_p"] for g in got], axis=0)
            if m == "RF":
                continue
            p = np.mean([g["inner_p"] for g in got], axis=0)
            row = {"repeat": r, "fold": f, "inner": macro_f1(y[got[0]["train"]], p)}
            if m != "VOTE":
                row |= {"best": got[0]["best"], "all": got[0]["inner_f1"]}
                assert abs(row["inner"] - got[0]["inner_f1"].max()) < 1e-9
            inner[m, v].append(row)
    assert all(np.isfinite(p).all() for p in prob.values())
    return prob, inner


# ---------------------------------------------------------------- report


def name(q: tuple) -> str:
    return f"{q[0]} {q[1]}"


def scores(d: pd.DataFrame, prob: dict, stage: int) -> pd.DataFrame:
    y, out = d["label"].to_numpy(int), []
    for t, m in final.tests(d).items():
        for (model, data), p in prob.items():
            for r in range(p.shape[0]):
                for j, s in enumerate(final.SEEDS):
                    q = p[r, j, m]
                    row = {"stage": stage, "model": model, "data": data, "test": t, "repeat": r}
                    row |= {"seed": s} | final.all_scores(y[m], q)
                    bad = q[y[m] == 0].argmax(axis=1) == 0
                    out.append(row | {"recall_bad": float(bad.mean())})
    return pd.DataFrame(out)


def bootstrap(d: pd.DataFrame, prob: dict) -> dict:
    """Every metric per draw of the children, (test, pair) -> metric -> draws."""
    named = {name(q): p for q, p in prob.items()}
    table, n = mean_table(d, named), d["child"].nunique()
    w = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, final.DRAWS).astype(float)
    of_all, out = pd.Index(pd.factorize(d["child"])[1]), {}
    for t, m in final.tests(d).items():
        code, kids = pd.factorize(d.loc[m, "child"])
        ww = w[:, of_all.get_indexer(kids)]
        bad = (d.loc[m, "label"] == 0).to_numpy()
        for q in prob:
            now = final.weighted(d, table, m, name(q), ww)
            view = ww[:, code][:, bad]
            hit = table.loc[m, f"{name(q)}|Bad"].to_numpy()[bad]
            out[t, q] = now | {"recall_bad": (view * hit).sum(1) / view.sum(1)}
    return out


def change(s: pd.DataFrame, boot: dict, t: int, q: tuple, base: tuple, c: str) -> tuple:
    """Change per repeat (mean of its seeds) and the 95% range over children."""
    g = s[s["test"] == t].groupby(["model", "data", "repeat"])[c].mean()
    e = (g.loc[q] - g.loc[base]).to_numpy()
    lo, hi = np.quantile(boot[t, q][c] - boot[t, base][c], [0.025, 0.975])
    return e, lo, hi


def change_text(e: np.ndarray, lo: float, hi: float) -> str:
    star = "  *" if lo > 0 or hi < 0 else ""
    wins = f"{int((e > 0).sum())}/{len(e)}"
    return (
        f"{e.mean():>+7.3f}{e.min():>+8.3f}{e.max():>+8.3f}{wins:>7}   {lo:+.3f} to {hi:+.3f}{star}"
    )


def match_lines(s: pd.DataFrame) -> list[str]:
    lines = ["CHECK  RF of stage 1 against the earlier reports, same splits, run by run"]
    for v, file in (("V1", "t3_final_compare"), *((v, "t3_combo_compare") for v in DATA)):
        old = pd.read_csv(REPORTS / f"{file}_2026-12-20.csv")
        now = s[(s["model"] == "RF") & (s["data"] == v)]
        both = now.merge(
            old[old["version"] == v], on=["test", "repeat", "seed"], suffixes=("", "_old")
        )
        far = max(float((both[c] - both[f"{c}_old"]).abs().max()) for c in final.METRICS)
        ok = len(both) == len(now) and far < 2e-5
        lines.append(
            f"  {v:<4}{file}: {'MATCH' if ok else 'NO MATCH'} ({len(both)} rows, largest "
            f"difference {far:.6f})"
        )
    return lines


def grid_lines(s: pd.DataFrame, boot: dict) -> list[str]:
    lines = []
    for t, title in ((1, "all views (headline)"), (2, "clean views")):
        g = s[s["test"] == t].groupby(["model", "data", "repeat"])["macro_f1"].mean()
        lines += ["", f"  macro F1, {title}"]
        lines.append(f"  {'':<6}" + "".join(f"{v:>8}" for v in DATA) + "   best    best per repeat")
        for m in MODELS:
            each = g.loc[m].unstack("data")[list(DATA)]
            mean = each.mean()
            lines.append(
                f"  {m:<6}"
                + "".join(f"{mean[v]:>8.3f}" for v in DATA)
                + f"   {mean.idxmax():<8}{', '.join(each.idxmax(axis=1))}"
            )
    lines += ["", "  change of macro F1 against the SAME model on V1, all views"]
    lines.append(f"  {'':<10}   mean     min     max   wins   95% range over children")
    for m in MODELS:
        for v in ("R0", "V1L", "V1G"):
            e = change(s, boot, 1, (m, v), (m, "V1"), "macro_f1")
            lines.append(f"  {m + ' ' + v:<10}{change_text(*e)}")
    lines += ["", "  change of macro F1 against RF on V1, every model on V1, all views"]
    for m in MODELS[1:]:
        lines.append(
            f"  {m + ' V1':<10}{change_text(*change(s, boot, 1, (m, 'V1'), BASE, 'macro_f1'))}"
        )
    return lines


def metric_lines(s: pd.DataFrame, t: int, pairs: list) -> list[str]:
    g = s[s["test"] == t].groupby(["model", "data"])[list(METRICS)].mean()
    lines = [f"  {'':<21}" + "".join(f"{name(q):>10}" for q in pairs)]
    for c, text in METRICS.items():
        lines.append(f"  {text:<21}" + "".join(f"{g.loc[q, c]:>10.3f}" for q in pairs))
    return lines


def show(setting: dict) -> str:
    return ", ".join(
        f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in setting.items()
    )


def setting_lines(inner: dict, pairs: list, settings: dict) -> list[str]:
    lines = [
        "  chosen = times the most common setting won / searches; distinct = different winners;",
        "  best - median = how much the winner beats the middle setting on the inner score",
        f"  {'':<10}{'chosen':>9}{'distinct':>10}{'best - median':>15}   most common setting",
    ]
    for m, v in pairs:
        if m in ("RF", "VOTE"):
            continue
        rows = inner[m, v]
        won = pd.Series([r["best"] for r in rows]).value_counts()
        gap = np.mean([r["all"].max() - np.median(r["all"]) for r in rows])
        lines.append(
            f"  {m + ' ' + v:<10}{f'{won.iloc[0]}/{len(rows)}':>9}{len(won):>10}{gap:>+15.3f}   "
            f"{show(settings[m][won.index[0]])}"
        )
        if m == "RFt":
            now = np.mean([r["all"].max() - r["all"][0] for r in rows])
            lines.append(
                f"  {'':<10}current RF settings won {int(won.get(0, 0))}/{len(rows)}; the winner beats "
                f"them by {now:+.3f} on the inner score"
            )
    return lines


def optimism_lines(d: pd.DataFrame, prob: dict, inner: dict, rows: dict) -> list[str]:
    y = d["label"].to_numpy(int)
    lines = [
        "  inner = score of the chosen setting where it was chosen; outer = new children, on the same",
        "  kind of rows (the version's own training rows), and on all views",
        f"  {'':<10}{'inner':>8}{'outer':>8}{'optimism':>10}{'outer, all views':>18}",
    ]
    for q, p in prob.items():
        if q[0] == "RF":
            continue
        own = rows[q[1]]
        flat = p.reshape(-1, len(d), 3)
        a = np.mean([r["inner"] for r in inner[q]])
        b = np.mean([macro_f1(y[own], k[own]) for k in flat])
        c = np.mean([macro_f1(y, k) for k in flat])
        lines.append(f"  {name(q):<10}{a:>8.3f}{b:>8.3f}{a - b:>+10.3f}{c:>18.3f}")
    return lines


def calibration_lines(d: pd.DataFrame, prob: dict) -> list[str]:
    y, lines = d["label"].to_numpy(int), []
    edges = np.array([0, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0001])
    for q, p in prob.items():
        call, top = p.argmax(-1), p.max(-1)
        right = call == y
        truth = np.eye(3)[y]
        which = np.digitize(top, edges[1:-1])
        ece = sum(
            (which == k).mean() * abs(top[which == k].mean() - right[which == k].mean())
            for k in range(6)
            if (which == k).any()
        )
        true_p = np.take_along_axis(p, np.broadcast_to(y, call.shape)[..., None], -1)
        brier, loss = ((p - truth) ** 2).sum(-1).mean(), -np.log(true_p.clip(1e-6)).mean()
        lines += [
            "",
            f"  {name(q)}: mean gap {ece:.3f}, Brier {brier:.3f}, log loss {loss:.3f} (lower is better)",
            f"    {'probability of the call':<26}{'views':>8}{'said':>8}{'right':>8}",
        ]
        for k in range(6):
            i = which == k
            if i.any():
                text = f"{edges[k]:.2f} to {min(edges[k + 1], 1):.2f}"
                lines.append(
                    f"    {text:<26}{i.mean():>8.0%}{top[i].mean():>8.2f}{right[i].mean():>8.2f}"
                )
        pb = p[..., 0]
        bins = np.digitize(pb, [0.1, 0.2, 0.4, 0.6, 0.8])
        cells = [
            f"{pb[bins == k].mean():.2f}/{np.broadcast_to(y == 0, pb.shape)[bins == k].mean():.2f}"
            for k in range(6)
            if (bins == k).any()
        ]
        lines.append(f"    P(Bad), said/really Bad per bin: {'  '.join(cells)}")
        shown = top >= LIMIT
        lines.append(
            f"    at {LIMIT} or more (shown): {shown.mean():.1%} of the views, right "
            f"{right[shown].mean():.1%}; under it (check by teacher): right if shown "
            f"{right[~shown].mean():.1%}"
        )
        bad = y == 0
        sb, cb = shown[..., bad], call[..., bad]
        lines.append(
            f"    the {int(bad.sum())} Bad views: shown as Bad {(sb & (cb == 0)).mean():.1%}, check by "
            f"teacher {(~sb).mean():.1%}, shown as Good or Perfect {(sb & (cb > 0)).mean():.1%}"
        )
    return lines


def rule_line(s: pd.DataFrame, boot: dict, q: tuple) -> str:
    e, lo, _ = change(s, boot, 1, q, BASE, "macro_f1")
    bad = change(s, boot, 1, q, BASE, "recall_bad")[0].mean()
    spec = change(s, boot, 1, q, BASE, "spec90")[0].mean()
    parts = {
        f"mean {e.mean():+.3f}": e.mean() > 0,
        f"wins {int((e > 0).sum())}/{len(e)}": (e > 0).sum() >= 0.8 * len(e),
        f"range from {lo:+.3f}": lo > 0,
        f"Bad recall {bad:+.3f}": bad >= -0.01,
        f"spec. at 0.90 {spec:+.3f}": spec >= -0.01,
    }
    text = ", ".join(f"{k} {'ok' if v else 'NO'}" for k, v in parts.items())
    return (
        f"  {name(q):<10}{'REPLACES RF' if all(parts.values()) else 'does not replace RF'}: {text}"
    )


def finalists(s: pd.DataFrame) -> list[tuple]:
    g = s[s["test"] == 1].groupby(["model", "data"])["macro_f1"].mean().drop(BASE)
    return list(g.sort_values(ascending=False, kind="stable").index[:2])


def report(d, rows, settings, one: tuple, two: tuple, check: bool) -> None:
    (p1, in1), (p2, in2) = one, two[:2]
    s1, s2 = scores(d, p1, 1), scores(d, p2, 2)
    pd.concat([s1, s2]).round(5).to_csv(SCORE_FILE, index=False)
    b1, b2 = bootstrap(d, p1), bootstrap(d, p2)
    pairs = list(p2)
    sizes = {t: int(m.sum()) for t, m in final.tests(d).items()}
    lines = [
        "Task 3 (standing long jump), group B: model families x data versions, nested tuning",
        "Method at the top of scripts/experiments/task3_models/t3_model_search.py.",
        "",
    ]
    if NOTES:
        lines += [NOTES, ""]
    lines += match_lines(s1) if check else ["(smoke run: numbers mean nothing)"]
    lines += [
        "",
        f"STAGE 2, THE RESULT  {STAGES[2][0]} new repeats x 5 forest seeds; finalists: "
        + ", ".join(name(q) for q in pairs[1:]),
    ]
    for t, title in ((1, "all views, original expert labels (HEADLINE)"), (2, "clean views")):
        lines += ["", f"  TEST {t}  {title}: {sizes[t]} views", *metric_lines(s2, t, pairs), ""]
        lines.append(
            f"  {'change vs RF V1':<21}   mean     min     max   wins   95% range over children"
        )
        for q in pairs[1:]:
            lines.append(f"  {name(q)}")
            for c, text in METRICS.items():
                lines.append(f"    {text:<19}{change_text(*change(s2, b2, t, q, BASE, c))}")
    lines += ["  * = the 95% range does not include 0", "", "RULE  (fixed before the run)"]
    lines += [rule_line(s2, b2, q) for q in pairs[1:]]
    lines += ["", f"STAGE 1, SCREEN ONLY  {STAGES[1][0]} repeats: model x data"]
    lines += grid_lines(s1, b1)
    v1 = [(m, "V1") for m in MODELS]
    lines += ["", "  every metric, models on V1, all views", *metric_lines(s1, 1, v1)]
    lines += ["", "SETTINGS  stage 2", *setting_lines(in2, pairs, settings)]
    voters = [(m, v) for n, v in pairs if n == "VOTE" for m in VOTERS]
    if voters:
        lines += ["  (the settings of the voting models in stage 2 are in the lines below)"]
        extra = {q: r for q, r in two[2].items() if q in voters}
        lines += setting_lines(extra, voters, settings)[3:]
    lines += ["", "SETTINGS  stage 1", *setting_lines(in1, list(p1), settings)]
    lines += ["", "OPTIMISM  stage 2", *optimism_lines(d, p2, in2, rows)]
    lines += ["", "OPTIMISM  stage 1", *optimism_lines(d, p1, in1, rows)]
    lines += ["", "CALIBRATION  stage 2, all views, all runs together", *calibration_lines(d, p2)]
    TEXT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


NOTES = ""


def main() -> None:
    global PARTS, TEXT_FILE, SCORE_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="use the saved searches")
    ap.add_argument("--smoke", type=Path, help="tiny run of everything, written to this folder")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.simplefilter("ignore", pd.errors.PerformanceWarning)  # wide table in mean_table
    settings = SETTINGS
    if args.smoke:
        PARTS, TEXT_FILE = args.smoke / "parts", args.smoke / "report.txt"
        SCORE_FILE = args.smoke / "scores.csv"
        settings = {m: k[:2] for m, k in SETTINGS.items()}
        STAGES.update({1: (1, 0), 2: (2, 5000)})
    PARTS.mkdir(parents=True, exist_ok=True)
    if os.name == "nt" and not args.report:  # keep the laptop awake while this program runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    d = load()
    x, rows, _ = build_all(d)
    x, rows = {v: x[v] for v in DATA}, {v: rows[v] for v in DATA}
    y, kid = d["label"].to_numpy(int), d["child"].to_numpy(str)
    mark = joblib.hash(
        (x, rows, y, kid, repr(settings), INNER, FOLDS, SEED, STAGES[1][1], STAGES[2][1])
    )
    grid = [(m, v) for m in MODELS for v in DATA]
    if not args.report:
        run_stage(1, grid, mark, x, y, kid, rows, settings)
    one = collect(1, grid, mark, y, kid)
    pairs = [BASE, *finalists(scores(d, one[0], 1))]
    print("finalists:", pairs, flush=True)
    if not args.report:
        run_stage(2, pairs, mark, x, y, kid, rows, settings)
    prob, inner = collect(2, pairs, mark, y, kid)
    voters = [(m, v) for n, v in pairs if n == "VOTE" for m in VOTERS]
    more = collect(2, voters, mark, y, kid)[1] if voters else {}
    report(d, rows, settings, one, (prob, inner, more), not args.smoke)


if __name__ == "__main__":
    main()
