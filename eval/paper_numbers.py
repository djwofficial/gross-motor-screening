"""The score numbers of the final report (sections VI-A to VI-E, group B), from one clue table.

    python scripts/make_clue_table.py --tasks 1 2 3 --out runs/paper/clue_table.csv
    python -m eval.paper_numbers --table runs/paper/clue_table.csv --out runs/paper

Writes results.json, results.md and three figures (models, confusion, confidence). Nothing in models/
is read or changed. The observations, the label test and the cleaned jump data (sections VI-F to VI-H)
come from other scripts.

All scores are out-of-fold: GroupKFold(5) by child, so no child is in training and test at once. Models
with a random part run with seeds 0 to 4 and the scores are averaged over folds and seeds, as in
model/train_rf.py. "gain" compares the forest with the one-clue rule on the same children: the children
are drawn again 2,000 times, and the range holds the middle 95% of the differences.

"bad" asks the screening question, Bad or not Bad (= Good or Perfect), of the same forest: found is the
share of the Bad clips that it calls Bad, cleared the share of the other clips that it does not call
Bad, flag_right the share of its Bad calls that are Bad. "clue_separates" is the chance that a random
clip with the higher score has the higher value in the clue of the scoring rule (AUC, a tie counts half).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from eval.report import LABELS, TASKS
from model.predict import CHECK_BY_TEACHER_BELOW
from model.train_rf import N_SPLITS, _kappa, _macro_f1, features_for, load_table, make_forest

SEEDS = range(5)
RULE_CLUE = {1: "one_foot_s", 2: "hops", 3: "jump_size"}  # the clue named in the scoring rule
LIMITS = [round(x, 2) for x in np.arange(0.35, 0.91, 0.05)]
DRAWS = 2000
CATCH = 0.90  # share of the Bad clips to find in "cleared_at_catch"


def _forest(seed: int):
    return make_forest(seed).set_params(n_jobs=1)  # the fits run side by side instead


MODELS = {
    "Most common score": lambda s: DummyClassifier(strategy="most_frequent"),
    "One-clue rule": lambda s: DecisionTreeClassifier(
        max_depth=2, class_weight="balanced", random_state=s
    ),
    "Logistic regression": lambda s: make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)
    ),
    "SVM (RBF)": lambda s: make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
    "Gradient boosting": lambda s: HistGradientBoostingClassifier(
        class_weight="balanced", random_state=s
    ),
    "Random forest": _forest,
}
FOREST = "Random forest"


def _fit(name: str, x: np.ndarray, y: np.ndarray, train, test, seed: int):
    """Predictions for the test rows, and the class shares when the model is the forest."""
    model = MODELS[name](seed).fit(x[train], y[train])
    if name != FOREST:
        return model.predict(x[test]), None
    proba = np.zeros((len(test), len(LABELS)))
    proba[:, model.classes_] = model.predict_proba(x[test])
    return proba.argmax(1), proba


def _scores(y: np.ndarray, preds: list[np.ndarray], splits: list) -> dict:
    """Mean over folds and seeds; sd is between folds, after averaging the seeds."""
    f1 = np.array(
        [[_macro_f1(y[te], p[te]) for _, te in s] for p, s in zip(preds, splits, strict=True)]
    )
    kappa = np.array(
        [[_kappa(y[te], p[te]) for _, te in s] for p, s in zip(preds, splits, strict=True)]
    )
    return {
        "f1": f1.mean(),
        "f1_sd": f1.mean(0).std(),
        "kappa": kappa.mean(),
        "kappa_sd": kappa.mean(0).std(),
    }


def _per_child(y: np.ndarray, preds: list[np.ndarray], g: np.ndarray) -> np.ndarray:
    """One confusion matrix per child, averaged over the seeds: (children, 3, 3)."""
    children = np.unique(g)
    return np.array(
        [
            np.mean([confusion_matrix(y[g == c], p[g == c], labels=[0, 1, 2]) for p in preds], 0)
            for c in children
        ]
    )


def _f1_of(cm: np.ndarray) -> np.ndarray:
    """F1 per score from confusion matrices (..., 3, 3)."""
    hit = np.diagonal(cm, axis1=-2, axis2=-1)
    return 2 * hit / np.maximum(cm.sum(-1) + cm.sum(-2), 1e-9)


def _bad_question(cm: np.ndarray) -> np.ndarray:
    """(found, cleared, flag_right) from confusion matrices (..., 3, 3), see the top of the file."""
    called = cm[..., :, 0]
    return np.stack(
        [
            called[..., 0] / cm[..., 0, :].sum(-1),
            1 - called[..., 1:].sum(-1) / cm[..., 1:, :].sum((-2, -1)),
            called[..., 0] / called.sum(-1),
        ],
        -1,
    )


def _cleared_at(p_bad: np.ndarray, bad: np.ndarray) -> float:
    """Share of the other clips below the highest limit on P(Bad) that still finds CATCH of the Bad."""
    ranked = np.sort(p_bad[bad])[::-1]
    limit = ranked[int(np.ceil(CATCH * len(ranked))) - 1]
    return float((p_bad[~bad] < limit).mean())


def _separates(value: np.ndarray, y: np.ndarray, low: int) -> float:
    pair = np.isin(y, (low, low + 1))
    return roc_auc_score(y[pair] == low + 1, value[pair])


def evaluate(table: pd.DataFrame, task: int) -> dict:
    rows = table[table.task == task].reset_index(drop=True)
    names = features_for(task)
    x, y, g = rows[names].to_numpy(float), rows.label.to_numpy(int), rows.child.to_numpy(str)
    by_child = list(GroupKFold(N_SPLITS).split(x, y, g))
    if any(set(g[tr]) & set(g[te]) for tr, te in by_child):
        raise ValueError("a child is in training and test at once")
    everything = list(range(len(names)))
    # variant -> (model, columns, splits per seed)
    todo = {
        m: (m, [names.index(RULE_CLUE[task])] if m == "One-clue rule" else everything, None)
        for m in MODELS
    }
    for k, n in enumerate(names):
        todo[f"without {n}"] = (FOREST, [i for i in everything if i != k], None)
    leaky = [list(KFold(N_SPLITS, shuffle=True, random_state=s).split(x)) for s in SEEDS]
    todo["files split at random"] = (FOREST, everything, leaky)

    jobs = [
        (v, s, i, m, cols, tr, te)
        for v, (m, cols, splits) in todo.items()
        for s in SEEDS
        for i, (tr, te) in enumerate(splits[s] if splits else by_child)
    ]
    done = Parallel(n_jobs=-1)(
        delayed(_fit)(m, x[:, cols], y, tr, te, s) for _, s, _, m, cols, tr, te in jobs
    )
    preds = {v: [np.full(len(y), -1) for _ in SEEDS] for v in todo}
    proba = [np.zeros((len(y), len(LABELS))) for _ in SEEDS]
    for (v, s, _, _, _, _, te), (p, share) in zip(jobs, done, strict=True):
        preds[v][s][te] = p
        if v == FOREST:
            proba[s][te] = share
    scores = {v: _scores(y, preds[v], todo[v][2] or [by_child] * len(SEEDS)) for v in todo}

    forest, rule = (_per_child(y, preds[v], g) for v in (FOREST, "One-clue rule"))
    draws = np.random.default_rng(0).integers(0, len(forest), (DRAWS, len(forest)))
    f_draw, r_draw = (_f1_of(cm[draws].sum(1)).mean(-1) for cm in (forest, rule))
    total = forest.sum(0)
    top, right = np.array([p.max(1) for p in proba]), np.array([p == y for p in preds[FOREST]])

    def at(limit: float) -> dict:
        keep = top >= limit
        return {"limit": limit, "scored": keep.mean(), "right": right[keep].mean()}

    bad = _bad_question(total)
    lo, hi = np.percentile(_bad_question(forest[draws].sum(1)), [2.5, 97.5], axis=0)
    attempt = (rows.child + "_" + rows.attempt.astype(str)).to_numpy(str)
    clue = rows[RULE_CLUE[task]].to_numpy(float)
    camera = rows.camera.to_numpy(int)
    return {
        "files": len(y),
        "children": len(forest),
        "files_per_score": np.bincount(y, minlength=3),
        "clues": names,
        "models": {m: scores[m] for m in MODELS},
        "random_split": scores["files split at random"],
        "same_attempt_in_training": np.mean(
            [np.isin(attempt[te], attempt[tr]).mean() for split in leaky for tr, te in split]
        ),
        "bad": {
            n: {"share": bad[i], "range": [lo[i], hi[i]]}
            for i, n in enumerate(("found", "cleared", "flag_right"))
        },
        "cleared_at_catch": np.mean([_cleared_at(p[:, 0], y == 0) for p in proba]),
        "clue_separates": {
            "bad_good": _separates(clue, y, 0),
            "good_perfect": _separates(clue, y, 1),
        },
        "without": {n: scores[f"without {n}"]["f1"] for n in names},
        "medians": {n: rows.groupby("label")[n].median().to_numpy() for n in names},
        "confusion_share": total / total.sum(1, keepdims=True),
        "f1_per_score": _f1_of(total),
        "pooled_f1": _f1_of(total).mean(),
        "pooled_f1_range": np.percentile(f_draw, [2.5, 97.5]),
        "gain_over_rule": _f1_of(total).mean() - _f1_of(rule.sum(0)).mean(),
        "gain_range": np.percentile(f_draw - r_draw, [2.5, 97.5]),
        "two_scores_off": (total[0, 2] + total[2, 0]) / total.sum(),
        "right": right.mean(),
        "camera_f1": {
            c: np.mean([_macro_f1(y[camera == c], p[camera == c]) for p in preds[FOREST]])
            for c in (1, 2, 3)
        },
        "at_app_limit": at(CHECK_BY_TEACHER_BELOW),
        "limits": [at(v) for v in LIMITS],
    }


def _plain(v):
    """Numpy values to plain Python, so json can write them."""
    if isinstance(v, dict):
        return {str(k): _plain(w) for k, w in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(w) for w in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def as_markdown(results: dict) -> str:
    lines = [
        "# Group B results, split by child",
        "",
        "Mean over 5 folds and 5 seeds; ± is the standard deviation between folds.",
        "",
        "| Model | " + " | ".join(f"Task {t} macro-F1 | Task {t} kappa" for t in results) + " |",
        "|---|" + "---|---|" * len(results),
    ]
    for m in MODELS:
        cells = [
            f"{r['models'][m]['f1']:.3f} ± {r['models'][m]['f1_sd']:.3f} | {r['models'][m]['kappa']:.3f}"
            for r in results.values()
        ]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    for t, r in results.items():
        lo, hi = r["gain_range"]
        a = r["at_app_limit"]
        found, cleared, flag = (r["bad"][n]["share"] for n in ("found", "cleared", "flag_right"))
        sep = r["clue_separates"]
        lines += [
            "",
            f"## Task {t}: {TASKS[int(t)]}",
            "",
            f"- {r['files']} files, {r['children']} children, {len(r['clues'])} clues",
            f"- F1 per score (Bad, Good, Perfect): {', '.join(f'{v:.2f}' for v in r['f1_per_score'])}",
            f"- forest minus one-clue rule: {r['gain_over_rule']:+.3f} (95% range {lo:+.3f} to {hi:+.3f})",
            f"- files split at random instead of by child: macro-F1 {r['random_split']['f1']:.3f};"
            f" {r['same_attempt_in_training']:.1%} of the test files then have the same attempt in training",
            f"- Bad or not Bad: {found:.1%} of the Bad files found, {cleared:.1%} of the others cleared,"
            f" {flag:.1%} of the Bad calls right",
            f"- when {CATCH:.0%} of the Bad files must be found: {r['cleared_at_catch']:.1%} of the others cleared",
            f"- {RULE_CLUE[int(t)]} alone: Good above Bad {sep['bad_good']:.1%}, Perfect above Good"
            f" {sep['good_perfect']:.1%}",
            f"- at the app's confidence limit {a['limit']}: {a['scored']:.0%} scored, {a['right']:.0%} of them right"
            f" (all: {r['right']:.0%})",
            f"- Bad called Perfect or the other way: {r['two_scores_off']:.1%}",
            f"- macro-F1 per camera: {', '.join(f'{c}: {v:.3f}' for c, v in r['camera_f1'].items())}",
            "",
            "| Expert | " + " | ".join(f"model {n}" for n in LABELS) + " |",
            "|---|---|---|---|",
            *(
                f"| {n} | " + " | ".join(f"{v:.0%}" for v in row) + " |"
                for n, row in zip(LABELS, r["confusion_share"], strict=True)
            ),
        ]
    return "\n".join(lines) + "\n"


BLUE, GREY, INK = "#2166ac", "#9a9a9a", "#222222"


def figures(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "Arial", "font.size": 8, "axes.spines.top": False}
        | {"axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"}
    )
    titles = {"1": "Stand on one leg", "2": "Hop on one leg", "3": "Standing long jump"}

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.9), sharey=True)
    order = list(MODELS)[::-1]
    for ax, (t, r) in zip(axes, results.items(), strict=True):
        for i, m in enumerate(order):
            s = r["models"][m]
            color = BLUE if m == FOREST else GREY
            ax.plot([s["f1"] - s["f1_sd"], s["f1"] + s["f1_sd"]], [i, i], color=color, lw=1.5)
            ax.plot(s["f1"], i, "o", color=color, ms=5)
            ax.text(0.9, i, f"{s['f1']:.2f}", va="center", ha="right", color=INK)
        ax.set(xlim=(0.1, 0.92), title=titles[t], xlabel="Macro-F1", yticks=range(len(order)))
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.set_yticklabels(order)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "models.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3))
    for ax, (t, r) in zip(axes, results.items(), strict=True):
        share = np.array(r["confusion_share"])
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{share[i, j]:.0%}",
                    ha="center",
                    va="center",
                    color="white" if share[i, j] > 0.55 else INK,
                )
        ax.set(xticks=range(3), yticks=range(3), title=titles[t], xlabel="Model score")
        ax.set_xticklabels(LABELS)
        ax.set_yticklabels(
            [f"{n}\n(n={k})" for n, k in zip(LABELS, r["files_per_score"], strict=True)]
        )
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Expert score")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "confusion.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.9), sharey=True)
    for ax, (t, r) in zip(axes, results.items(), strict=True):
        scored = [100 * p["scored"] for p in r["limits"]]
        right = [100 * p["right"] for p in r["limits"]]
        ax.plot(scored, right, color=BLUE, lw=1.5)
        a = r["at_app_limit"]
        px, py = 100 * a["scored"], 100 * a["right"]
        ax.plot(px, py, "o", color=BLUE, ms=6, mec="white")
        ax.annotate(
            f"limit {a['limit']}:\n{px:.0f}% scored,\n{py:.0f}% right",
            (px, py),
            xytext=(97, 98),
            textcoords="data",
            ha="left",
            va="top",
            color=INK,
            arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.6, "shrinkB": 4},
        )
        ax.set(xlim=(100, 0), ylim=(60, 100), title=titles[t], xlabel="Clips scored (%)")
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Scored correctly (%)")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "confidence.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", required=True)
    parser.add_argument("--out", default="runs/paper")
    parser.add_argument("--figures-only", action="store_true", help="draw again from results.json")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.figures_only:
        table = load_table(args.table)
        results = _plain({t: evaluate(table, t) for t in TASKS})
        (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        (out / "results.md").write_text(as_markdown(results), encoding="utf-8")
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    figures(results, out)
    print((out / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
