"""EXPERIMENT (2026-12-20), task 3, group B: filter 3, round 2, "find similar". Removes no data.

P(Bad) = out-of-fold probability of Bad from R0 of t3_clean_compare.py (all rows, 17 clues, same
forest and 10 x GroupKFold(5) by child), mean over the repeats, then over the attempt's views that
are not in the filter 1 v2 list. Scored: every Good/Perfect attempt not reviewed in round 1.
On the page: the 15 highest P(Bad) and 3 random controls with P(Bad) < 0.1, shuffled. The scores are
written to filter3_r2_key.csv before any answer exists.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/filter3_r2.py
      .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/filter3_r2.py --answers "U01 yes keep, ..."
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from filter3_takeoff import PAGE, STYLE  # noqa: E402
from t3_clean_compare import WORKERS  # noqa: E402
from t3_filter_compare import FOLDS, LABELS, REPEATS, SEED, load, measures  # noqa: E402
from t3_suspects import video_paths  # noqa: E402

from model.train_rf import features_for, make_forest  # noqa: E402

REPORTS = ROOT / "reports"
KEY, PAGE_FILE = REPORTS / "filter3_r2_key.csv", REPORTS / "filter3_review_r2.html"
LABEL_FILE = REPORTS / "filter3_labels_t3.csv"
TOP, CONTROLS, LOW = 15, 3, 0.1
RULE = "Remove only if the first jump's take-off is clearly one foot first."


def fold_prob(job: tuple) -> np.ndarray:
    x, y, train, test = job
    forest = make_forest(0).set_params(n_jobs=1).fit(x[train], y[train])
    assert list(forest.classes_) == [0, 1, 2]
    return forest.predict_proba(x[test])


def p_bad(d: pd.DataFrame) -> np.ndarray:
    """Mean out-of-fold P(Bad) per view; checks that the model is R0 of t3_clean_compare."""
    x, y = d[features_for(3)].to_numpy(float), d["label"].to_numpy(int)
    splits = []
    for r in range(REPEATS):
        cv = GroupKFold(FOLDS, shuffle=True, random_state=SEED + r)
        splits += [(r, *s) for s in cv.split(d, y, d["child"].to_numpy())]
    with ProcessPoolExecutor(WORKERS) as pool:
        probs = list(pool.map(fold_prob, [(x, y, tr, te) for _, tr, te in splits]))
    old = pd.read_csv(REPORTS / "t3_clean_compare_2026-12-20.csv")
    old = old[(old["run"] == "R0") & (old["test"] == "original")].reset_index(drop=True)
    out = np.full((REPEATS, len(d)), np.nan)
    for k, ((r, _, test), p) in enumerate(zip(splits, probs, strict=True)):
        out[r, test] = p[:, 0]
        m = measures(y[test], p.argmax(axis=1))
        assert all(np.isclose(m[c], old.at[k, c], atol=1e-5) for c in m), "this is not R0"
    assert np.isfinite(out).all()
    return out.mean(axis=0)


def write_page(c: pd.DataFrame) -> None:
    html = PAGE
    for a, z in (
        ("Take-off review, filter 3</title>", "Take-off review, filter 3, round 2</title>"),
        ("<h1>Take-off review, filter 3</h1>", "<h1>Take-off review, filter 3, round 2</h1>"),
        (
            "Step 1: do both feet leave the ground together? Step 2: see the expert label and the "
            "measurements, then decide.",
            "Step 1: look at the <b>first jump</b> only. Step 2: see the expert label, the model's "
            "P(Bad) and KEE, then decide.",
        ),
        (
            "<p><b>Good or Perfect:</b> remove only if the take-off is clearly one foot first.</p>\n"
            "<p><b>B027_GMS_3_4 (Bad):</b> remove only if the take-off is clearly both feet.</p>",
            f"<p><b>{RULE}</b></p>",
        ),
        (
            "Step 1: do both feet leave the ground together?",
            "Step 1: do both feet leave the ground together on the FIRST jump?",
        ),
        ('PRE="filter3_"', 'PRE="filter3r2_"'),
        (
            'line("KEE, both feet leave together",d.kee),line("takeoff_gap",d.gap)',
            'line("P(Bad) of the model",d.p),line("KEE, both feet leave together",d.kee)',
        ),
        ("__STYLE__", STYLE),
        ("__SIG__", " ".join(c.index)),
    ):
        assert html.count(a) == 1, a
        html = html.replace(a, z)
    paths, data = video_paths(), []
    for i, x in c.iterrows():
        votes = f"{int(x['kee_yes'])} yes, {int(x['kee_no'])} no"
        data.append(
            {
                "id": x["review_id"],
                "label": x["expert_label"],
                "p": f"{x['p_bad']:.2f}",
                "kee": f"{x['kee']} ({votes})" if x["kee_yes"] + x["kee_no"] else "no answer",
                "rule": RULE,
                "videos": [
                    {
                        "cam": k,
                        "src": Path(paths[f"{i}_{k}"]).as_uri(),
                        "best": bool(k == x["best_cam"]),
                    }
                    for k in (1, 2, 3)
                ],
            }
        )
    PAGE_FILE.write_text(html.replace("__DATA__", json.dumps(data)), encoding="utf-8")


def build() -> None:
    d = load()
    d["attempt"] = d["view"].str[:-2]
    d["p_bad"] = p_bad(d)
    use = d[d["reason"] == ""].groupby("attempt")["p_bad"].agg(["mean", "size"])
    a = d.drop_duplicates("attempt").set_index("attempt")[["child", "label"]]
    info = pd.read_csv(REPORTS / "filter3_takeoff_gap.csv").set_index("attempt_id")
    a = a.join(info[["best_cam", "kee", "kee_yes", "kee_no"]])
    a["p_bad"], a["n_views"] = use["mean"].round(4), use["size"]
    todo = a[(a["label"] > 0) & ~a.index.isin(pd.read_csv(LABEL_FILE)["attempt"])]
    s = todo[todo["p_bad"].notna()].sort_values("p_bad", ascending=False, kind="stable").copy()

    rng = np.random.default_rng(SEED + 2)
    low = s.index[s["p_bad"] < LOW]
    top, controls = list(s.index[:TOP]), list(rng.choice(low, CONTROLS, replace=False))
    assert not set(top) & set(controls)
    s["pick"] = ["top" if i in top else "control" if i in controls else "" for i in s.index]
    order = rng.permutation(top + controls)
    s["review_id"] = pd.Series({i: f"U{k:02d}" for k, i in enumerate(order, 1)})
    s["expert_label"] = [LABELS[k] for k in s["label"]]
    s["n_views"] = s["n_views"].astype(int)
    cols = ["review_id", "child", "expert_label", "p_bad", "n_views", "pick", "kee", "kee_yes"]
    s[[*cols, "kee_no", "best_cam"]].rename_axis("attempt").to_csv(KEY)
    write_page(s.loc[order])
    print(
        f"Good/Perfect attempts not reviewed yet: {len(todo)}; scored {len(s)}, "
        f"{len(todo) - len(s)} have no view outside the filter 1 v2 list.\n"
        f"P(Bad): median {s['p_bad'].median():.2f}, over 0.5 in {int((s['p_bad'] > 0.5).sum())}; "
        f"the top {TOP} run from {s['p_bad'].iloc[0]:.2f} to {s['p_bad'].iloc[TOP - 1]:.2f}; "
        f"{len(low)} attempts under {LOW} for the {CONTROLS} controls.\n"
        f"Scores: {KEY.relative_to(ROOT).as_posix()}; page: {PAGE_FILE.relative_to(ROOT).as_posix()}"
    )


# ---------------------------------------------------------------- answers


def save_answers(line: str) -> None:
    key = pd.read_csv(KEY, keep_default_na=False)
    key = key[key["review_id"] != ""].set_index("review_id").sort_index()
    got = {}
    for part in filter(None, (p.strip() for p in re.split(r"[,;\n]", line))):
        m = re.fullmatch(r"(U\d\d)\s+(yes|no|cant|can't see)\s+(remove|keep|unsure)", part, re.I)
        if not m or m[1].upper() not in key.index or m[1].upper() in got:
            sys.exit(f"Can't read this answer (or it is there twice): {part!r}. Nothing was saved.")
        got[m[1].upper()] = (
            "cant" if m[2].lower().startswith("can") else m[2].lower(),
            m[3].lower(),
        )
    if missing := sorted(set(key.index) - set(got)):
        sys.exit(f"No answer for {', '.join(missing)}. Nothing was saved.")
    new = key[["attempt", "expert_label", "kee", "p_bad", "pick"]].rename(
        columns={"pick": "source"}
    )
    new.insert(1, "both_feet", [got[i][0] for i in new.index])
    new.insert(2, "verdict", [got[i][1] for i in new.index])
    new = new.reset_index().assign(round=2)

    old = pd.read_csv(LABEL_FILE)
    if "round" not in old:
        old["round"] = 1
    before = old[old["round"] == 2]
    if len(before):
        same = ["review_id", "attempt", "both_feet", "verdict"]
        if before[same].to_numpy().tolist() != new[same].to_numpy().tolist():
            sys.exit(f"{LABEL_FILE} already has other round 2 answers. Nothing was saved.")
    else:
        both = pd.concat([old, new], ignore_index=True)
        assert both["attempt"].is_unique
        both.to_csv(LABEL_FILE, index=False)

    where = LABEL_FILE.relative_to(ROOT).as_posix()
    print(f"Round 2: {len(new)} answers in {where}. No data was removed.\n")
    print(f"{'':<12}{'remove':>8}{'keep':>8}{'unsure':>8}   step 1: yes / no / can't see")
    for name, title in (("top", f"top {TOP}"), ("control", "controls")):
        g = new[new["source"] == name]
        verdicts = "".join(
            f"{int((g['verdict'] == w).sum()):>8}" for w in ("remove", "keep", "unsure")
        )
        feet = " / ".join(str(int((g["both_feet"] == w).sum())) for w in ("yes", "no", "cant"))
        print(f"{title:<12}{verdicts}   {feet}")

    def auc(g: pd.DataFrame, col: str, yes: str, no: str) -> str:
        g = g[g[col].isin([yes, no])]
        n = int((g[col] == yes).sum())
        if n in (0, len(g)):
            return f"not possible ({n} {yes}, {len(g) - n} {no})"
        return f"{roc_auc_score(g[col] == yes, g['p_bad']):.2f} ({n} {yes}, {len(g) - n} {no})"

    top = new[new["source"] == "top"]
    print("\nAUC of P(Bad), scores made before these answers:")
    print(f"  remove vs keep, all {len(new)}:          {auc(new, 'verdict', 'remove', 'keep')}")
    print(f"  remove vs keep, top {TOP} only:     {auc(top, 'verdict', 'remove', 'keep')}")
    print(f"  one foot first vs both, all {len(new)}:  {auc(new, 'both_feet', 'no', 'yes')}")
    print("  The controls have a low P(Bad) by design, which lifts the AUC over all of them.")
    print("remove: " + (", ".join(new.loc[new["verdict"] == "remove", "attempt"]) or "none"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", help="the line copied from the page; saves it, rebuilds nothing")
    args = ap.parse_args()
    if args.answers is not None:
        save_answers(args.answers)
    elif "round" in pd.read_csv(LABEL_FILE):
        sys.exit("Round 2 was answered already, not rebuilding the page.")
    else:
        build()


if __name__ == "__main__":
    main()
