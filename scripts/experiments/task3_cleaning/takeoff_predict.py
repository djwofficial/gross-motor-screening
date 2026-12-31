"""EXPERIMENT (2026-12-20), task 3, group B: can a skeleton clue predict my take-off answer?
Changes no data, no model and no app code.

Model: logistic regression (standardized, C = 1) on takeoff_gap_moved alone, the frames between the
two feet moving from their standing place (filter3_takeoff.py). Target: I said "no" to "both feet
leave together". Trained on the Good/Perfect answers in filter3_labels_t3.csv without verdict unsure
and without "can't see". KEE is not used, because the app has none.
Page: 15 attempts not reviewed in filter 3, any label, no view on the filter 1 v2 list, gap
measured: the 8 highest P(one foot first) and 7 at even steps through the rest, shuffled. The key
with every prediction is written before any answer exists.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/takeoff_predict.py
      .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/takeoff_predict.py --answers "P01 yes, ..."
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from filter3_takeoff import PAGE, STYLE  # noqa: E402
from t3_suspects import video_paths  # noqa: E402

REPORTS = ROOT / "reports"
KEY, PAGE_FILE = REPORTS / "takeoff_predict_key.csv", REPORTS / "takeoff_predict.html"
ANSWER_FILE = REPORTS / "takeoff_predict_answers.csv"
SEED, TOP, SPREAD = 113000163, 8, 7
CLUE = "takeoff_gap_moved"


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0))


def write_page(c: pd.DataFrame) -> None:
    html = PAGE
    for a, z in (
        ("<title>Take-off review, filter 3</title>", "<title>Take-off prediction test</title>"),
        ("<h1>Take-off review, filter 3</h1>", "<h1>Take-off prediction test</h1>"),
        (
            "Step 1: do both feet leave the ground together? Step 2: see the expert label and the "
            "measurements, then decide.",
            "Step 1: look at the <b>first jump</b> only. Then reveal what the model, KEE and the "
            "expert said.",
        ),
        (
            "<p><b>Good or Perfect:</b> remove only if the take-off is clearly one foot first.</p>\n"
            "<p><b>B027_GMS_3_4 (Bad):</b> remove only if the take-off is clearly both feet.</p>\n",
            "",
        ),
        (
            "Step 1: do both feet leave the ground together?",
            "Step 1: do both feet leave the ground together on the FIRST jump?",
        ),
        ("Step 2: remove this jump?", "Step 2: what the others say"),
        ('PRE="filter3_"', 'PRE="takeoffp_"'),
        (
            'line("Expert label",d.label),\n    line("KEE, both feet leave together",d.kee),'
            'line("takeoff_gap",d.gap),\n    el("p",{className:"dim",textContent:d.rule}),'
            'radios(d.id,"verdict",["remove","keep","unsure"],"verdict"))',
            'line("Model, both feet leave together",d.guess),'
            'line("KEE, both feet leave together",d.kee),line("Expert label",d.label))',
        ),
        ('get(d.id+"_feet"),get(d.id+"_verdict")', 'get(d.id+"_feet")'),
        ('left=DATA.filter(d=>!get(d.id+"_verdict"))', 'left=DATA.filter(d=>!get(d.id+"_feet"))'),
        ('DATA.some(d=>!get(d.id+"_verdict"))', 'DATA.some(d=>!get(d.id+"_feet"))'),
        ("__STYLE__", STYLE),
        ("__SIG__", " ".join(c["attempt"])),
    ):
        assert html.count(a) == 1, a
        html = html.replace(a, z)
    assert "_verdict" not in html
    paths, data = video_paths(), []
    for x in c.itertuples():
        votes = f" ({x.kee_yes} yes, {x.kee_no} no)" if x.kee_yes + x.kee_no else ""
        data.append(
            {
                "id": x.review_id,
                "guess": f"{x.model_guess} (P one foot first = {x.model_p:.3f})",
                "kee": f"{x.kee_3_3}{votes}",
                "label": x.label,
                "videos": [
                    {
                        "cam": k,
                        "src": Path(paths[f"{x.attempt}_{k}"]).as_uri(),
                        "best": k == x.best_cam,
                    }
                    for k in (1, 2, 3)
                ],
            }
        )
    PAGE_FILE.write_text(html.replace("__DATA__", json.dumps(data)), encoding="utf-8")


def build() -> None:
    gaps = pd.read_csv(REPORTS / "filter3_takeoff_gap.csv").set_index("attempt_id")
    gaps = gaps.drop(columns="attempt").rename_axis("attempt")
    mine = pd.read_csv(REPORTS / "filter3_labels_t3.csv")
    t = mine[mine["expert_label"].isin(["Good", "Perfect"]) & (mine["verdict"] != "unsure")]
    t = t[t["both_feet"].isin(["yes", "no"])]
    t = t.assign(gap=t["attempt"].map(gaps[CLUE]), child=t["attempt"].str[:4])
    n_all, t = len(t), t[t["gap"].notna()]
    x, y = t[["gap"]].to_numpy(float), (t["both_feet"] == "no").to_numpy(int)
    p = cross_val_predict(
        new_model(), x, y, groups=t["child"], cv=LeaveOneGroupOut(), method="predict_proba"
    )[:, 1]
    model = new_model().fit(x, y)
    scale, fit = model[0], model[1]
    slope = fit.coef_[0, 0] / scale.scale_[0]
    half = scale.mean_[0] - fit.intercept_[0] / slope

    listed = pd.read_csv(REPORTS / "filter1_t3_v2_drop_2026-12-20.csv")["file"].str[:-2]
    pool = gaps[~gaps.index.isin(mine["attempt"]) & ~gaps.index.isin(listed) & gaps[CLUE].notna()]
    rng = np.random.default_rng(SEED + 3)
    pool = pool.iloc[rng.permutation(len(pool))].copy()  # equal P: random order
    pool["model_p"] = model.predict_proba(pool[[CLUE]].to_numpy(float))[:, 1].round(4)
    pool = pool.sort_values("model_p", ascending=False, kind="stable")
    rest = np.linspace(TOP, len(pool) - 1, SPREAD).round().astype(int)
    c = pool.iloc[[*range(TOP), *rest]].copy()
    c["pick"] = ["highest"] * TOP + ["spread"] * SPREAD
    c = c.iloc[rng.permutation(len(c))].reset_index()
    c["review_id"] = [f"P{k:02d}" for k in range(1, len(c) + 1)]
    c["model_guess"] = np.where(c["model_p"] >= 0.5, "no", "yes")
    c = c.rename(columns={"expert_label": "label", "kee": "kee_3_3"})
    cols = ["review_id", "attempt", "label", CLUE, "kee_3_3", "model_p", "model_guess", "pick"]
    c[[*cols, "kee_yes", "kee_no", "best_cam"]].to_csv(KEY, index=False)
    write_page(c)

    said = p >= 0.5
    print(
        f"TRAINING  {len(t)} of my Good/Perfect answers ({int(y.sum())} no, {int((1 - y).sum())} yes; "
        f"{n_all - len(t)} more have no measured gap), {t['child'].nunique()} children\n"
        f"  leave one child out: AUC {roc_auc_score(y, p):.2f}; at P >= 0.5 right in "
        f"{int((said == y).sum())} of {len(y)} (always yes: {int((1 - y).sum())}), "
        f"{int((said & (y == 1)).sum())} of {int(y.sum())} no found, "
        f"{int((said & (y == 0)).sum())} false alarms\n"
        f"  the model guesses 'no' once the gap is over {half:.2f} frames\n"
        f"PICKS  {len(c)} of {len(pool)} attempts that qualify; the model guesses 'no' for "
        f"{int((c['model_guess'] == 'no').sum())} of the {len(c)} "
        f"and {int((pool['model_p'] >= 0.5).sum())} of the {len(pool)}\n"
        f"  key saved: {KEY.relative_to(ROOT).as_posix()}; page: {PAGE_FILE.relative_to(ROOT).as_posix()}"
    )


def save_answers(line: str) -> None:
    key = pd.read_csv(KEY).set_index("review_id")
    got = {}
    for part in filter(None, (q.strip() for q in re.split(r"[,;\n]", line))):
        m = re.fullmatch(r"(P\d\d)\s+(yes|no|cant|can't see)", part, re.I)
        if not m or m[1].upper() not in key.index or m[1].upper() in got:
            sys.exit(f"Can't read this answer (or it is there twice): {part!r}. Nothing was saved.")
        got[m[1].upper()] = "cant" if m[2].lower().startswith("can") else m[2].lower()
    if missing := sorted(set(key.index) - set(got)):
        sys.exit(f"No answer for {', '.join(missing)}. Nothing was saved.")
    d = key.assign(me=pd.Series(got)).reset_index()
    if ANSWER_FILE.exists() and list(pd.read_csv(ANSWER_FILE)["me"]) != list(d["me"]):
        sys.exit(f"{ANSWER_FILE} already has other answers. Nothing was saved.")
    d.to_csv(ANSWER_FILE, index=False)

    print(f"{'id':<5}{'attempt':<15}{'label':<9}{'gap':>5}{'P':>7}  {'model':<7}{'KEE':<13}me")
    for r in d.itertuples():
        print(
            f"{r.review_id:<5}{r.attempt:<15}{r.label:<9}{r.takeoff_gap_moved:>5g}{r.model_p:>7.3f}  "
            f"{r.model_guess:<7}{r.kee_3_3:<13}{r.me}"
        )
    s = d[d["me"] != "cant"]
    no, guess = s["me"] == "no", s["model_guess"] == "no"
    kee = s[s["kee_3_3"].isin(["Yes", "No"])]
    kee_no, my_no = kee["kee_3_3"] == "No", kee["me"] == "no"
    print(
        f"\n{len(s)} answers compared, {len(d) - len(s)} can't see left out\n"
        f"model agrees with me:       {int((guess == no).sum())} of {len(s)}\n"
        f"'always yes' agrees:        {int((~no).sum())} of {len(s)}\n"
        f"my no answers it guessed:   {int((guess & no).sum())} of {int(no.sum())}\n"
        f"its false alarms:           {int((guess & ~no).sum())} of my {int((~no).sum())} yes\n"
        f"KEE agrees with me:         {int((kee_no == my_no).sum())} of {len(kee)} "
        f"({len(s) - len(kee)} without a KEE majority); it has {int((kee_no & my_no).sum())} of my "
        f"{int(my_no.sum())} no, {int((kee_no & ~my_no).sum())} false alarms\n"
        f"  model on the same {len(kee)}:      {int((guess[kee.index] == my_no).sum())} of {len(kee)}"
    )
    if 0 < no.sum() < len(s):
        print(f"AUC of P on these answers:  {roc_auc_score(no, s['model_p']):.2f}")
    print("8 of the 15 were picked for a high P, so these shares don't hold for all attempts.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", help="the line copied from the page; rebuilds nothing")
    args = ap.parse_args()
    if args.answers is not None:
        save_answers(args.answers)
    elif ANSWER_FILE.exists():
        sys.exit("The page was answered already, not rebuilding it.")
    else:
        build()


if __name__ == "__main__":
    main()
