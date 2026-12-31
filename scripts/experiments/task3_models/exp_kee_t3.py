"""EXPERIMENT (2026-12-17): are the KEE human observation labels for task 3 (standing long jump)
useful for the app? Four tests, printed only. Changes no repo file, writes no file.

Input: data/kee_task3_2026-12-17.csv (export of the KEE label sheet; kept out of git through
.git/info/exclude). One row = one rater's answers for one attempt. Rater names are replaced by
R1..R11 right after loading and never printed or saved.

Join: the sheet's 檔案 column is the camera-2 group B file (B031_GMS_3_5_2 -> B/B031_GMS_3_5_2.json
in data/raw/B_skel.zip). Clues: features.clues.compute(3, ...) after picking the child exactly like
scripts/make_clue_table.py; Korean label = the file's label_index (0 Bad / 1 Good / 2 Perfect).

One label per attempt = majority vote of all its raters, Can't see left out; a tie (or no answer
left) drops the attempt for that item.

TEST 1  human agreement: pilot (7 attempts x all raters) Fleiss' kappa; overlap pairs Cohen's kappa
TEST 2  can the current clues predict each item's majority answer? (forest vs most-common answer)
TEST 3  % Yes per item for each Korean label
TEST 4  task 3 forest on the same joined attempts: (a) clues vs (b) clues + human item answers

Forests: model.train_rf.make_forest, GroupKFold(5) by child, seeds 0-4 = 25 runs (as in
scripts/experiments/task3_models/exp_t3_best.py). Weighted kappa = quadratic weights (model.train_rf._kappa).

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_models/exp_kee_t3.py
"""

from __future__ import annotations

import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common.pick import pick_child  # noqa: E402
from data.load_b import DEFAULT_ZIP, FPS, parse_name, read_file  # noqa: E402
from features.clues import compute  # noqa: E402
from model.train_rf import _kappa, features_for, make_forest  # noqa: E402

SHEET = Path(__file__).resolve().parents[3] / "data" / "kee_task3_2026-12-17.csv"
MIN_FRAMES = 30  # same as scripts/make_clue_table.py
N_SPLITS, SEEDS = 5, range(5)

ROUND, RATER, ATTEMPT, FILE = "輪次", "標註者", "嘗試編號", "檔案"
PILOT, MAIN, OVERLAP = "試做", "正式", "重疊"
CANT = "Can't see"
NO_ANS = "no answer"
ITEMS = {  # sheet column prefix -> short English name (translation of the sheet header)
    "3.1": "knees bent + arms back before takeoff",
    "3.2": "arms swing forward-up at takeoff",
    "3.3": "both feet leave together",
    "3.4": "both feet land together",
    "3.5": "arms swing down at landing",
    "3.6": "keeps balance after landing",
    "3.7": "distance (Under half/Half-one/Over one)",
    "3.8": "jumped more than once",
}
ORDINAL = "3.7"
YES_NO = {"No": 0, "Yes": 1}
DISTANCE = {"Under half": 0, "Half to one": 1, "Over one": 2}
LABEL_NAMES = ("Bad", "Good", "Perfect")


def codes(item: str) -> dict[str, int]:
    return DISTANCE if item == ORDINAL else YES_NO


# --- load --------------------------------------------------------------------------------------
def load_sheet() -> pd.DataFrame:
    d = pd.read_csv(SHEET, dtype=str)
    names = pd.unique(d[RATER].dropna())
    d[RATER] = d[RATER].map({n: f"R{i + 1}" for i, n in enumerate(names)})  # names gone from here
    rename = {}
    for c in d.columns:
        for item in ITEMS:
            if c.startswith(item + " "):
                rename[c] = item
    d = d.rename(columns=rename)
    missing = [i for i in ITEMS if i not in d.columns]
    if missing:
        raise SystemExit(f"sheet is missing item columns {missing}")
    for item in ITEMS:
        d[item] = d[item].str.strip()
        bad = set(d[item].dropna()) - set(codes(item)) - {CANT}
        if bad:
            raise SystemExit(f"item {item}: unexpected answers {sorted(bad)}")
    return d


def to_code(d: pd.DataFrame, item: str) -> pd.Series:
    """Answer -> number; Can't see and empty -> NaN."""
    return d[item].map(codes(item)).astype(float)


def majority(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (one row per attempt: majority code per item, NaN when dropped; drop reasons per item)."""
    out, why = {}, {}
    for item in ITEMS:
        c = d.assign(v=to_code(d, item))
        vals, reasons = {}, {NO_ANS: 0, "tie": 0}
        for att, g in c.groupby(ATTEMPT):
            counts = g["v"].dropna().value_counts()
            if counts.empty:
                reasons[NO_ANS] += 1
                vals[att] = np.nan
            elif len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
                reasons["tie"] += 1
                vals[att] = np.nan
            else:
                vals[att] = float(counts.index[0])
        out[item] = pd.Series(vals)
        why[item] = reasons
    return pd.DataFrame(out), pd.DataFrame(why).T


def load_clues(files: list[str]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Clues + label for each sheet file; -> (table indexed by file, failures by reason)."""
    rows, fail = [], {}
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        names = set(z.namelist())
        for f in files:
            name = f"B/{f}.json"
            try:
                m = parse_name(name)
            except ValueError:
                fail.setdefault("not a dataset file name", []).append(f)
                continue
            if m["task"] != 3 or m["camera"] != 2:
                fail.setdefault("not task 3 camera 2", []).append(f)
                continue
            if name not in names:
                fail.setdefault("file not in B_skel.zip", []).append(f)
                continue
            frames, label, _ = read_file(z, name)
            if len(frames) < MIN_FRAMES:
                fail.setdefault(f"under {MIN_FRAMES} frames", []).append(f)
                continue
            if max(len(fr) for fr in frames) <= 1:
                pts = np.stack(
                    [fr[0] if len(fr) else np.zeros((25, 3), np.float32) for fr in frames]
                )
            else:
                pts = pick_child(frames)
            t = np.arange(len(pts)) / FPS
            try:
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    clues = compute(3, pts, t)
            except ValueError:
                fail.setdefault("no torso (compute raised)", []).append(f)
                continue
            rows.append({"file": f, "child": m["child"], "label": label, **clues})
    return pd.DataFrame(rows).set_index("file"), fail


# --- stats -------------------------------------------------------------------------------------
def fleiss(table: np.ndarray) -> tuple[float, float, int]:
    """table (attempts, categories) = rater counts. Raters per attempt may differ (Can't see
    left out), so P_i uses each attempt's own n_i (Fleiss 1971 formula with n -> n_i).
    -> (mean pairwise agreement, kappa, attempts used); attempts with < 2 answers are skipped."""
    n = table.sum(axis=1)
    table, n = table[n >= 2], n[n >= 2]
    if len(n) == 0:
        return np.nan, np.nan, 0
    p_i = (table * (table - 1)).sum(axis=1) / (n * (n - 1))
    p_bar = p_i.mean()
    p_j = table.sum(axis=0) / n.sum()
    p_e = float((p_j**2).sum())
    kappa = (p_bar - p_e) / (1 - p_e) if p_e < 1 else np.nan
    return float(p_bar), float(kappa), len(n)


def cv_runs(x, y, groups, labels, importances: bool = False):
    """25 runs (5 seeds x GroupKFold(5) by child). -> dict of per-run arrays."""
    folds = list(GroupKFold(n_splits=N_SPLITS).split(x, y, groups))
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te]), "child in train and test"
    res = {"f1": [], "base_f1": [], "kappa": [], "imp": []}
    for seed in SEEDS:
        for tr, te in folds:
            rf = make_forest(seed).fit(x[tr], y[tr])
            pr = rf.predict(x[te])
            base = DummyClassifier(strategy="most_frequent").fit(x[tr], y[tr]).predict(x[te])
            res["f1"].append(f1_score(y[te], pr, labels=labels, average="macro", zero_division=0))
            res["base_f1"].append(
                f1_score(y[te], base, labels=labels, average="macro", zero_division=0)
            )
            res["kappa"].append(_kappa(y[te], pr))
            if importances:
                res["imp"].append(rf.feature_importances_)
    return {k: np.array(v) for k, v in res.items()}


# --- the tests ---------------------------------------------------------------------------------
def step0(d: pd.DataFrame) -> None:
    print("=== STEP 0: the sheet ===")
    print(f"rows (one rater x one attempt): {len(d)}")
    print(f"unique attempts: {d[ATTEMPT].nunique()} | raters: {d[RATER].nunique()}")
    for r, name in ((PILOT, "pilot"), (MAIN, "main"), (OVERLAP, "overlap")):
        s = d[d[ROUND] == r]
        print(f"  {name:<8} ({r}): {len(s):>3} rows, {s[ATTEMPT].nunique():>3} unique attempts")
    other = d[~d[ROUND].isin([PILOT, MAIN, OVERLAP])]
    if len(other):
        print(f"  other round values: {len(other)} rows {sorted(other[ROUND].dropna().unique())}")
    print("Can't see rate per item (counted over all rows):")
    for item, name in ITEMS.items():
        n = int((d[item] == CANT).sum())
        print(f"  {item} {name:<42} {n:>3}/{len(d)} = {n / len(d):5.1%}")


def join_report(d: pd.DataFrame, clues: pd.DataFrame, fail: dict, maj: pd.DataFrame, why) -> None:
    print("\n=== JOIN: sheet attempts -> camera-2 skeleton file -> current task 3 clues ===")
    mism = d[d[FILE] != d[ATTEMPT] + "_2"]
    print(f"rows where 檔案 is not 嘗試編號 + '_2': {len(mism)}")
    n_files = d[FILE].nunique()
    print(
        f"unique files in the sheet: {n_files} | joined: {len(clues)} | failed: "
        f"{sum(len(v) for v in fail.values())}"
    )
    for reason, fs in fail.items():
        print(f"  failed, {reason}: {len(fs)} files")
    lost_rows = d[~d[FILE].isin(clues.index)]
    print(f"rows lost by failed joins: {len(lost_rows)}")
    print(
        f"joined attempts: {len(clues)} from {clues['child'].nunique()} children | Korean label "
        + ", ".join(f"{n} {int((clues['label'] == i).sum())}" for i, n in enumerate(LABEL_NAMES))
    )
    print(
        "Majority vote per attempt (Can't see left out). Counted in attempts, all "
        f"{len(maj)} sheet attempts / joined attempts:"
    )
    print(
        f"  {'item':<5}{'kept':>6}{'tie':>6}{'no ans':>8}   {'kept & joined':>13}  answer mix "
        "(joined)"
    )
    for item in ITEMS:
        kept = maj[item].dropna()
        kj = kept[kept.index.map(lambda a: f"{a}_2" in clues.index)]
        mix = kj.value_counts().sort_index()
        names = {v: k for k, v in codes(item).items()}
        mix_s = ", ".join(f"{names[int(k)]} {v}" for k, v in mix.items())
        print(
            f"  {item:<5}{len(kept):>6}{int(why.loc[item, 'tie']):>6}"
            f"{int(why.loc[item, NO_ANS]):>8}   {len(kj):>13}  {mix_s}"
        )


def test1(d: pd.DataFrame) -> None:
    print("\n=== TEST 1: do humans agree? ===")
    pilot = d[d[ROUND] == PILOT]
    print(
        f"Pilot: {pilot[ATTEMPT].nunique()} attempts x {pilot[RATER].nunique()} raters = "
        f"{len(pilot)} rows. Agreement = mean over attempts of the share of rater PAIRS that "
        "agree; Fleiss' kappa over attempts."
    )
    print(
        f"  {'item':<5}{'rows used':>10}{'Cant excl':>10}{'attempts':>9}{'% agree':>9}"
        f"{'Fleiss k':>10}"
    )
    for item in ITEMS:
        v = pilot.assign(v=to_code(pilot, item))
        excl = int(v["v"].isna().sum())
        k = len(codes(item))
        table = np.array(
            [np.bincount(g["v"].dropna().astype(int), minlength=k) for _, g in v.groupby(ATTEMPT)]
        )
        agree, kappa, used = fleiss(table)
        print(f"  {item:<5}{len(v) - excl:>10}{excl:>10}{used:>9}{agree:>9.0%}{kappa:>10.2f}")

    main = d[d[ROUND] == MAIN]
    over = d[d[ROUND] == OVERLAP]
    pairs = over.merge(main, on=ATTEMPT, suffixes=("_o", "_m"))
    n_main_per = main.groupby(ATTEMPT).size()
    print(
        f"\nOverlap: {len(over)} overlap rows -> {len(pairs)} (main, overlap) PAIRS on "
        f"{pairs[ATTEMPT].nunique()} attempts | overlap rows without a main row: "
        f"{len(set(over[ATTEMPT]) - set(main[ATTEMPT]))} | attempts with >1 main row: "
        f"{int((n_main_per > 1).sum())} | pairs with the same rater twice: "
        f"{int((pairs[RATER + '_o'] == pairs[RATER + '_m']).sum())}"
    )
    print(
        "  Cohen's kappa (3.7: quadratic-weighted kappa). Pairs with Can't see on either side "
        "excluded."
    )
    print(f"  {'item':<5}{'pairs used':>11}{'Cant excl':>10}{'% agree':>9}{'kappa':>8}")
    for item in ITEMS:
        a = pairs[item + "_o"].map(codes(item))
        b = pairs[item + "_m"].map(codes(item))
        ok = a.notna() & b.notna()
        a, b = a[ok].astype(int), b[ok].astype(int)
        weights = "quadratic" if item == ORDINAL else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k = cohen_kappa_score(a, b, labels=sorted(codes(item).values()), weights=weights)
        print(
            f"  {item:<5}{int(ok.sum()):>11}{int((~ok).sum()):>10}{(a == b).mean():>9.0%}{k:>8.2f}"
        )


def joined_majority(maj: pd.DataFrame, clues: pd.DataFrame) -> pd.DataFrame:
    m = maj.copy()
    m.index = [f"{a}_2" for a in m.index]
    return clues.join(m, how="inner")


def test2(j: pd.DataFrame) -> None:
    print("\n=== TEST 2: can the current clues predict each item's majority answer? ===")
    feats = features_for(3)
    print(
        f"Features: features_for(3) = {len(feats)} clues of the camera-2 file. Counted in "
        "joined ATTEMPTS with a kept majority. macro-F1 mean of 25 runs; base = most common "
        "answer in the training folds."
    )
    print(
        f"  {'item':<5}{'attempts':>9}{'children':>9}{'forest F1':>10}{'base F1':>9}"
        f"{'wins/25':>8}   top 3 clues (mean impurity importance)"
    )
    for item in ITEMS:
        s = j[j[item].notna()]
        y = s[item].to_numpy(dtype=int)
        labels = sorted(codes(item).values())
        if s["child"].nunique() < N_SPLITS or len(np.unique(y)) < 2:
            print(f"  {item:<5}{len(s):>9}  too few children or one answer only: skipped")
            continue
        x = s[feats].fillna(-9).to_numpy(dtype=np.float64)
        r = cv_runs(x, y, s["child"].astype(str).to_numpy(), labels, importances=True)
        imp = r["imp"].mean(axis=0)
        top = ", ".join(f"{feats[i]} {imp[i]:.2f}" for i in np.argsort(imp)[::-1][:3])
        wins = int((r["f1"] > r["base_f1"]).sum())
        print(
            f"  {item:<5}{len(s):>9}{s['child'].nunique():>9}{r['f1'].mean():>10.3f}"
            f"{r['base_f1'].mean():>9.3f}{wins:>8}   {top}"
        )


def test3(j: pd.DataFrame) -> None:
    print("\n=== TEST 3: does the item separate Bad / Good / Perfect? ===")
    print(
        "Counted in joined ATTEMPTS with a kept majority for that item; Korean label of the "
        "camera-2 file. n = attempts, then % with that majority answer."
    )
    head = "".join(f"{n:>16}" for n in LABEL_NAMES)
    print(f"  {'item / answer':<22}{head}")
    for item in ITEMS:
        s = j[j[item].notna()]
        answers = list(DISTANCE.items()) if item == ORDINAL else [("Yes", 1)]
        for word, code in answers:
            cells = []
            for lab in range(3):
                g = s[s["label"] == lab][item]
                cells.append(f"n={len(g):<4}{(g == code).mean() if len(g) else np.nan:>8.0%}")
            print(f"  {item + ' ' + word:<22}" + "".join(f"{c:>16}" for c in cells))


def test4(j: pd.DataFrame) -> None:
    print("\n=== TEST 4: upper bound: task 3 forest with vs without the human answers ===")
    feats = features_for(3)
    items = list(ITEMS)
    x_a = j[feats].fillna(-9).to_numpy(dtype=np.float64)
    x_b = np.column_stack([x_a, j[items].fillna(-1).to_numpy(dtype=np.float64)])
    y = j["label"].to_numpy(dtype=int)
    g = j["child"].astype(str).to_numpy()
    print(
        f"Same {len(j)} joined ATTEMPTS ({j['child'].nunique()} children) for both; target = "
        "Korean label 0/1/2. (b) adds the 8 majority answers (Yes 1 / No 0, 3.7 as 0/1/2, "
        "dropped or tie -> -1)."
    )
    ra = cv_runs(x_a, y, g, [0, 1, 2])
    rb = cv_runs(x_b, y, g, [0, 1, 2])
    print(f"  {'version':<26}{'macro-F1':>9}{'w-kappa':>9}")
    print(f"  {'(a) clues only':<26}{ra['f1'].mean():>9.3f}{ra['kappa'].mean():>9.3f}")
    print(f"  {'(b) clues + human items':<26}{rb['f1'].mean():>9.3f}{rb['kappa'].mean():>9.3f}")
    print(f"  {'most common label':<26}{ra['base_f1'].mean():>9.3f}")
    print(
        f"  (b) beats (a) in {int((rb['f1'] > ra['f1']).sum())}/25 runs on macro-F1, "
        f"{int((rb['kappa'] > ra['kappa']).sum())}/25 on kappa (ties: F1 "
        f"{int((rb['f1'] == ra['f1']).sum())})"
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    d = load_sheet()
    step0(d)
    maj, why = majority(d)
    clues, fail = load_clues(sorted(d[FILE].dropna().unique()))
    join_report(d, clues, fail, maj, why)
    test1(d)
    j = joined_majority(maj, clues)
    test2(j)
    test3(j)
    test4(j)


if __name__ == "__main__":
    main()
