"""EXPERIMENT (2026-12-20): active learning for filter 2 on task 3 (standing long jump), group B.
Which expert labels are not earned by the jump's distance but carried over from the child's other
attempts? Short rounds of 10 reviewed attempts. Removes and changes no data.

Scope: only attempts with expert label Good or Perfect. Paper rule for task 3: Bad = can't jump with
feet together, Good = can, Perfect = a long jump with feet together. So distance only separates Good
from Perfect and can't overturn Bad. Bad attempts still count as "the child's other attempts" and in
the percentiles of a camera. Round 1 was picked before this rule: its page, key and predictions stay
as they were, verdicts on its Bad-labelled picks are ignored and a distance score "Bad" counts as
"Good" (both = short).

remove = the label does not fit this jump's distance AND matches the child's other attempts.

Jump size of a view: best_jump_size from the repaired table (outframe views: repaired value). Glitch
views are never used. No jump found: size 0 if the ankles are visible in >= 70% of the frames (same
rule as t3_suspects.py), else the view is not used. Sizes become percentiles within one camera; an
attempt gets the median over its usable cameras.

Features (distance and labels only; higher = more suspicious; a gap the child has no attempt for is
set to the training average, so it counts neither way)
  misfit       how far the jump sits toward the other label among the attempts with its own label:
               Perfect short, Good long
  gap_same     percentile points this jump lies further that way than the child's other attempts with
               the SAME label (their median)
  gap_next     the same against the child's attempts with the other label (Good <-> Perfect)
  consistency  share of the child's other attempts with the same label
The set is fixed beforehand (n_attempts is only listed), because few labels can't choose features.
Model: standardized logistic regression, C = 1.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/bias_al.py --round 1   (only refits)
      .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/bias_al.py --round 2 --answers "B01 Good remove, ..."
Finish line: two rounds in a row at least 3 of the 4 "highest" picks are removes, or two rounds in a
row none of them is. Then only the summary is written, no new picks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from t3_suspects import LABELS, MIN_VISIBLE, load_files, video_paths  # noqa: E402

from features.clues import _T3_FILL  # noqa: E402

REPORTS = ROOT / "reports"
LABEL_FILE = REPORTS / "bias_labels_t3.csv"
SEED, PER_CHILD, HIGH_REMOVES = 113000163, 2, 3
# highest first: with no P over 0.5 the most unsure attempts would be the highest ones
PICKS = {"highest": 4, "unsure": 4, "lowest": 2}
FEATURES = {
    "misfit": "the jump is unusual for its label, toward the other label (Perfect short, Good long)",
    "gap_same": "it lies further that way than the child's other attempts with the same label",
    "gap_next": "it also passes the child's attempts with the other label (Good or Perfect)",
    "consistency": "the child's other attempts have the same label",
}
ROUND0_REMOVE = {
    "S02": "B197_GMS_3_4",
    "S08": "B197_GMS_3_2",
    "S15": "B231_GMS_3_3",
    "S24": "B242_GMS_3_2",
    "S25": "B221_GMS_3_1",
}
PARKED = {"S07": "B027_GMS_3_4"}  # confirmed on distance, but labelled Bad
PARK_REASON = "confirmed on distance, but distance can't overturn Bad; check feet together"
PARK_FILE = REPORTS / "filter3_parked.csv"
COLUMNS = ["attempt", "verdict", "blind_distance_score", "round", "in_scope"]


# ---------------------------------------------------------------- labels


def key_file(n: int) -> Path:
    return REPORTS / f"bias_al_r{n}_key.csv"


def round_0() -> pd.DataFrame:
    """S01-S29 without the parked attempts; in_scope = 0 for expert label Bad (not used)."""
    key = pd.read_csv(REPORTS / "t3_suspects_key_2026-12-18.csv").set_index("review_id")
    known = ROUND0_REMOVE | PARKED
    assert all(key.at[s, "id"] == a for s, a in known.items()), "the S-numbers changed"
    key = key.loc[[s for s in (f"S{i:02d}" for i in range(1, 30)) if s not in PARKED]]
    return pd.DataFrame(
        {
            "attempt": key["id"].to_numpy(),
            "verdict": ["remove" if s in ROUND0_REMOVE else "keep" for s in key.index],
            "blind_distance_score": "",
            "round": 0,
            "in_scope": (key["expert_label"] != "Bad").astype(int).to_numpy(),
        }
    )


def park() -> None:
    rows = pd.DataFrame(
        [(a, "Bad", PARK_REASON) for a in PARKED.values()],
        columns=["attempt", "expert_label", "reason"],
    )
    if PARK_FILE.exists():
        rows = pd.concat([pd.read_csv(PARK_FILE), rows]).drop_duplicates("attempt")
    rows.to_csv(PARK_FILE, index=False)


def parse_answers(line: str, n: int) -> pd.DataFrame:
    """'B01 Good remove, ...' -> label rows of round n. Stops on anything missing or unknown."""
    key = pd.read_csv(key_file(n)).set_index("review_id")
    got = {}
    for part in filter(None, (p.strip() for p in re.split(r"[,;\n]", line))):
        m = re.fullmatch(r"(B\d\d)\s+(Bad|Good|Perfect)\s+(remove|keep|unsure)", part, re.I)
        if not m or m[1].upper() not in key.index or m[1].upper() in got:
            sys.exit(f"Can't read this answer (or it is there twice): {part!r}. Nothing was saved.")
        score = m[2].capitalize()
        if score == "Bad" and n > 1:
            sys.exit(
                f"Distance is only Good (short) or Perfect (long): {part!r}. Nothing was saved."
            )
        got[m[1].upper()] = ("Good" if score == "Bad" else score, m[3].lower())
    if missing := sorted(set(key.index) - set(got)):
        sys.exit(f"No answer for {', '.join(missing)}. Nothing was saved.")
    rows = [
        (key.at[b, "attempt"], verdict, score, n, int(key.at[b, "expert_label"] != "Bad"))
        for b, (score, verdict) in sorted(got.items())
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def read_labels() -> pd.DataFrame:
    return pd.read_csv(LABEL_FILE, keep_default_na=False)


def update_labels(n: int, answers: str | None) -> pd.DataFrame:
    """Labels of the rounds before n, with the answers of round n - 1 added."""
    labels = round_0()
    if LABEL_FILE.exists():
        later = read_labels().query("round > 0")
        labels = pd.concat([labels, later], ignore_index=True)[COLUMNS] if len(later) else labels
    if answers:
        if n < 2:
            sys.exit("Round 1 takes no answers.")
        new, old = parse_answers(answers, n - 1), labels[labels["round"] == n - 1]
        if len(old) and not old.reset_index(drop=True).equals(new):
            sys.exit(f"Round {n - 1} already has other answers in {LABEL_FILE}. Nothing was saved.")
        if not len(old):
            labels = pd.concat([labels, new], ignore_index=True)
    if missing := sorted(set(range(n)) - set(labels["round"])):
        sys.exit(f"The answers of round {missing[-1]} are missing: give them with --answers.")
    assert labels["attempt"].is_unique
    labels.to_csv(LABEL_FILE, index=False)
    return labels[labels["round"] < n].reset_index(drop=True)


# ---------------------------------------------------------------- features


def load_views() -> pd.DataFrame:
    """One row per view: reason (filter 1 v2), size (NaN = not usable), percentiles per camera."""
    v = load_files()
    drop = pd.read_csv(REPORTS / "filter1_t3_v2_drop_2026-12-20.csv").set_index("file")["reason"]
    fixed = pd.read_csv(REPORTS / "clue_table_t3_repaired_2026-12-20.csv")
    size = fixed.set_index(fixed["file"].str.removesuffix(".json"))["best_jump_size"]
    v["reason"] = v["file"].map(drop).fillna("")
    v["glitch"] = v["reason"].isin(["glitch", "both"])
    assert not set(v.loc[v["glitch"], "file"]) & set(size.index)
    v["size"] = v["file"].map(size)
    none = v["size"] == _T3_FILL
    clear = none & (v["reason"] == "") & (v["ankle_visible"] >= MIN_VISIBLE)
    v["no_jump"] = clear
    v["size"] = v["size"].mask(none).mask(clear, 0.0)
    v["pct"] = 100 * v.groupby("camera")["size"].rank(pct=True)
    g = v.groupby(["camera", "label"])["size"]
    v["pct_label"] = 100 * (g.rank() - 0.5) / g.transform("count")
    return v


def attempts(v: pd.DataFrame) -> pd.DataFrame:
    a = v.groupby("id").agg(
        child=("child", "first"),
        attempt=("attempt", "first"),
        label=("label", "first"),
        jump_pct=("pct", "median"),
        pct_label=("pct_label", "median"),
        n_cameras=("size", "count"),
    )
    assert len(a) == 366 and (v.groupby("id")["label"].nunique() == 1).all()
    # best camera to watch: measured and in frame, then not glitched, then the clearest ankles
    v = v.assign(good=v["size"].notna() & (v["reason"] == ""), fine=~v["glitch"])
    best = v.sort_values(["good", "fine", "ankle_visible"], ascending=False).groupby("id")
    a["best_cam"] = best["camera"].first()
    a["n_attempts"] = a.groupby("child")["label"].transform("count")

    rows = {}
    for i, x in a[a["label"] > 0].iterrows():
        others = a[(a["child"] == x["child"]) & (a.index != i)]
        if not len(others) or np.isnan(x["jump_pct"]):
            continue
        toward = 3 - x["label"]  # Good <-> Perfect
        sign = 1 if x["label"] == 1 else -1  # a Good is suspicious when long, a Perfect when short

        def gap(label: int, x: pd.Series = x, o: pd.DataFrame = others, s: int = sign) -> float:
            return s * (x["jump_pct"] - o.loc[o["label"] == label, "jump_pct"].median())

        misfit = x["pct_label"] if sign > 0 else 100 - x["pct_label"]
        rows[i] = {
            "misfit": misfit,
            "gap_same": gap(x["label"]),
            "gap_next": gap(toward),
            "consistency": float((others["label"] == x["label"]).mean()),
        }
    return a.join(pd.DataFrame.from_dict(rows, orient="index")[list(FEATURES)])


# ---------------------------------------------------------------- model


def new_model() -> Pipeline:
    return make_pipeline(
        SimpleImputer(keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000),
    )


def leave_one_child_out(x: np.ndarray, y: np.ndarray, child: np.ndarray) -> np.ndarray:
    p = np.full(len(y), np.nan)
    for train, test in LeaveOneGroupOut().split(x, y, child):
        p[test] = new_model().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return p


def pick(a: pd.DataFrame, reviewed: set[str], n: int) -> pd.DataFrame:
    """10 unreviewed attempts, at most 2 per child, in shuffled order with review ids."""
    rng = np.random.default_rng(SEED + n)
    pool = a[a["p_remove"].notna() & ~a.index.isin(reviewed)]
    pool = pool.iloc[rng.permutation(len(pool))]  # equal P: random order
    order = {
        "unsure": (pool["p_remove"] - 0.5).abs(),
        "highest": -pool["p_remove"],
        "lowest": pool["p_remove"],
    }
    taken: dict[str, str] = {}
    for kind, count in PICKS.items():
        left = count
        for i in order[kind].sort_values(kind="stable").index:
            same = sum(a.at[t, "child"] == a.at[i, "child"] for t in taken)
            if left and i not in taken and same < PER_CHILD:
                taken[i] = kind
                left -= 1
        assert left == 0
    out = a.loc[rng.permutation(list(taken))].copy()
    out.insert(0, "review_id", [f"B{k:02d}" for k in range(1, len(out) + 1)])
    out["pick"] = out.index.map(taken)
    return out


def training_set(labels: pd.DataFrame, a: pd.DataFrame, before: int) -> pd.DataFrame:
    """Features, child and y (1 = remove) of the in-scope labels of the rounds before `before`."""
    use = (labels["in_scope"] == 1) & (labels["verdict"] != "unsure") & (labels["round"] < before)
    lab = labels[use].set_index("attempt")
    t = a.loc[lab.index, ["child", "label", *FEATURES]]
    assert (t["label"] > 0).all(), "a Bad-labelled attempt in the training labels"
    assert t["consistency"].notna().all(), "a reviewed attempt has no usable jump size"
    return t.assign(y=(lab["verdict"] == "remove").astype(int))


def fit_predict(t: pd.DataFrame, a: pd.DataFrame) -> tuple[Pipeline, pd.Series]:
    """-> the model and P(remove) of every attempt that has features."""
    cols = list(FEATURES)
    model = new_model().fit(t[cols].to_numpy(float), t["y"].to_numpy())
    can = a["consistency"].notna()
    p = pd.Series(np.nan, index=a.index)
    p[can] = model.predict_proba(a.loc[can, cols].to_numpy(float))[:, 1].round(4)
    return model, p


def honest_tests(labels: pd.DataFrame, a: pd.DataFrame, n: int) -> list[str]:
    """My in-scope verdicts per round against P made before them. Round 1 has two models: (a) the one
    that made the picks, (b) its refit for Good and Perfect only. Later rounds have one."""
    out = [
        "",
        "HONEST TEST  my new verdicts against models made before I gave them (P >= 0.5 = remove)",
    ]
    if n == 1:
        return [*out, "  none yet: no answers of round 1"]
    table = ["  model            right    unsure  removes found  false alarms"]
    for r in range(1, n):
        m = labels[(labels["round"] == r) & (labels["in_scope"] == 1)].merge(
            pd.read_csv(key_file(r)), on="attempt", validate="1:1"
        )
        m = m.sort_values("review_id")
        refit = m["attempt"].map(fit_predict(training_set(labels, a, r), a)[1])
        models = {f"round {r}": m["p_remove"]}
        if r == 1:
            models = {"round 1 (a)": m["p_remove"], "round 1 (b) refit": refit}
        else:
            assert np.allclose(refit, m["p_remove"], atol=1e-3), f"round {r}: P changed"
        sure, true = m["verdict"] != "unsure", m["verdict"] == "remove"
        for name, p in models.items():
            said = p >= 0.5
            right = f"{int((sure & (said == true)).sum())} of {len(m)}"
            found = f"{int((said & true).sum())} of {int(true.sum())}"
            alarms = int((said & sure & ~true).sum())
            table.append(f"  {name:<19}{right:<9}{int((~sure).sum()):<8}{found:<15}{alarms}")
        if r == n - 1:
            out.append(
                f"  {'':<5}{'attempt':<15}{'label':<9}{'distance':<10}{'verdict':<9}{'pick':<9}"
                + ("P (a)   P (b)" if r == 1 else "P")
            )
            for i, t in zip(m.index, m.itertuples(), strict=True):
                ps = "   ".join(f"{p[i]:.3f}" for p in models.values())
                out.append(
                    f"  {t.review_id:<5}{t.attempt:<15}{t.expert_label:<9}"
                    f"{t.blind_distance_score:<10}{t.verdict:<9}{t.pick:<9}{ps}"
                )
    return [*out, "", *table, "  (an unsure answer does not count as right)"]


def finish_line(labels: pd.DataFrame, n: int) -> tuple[bool, list[str]]:
    """Two rounds in a row with >= HIGH_REMOVES removes among the highest picks, or two with none."""
    ends, out = [], []
    for r in range(1, n):
        key = pd.read_csv(key_file(r))
        high = key.loc[key["pick"] == "highest", "attempt"]
        m = labels[(labels["round"] == r) & (labels["in_scope"] == 1)].set_index("attempt")
        got = int((m["verdict"].reindex(high) == "remove").sum())
        ends.append("many" if got >= HIGH_REMOVES else "none" if got == 0 else "")
        out.append(f"  round {r}: {got} of {len(high)} highest picks are removes")
    met = len(ends) > 1 and ends[-1] != "" and ends[-1] == ends[-2]
    rule = f">= {HIGH_REMOVES} of 4 in two rounds in a row, or 0 of 4 in two rounds in a row"
    return met, ["", f"FINISH LINE  {'MET' if met else 'not met'} ({rule})", *out]


# ---------------------------------------------------------------- page

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Jump review, round __N__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{color-scheme:dark;--bg:#14171a;--card:#1d2226;--line:#343c42;--text:#e6e9eb;--dim:#9aa5ad;--on:#e9b44c}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.5 "Segoe UI",system-ui,sans-serif}
main,.bar>div{max-width:1500px;margin:auto;padding:0 20px}
h1{font-size:24px;margin:24px 0 4px}h2{font-size:21px;margin:0}h3{font-size:16px;margin:18px 0 8px}
p{margin:4px 0;max-width:80ch}.dim{color:var(--dim)}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:18px;margin:22px 0}
.vids{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.others{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
figure{margin:0}figcaption{font-size:14px;color:var(--dim);padding:4px 2px}
video{width:100%;aspect-ratio:16/9;background:#000;border-radius:4px;display:block;outline:3px solid transparent}
.best video{outline-color:var(--on)}.best figcaption{color:var(--on)}
.row{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:12px 0}
button,.opt span{font:inherit;color:var(--text);background:#2a3136;border:1px solid #4a545b;border-radius:6px;padding:7px 16px;cursor:pointer;display:inline-block}
button:hover:enabled,.opt:hover span{border-color:var(--dim)}
button:disabled{opacity:.45;cursor:default}button.on{border-color:var(--on);color:var(--on)}
.opt input{position:absolute;opacity:0}.opt{position:relative}
.opt input:checked+span{background:var(--on);border-color:var(--on);color:#14171a;font-weight:600}
.opt input:disabled:not(:checked)+span{opacity:.4;cursor:default}
:focus-visible,.opt input:focus-visible+span{outline:2px solid #fff;outline-offset:2px}
.label{font-weight:600;color:var(--text)}.big{font-size:18px}
.bar{position:sticky;bottom:0;background:#0e1012;border-top:1px solid var(--line);padding:10px 0}
#line{width:100%;margin-top:8px;background:var(--card);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:8px;font:14px Consolas,monospace}
@media(max-width:800px){.vids{grid-template-columns:1fr}}
</style></head><body><main>
<h1>Jump review, round __N__</h1>
<p>Step 1: judge only the distance: short (Good-level) or long (Perfect-level). Step 2: see the expert label and the child's other attempts, then decide.</p>
<p><b>remove</b> = the label is not earned by this jump's distance <b>and</b> it matches the child's other attempts. Everything else is <b>keep</b>.</p>
<p class="dim">The outlined camera has the clearest view. Your step 1 answer is locked when you press reveal. Answers are saved in this browser.</p>
<div id="list"></div></main>
<div class="bar"><div><div class="row" style="margin:0"><button id="copy">Copy my answers</button><span id="status" role="status"></span></div>
<input id="line" readonly hidden aria-label="My answers"></div></div>
<script>
const N=__N__,DATA=__DATA__,SIG="__SIG__",PRE="bias"+N+"_";
const get=k=>localStorage.getItem(PRE+k),set=(k,v)=>localStorage.setItem(PRE+k,v);
if(get("sig")!==SIG){Object.keys(localStorage).filter(k=>k.startsWith(PRE)).forEach(k=>localStorage.removeItem(k));set("sig",SIG)}
const el=(t,props={},...kids)=>{const e=Object.assign(document.createElement(t),props);e.append(...kids);return e};
const CAM={1:"Camera 1, front",2:"Camera 2, right 45°",3:"Camera 3, left 45°"};
const video=(src,cap,best)=>{const v=el("video",{src,muted:true,controls:true,preload:"metadata",playsInline:true});
  return el("figure",{className:best?"best":""},v,el("figcaption",{},...cap))};
function controls(box,n){const vs=()=>[...box.querySelectorAll("video")];
  const half=el("button",{textContent:"Half speed",onclick(){const on=half.classList.toggle("on");half.setAttribute("aria-pressed",on);vs().forEach(v=>{v.defaultPlaybackRate=v.playbackRate=on?.5:1})}});
  return el("div",{className:"row"},
    el("button",{textContent:n,onclick(){document.querySelectorAll("video").forEach(v=>v.pause());vs().forEach(v=>{v.currentTime=0;v.play().catch(()=>{})})}}),
    el("button",{textContent:"Pause",onclick(){vs().forEach(v=>v.pause())}}),half)}
function radios(id,kind,opts){const row=el("div",{className:"row"});row.setAttribute("role","radiogroup");
  for(const o of opts)row.append(el("label",{className:"opt"},el("input",{type:"radio",name:id+kind,value:o,checked:get(id+"_"+kind)===o,onchange(){set(id+"_"+kind,o);refresh()}}),el("span",{textContent:TEXT[o]||o})));
  return row}
const TEXT={Good:"short (Good-level)",Perfect:"long (Perfect-level)"};
const parts={};
for(const d of DATA){
  const vids=el("div",{className:"vids"},...d.videos.map(v=>video(v.src,[CAM[v.cam]+(v.best?" (best view)":"")],v.best)));
  const score=radios(d.id,"score",["Good","Perfect"]);score.setAttribute("aria-label",d.id+" distance");
  const why=el("span",{className:"dim"}),btn=el("button",{textContent:"Reveal",onclick(){set(d.id+"_shown","1");refresh()}}),step2=el("div");
  document.getElementById("list").append(el("section",{id:d.id},el("h2",{textContent:d.id}),
    el("h3",{textContent:"Step 1: is this jump short or long?"}),vids,controls(vids,"Play all 3"),score,
    el("div",{className:"row"},btn,why),step2));
  parts[d.id]={d,score,btn,why,step2}}
function show(p){const d=p.d,box=el("div",{className:"others"},...d.others.map(o=>video(o.src,["Attempt "+o.attempt+": ",el("span",{className:"label",textContent:o.label})],false)));
  const verdict=radios(d.id,"verdict",["remove","keep","unsure"]);verdict.setAttribute("aria-label",d.id+" verdict");
  p.step2.append(el("h3",{textContent:"Step 2: is the label carried over from the child?"}),
    el("p",{className:"big"},"Expert label of this jump (attempt "+d.attempt+"): ",el("span",{className:"label",textContent:d.label})),
    el("p",{className:"dim",textContent:"The child's other attempts, best camera each:"}),box,controls(box,"Play all others"),verdict)}
const needs=d=>[d.id,...d.same_child].filter(i=>!get(i+"_score"));
function refresh(){for(const p of Object.values(parts)){const d=p.d,shown=get(d.id+"_shown"),open=needs(d);
    const lock=[d.id,...d.same_child].some(i=>get(i+"_shown"));
    p.score.querySelectorAll("input").forEach(i=>i.disabled=lock);
    p.btn.hidden=!!shown;p.btn.disabled=open.length>0;
    p.why.textContent=shown?"":open.includes(d.id)?"Answer step 1 first.":open.length?"Same child as "+open.join(", ")+": answer step 1 there first too.":"";
    if(shown&&!p.step2.childNodes.length)show(p)}
  const left=DATA.filter(d=>!get(d.id+"_verdict")).map(d=>d.id);
  document.getElementById("status").textContent=left.length?(DATA.length-left.length)+" of "+DATA.length+" done. Left: "+left.join(", "):"All "+DATA.length+" done."}
document.getElementById("copy").onclick=async()=>{const s=document.getElementById("status"),line=document.getElementById("line");
  refresh();if(DATA.some(d=>!get(d.id+"_verdict"))){s.textContent="Not copied yet. "+s.textContent;return}
  line.value=DATA.map(d=>[d.id,get(d.id+"_score"),get(d.id+"_verdict")].join(" ")).join(", ");line.hidden=false;line.focus();line.select();
  let ok=false;try{await navigator.clipboard.writeText(line.value);ok=true}catch{ok=document.execCommand("copy")}
  s.textContent=ok?"Copied. Paste the line in the chat.":"Copy the line below by hand."};
refresh();
</script></body></html>
"""


def write_page(picks: pd.DataFrame, a: pd.DataFrame, n: int) -> Path:
    paths = video_paths()

    def src(attempt: str, cam: int) -> str:
        return Path(paths[f"{attempt}_{cam}"]).as_uri()

    data = []
    for i, x in picks.iterrows():
        others = a[(a["child"] == x["child"]) & (a.index != i)].sort_values("attempt")
        same = picks[(picks["child"] == x["child"]) & (picks.index != i)]
        data.append(
            {
                "id": x["review_id"],
                "attempt": int(x["attempt"]),
                "label": LABELS[x["label"]],
                "same_child": list(same["review_id"]),
                "videos": [
                    {"cam": c, "src": src(i, c), "best": bool(c == x["best_cam"])}
                    for c in (1, 2, 3)
                ],
                "others": [
                    {
                        "attempt": int(o.attempt),
                        "label": LABELS[o.label],
                        "src": src(o.Index, o.best_cam),
                    }
                    for o in others.itertuples()
                ],
            }
        )
    html = PAGE.replace("__N__", str(n)).replace("__SIG__", " ".join(picks.index))
    path = REPORTS / f"bias_al_r{n}_review.html"
    path.write_text(html.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    return path


# ---------------------------------------------------------------- one round


def scope_notes(labels: pd.DataFrame, a: pd.DataFrame) -> list[str]:
    """What the Good / Perfect scope leaves out."""
    first = labels[(labels["round"] == 0) & (labels["in_scope"] == 0)]["attempt"]
    out = [
        f"  not used, expert label Bad: {', '.join(first)} (round 0, keep)",
        f"  moved to {PARK_FILE.name}: {', '.join(PARKED.values())}",
    ]
    later = labels[(labels["round"] == 1) & (labels["in_scope"] == 0)]
    if (labels["round"] == 1).any():
        ids = pd.read_csv(key_file(1)).set_index("attempt")["review_id"]
        rows = [f"{ids[t.attempt]} {t.attempt} (you said {t.verdict})" for t in later.itertuples()]
        out.append(f"  round 1 verdicts ignored, expert label Bad: {', '.join(rows) or 'none'}")
    old = pd.read_csv(REPORTS / "bias_al_r1_predictions.csv", keep_default_na=False)
    old = old[(old["verdict"] == "") & (pd.to_numeric(old["p_remove"]) > 0.5)]
    out.append(
        f"  round 1 model, not reviewed and P > 0.5: {len(old)} attempts, "
        f"{int((old['label'] == 'Bad').sum())} of them Bad-labelled"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--answers", help="the line copied from the page of the round before")
    args = ap.parse_args()
    n = args.round
    if n < 1:
        ap.error("--round starts at 1")
    warnings.filterwarnings("error", category=RuntimeWarning)

    labels = update_labels(n, args.answers)
    park()
    v = load_views()
    a = attempts(v)
    cols = list(FEATURES)
    can = a["consistency"].notna()

    used = labels[labels["in_scope"] == 1]
    t = training_set(labels, a, n)
    y, child = t["y"].to_numpy(), t["child"].to_numpy()
    k, total = int(y.sum()), len(y)
    oof = leave_one_child_out(t[cols].to_numpy(float), y, child)
    top = int(y[np.argsort(-oof, kind="stable")[:k]].sum())
    model, a["p_remove"] = fit_predict(t, a)
    a["verdict"] = used.set_index("attempt")["verdict"].reindex(a.index).fillna("")
    finished, finish = finish_line(labels, n)

    count = " ".join(
        f"{w} {int((used['verdict'] == w).sum())}" for w in ("remove", "keep", "unsure")
    )
    out = [
        f"Filter 2, child-level label bias in task 3: round {n}. No data was removed or changed.",
        "",
        f"LABELS SO FAR  {len(used)} Good or Perfect attempts: {count}",
        *scope_notes(labels, a),
        *honest_tests(labels, a, n),
        "",
        f"LEAVE ONE CHILD OUT  ({total} labels, {t['child'].nunique()} children)",
        f"  removes in the top {k}: {top} of {k} (picking at random: {k * k / total:.1f})",
        f"  right at P >= 0.5: {int(((oof >= 0.5) == y).sum())} of {total} (always saying keep: "
        f"{total - k}); removes found {int(((oof >= 0.5) & (y == 1)).sum())} of {k}",
        "  features, strongest first (weight per standard deviation; + = more likely remove):",
    ]
    weights = model[-1].coef_[0]
    for j in np.argsort(-np.abs(weights)):
        out.append(f"    {weights[j]:+.2f}  {cols[j]:<12}{FEATURES[cols[j]]}")

    open_ = a[a["p_remove"].notna() & (a["verdict"] == "")]
    likely, mine = open_[open_["p_remove"] > 0.5], a[a["verdict"] == "remove"]

    def per_label(d: pd.DataFrame) -> str:
        return " / ".join(str(int((d["label"] == k).sum())) for k in (0, 1, 2))

    both = len(mine) + len(likely)
    scope = a["label"] > 0
    single = int((scope & (a["n_attempts"] == 1)).sum())
    blind = int((scope & (a["n_attempts"] > 1) & ~can).sum())
    out += [
        "",
        f"ALL {len(a)} ATTEMPTS{'':<24}total   Bad / Good / Perfect",
        f"  all{'':<33}{len(a):>5}   {per_label(a)}",
        f"  removes I confirmed{'':<17}{len(mine):>5}   {per_label(mine)}",
        f"  not reviewed, P > 0.5{'':<15}{len(likely):>5}   {per_label(likely)}",
        f"  together{'':<28}{both:>5}   {per_label(pd.concat([mine, likely]))}"
        f"   = {100 * both / len(a):.1f}% of {len(a)},"
        f" {100 * both / scope.sum():.1f}% of the {int(scope.sum())} Good and Perfect",
        f"  no P: all Bad; of Good and Perfect {single} attempts of children with one "
        f"attempt, {blind} without a usable jump size",
        "  P is a rough guess: round 0 came from a suspect list, not from a random sample.",
    ]

    out += finish
    if n == 1:
        out[0] = out[0].replace("round 1.", "round 1 refitted for Good and Perfect only.")
        out += ["", "The round 1 page, key, predictions and summary were not changed."]
        text = "\n".join(out)
        (REPORTS / "bias_al_r1_refit_summary.txt").write_text(text + "\n", encoding="utf-8")
        print(text)
        return

    show = ["child", "label", "verdict", "p_remove", "best_cam", "n_cameras", "n_attempts"]
    table = a[[*show, "jump_pct", "pct_label", *cols]].round(4).rename_axis("attempt")
    table["label"] = [LABELS[i] for i in table["label"]]
    table.to_csv(REPORTS / f"bias_al_r{n}_predictions.csv")
    if not finished:
        picks = pick(a, set(labels["attempt"]), n)
        key = table.loc[picks.index].drop(columns="verdict").reset_index()
        key.insert(0, "review_id", picks["review_id"].to_numpy())
        key.insert(5, "pick", picks["pick"].to_numpy())
        key.rename(columns={"label": "expert_label"}).to_csv(key_file(n), index=False)
        page = write_page(picks, a, n)
        out += [
            "",
            f"NEXT  review {page.relative_to(ROOT).as_posix()}; open the key and prediction files only",
            "  after that, they hold the expert labels and P.",
        ]
    else:
        out += ["", "NEXT  nothing to review: the finish line is met."]
    text = "\n".join(out)
    (REPORTS / f"bias_al_r{n}_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
