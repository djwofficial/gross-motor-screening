"""EXPERIMENT (2026-12-20), task 3, group B: filter 3, take-off with both feet. Paper: Bad = "cannot
jump with feet together", read as the take-off. Removes and changes no data.

takeoff_gap = frames between the left and the right foot leaving the ground, per view:
  height of a foot   mean height of its ankle, heel and big toe over their own standing level (median of
                     the 0.6 s before the jump), torso lengths; gaps up to 0.15 s are bridged
  leaves the ground  first frame of the unbroken run over 0.05 that leads to the top of the jump
  jump               first full jump of features.clues; without one the hip-only jump of t3_repair.py
A view counts if it is no glitch view (filter 1 v2) and both ankles have score > 0.1 in >= 90% of the
frames from 0.6 s before the jump to its top. An attempt gets the median over its cameras.
takeoff_gap_moved (reported for comparison only) = the same, but a foot leaves when its ankle, heel
and toe have all moved more than 0.05 from their standing place, in any direction.

Candidates (at most 30): (d) the parked Bad attempt, (a) Good/Perfect with KEE 3.3 "both feet leave
together" = No by majority (join and vote of exp_kee_t3.py), (c) Good/Perfect with a takeoff_gap in
the top 5%, largest first.

Run:  .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/filter3_takeoff.py
      .venv\\Scripts\\python.exe scripts/experiments/task3_cleaning/filter3_takeoff.py --answers "T01 yes keep, ..."
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE), str(HERE.parent / "task3_models")]

from bias_al import PAGE as BIAS_PAGE  # noqa: E402
from exp_kee_t3 import ATTEMPT, load_sheet, majority, to_code  # noqa: E402
from t3_repair import WORKERS, read_views  # noqa: E402
from t3_suspects import LABELS, video_paths  # noqa: E402

from common import body25 as b  # noqa: E402
from data.load_b import list_files, parse_name  # noqa: E402
from features import clues as fc  # noqa: E402

REPORTS = ROOT / "reports"
SUMMARY = REPORTS / "filter3_summary_2026-12-20.txt"
KEY, GAPS = REPORTS / "filter3_key.csv", REPORTS / "filter3_takeoff_gap.csv"
PAGE_FILE, LABEL_FILE = REPORTS / "filter3_review.html", REPORTS / "filter3_labels_t3.csv"
SEED, CAP, TOP = 113000163, 30, 0.05
BEFORE_S, LIFT, MOVED, BRIDGE_S, MIN_SEEN = 0.6, 0.05, 0.05, 0.15, 0.9
FEET = ((b.L_ANKLE, b.L_HEEL, b.L_BIG_TOE), (b.R_ANKLE, b.R_HEEL, b.R_BIG_TOE))
NAMES = {"a": "KEE says No", "c": "large takeoff_gap", "d": "parked (Bad)"}


# ---------------------------------------------------------------- the clue


def run_starts(up: np.ndarray, height: np.ndarray, air: np.ndarray) -> tuple[int, int] | None:
    """up (2, T) = foot off the ground. First frame of each foot's run that holds the jump's top."""
    both = height.min(axis=0)
    if not np.isfinite(both[air]).any():
        return None
    top = air[np.nanargmax(both[air])]
    if not up[:, top].all():
        return None
    return tuple(int(np.flatnonzero(np.r_[True, ~u[: top + 1]])[-1]) for u in up)


def view_gap(points: np.ndarray, t: np.ndarray, jump: tuple[float, float]) -> dict:
    """Signed gaps in frames (minus = the left foot first; NaN = not measured)."""
    out = {"gap": np.nan, "moved": np.nan}
    p = fc._task3_pose(points)
    before = (t >= jump[0] - BEFORE_S - 1e-6) & (t <= jump[0] + 1e-6)
    air = np.flatnonzero((t >= jump[0] - 1e-6) & (t <= jump[1] + 1e-6))
    ankles = (points[:, [b.L_ANKLE, b.R_ANKLE], 2] > 0.1).all(axis=1)
    out["seen"] = float(ankles[np.flatnonzero(before)[0] : air[-1] + 1].mean())
    if out["seen"] < MIN_SEEN:
        return out
    xy = np.array(
        [
            [[fc._interp_short_gaps(p[:, i, c], t, BRIDGE_S) for c in (0, 1)] for i in f]
            for f in FEET
        ]
    )  # foot, point, x/y, frame
    stand = np.nanmedian(xy[..., before], axis=3)[..., None]
    height = (xy - stand)[:, :, 1].mean(axis=1)
    far = np.hypot(*np.moveaxis(xy - stand, 2, 0)).min(axis=1)
    for name, value, limit in (("gap", height, LIFT), ("moved", far, MOVED)):
        starts = run_starts(value > limit, value, air)
        if starts:
            out[name] = starts[0] - starts[1]
    return out


def measure(names: list[str]) -> list[dict]:
    warnings.simplefilter("ignore", RuntimeWarning)
    rows = []
    for v in read_views(names):
        jump = v["jump"] or v["hip_jump"]
        row = {k: v[k] for k in ("file", "child", "attempt", "camera", "label")}
        row["clip_seen"] = float(v["seen"].mean())
        rows.append({**row, **(view_gap(v["points"], v["t"], jump) if jump else {})})
    return rows


def attempts(v: pd.DataFrame) -> pd.DataFrame:
    reason = pd.read_csv(REPORTS / "filter1_t3_v2_drop_2026-12-20.csv").set_index("file")["reason"]
    v["glitch"] = v["file"].map(reason).isin(["glitch", "both"])
    v.loc[v["glitch"], ["gap", "moved"]] = np.nan
    v["id"] = v["file"].str[:-2]
    v = v.sort_values(["id", "camera"])
    g = v.groupby("id")
    a = g.agg(child=("child", "first"), attempt=("attempt", "first"), label=("label", "first"))
    assert len(a) == 366
    a["takeoff_gap"] = v["gap"].abs().groupby(v["id"]).median()
    a["takeoff_gap_moved"] = v["moved"].abs().groupby(v["id"]).median()
    a["signed"] = g["gap"].median()
    for c in (1, 2, 3):
        a[f"gap_cam{c}"] = v[v["camera"] == c].set_index("id")["gap"]
    a["n_cameras"] = g["gap"].count()
    best = v.assign(ok=~v["glitch"], seen=v["seen"].fillna(0))
    best = best.sort_values(["ok", "seen", "clip_seen"], ascending=False).groupby("id")
    a["best_cam"] = best["camera"].first()

    sheet = load_sheet()
    vote = majority(sheet)[0]["3.3"]
    assert set(vote.index) == set(a.index)
    code = to_code(sheet, "3.3")
    a["kee"] = vote.map({0.0: "No", 1.0: "Yes"}).fillna("no majority")
    a["kee_yes"] = (code == 1).groupby(sheet[ATTEMPT]).sum()
    a["kee_no"] = (code == 0).groupby(sheet[ATTEMPT]).sum()
    return a


def choose(a: pd.DataFrame) -> tuple[pd.DataFrame, float, dict[str, int]]:
    """-> (candidates in shuffled order with ids, cutoff of (c), number found per source)."""
    good = a["label"] > 0
    parked = pd.read_csv(REPORTS / "filter3_parked.csv")["attempt"]
    cutoff = float(a.loc[good, "takeoff_gap"].quantile(1 - TOP))
    large = a[good & (a["takeoff_gap"] >= cutoff)]
    found = {
        "d": list(parked),
        "a": list(a.index[good & (a["kee"] == "No")]),
        "c": list(large.sort_values("takeoff_gap", ascending=False, kind="stable").index),
    }
    source: dict[str, str] = {}
    for s, ids in found.items():
        for i in ids:
            if i in source:
                source[i] += s
            elif len(source) < CAP:
                source[i] = s
    rng = np.random.default_rng(SEED)
    c = a.loc[rng.permutation(list(source))].copy()
    c.insert(0, "review_id", [f"T{k:02d}" for k in range(1, len(c) + 1)])
    c["source"] = c.index.map(source)
    return c, cutoff, {s: len(ids) for s, ids in found.items()}


# ---------------------------------------------------------------- page

STYLE = BIAS_PAGE[BIAS_PAGE.index("<style>") : BIAS_PAGE.index("</style>") + 8]
PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Take-off review, filter 3</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
__STYLE__</head><body><main>
<h1>Take-off review, filter 3</h1>
<p>Step 1: do both feet leave the ground together? Step 2: see the expert label and the measurements, then decide.</p>
<p><b>Good or Perfect:</b> remove only if the take-off is clearly one foot first.</p>
<p><b>B027_GMS_3_4 (Bad):</b> remove only if the take-off is clearly both feet.</p>
<p class="dim">The outlined camera has the clearest view. Your step 1 answer is locked when you press reveal. Answers are saved in this browser.</p>
<div id="list"></div></main>
<div class="bar"><div><div class="row" style="margin:0"><button id="copy">Copy my answers</button><span id="status" role="status"></span></div>
<input id="line" readonly hidden aria-label="My answers"></div></div>
<script>
const DATA=__DATA__,SIG="__SIG__",PRE="filter3_";
const get=k=>localStorage.getItem(PRE+k),set=(k,v)=>localStorage.setItem(PRE+k,v);
if(get("sig")!==SIG){Object.keys(localStorage).filter(k=>k.startsWith(PRE)).forEach(k=>localStorage.removeItem(k));set("sig",SIG)}
const el=(t,props={},...kids)=>{const e=Object.assign(document.createElement(t),props);e.append(...kids);return e};
const CAM={1:"Camera 1, front",2:"Camera 2, right 45°",3:"Camera 3, left 45°"},TEXT={cant:"can't see"};
const video=v=>el("figure",{className:v.best?"best":""},el("video",{src:v.src,muted:true,controls:true,preload:"metadata",playsInline:true}),
  el("figcaption",{textContent:CAM[v.cam]+(v.best?" (best view)":"")}));
function controls(box){const vs=[...box.querySelectorAll("video")],speed={};
  const setSpeed=r=>{for(const [k,b] of Object.entries(speed)){const on=+k===r;b.classList.toggle("on",on);b.setAttribute("aria-pressed",on)}
    vs.forEach(v=>{v.defaultPlaybackRate=v.playbackRate=r})};
  for(const [r,name] of [[.5,"Half speed"],[.25,"Quarter speed"]])speed[r]=el("button",{textContent:name,onclick(){setSpeed(speed[r].classList.contains("on")?1:r)}});
  return el("div",{className:"row"},
    el("button",{textContent:"Play all 3",onclick(){document.querySelectorAll("video").forEach(v=>v.pause());vs.forEach(v=>{v.currentTime=0;v.play().catch(()=>{})})}}),
    el("button",{textContent:"Pause",onclick(){vs.forEach(v=>v.pause())}}),speed[.5],speed[.25])}
function radios(id,kind,opts,label){const row=el("div",{className:"row"});row.setAttribute("role","radiogroup");row.setAttribute("aria-label",id+" "+label);
  for(const o of opts)row.append(el("label",{className:"opt"},el("input",{type:"radio",name:id+kind,value:o,checked:get(id+"_"+kind)===o,onchange(){set(id+"_"+kind,o);refresh()}}),el("span",{textContent:TEXT[o]||o})));
  return row}
const parts={};
for(const d of DATA){
  const vids=el("div",{className:"vids"},...d.videos.map(video)),first=radios(d.id,"feet",["yes","no","cant"],"both feet together");
  const why=el("span",{className:"dim"}),btn=el("button",{textContent:"Reveal",onclick(){set(d.id+"_shown","1");refresh()}}),step2=el("div");
  document.getElementById("list").append(el("section",{id:d.id},el("h2",{textContent:d.id}),
    el("h3",{textContent:"Step 1: do both feet leave the ground together?"}),vids,controls(vids),first,
    el("div",{className:"row"},btn,why),step2));
  parts[d.id]={d,first,btn,why,step2}}
function show(p){const d=p.d,line=(k,v)=>el("p",{},k+": ",el("span",{className:"label",textContent:v}));
  p.step2.append(el("h3",{textContent:"Step 2: remove this jump?"}),line("Expert label",d.label),
    line("KEE, both feet leave together",d.kee),line("takeoff_gap",d.gap),
    el("p",{className:"dim",textContent:d.rule}),radios(d.id,"verdict",["remove","keep","unsure"],"verdict"))}
function refresh(){for(const p of Object.values(parts)){const id=p.d.id,shown=get(id+"_shown"),done=get(id+"_feet");
    p.first.querySelectorAll("input").forEach(i=>i.disabled=!!shown);
    p.btn.hidden=!!shown;p.btn.disabled=!done;p.why.textContent=done?"":"Answer step 1 first.";
    if(shown&&!p.step2.childNodes.length)show(p)}
  const left=DATA.filter(d=>!get(d.id+"_verdict")).map(d=>d.id);
  document.getElementById("status").textContent=left.length?(DATA.length-left.length)+" of "+DATA.length+" done. Left: "+left.join(", "):"All "+DATA.length+" done."}
document.getElementById("copy").onclick=async()=>{const s=document.getElementById("status"),line=document.getElementById("line");
  refresh();if(DATA.some(d=>!get(d.id+"_verdict"))){s.textContent="Not copied yet. "+s.textContent;return}
  line.value=DATA.map(d=>[d.id,get(d.id+"_feet"),get(d.id+"_verdict")].join(" ")).join(", ");line.hidden=false;line.focus();line.select();
  let ok=false;try{await navigator.clipboard.writeText(line.value);ok=true}catch{ok=document.execCommand("copy")}
  s.textContent=ok?"Copied. Paste the line in the chat.":"Copy the line below by hand."};
refresh();
</script></body></html>
"""


def gap_text(x: pd.Series) -> str:
    cams = ", ".join(
        f"camera {c} "
        + ("not measured" if np.isnan(x[f"gap_cam{c}"]) else f"{abs(x[f'gap_cam{c}']):.0f}")
        for c in (1, 2, 3)
    )
    if np.isnan(x["takeoff_gap"]):
        return "not measured"
    signs = {np.sign(x[f"gap_cam{c}"]) for c in (1, 2, 3)} - {0} - {np.nan}
    signs = {s for s in signs if np.isfinite(s)}
    foot = {(-1.0,): ", left foot first", (1.0,): ", right foot first"}.get(tuple(signs), "")
    if len(signs) > 1:
        foot = ", cameras disagree on which foot"
    return f"{x['takeoff_gap']:g} frames{foot} ({cams})"


def write_page(c: pd.DataFrame) -> None:
    paths = video_paths()
    data = []
    for i, x in c.iterrows():
        votes = int(x["kee_yes"] + x["kee_no"])
        data.append(
            {
                "id": x["review_id"],
                "label": LABELS[x["label"]],
                "kee": f"{x['kee']} ({int(x['kee_yes'])} yes, {int(x['kee_no'])} no)"
                if votes
                else "no answer",
                "gap": gap_text(x),
                "rule": "Good or Perfect: remove only if the take-off is clearly one foot first."
                if x["label"]
                else "Bad: remove only if the take-off is clearly both feet.",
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
    html = PAGE.replace("__STYLE__", STYLE).replace("__SIG__", " ".join(c.index))
    PAGE_FILE.write_text(html.replace("__DATA__", json.dumps(data)), encoding="utf-8")


# ---------------------------------------------------------------- answers


def save_answers(line: str) -> None:
    key = pd.read_csv(KEY).set_index("review_id")
    got = {}
    for part in filter(None, (p.strip() for p in re.split(r"[,;\n]", line))):
        m = re.fullmatch(r"(T\d\d)\s+(yes|no|cant|can't see)\s+(remove|keep|unsure)", part, re.I)
        if not m or m[1].upper() not in key.index or m[1].upper() in got:
            sys.exit(f"Can't read this answer (or it is there twice): {part!r}. Nothing was saved.")
        feet = m[2].lower()
        got[m[1].upper()] = ("cant" if feet.startswith("can") else feet, m[3].lower())
    if missing := sorted(set(key.index) - set(got)):
        sys.exit(f"No answer for {', '.join(missing)}. Nothing was saved.")
    ids = sorted(got)
    d = key.loc[ids, ["attempt", "expert_label", "kee", "takeoff_gap", "source"]].copy()
    d.insert(1, "both_feet", [got[i][0] for i in ids])
    d.insert(2, "verdict", [got[i][1] for i in ids])
    d = d.reset_index()
    if LABEL_FILE.exists() and not pd.read_csv(LABEL_FILE).astype(str).equals(d.astype(str)):
        sys.exit(f"{LABEL_FILE} already has other answers. Nothing was saved.")
    d.to_csv(LABEL_FILE, index=False)

    print(
        f"Saved {len(d)} answers to {LABEL_FILE.relative_to(ROOT).as_posix()}. No data was removed."
    )
    words = ["remove", "keep", "unsure"]
    source = d["source"].map(lambda s: " and ".join(NAMES[k] for k in s))
    for title, by in (
        ("expert label", d["expert_label"]),
        ("your step 1 answer, both feet together", d["both_feet"]),
        ("KEE 3.3", d["kee"]),
        ("source", source),
    ):
        t = pd.crosstab(by, d["verdict"]).reindex(columns=words, fill_value=0)
        print(f"\n{title + ':':<42}" + "".join(f"{w:>8}" for w in words))
        for name, row in t.iterrows():
            print(f"  {name:<40}" + "".join(f"{v:>8}" for v in row))
    print(f"\n{'all':<42}" + "".join(f"{int((d['verdict'] == w).sum()):>8}" for w in words))
    print("remove: " + (", ".join(d.loc[d["verdict"] == "remove", "attempt"]) or "none"))


# ---------------------------------------------------------------- build


def auc_line(a: pd.DataFrame, clue: str, who: pd.Series) -> str:
    d = a[who & a["kee"].isin(["Yes", "No"]) & a[clue].notna()]
    no = d["kee"] == "No"
    q = [d.loc[m, clue].quantile([0.25, 0.5, 0.75]) for m in (~no, no)]
    text = [f"{v.iloc[1]:g} ({v.iloc[0]:g}-{v.iloc[2]:g})" for v in q]
    return (
        f"{roc_auc_score(no, d[clue]):>7.2f}{int((~no).sum()):>7}{int(no.sum()):>5}"
        f"{text[0]:>17}{text[1]:>17}"
    )


def build() -> None:
    names = [n for n in list_files() if parse_name(n)["task"] == 3]
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = pool.map(measure, [names[i :: WORKERS * 2] for i in range(WORKERS * 2)])
        v = pd.DataFrame([r for p in parts for r in p])
    a = attempts(v)
    c, cutoff, found = choose(a)
    good = a["label"] > 0

    table = (
        a.drop(columns="signed").rename(columns={"label": "expert_label"}).rename_axis("attempt_id")
    )
    table["expert_label"] = [LABELS[i] for i in table["expert_label"]]
    table.to_csv(GAPS)
    key = table.loc[c.index].drop(columns="attempt").rename_axis("attempt").reset_index()
    key.insert(0, "review_id", c["review_id"].to_numpy())
    key["source"] = c["source"].to_numpy()
    key.to_csv(KEY, index=False)
    write_page(c)

    measured = a["takeoff_gap"].notna()
    over = good & (a["takeoff_gap"] >= cutoff)
    used = {s: int(c["source"].str[0].eq(s).sum()) for s in "dac"}
    also = int(c["source"].eq("ac").sum())
    out = [
        "Filter 3 for task 3: take-off with both feet. Group B only. No data was removed or changed.",
        "",
        "CLUE takeoff_gap  frames (30 per second) between the left and the right foot leaving the ground",
        f"  foot height = mean of ankle, heel and big toe over their standing level ({BEFORE_S} s before "
        "the jump);",
        f"  off the ground = over {LIFT} torso lengths, unbroken up to the top of the jump; median over "
        "the",
        f"  cameras that are no glitch view and see both ankles in >= {100 * MIN_SEEN:.0f}% of the frames.",
        f"  measured in {int(measured.sum())} of {len(a)} attempts ({int((measured & good).sum())} of "
        f"{int(good.sum())} Good/Perfect), {int(v['gap'].notna().sum())} of {len(v)} views",
        "",
        "AGAINST KEE 3.3 'both feet leave together' (majority; AUC: No should have the larger gap)",
        f"  {'':<36}{'AUC':>7}{'Yes':>7}{'No':>5}{'Yes median (IQR)':>17}{'No median (IQR)':>17}",
        f"  {'takeoff_gap, all labels':<36}{auc_line(a, 'takeoff_gap', a['label'] >= 0)}",
        f"  {'takeoff_gap, Good/Perfect':<36}{auc_line(a, 'takeoff_gap', good)}",
        f"  {'moved in any direction, all labels':<36}"
        f"{auc_line(a, 'takeoff_gap_moved', a['label'] >= 0)}",
        f"  {'moved in any direction, Good/Perfect':<36}{auc_line(a, 'takeoff_gap_moved', good)}",
        "  KEE answers of all 366 attempts: "
        + ", ".join(f"{k} {int((a['kee'] == k).sum())}" for k in ("Yes", "No", "no majority"))
        + f"; Good/Perfect: {int((good & (a['kee'] == 'Yes')).sum())} Yes, "
        f"{int((good & (a['kee'] == 'No')).sum())} No",
        "  The child jumps toward the camera, so a foot in the air often looks no higher in the picture.",
        "  That is why 'moved in any direction' (not used to choose anything) fits KEE better.",
        "  The way to combine the points was picked after looking at KEE; other heights, limits and",
        "  standing windows gave an AUC of 0.53 to 0.77. Most KEE majorities are one rater's answer.",
        "",
        f"CANDIDATES {len(c)} (cap {CAP})",
        f"  (a) Good/Perfect, KEE No: {found['a']} found, {used['a']} on the page ({also} of them also in "
        "c)",
        f"  (c) Good/Perfect, takeoff_gap >= {cutoff:g} frames (top {100 * TOP:.0f}%): {found['c']} found"
        f", {used['c']} added beyond (a), largest gaps first",
        f"      ({int((over & (a['kee'] == 'Yes')).sum())} of the {found['c']} have KEE Yes)",
        f"  (d) parked Bad attempt: {used['d']}",
        "  Bad / Good / Perfect: "
        + " / ".join(str(int((c["label"] == k).sum())) for k in (0, 1, 2)),
        "",
        "REVIEW  reports/filter3_review.html; reports/filter3_key.csv shows the answers, open it after.",
    ]
    text = "\n".join(out)
    SUMMARY.write_text(text + "\n", encoding="utf-8")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", help="the line copied from the page; saves it, rebuilds nothing")
    args = ap.parse_args()
    if args.answers is not None:
        save_answers(args.answers)
    elif LABEL_FILE.exists():
        sys.exit(f"{LABEL_FILE} exists: the page was answered already, not rebuilding it.")
    else:
        build()


if __name__ == "__main__":
    main()
