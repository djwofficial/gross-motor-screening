"""Teaches the computer one person's answers: ten clips, learn, ten new clips, learn, until it is reliable.

    python3 retrain.py marty              (Windows: py retrain.py marty)
    python3 retrain.py marty answers.csv  (when the downloaded file is somewhere else)

Plain Python 3.9 or newer, nothing to install, no internet. This file is copied into the folder that
the teammates get (there it is called retrain.py). Each time it runs, it does this per question:

1. Reads the answers: every label_answers_marty_*.csv in this folder and in Downloads.
2. Tests the computer on the ten newest clips. Its guesses were fixed before the person answered them.
3. Reliable: done. Otherwise it corrects itself: it takes the body measure that fits all answers so
   far best, and learns the limit between yes and no. One measure with one limit is the kind of rule
   that the app has.
4. Writes a page with ten new clips (marty_round2.html): five on which it now says yes and five on
   which it says no, picked at random.

It gives up on a question when none of its measures fits the answers, because more clips can't repair
that. Everything is kept in result_marty.json, the file to send back.

A question can also have a fixed number of rounds ("rounds" in data/plan.json). Then it always takes
that many, and after the last one the computer judges all other clips by itself: yes, no, or not sure
when the chance is below 70%, the same limit as in the app.
"""

import csv
import gzip
import json
import random
import sys
from math import comb, exp, log
from pathlib import Path
from statistics import pstdev

HERE = Path(__file__).resolve().parent
TEN, ENOUGH_ROUNDS, MOST_ROUNDS = 10, 6, 10
HIGH, LOW = (
    0.85,
    0.75,
)  # AUC. 1: the measure puts every yes above every no. 0.5: like tossing a coin
SURE = 0.7
YES = ("Y", "H", "O")  # 3.7: half a body height or more
NO = ("N", "U")


def says(value: float, limit: float, up: bool) -> bool:
    return value >= limit if up else value <= limit


def auc(rows: list[tuple[float, bool]], up: bool):
    """How often a clip with a yes has the higher measure than a clip with a no. None without both."""
    yes, no = [v for v, y in rows if y], [v for v, y in rows if not y]
    if not yes or not no:
        return None
    wins = sum((a > b) + (a == b) / 2 for a in yes for b in no) / (len(yes) * len(no))
    return wins if up else 1 - wins


def learn(rows: list[tuple[float, bool]], up: bool) -> float:
    """The limit that gives the most of the person's answers back. Yes and no count the same, also when
    nearly all answers are yes: otherwise the limit goes to the far end. Ties: the middle one."""
    values = sorted({v for v, _ in rows})
    middles = [(values[i] + values[i + 1]) / 2 for i in range(len(values) - 1)]
    limits = [values[0] - 1e-6, *middles, values[-1] + 1e-6]

    def right(limit):
        sides = [[says(v, limit, up) == s for v, y in rows if y == s] for s in (True, False)]
        return sum((sum(side) + 1) / (len(side) + 2) for side in sides)

    top = max(map(right, limits))
    best = [x for x in limits if right(x) > top - 1e-9]
    return best[len(best) // 2]


def choose(measures: list[dict], rows: list[tuple[list, bool]], now: int, older: float = 20) -> int:
    """The measure that fits the answers best. Ten answers say little, so the AUC on the older labels
    counts too, like `older` answers. It changes only for one that is clearly better."""
    yes = sum(y for _, y in rows)
    weight = 4 * yes * (len(rows) - yes) / len(rows)  # ten answers, five of them yes: 10

    def fit(i):
        new = auc([(v[i], y) for v, y in rows], measures[i]["up"]) or 0
        return (weight * new + older * measures[i]["old"]) / (weight + older)

    best = max(range(len(measures)), key=fit)
    return best if fit(best) > fit(now) + 0.02 else now


def proven(right: int, tested: int) -> bool:
    """True when a rule that is right only 70% of the time would hardly ever (1 in 20) do this well.

    70% is where the app itself starts to call an answer sure. It takes 10 of 10, 18 of 20 or 26 of 30.
    """
    luck = (comb(tested, k) * 0.7**k * 0.3 ** (tested - k) for k in range(right, tested + 1))
    return sum(luck) <= 0.05


def reliable(tests: list[tuple[bool, bool, float]], up: bool) -> bool:
    """tests: (what the computer said, what the person answered, the measure) on clips new to the rule."""
    right = sum(said == answer for said, answer, _ in tests)
    sides = [[said == y for said, y, _ in tests if said == kind] for kind in (True, False)]
    high = auc([(v, y) for _, y, v in tests], up)
    balanced = all(len(s) >= 3 and sum(s) >= 0.7 * len(s) for s in sides)
    return balanced and proven(right, len(tests)) and high >= HIGH


def chance(value: float, limit: float, up: bool, steep: float) -> float:
    """The chance of a yes: one half at the limit, further away from it more certain."""
    away = (limit - value if up else value - limit) * steep
    return 1 / (1 + exp(max(min(away, 30), -30)))  # never exactly 0 or 1


def steepness(rows: list[tuple[float, bool]], limit: float, up: bool) -> float:
    """How fast that chance changes, so that it fits the person's answers best. A few answers are
    never proof, so a yes counts as a bit less than 1 and a no as a bit more than 0 (Platt 1999)."""
    yes = sum(y for _, y in rows)
    goal = {True: (yes + 1) / (yes + 2), False: 1 / (len(rows) - yes + 2)}
    size = pstdev(v for v, _ in rows) or 1

    def fit(steep):
        chances = [(chance(v, limit, up, steep), goal[y]) for v, y in rows]
        return sum(g * log(p) + (1 - g) * log(1 - p) for p, g in chances)

    return max((10 ** (i / 20) / size for i in range(-20, 41)), key=fit)


def judge_rest(plan: dict, state: dict, rows: list, pick: int) -> str:
    """The computer answers every clip that the person did not see, with the rule from all answers."""
    measure = plan["measures"][pick]
    answered = [(v[pick], y) for v, y in rows]
    limit = learn(answered, measure["up"])
    steep = steepness(answered, limit, measure["up"])
    seen = {a for r in state["rounds"] for a in r["clips"]}
    clips = {}
    for a, v in plan["values"].items():
        if a not in seen:
            p = chance(v[pick], limit, measure["up"], steep)
            clips[a] = {"says": "Y" if says(v[pick], limit, measure["up"]) else "N"}
            clips[a]["chance"] = round(max(p, 1 - p), 3)
    state["rest"] = {"measure": measure["name"], "limit": limit, "steep": steep, "clips": clips}
    sure = [c["says"] for c in clips.values() if c["chance"] >= SURE]
    return (
        f"the computer judged the other {len(clips)} clips by itself: {sure.count('Y')} yes, "
        f"{sure.count('N')} no, {len(clips) - len(sure)} not sure. Its rule now: yes when "
        f"{measure['words'].format(limit)}"
    )


def ten_new(
    values: dict, now: int, limit: float, up: bool, pool: list, used: list, seed: str
) -> list:
    """Five clips on which the computer says yes and five on which it says no, other children first."""
    left = sorted(a for a in pool if a not in used)
    random.Random(seed).shuffle(left)
    left.sort(key=lambda a: a[:4] in {u[:4] for u in used})
    yes = [a for a in left if says(values[a][now], limit, up)]
    no = [a for a in left if a not in yes]
    n = max(min(TEN // 2, len(yes)), TEN - len(no))
    pick = yes[:n] + no[: TEN - n]
    random.Random(seed + "order").shuffle(pick)
    return pick


def open_clips(q: str, state: dict, answers: dict) -> list[str]:
    """The clips of the newest round that have no answer yet."""
    return [a for a in state["rounds"][-1]["clips"] if f"{q}|{a}_2" not in answers]


def step(q: str, plan: dict, state: dict, answers: dict) -> list[str]:
    """Moves one question on by one round, if its newest clips are answered; returns lines to print."""
    rounds, values, measures = state["rounds"], plan["values"], plan["measures"]
    waiting = open_clips(q, state, answers)
    if state["status"] != "open":
        return [f"finished before: {state['status']}"]
    if waiting:
        return [f"waiting: {len(waiting)} of {len(rounds[-1]['clips'])} clips still to answer"]
    given = {}
    for a in (a for r in rounds for a in r["clips"]):
        code = answers[f"{q}|{a}_2"]["a"]
        if code in YES + NO:  # the others: can't tell
            given[a] = code in YES
    rows = [(values[a], y) for a, y in given.items()]
    fixed = plan.get("rounds")  # this many rounds, not fewer and not more
    best_before = max(range(len(measures)), key=lambda i: measures[i]["old"])
    now = rounds[-1].get("measure", best_before)
    up, lines = measures[now]["up"], []

    def stop(status, why):
        state["status"] = status
        return [*lines, why]

    same = [r for r in rounds if r.get("measure") == now and r["since"] == rounds[-1]["since"]]
    new = [
        (r["says"][a], given[a], values[a][now], a) for r in same for a in r["clips"] if a in given
    ]
    tests = [row[:3] for row in new]
    good = bool(tests) and reliable(tests, up)
    if tests:
        high = auc([(v, y) for _, y, v in tests], up)
        result = {"new_clips": len(tests), "right": sum(x == y for x, y, _ in tests), "auc": high}
        app = [plan["today"][a] == y for _, y, _, a in new if plan["today"][a] is not None]
        result["app_today_right"] = sum(app) if app else None
        rounds[-1]["test"] = state["test"] = result
        today = f" (the app today: {sum(app)} of {len(app)})" if app else ""
        score = "no AUC yet, all your answers are the same" if high is None else f"AUC {high:.2f}"
        lines.append(
            f"round {len(rounds)}: in {result['right']} of {len(tests)} new clips the computer gave "
            f"your answer{today}, {score}"
        )
        if good and not fixed:
            rule = measures[now]["words"].format(rounds[-1]["limit"])
            return stop("reliable", f"RELIABLE. Its rule: yes when {rule}")
    if len(rows) < 5:
        return stop("stopped", "stopped: too many clips can't be judged from a stick figure")
    fits = [auc([(v[i], y) for v, y in rows], m["up"]) for i, m in enumerate(measures)]
    if len(rounds) >= (fixed or 3):
        yes = sum(given.values())
        if min(yes, len(rows) - yes) < 3:
            return stop(
                "stopped", "stopped: nearly all your answers are the same, so there is no limit"
            )
        if max(fits) < LOW:
            return stop(
                "stopped",
                f"stopped: none of its {len(measures)} body measures fits your answers (best AUC "
                f"{max(fits):.2f}). It needs a new measure, more clips don't help",
            )
    if len(rounds) == fixed:
        pick = now if good else choose(measures, rows, now)
        lines.append("RELIABLE on new clips" if good else "NOT PROVEN reliable on new clips")
        if pick != now:
            lines.append("it now looks at another body measure, which no new clip has tested yet")
        rest = judge_rest(plan, state, rows, pick)
        return stop("reliable" if good else "not proven", rest)
    pick = choose(measures, rows, now)
    limit = learn([(v[pick], y) for v, y in rows], measures[pick]["up"])
    used = [a for r in rounds for a in r["clips"]]
    clips = ten_new(
        values, pick, limit, measures[pick]["up"], plan["pool"], used, f"{q}{len(rounds)}"
    )
    if len(rounds) == MOST_ROUNDS or len(clips) < TEN:
        return stop("stopped", f"stopped: {len(rounds)} rounds and still not reliable")
    changed = pick != now or len(rounds) == 1
    rounds.append({"measure": pick, "limit": limit, "clips": clips})
    rounds[-1]["since"] = len(rounds) if changed else rounds[-2]["since"]  # the tests start again
    rounds[-1]["says"] = {a: says(values[a][pick], limit, measures[pick]["up"]) for a in clips}
    if pick != now and tests:
        lines.append(
            "it corrected itself: it now looks at another body measure, so the test starts again"
        )
    yet = "it " if good or not tests else "not reliable yet, it "
    lines.append(f"{yet}learned from your answers. Next: ten new clips")
    if len(rounds) > ENOUGH_ROUNDS:
        lines.append(
            "most questions that can get reliable are so by now, so stopping here is fine too"
        )
    return lines


def read_answers(person: str, more: list[str]) -> dict[str, dict]:
    """{"1.2|B063_GMS_1_3_2": {"a": "Y", "d": "1", "t": time}}, the newest answer per clip."""
    places = [HERE, HERE / "answers", Path.home() / "Downloads", Path.cwd()]
    found = {p.resolve() for d in places for p in d.glob(f"label_answers_{person}_*.csv")}
    out: dict[str, dict] = {}
    for path in sorted(found | {Path(m).resolve() for m in more}):
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                key = f"{r['q']}|{r['file']}"
                if key not in out or r["time"] > out[key]["t"]:
                    out[key] = {"a": r["answer"], "d": r["detail"], "t": r["time"]}
    return out


def write_page(
    person: str, title: str, number: int, todo: list[tuple[str, str]], rounds: int = 0
) -> str:
    clips, marks = {}, {}
    for task in sorted({q[0] for q, _ in todo}):
        with gzip.open(HERE / "data" / f"clips{task}.json.gz", "rt", encoding="utf-8") as f:
            stock = json.load(f)
        for attempt in {name[:-2] for q, name in todo if q[0] == task}:
            clips.update({f"{attempt}_{c}": stock["clips"][f"{attempt}_{c}"] for c in (1, 2, 3)})
            marks[attempt] = stock["marks"].get(attempt, {})
    page = {"fps": 30, "todo": todo, "clips": clips, "share": person, "marks": marks}
    page["title"] = f"{title} (round {number}{f' of {rounds}' if rounds else ''})"
    html = (HERE / "data" / "page.html").read_text(encoding="utf-8")
    out = HERE / f"{person}_round{number}.html"
    out.write_text(html.replace("/*DATA*/null", json.dumps(page)), encoding="utf-8")
    return out.name


def main(person: str, more: list[str]) -> None:
    plan = json.loads((HERE / "data" / "plan.json").read_text(encoding="utf-8"))
    person = {"amarty": "marty"}.get(person.lower(), person.lower())
    if person not in plan["people"]:
        raise SystemExit(f"Who is {person}? Use one of: {', '.join(plan['people'])}")
    me, saved = plan["people"][person], HERE / f"result_{person}.json"
    state = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    state = state or {
        "person": person,
        "answers": {},
        "questions": {
            q: {"status": "open", "rounds": [{"clips": first}]} for q, first in me["first"].items()
        },
    }
    for key, new in read_answers(person, more).items():
        if key.split("|")[0] not in state["questions"]:
            continue  # from another folder of the same person
        if key not in state["answers"] or new["t"] > state["answers"][key]["t"]:
            state["answers"][key] = new
    if not state["answers"]:
        raise SystemExit(
            f"No answers found. On the page, click Download answers first. I looked for "
            f"label_answers_{person}_*.csv in {HERE} and in {Path.home() / 'Downloads'}."
        )
    for q, s in state["questions"].items():
        lines = step(q, plan["questions"][q], s, state["answers"])
        while s["status"] == "open" and not open_clips(q, s, state["answers"]):
            lines = step(q, plan["questions"][q], s, state["answers"])  # answered already: go on
        print(f"{q} {plan['questions'][q]['title']}", *lines, sep="\n    ")
    saved.write_text(json.dumps(state, indent=1), encoding="utf-8")
    todo: dict[int, list] = {}
    for q, s in state["questions"].items():
        if s["status"] == "open":
            clips = [(q, f"{a}_2") for a in s["rounds"][-1]["clips"]]
            todo.setdefault(len(s["rounds"]), []).extend(clips)
    print()
    for number, clips in sorted(todo.items()):
        page = f"{person}.html"
        if number > 1:
            page = write_page(person, me["title"], number, clips, me.get("rounds", 0))
        left = sum(f"{q}|{name}" not in state["answers"] for q, name in clips)
        print(f"NEXT: open {page}, answer {left} clips, download, then run this again.")
    if not todo:
        print(f"ALL DONE. Send {saved.name} back to the person who gave you this folder.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Say who you are: python3 retrain.py marty")
    main(sys.argv[1], sys.argv[2:])
