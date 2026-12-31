"""Join the answer files that teammates sent back and say how far people agree (group B, CC0).

    python scripts/experiments/label_check/label_check_merge.py LIST.csv FOLDER OUT.csv [task3_check.json]

FOLDER holds the downloaded label_answers_*.csv files, one per person; the optional JSON adds the
answers from label_check_server.py as one more person. Only clips in LIST.csv count. A person who sent
two files (same code, e.g. "... (1).csv") counts once, with the latest answer per clip.
Prints per question: how often two people give the same answer, and Krippendorff's alpha (nominal;
0 = chance, 1 = always the same). "Can't tell" counts as no answer. OUT.csv has one row per clip:
votes, the majority answer, and "split" when no answer has more than half of the votes.
"""

import csv
import json
import re
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path


def read_people(folder: str, extra: str = "") -> dict[str, dict]:
    """Person -> {(question, file): answer}."""
    people: dict[str, dict] = {}
    for path in sorted(Path(folder).glob("*.csv")):
        person = re.sub(r"\s*\(\d+\)$", "", path.stem)
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                mine, key = people.setdefault(person, {}), (r["q"], r["file"])
                if key not in mine or r["time"] > mine[key][0]:
                    mine[key] = (r["time"], r["answer"])
    if extra:
        saved = json.loads(Path(extra).read_text(encoding="utf-8"))
        people["local"] = {tuple(k.split("|")): (v["t"], v["a"]) for k, v in saved.items()}
    return {p: {k: a for k, (_, a) in mine.items()} for p, mine in people.items()}


def agreement(units: list[list[str]]) -> tuple[float, float]:
    """(share of equal pairs, Krippendorff's alpha) over clips with at least two answers."""
    pairs: Counter = Counter()
    for votes in units:
        for a, b in permutations(votes, 2):
            pairs[a, b] += 1 / (len(votes) - 1)
    n = sum(pairs.values())
    if not n:
        return float("nan"), float("nan")
    totals: Counter = Counter()
    for (a, _), w in pairs.items():
        totals[a] += w
    observed = sum(w for (a, b), w in pairs.items() if a != b) / n
    expected = 1 - sum(w * (w - 1) for w in totals.values()) / (n * (n - 1))
    return 1 - observed, 1 - observed / expected if expected else float("nan")


def main(list_csv: str, folder: str, out: str, extra: str = "") -> None:
    people = read_people(folder, extra)
    with open(list_csv, encoding="utf-8") as f:
        todo = [(r["q"], r["file"]) for r in csv.DictReader(f)]
    for person, mine in people.items():
        print(f"{person}: {sum(k in mine for k in todo)} of {len(todo)} answered")
    rows, units = [], {}
    for key in todo:
        given = [mine[key] for mine in people.values() if key in mine]
        votes = [a for a in given if a != "C"]
        units.setdefault(key[0], []).append(votes)
        top, count = (Counter(votes).most_common(1) or [("", 0)])[0]
        rows.append(
            [*key, *(given.count(a) for a in "YNUHOC"), top if count * 2 > len(votes) else "split"]
        )
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["q", "file", *"YNUHOC", "majority"], *rows])
    for q, votes in units.items():
        both = sum(len(v) > 1 for v in votes)
        if not both:  # everybody had their own questions
            print(
                f"{q}: {sum(map(bool, votes))} of {len(votes)} clips answered, by one person each"
            )
            continue
        same, alpha = agreement(votes)
        split = sum(r[0] == q and r[-1] == "split" for r in rows)
        print(
            f"{q}: {both} clips with 2+ answers, same answer {same:.0%}, alpha {alpha:.2f}, no majority {split}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:5])
