"""What the new answers say about the old labels, and the next few clips to check (group B).

    python scripts/experiments/label_check/label_check_next.py ANSWERS.json LABELS.csv NEXT.csv 3.1 [5]

ANSWERS.json comes from label_check_server.py. LABELS.csv has one row per question and clip: q, file,
old (the label so far, Y / N or empty), p (chance of Y from a model that never saw this child) and
kind: plain, opposite (model and label disagree), split (the raters disagree) or unseen.
Two of every five clips are random 'plain' ones. Only those say how good the labels are in general;
the doubtful clips are hard on purpose and would make every label look bad. The clips come in mixed
order and the page never says which is which.
"""

import csv
import json
import random
import sys

YES = {"Y": "Y", "H": "Y", "O": "Y", "N": "N", "U": "N"}


def wilson(hit: int, n: int) -> str:
    """Share with its 95% range."""
    if not n:
        return "-"
    z, p = 1.96, hit / n
    mid = (p + z * z / 2 / n) / (1 + z * z / n)
    half = z * ((p * (1 - p) + z * z / 4 / n) / n) ** 0.5 / (1 + z * z / n)
    return f"{hit}/{n} ({max(mid - half, 0):.0%} to {min(mid + half, 1):.0%})"


def main(answers: str, labels: str, out: str, question: str, count: str = "5") -> None:
    with open(answers, encoding="utf-8") as f:
        new = {tuple(k.split("|")): v["a"] for k, v in json.load(f).items()}
    with open(labels, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r["q"], r["file"]) in new or r["q"] == question]
    for q in sorted({q for q, _ in new}):
        seen = [(r, new[q, r["file"]]) for r in rows if r["q"] == q and (q, r["file"]) in new]
        print(f"{q}: {len(seen)} answered, can't tell {sum(a == 'C' for _, a in seen)}")
        for name, kinds in (("random", {"plain"}), ("doubtful", {"opposite", "split", "unseen"})):
            x = [(r, YES[a]) for r, a in seen if a in YES and r["kind"] in kinds and r["old"]]
            old = sum(r["old"] == a for r, a in x)
            model = sum(("Y" if float(r["p"]) > 0.5 else "N") == a for r, a in x)
            print(f"  {name}: old label right {wilson(old, len(x))}, model {wilson(model, len(x))}")
    n = int(count)
    left = [r for r in rows if r["q"] == question and (question, r["file"]) not in new]
    rng = random.Random(len(new))
    plain = [r for r in left if r["kind"] == "plain"]
    opposite = [r for r in left if r["kind"] == "opposite"]
    opposite.sort(key=lambda r: -abs(float(r["p"]) - 0.5))  # the surest disagreement first
    other = [r for r in left if r["kind"] in ("split", "unseen")]
    pick = rng.sample(plain, min(2 * n // 5, len(plain)))
    pick += opposite[: n - n // 5 - len(pick)]
    pick += rng.sample(other, min(n - len(pick), len(other)))
    rng.shuffle(pick)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["q", "file"])
        w.writerows([r["q"], r["file"]] for r in pick)
    print("next", question, len(pick), "clips;", len(left) - len(pick), "left after these")


if __name__ == "__main__":
    main(*sys.argv[1:6])
