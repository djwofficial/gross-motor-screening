"""The script that the teammates' Claude runs after each round of ten clips (retrain.py)."""

import gzip
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/experiments/label_check/label_check_retrain.py"
SIZE = {
    f"B{i:03d}_GMS_3_1": i / 100 for i in range(1, 121)
}  # the body measure of 120 made-up clips
LIMIT = 0.6  # the made-up person says yes from here


@pytest.fixture
def folder(tmp_path):
    """A small package for one person with one question, made the same way as the real ones."""

    def make(rounds=None):
        (tmp_path / "data").mkdir()
        (tmp_path / "Downloads").mkdir()
        shutil.copy(SCRIPT, tmp_path / "retrain.py")
        (tmp_path / "data/page.html").write_text("const D=/*DATA*/null;\n")
        clips = {f"{a}_{c}": "points" for a in SIZE for c in (1, 2, 3)}
        with gzip.open(tmp_path / "data/clips3.json.gz", "wt") as f:
            json.dump({"clips": clips, "marks": {}}, f)
        measure = {"name": "far", "up": True, "words": "the hands swing over {:.2f}", "old": 0.9}
        question = {
            "title": "Do both arms swing?",
            "measures": [measure],
            "values": {a: [v] for a, v in SIZE.items()},
            "today": dict.fromkeys(SIZE),
            "pool": list(SIZE),
        }
        person = {"title": "Freya", "first": {"3.x": list(SIZE)[5::12]}}
        if rounds:
            question["rounds"] = person["rounds"] = rounds
        plan = {"people": {"freya": person}, "questions": {"3.x": question}}
        (tmp_path / "data/plan.json").write_text(json.dumps(plan))
        return tmp_path

    return make


def clips_to_do(folder, number):
    if number == 1:
        plan = json.loads((folder / "data/plan.json").read_text())
        return plan["people"]["freya"]["first"]["3.x"]
    page = json.loads(
        re.search(r"const D=(.*);", (folder / f"freya_round{number}.html").read_text())[1]
    )
    assert all(f"{name[:-2]}_{c}" in page["clips"] for _, name in page["todo"] for c in (1, 2, 3))
    return [name[:-2] for _, name in page["todo"]]


def answer(folder, number, says):
    rows = [
        f"3.x,{a}_2,{says(a)},,2,2026-12-21T0{number}:00:00.000Z,123"
        for a in clips_to_do(folder, number)
    ]
    text = "\n".join(["q,file,answer,detail,seconds,time,camera", *rows])
    (folder / f"Downloads/label_answers_freya_x{number}.csv").write_text(text)


def retrain(folder):
    home = {"HOME": str(folder), "USERPROFILE": str(folder)}
    run = [sys.executable, str(folder / "retrain.py"), "freya"]
    done = subprocess.run(run, cwd=folder, env=home, capture_output=True, text=True, check=True)
    return done.stdout, json.loads((folder / "result_freya.json").read_text())


def swings(a):
    return "Y" if SIZE[a] >= LIMIT else "N"


def test_three_rounds_and_then_the_computer_judges_the_other_clips(folder):
    folder = folder(rounds=3)
    for number in (1, 2, 3):
        answer(folder, number, swings)
        text, result = retrain(folder)
        assert (folder / "freya_round4.html").exists() is False
        assert ("ALL DONE" in text) is (number == 3)
    assert "(round 3 of 3)" in (folder / "freya_round3.html").read_text()
    assert len(result["answers"]) == 30
    question = result["questions"]["3.x"]
    assert question["status"] == "reliable"
    rest = question["rest"]["clips"]
    seen = {a for r in question["rounds"] for a in r["clips"]}
    assert len(seen) == 30 and set(rest) == set(SIZE) - seen
    far = [a for a in rest if abs(SIZE[a] - LIMIT) > 0.1]
    assert all(rest[a]["says"] == swings(a) for a in far)
    nearest, furthest = (f(rest, key=lambda a: abs(SIZE[a] - LIMIT)) for f in (min, max))
    assert rest[nearest]["chance"] < 0.7 < rest[furthest]["chance"]  # near the limit: not sure
    assert "finished before" in retrain(folder)[0]  # once more changes nothing


def test_answers_that_are_all_the_same_are_not_used_to_judge_the_rest(folder):
    folder = folder(rounds=3)
    for number in (1, 2, 3):
        answer(folder, number, lambda a: "Y")
        _, result = retrain(folder)
    assert result["questions"]["3.x"]["status"] == "stopped"
    assert "rest" not in result["questions"]["3.x"]


def test_without_a_fixed_number_it_stops_when_reliable_and_judges_nothing_by_itself(folder):
    folder = folder()
    number = 1
    while True:
        answer(folder, number, swings)
        text, result = retrain(folder)
        if "ALL DONE" in text:
            break
        number += 1
    assert result["questions"]["3.x"]["status"] == "reliable"
    assert "rest" not in result["questions"]["3.x"]
    assert "(round 2)" in (folder / "freya_round2.html").read_text()


def test_it_waits_for_the_clips_without_an_answer_and_ignores_other_questions(folder):
    folder = folder(rounds=3)
    answer(folder, 1, swings)
    file = folder / "Downloads/label_answers_freya_x1.csv"
    lines = file.read_text().splitlines()
    other = "3.2,B001_GMS_3_1_2,Y,high,2,2026-12-20T01:00:00.000Z,123"  # from an older folder
    file.write_text("\n".join([*lines[:7], other]))
    text, result = retrain(folder)
    assert "waiting: 4 of 10" in text and "answer 4 clips" in text
    assert len(result["answers"]) == 6
    assert not (folder / "freya_round2.html").exists()
