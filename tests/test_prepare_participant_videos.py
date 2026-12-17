import csv
import json
from pathlib import Path

import pytest

from scripts.prepare_participant_videos import participant_label, prepare, reporting_age


@pytest.mark.parametrize(
    ("age", "reported"),
    [(52, 52), (53, 60), (54, 54), (59, 59), (60, 72), (69, 72), (70, 70), (72, 72)],
)
def test_reporting_age_uses_source_age(age, reported):
    assert reporting_age(age) == reported


@pytest.mark.parametrize(
    ("code", "label"),
    [
        ("1", (1, "1")),
        ("6Second", (6, "6_ver2")),
        ("7", (7, "7")),
        ("7Second", (7, "7_ver2")),
        ("8", (8, "8_ver2")),
        ("8VER2", (8, "8_ver2")),
        ("16", (16, "16_ver2")),
        ("17", (17, "17_ver3")),
        ("19Third", (19, "19_ver3")),
        ("22", (22, "22_ver3")),
        ("23", None),
        ("23Second", None),
        ("Daryn7", None),
        ("test", None),
    ],
)
def test_participant_version(code, label):
    assert participant_label(code) == label


def write_attempt(source, child, age, *, consent=3, summary_age=None):
    path = source / f"{child}_task2_try1_L.json"
    fields = {
        "child": child,
        "task": 2,
        "try": 1,
        "leg": "L",
        "age_months": age,
        "consent_level": consent,
    }
    path.write_text(json.dumps({"meta": fields}), encoding="utf-8")
    bundle = path.with_suffix("")
    bundle.mkdir()
    (bundle / "summary.txt").write_text(
        f"Age (months)    : {age if summary_age is None else summary_age}\n", encoding="utf-8"
    )
    for kind in ("raw", "ui", "stick"):
        (bundle / f"{kind}.mp4").write_bytes(f"synthetic {kind}".encode())
    return {**fields, "json_file": path.name}


def write_log(source: Path, rows: list[dict]) -> None:
    with (source / "log.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_staging_preserves_log_order_and_original_video_bytes(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    out = tmp_path / "output"
    rows = [
        write_attempt(source, "7SECOND", 53),
        write_attempt(source, "Daryn", 53),
        write_attempt(source, "7", 60),
        write_attempt(source, "17", 64, consent=2),
        write_attempt(source, "22", 53, consent=1),
        write_attempt(source, "23", 53),
    ]
    write_log(source, rows)
    originals = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}

    expected = {"selected": 4, "excluded": 2, "videos": 7, "review": 0}
    assert prepare(source) == expected
    assert not out.exists()
    assert prepare(source, out) == expected
    assert prepare(source, out) == expected
    assert {p: p.read_bytes() for p in originals} == originals

    seven = out / "videos" / "7"
    assert sorted(p.name for p in seven.iterdir()) == [
        "0001_7_ver2_task2_try1",
        "0003_7_task2_try1",
    ]
    assert sorted(p.name for p in (seven / "0001_7_ver2_task2_try1").iterdir()) == [
        "01_raw_age60.mp4",
        "02_ui_age60.mp4",
        "03_stick_age60.mp4",
    ]
    assert (seven / "0003_7_task2_try1" / "01_raw_age72.mp4").read_bytes() == b"synthetic raw"
    assert [p.name for p in (out / "videos" / "17").rglob("*.mp4")] == ["03_stick_age72.mp4"]
    assert not (out / "videos" / "22").exists()
    with (out / "age_report.csv").open(newline="", encoding="utf-8") as stream:
        report = list(csv.DictReader(stream))
    assert [row["source_order"] for row in report] == ["1", "3", "4", "5"]
    assert [row["recorded_age_months"] for row in report] == ["53", "60", "64", "53"]
    assert [row["report_age"] for row in report] == ["5 tahun", "6 tahun", "6 tahun", "5 tahun"]


def test_staging_flags_conflicts_and_keeps_unaffected_videos(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    out = tmp_path / "output"
    mismatched_age = write_attempt(source, "1", 53, summary_age=54)
    missing_video = write_attempt(source, "2", 53)
    bad_consent = write_attempt(source, "3", 53)
    duplicate = write_attempt(source, "4", 53)
    write_attempt(source, "5", 53)
    (source / "2_task2_try1_L" / "stick.mp4").unlink()
    bad_consent["consent_level"] = 1
    write_log(source, [mismatched_age, missing_video, bad_consent, duplicate, duplicate])

    assert prepare(source, out) == {"selected": 5, "excluded": 0, "videos": 2, "review": 6}
    conflict = out / "videos" / "2" / "0002_2_task2_try1" / "02_ui_age60.mp4"
    conflict.write_bytes(b"existing different video")
    assert prepare(source, out)["videos"] == 1
    assert conflict.read_bytes() == b"existing different video"
    with (out / "age_report.csv").open(newline="", encoding="utf-8") as stream:
        assert [row["issues"] for row in csv.DictReader(stream)] == [
            "age mismatch across log, record and summary",
            "ui destination conflict, stick missing or empty",
            "missing or mismatched consent",
            "duplicate log entry",
            "duplicate log entry",
            "missing log entry",
        ]
