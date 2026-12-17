"""Recheck an existing run and stage its ordered video copies on the approved encrypted drive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

AGE_LINE = re.compile(r"^Age \(months\)[ \t]*:[ \t]*([0-9]+)[ \t]*$", re.MULTILINE)
RECORD_NAME = re.compile(r"(?P<child>\w+)_task[123]_try[0-9]+_[LR]\.json", re.IGNORECASE)
LOG_FIELDS = {"child", "task", "try", "age_months", "consent_level", "json_file"}
REPORT_FIELDS = (
    "source_order",
    "participant",
    "task",
    "try",
    "json_file",
    "recorded_age_months",
    "report_age_months",
    "report_age",
    "issues",
)
VIDEOS = ("raw", "ui", "stick")


def participant_label(code: str) -> tuple[int, str] | None:
    match = re.fullmatch(r"([0-9]{1,2})(?:_?ver([123])|(second|third))?", code.strip().casefold())
    if match is None:
        return None
    number = int(match[1])
    if not 1 <= number <= 22:
        return None
    version = match[2] or {"second": "2", "third": "3"}.get(match[3])
    if version is not None:
        return number, f"{number}_ver{version}"
    if number >= 17:
        return number, f"{number}_ver3"
    if number >= 8:
        return number, f"{number}_ver2"
    return number, str(number)


def reporting_age(months: int) -> int:
    if months == 53:
        return 60
    if 60 <= months <= 69:
        return 72
    return months


def positive_int(value: object) -> int | None:
    if isinstance(value, (int, str)) and re.fullmatch(r"[0-9]+", str(value).strip()):
        return int(value) or None
    return None


def read_metadata(path: Path) -> dict:
    if path.is_symlink():
        return {}
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))["meta"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


def summary_age(bundle: Path) -> int | None:
    path = bundle / "summary.txt"
    if bundle.is_symlink() or path.is_symlink():
        return None
    try:
        ages = AGE_LINE.findall(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        return None
    return positive_int(ages[0]) if len(ages) == 1 else None


def checksum(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def stage_video(source: Path, destination: Path) -> bool:
    """Copy the file once and check its bytes. A different existing file is a conflict."""
    if destination.is_symlink():
        return False
    try:
        target = destination.open("xb")
    except FileExistsError:
        return destination.is_file() and checksum(source) == checksum(destination)
    try:
        with target, source.open("rb") as original:
            shutil.copyfileobj(original, target)
        if checksum(source) == checksum(destination):
            return True
    except OSError:
        destination.unlink(missing_ok=True)
        raise
    destination.unlink(missing_ok=True)
    return False


def check_attempt(
    source: Path,
    row: dict,
    report: dict,
    staged_root: Path | None,
    number: int,
    ordinal: str,
    duplicate: bool,
) -> int:
    filename = report["json_file"]
    task = positive_int(row["task"])
    attempt = positive_int(row["try"])
    name_match = RECORD_NAME.fullmatch(filename)
    if duplicate:
        report["issues"] = "duplicate log entry"
        return 0
    if name_match is None or task not in (1, 2, 3) or attempt is None:
        report["issues"] = "invalid record reference"
        return 0
    path = source / filename
    meta = read_metadata(path)
    bundle = path.with_suffix("")
    child = str(row["child"]).strip().casefold()
    if (
        not meta
        or str(meta.get("child", "")).strip().casefold() != child
        or name_match["child"].casefold() != child
        or positive_int(meta.get("task")) != task
        or positive_int(meta.get("try")) != attempt
        or not filename.casefold().startswith(f"{child}_task{task}_try{attempt}_")
        or (row.get("leg") and row["leg"] != meta.get("leg"))
    ):
        report["issues"] = "missing record or mismatched attempt"
        return 0

    ages = (
        positive_int(row["age_months"]),
        positive_int(meta.get("age_months")),
        summary_age(bundle),
    )
    if None in ages:
        report["issues"] = "missing or invalid age"
        return 0
    if ages[0] != ages[1] or ages[0] != ages[2]:
        report["issues"] = "age mismatch across log, record and summary"
        return 0
    months = reporting_age(ages[0])
    report["report_age_months"] = months
    report["report_age"] = f"{months // 12} tahun" if months % 12 == 0 else f"{months} bulan"

    consent = positive_int(row["consent_level"])
    if consent not in (1, 2, 3) or consent != positive_int(meta.get("consent_level")):
        report["issues"] = "missing or mismatched consent"
        return 0
    allowed = {1: (), 2: ("stick",), 3: VIDEOS}[consent]
    output = None
    if staged_root is not None and allowed:
        parent = staged_root / str(number)
        output = parent / f"{ordinal}_{report['participant']}_task{task}_try{attempt}"
        if staged_root.is_symlink() or parent.is_symlink() or output.is_symlink():
            report["issues"] = "destination is a symbolic link"
            return 0
        try:
            output.mkdir(parents=True, exist_ok=True)
        except OSError:
            report["issues"] = "could not create the attempt folder"
            return 0

    issues = []
    found = 0
    for index, kind in enumerate(VIDEOS, 1):
        if kind not in allowed:
            continue
        video = bundle / f"{kind}.mp4"
        try:
            if video.is_symlink() or not video.is_file() or not video.stat().st_size:
                issues.append(f"{kind} missing or empty")
            elif output is not None and not stage_video(
                video, output / f"{index:02d}_{kind}_age{months}.mp4"
            ):
                issues.append(f"{kind} destination conflict")
            else:
                found += 1
        except OSError:
            issues.append(f"{kind} read or copy error")
    report["issues"] = ", ".join(issues)
    return found


def prepare(source: Path, output: Path | None = None) -> Counter:
    """Return aggregate counts and, if requested, write the staging tree and CSV report."""
    source = source.resolve()
    if output is not None:
        output = output.resolve()
        if output == source or source.is_relative_to(output / "videos"):
            raise ValueError("Choose a separate staging directory.")
    with (source / "log.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not LOG_FIELDS.issubset(reader.fieldnames or []):
            raise ValueError("The source log is missing required columns.")
        rows = list(reader)

    references = Counter(row["json_file"] for row in rows)
    counts = Counter(selected=0, videos=0, review=0, excluded=0)
    reports = []
    width = max(4, len(str(len(rows))))
    staged_root = output / "videos" if output is not None else None
    for index, row in enumerate(rows, 1):
        participant = participant_label(row["child"] or "")
        if participant is None:
            counts["excluded"] += 1
            continue
        number, label = participant
        ordinal = f"{index:0{width}d}"
        report = {
            "source_order": index,
            "participant": label,
            "task": row["task"],
            "try": row["try"],
            "json_file": row["json_file"] or "",
            "recorded_age_months": row["age_months"],
        }
        counts["selected"] += 1
        counts["videos"] += check_attempt(
            source, row, report, staged_root, number, ordinal, references[row["json_file"]] > 1
        )
        counts["review"] += bool(report["issues"])
        reports.append(report)

    for path in sorted(source.glob("*.json")):
        match = RECORD_NAME.fullmatch(path.name)
        if match and participant_label(match["child"]) and path.name not in references:
            reports.append({"json_file": path.name, "issues": "missing log entry"})
            counts["review"] += 1

    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        handle = NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output, prefix=".age-report-", delete=False
        )
        temporary = Path(handle.name)
        try:
            with handle:
                writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
                writer.writeheader()
                writer.writerows(reports)
            temporary.replace(output / "age_report.csv")
        finally:
            temporary.unlink(missing_ok=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder containing the original log.csv")
    parser.add_argument(
        "--out", type=Path, help="staging directory on the approved encrypted drive"
    )
    args = parser.parse_args()
    try:
        counts = prepare(args.source, args.out)
    except (OSError, ValueError, csv.Error):
        parser.exit(1, "Could not process the run. Check the source log and staging directory.\n")
    for name, count in counts.items():
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
