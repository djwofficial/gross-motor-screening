# Gross motor screening

NTHU ML final project, Group 11, together with KEE.

A laptop webcam records a preschool child (36-53 months) doing one of three tasks:

1. stand on one leg
2. hop on one leg
3. standing long jump

RTMPose finds the body points. From them the app builds a timeline of what happened and a set of
movement clues, and a random forest gives a score: 0 Bad, 1 Good or 2 Perfect. Next to the score,
the app answers the questions of the teachers' observation sheet with YES or NO.

The model is trained on group B of the Korean multiview child motor development dataset
(Kim et al. 2023).

## How it works

```
webcam or video
  -> RTMPose (rtmlib, Halpe-26)  -> BODY_25 points
  -> track the child, cut the recording into attempts
  -> guess the task and the support leg
  -> timeline + movement clues (seconds and torso lengths, not pixels)
  -> random forest score 0 / 1 / 2  +  YES / NO answers per question
  -> saved try (JSON + log.csv, videos depending on consent)
```

The dataset files and the webcam end up in the same format, so the same clue code runs on both.

## Setup

Python 3.12. rtmlib is installed with `--no-deps`, otherwise it pulls in the CPU onnxruntime.

**Mac (Apple silicon), CPU**

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt -r requirements-dev.txt
uv pip install --no-deps rtmlib==0.0.16
python -m live.gesture --download
```

**Windows + NVIDIA (CUDA 13 or newer in `nvidia-smi`)**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pip install --no-deps rtmlib==0.0.16
python -m live.gesture --download
```

`live.gesture --download` fetches the hand model once. Without it, a raised hand starts the
recording instead of an open palm.

## Running it

Double-click `Open GUI.command` (Mac) or `Open GUI.bat` (Windows) for the live window, or
`Open Video.command` / `Open Video.bat` for a recorded clip. On a Mac, allow Terminal to use the
camera the first time.

In the window:

- **open palm** to the camera: 3-2-1, then recording starts
- several tasks can follow each other; each attempt gets a card with the task, the score and the
  observation questions (`?` when the app is unsure)
- **crossed arms (X)** stops; every attempt is saved as its own try
- **W** replays the saved attempts, **G** opens the label videos (one slow-motion clip per
  question, with heat on what was measured)
- **Space** starts and stops by hand; every key is also a button at the bottom

From the terminal:

```bash
python -m app.ui --camera 0 --device cpu --pose-mode lightweight --show-score   # Mac
python -m app.ui --camera 0 --device cuda --show-score                          # Windows
python -m app.ui --video clip.mp4 --device cpu --pose-mode lightweight --show-score
python -m app.ui --camera 0                  # testing mode, no score on screen
python -m app.demo --fake --out runs/fake    # no webcam needed
python -m app.main --fake --out runs/fake    # whole pipeline once on a fake try
python -m dashboard --runs <folder>          # browse saved tries at localhost:8765
python rescore.py <folder>                   # score saved tries again
```

Saved tries go to `~/Desktop/gross-motor-output` unless `--out` says otherwise.

## Dataset and training

Get `B_skel.zip` (CC0) from GigaDB, doi [10.5524/102382](https://doi.org/10.5524/102382), and put
it in `data/raw/` without unzipping it.

```bash
python scripts/summarize_group_B.py
python scripts/make_clue_table.py --tasks 1 2 3 --out runs/clue_table.csv
python -m model.train_rf --table runs/clue_table.csv              # cross-validation only
python -m model.train_rf --table runs/clue_table.csv --task 1 --save
python -m eval.report --table runs/clue_table.csv
```

Training splits by child, never by file or attempt.

## Development

```bash
ruff format . && ruff check .
pytest
```

CI runs the same checks. Team rules and file owners: [AGENTS.md](AGENTS.md).

## What's where

```
app/        window, result cards, replay, label videos, saving, main pipeline
live/       webcam + RTMPose, Halpe-26 -> BODY_25, tracking, gestures, attempt cutting
features/   timeline and movement clues per task
model/      random forest, task classifier, baseline
models/     trained .joblib files
common/     shared Try format, BODY_25 names, normalisation, picking the child
data/       group B loader
eval/       report and agreement with KEE
viz/        stick figure replay, face blur
dashboard/  local read-only page for saved tries
scripts/    dataset tools, video tools, experiments
tests/      contracts/ (fixed interfaces) and behaviour tests
```

## Team

Daryn (lead), Marty, Louise, Revallo, Freya, Theresia.

## References

- Kim H. H. et al. (2023). GigaScience 12, giad039.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10220505
- Dataset authors' code: https://github.com/DigitalHealthcareLab/22ActionRecognitionTool
- rtmlib: https://github.com/Tau-J/rtmlib
