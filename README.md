# Gross motor screening

NTHU ML final project, Group 11, together with KEE.

A laptop webcam watches a preschool child (36-53 months) do one of three tasks:

1. stand on one leg
2. hop on one leg
3. standing long jump

RTMPose finds the body points, we turn them into a timeline and a few movement clues, and a
random forest gives a score: 0 Bad, 1 Good or 2 Perfect. It's meant to help teachers notice kids
who might need a closer look. It is not a diagnosis.

The model is trained on group B of the Korean child motor development dataset
(Kim et al. 2023). Real kids from our testing day are only used to test, never to train.

More background: [docs/project.md](docs/project.md). Rules for the team and for AI tools:
[AGENTS.md](AGENTS.md), read it before your first PR.

## Setup

Python 3.12. rtmlib is installed with `--no-deps` because otherwise it pulls in the CPU
onnxruntime and breaks the GPU one.

**Mac (Apple silicon), runs on CPU**

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt -r requirements-dev.txt
uv pip install --no-deps rtmlib==0.0.16
python -m live.gesture --download
```

**Windows + NVIDIA**

`nvidia-smi` should say CUDA 13.x or newer. You don't need to install CUDA yourself, pip does it.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pip install --no-deps rtmlib==0.0.16
python -m live.gesture --download
python -c "import onnxruntime as o; print(o.get_available_providers())"
```

The last line should include `CUDAExecutionProvider`.

`live.gesture --download` grabs the hand model once (needs internet). Without it the app still
works, a raised hand just counts as the start signal.

## Dataset

Get `B_skel.zip` (202 MB, CC0) from GigaDB, doi
[10.5524/102382](https://doi.org/10.5524/102382), and drop it in `data/raw/`. Don't unzip it.
It never goes into git.

Quick check:

```bash
python scripts/summarize_group_B.py
# files: 4661 | children: 106 | attempts: 1555
```

## Running it

Easiest: double-click `Open GUI.command` (Mac) or `Open GUI.bat` (Windows). On Mac, allow
Terminal to use the camera the first time. The Mac script picks the first camera that isn't black,
so an iPhone hooked up as Continuity Camera won't steal it.

How the window works:

- child holds an **open palm** to the camera, you get a 3-2-1, then it records
- they can do several tasks in a row; each attempt gets a card with the task, score and the
  questions of the observation sheet, answered YES / NO by the app ("?" = it is not sure)
- **crossed arms (X)** stops it and every attempt is saved as its own try
- a movement the app does not recognise as a task is skipped (not shown, not saved)
- a **click on the result card** holds it on screen (click again to let it go); a **click on a
  task on the right** opens its card again as a popup, also when it was not recorded; a saved one
  has REPLAY and LABEL VIDEOS buttons too
- **W** (or REPLAY on the popup) replays the saved attempts of this child in the
  window: stick figure, timeline and answers, with the camera picture behind it only for consent
  level 3 with a saved video. Space pauses, A / D earlier / later attempt, S slow motion, a click
  on the timeline jumps there, W closes. Nothing is recorded while a replay is open
- after the cards and the summary the **label videos** open by themselves (**G** opens them again
  for any saved attempt): one slow-motion video per question, all on one screen, with heat on what
  was measured (the knees, the feet, the hands, the way on the floor). A click or 1 to 7 shows one
  video big with an explanation, the same again goes back. Space pauses, S speed, A / D earlier /
  later attempt, G closes. More heat only means more, not better or worse. An open palm still
  starts the next recording
- Space starts/stops by hand, every key is also a button at the bottom

Recorded video instead of the camera: click **Load video** (or O) in the window, or double-click
`Open Video.command` / `Open Video.bat`. The clip holds fullscreen on its first frame until
**Play video** (Space), so nothing of its start is missed, then plays and records like a live
session: every attempt gets its card, no palm or X needed, and all attempts are saved when it
ends. The
child comes from the saved try next to the clip (`<name>/raw.mp4` + `<name>.json`), else it is the
child already entered; only when neither is known does the form open first. Tries from a video go
to `<out>/<clip>_new/` (e.g. `K03_task3_try2_L_new/`), apart from the live tries; the dashboard lists
it as its own run. Loading the same clip again replaces that folder once the new tries are saved.

One video per child instead of one clip per try: `python -m scripts.join_child_videos <run>` puts
every clip of a child back to back in `<run>/joined/<child>_all/raw.mp4` (`--only K03`, `--date
2026-11-29`). Load that file like any clip: the child is filled in, the window starts afresh where
the next clip begins, and the tries go to `<out>/<child>_all_new/`. With ffmpeg installed the frames
are copied as they are; without it the video is written again with OpenCV.

From the terminal:

```bash
# live window with score (same as the double-click)
python -m app.ui --camera 0 --device cpu --pose-mode lightweight --show-score   # Mac
python -m app.ui --camera 0 --device cuda --show-score                          # Windows

python -m app.ui --video clip.mp4 --device cpu --pose-mode lightweight --show-score   # a recorded clip
python -m app.ui --camera 0            # testing mode, no score on screen
python -m app.demo --fake              # no webcam needed
python -m app.main --fake              # whole pipeline once on a fake try
python -m app.ui --camera 0 --show-score --mode auto   # old start: child stands still in the area
python -m dashboard                    # look through saved tries at localhost:8765
python rescore.py runs/<date>          # score saved tries again, should match (stands and jumps saved before 2026-12-23 can differ)
```

Saved tries end up in `runs/`: one JSON per try plus a `log.csv`. That folder is gitignored.
Anything from real kids goes to the encrypted drive only.

## Before you push

```bash
ruff format . && ruff check .
pytest
```

CI runs the same thing. Commit to `main` (`git pull --rebase origin main` first) or open a PR,
and put `Closes #<issue>` in the message. `common/`, `tests/contracts/`, `app/main.py` and the
requirements files go through Daryn.

## What's where

```
app/        the window (ui, demo, screen), sessions and saving, main pipeline
live/       webcam + RTMPose, Halpe-26 -> BODY_25, tracking, gestures, start/end, attempt cutting
features/   timeline and movement clues per task
model/      random forest training/prediction, task classifier, baseline
models/     trained .joblib files
common/     shared Try format, BODY_25 names, torso-length normalisation, picking the child
data/       group B loader (raw/ is gitignored)
eval/       report, agreement with KEE, dry run counts
viz/        stick figure replay, face blur
dashboard/  local read-only page for saved runs
scripts/    dataset summary, clue checks, task 3 experiments
tests/      contracts/ (the interfaces) + everything else
docs/       project background, task cards, per-person notes, testing day sheets
```

## Who

Daryn (lead), Marty, Louise, Revallo, Freya, Theresia. Who owns which file is in
[AGENTS.md](AGENTS.md).

## References

- Kim H. H. et al. (2023). GigaScience 12, giad039.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10220505
- Dataset authors' code (reference only): https://github.com/DigitalHealthcareLab/22ActionRecognitionTool
- rtmlib: https://github.com/Tau-J/rtmlib
