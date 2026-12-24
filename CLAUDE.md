# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

The rules, file owners, fixed signatures and versions are in AGENTS.md (imported above, also read by
Codex). Change a rule there, not here. This file only adds commands and how the parts fit together.

## Commands

Setup is in README.md. rtmlib must be installed with `--no-deps`. The commands below assume the venv
is active (`source .venv/bin/activate`), otherwise use `.venv/bin/python -m ...`.

```bash
pytest                                                      # everything, about 2 minutes
pytest tests/test_app_observe.py                            # one file
pytest tests/test_main.py::test_fake_mode_does_not_import_rtmlib_or_cv2   # one test
pytest tests/contracts                                      # only the fixed interfaces
ruff format . && ruff check .                               # CI checks both, then runs pytest

python -m app.main --fake --out runs/fake                   # whole pipeline once, no window or camera
python -m app.demo --fake --out runs/fake                   # score window on fake tries
python -m app.ui --video clip.mp4 --device cpu --pose-mode lightweight --show-score --out runs/clip
python rescore.py <folder with tries>                       # exits 1 when a score differs from the saved one
```

**Always pass `--out` when testing.** Without it `app.main`, `app.ui` and `app.demo` write to
`~/Desktop/gross-motor-output` (`DEFAULT_OUT_DIR` in `app/session.py`), where real sessions are saved.

Retraining needs `data/raw/B_skel.zip` (read as a zip, never unzipped):

```bash
python scripts/make_clue_table.py --tasks 1 2 3 --out runs/clue_table.csv
python -m model.train_rf --table runs/clue_table.csv             # prints macro-F1 and kappa, saves nothing
python -m model.train_rf --table runs/clue_table.csv --task 1 --save   # overwrites models/task1_rf.joblib
python -m eval.report --table runs/clue_table.csv
```

## How it fits together

**Two sources, one path.** Group B files (`data/load_b.py`, `common/pick.py`) and the webcam
(`live/pose.py`, `live/convert.py`, `live/track.py`) both end as BODY_25 pixel points plus seconds,
and both go through the same `features/clues.py`. A `Try` always keeps raw, unmirrored pixels;
normalising happens inside the clue code. Group B has three cameras per attempt: camera 1 is in front
like our webcam, 2 and 3 stand at 45 degrees. Judge anything meant for the webcam on camera 1.

**One scoring function.** `app.main.score_try` is used by the live card, by saving and by `rescore.py`,
so they can't drift apart. For task 3 it also corrects for a child who stands far from the camera
(`features/distance.py`, needs `width`/`height` in the meta). The clue table used for training is not
corrected, and the forest was not trained again for it.

**Changing a clue.** `CLUE_NAMES[task]` is the feature list of the forest (without `duration_s`), and
each `.joblib` stores its own copy. After adding, renaming or redefining a clue: rebuild the clue table,
retrain, and expect `rescore.py` to differ on older tries. `train_rf` refuses a table that misses a clue
column. `models/task3_rf_v1.joblib` is an experiment, the app does not load it.

**The score and the YES/NO answers are separate.** The score is the random forest. The answers on the
result card are the questions of the observation sheet and never change the score:
- `app/observe.py` holds the questions (`RULES`), the clue each one needs (`EXTRA`) and how often a YES
  and a NO were right on group B. Below `SURE_FROM` an answer is drawn as unsure.
- `app/one_leg.py` (task 1), `app/hop.py` and `app/stops.py` (task 2), `app/knees.py`, `app/swing.py` and
  `app/landing.py` (task 3) measure them. `_measured` in `app/demo.py` collects the values.
- `app/evidence.py` repeats the same measures frame by frame for the heat in the label videos. When you
  change a measure, change it there too (`tests/test_app_labels.py` compares the two).
- The `WEIGHTS` and limits in these modules come from scripts in `scripts/experiments/`, named in each
  docstring. Run the script again instead of editing a number by hand.
- They are not in the saved JSON: a card, replay or label video measures them again from the saved points.

**The window has three layers.**
1. `Controller` (`app/ui.py`): keys and states (setup, readiness, idle, ready, countdown, recording,
   confirm). It only changes its own state and returns actions such as `("start", how)`.
2. `Runner` (`app/ui.py`): `_apply` calls `_do_<action>` for each of them. It buffers frames, scores and
   saves, and draws nothing. `DemoRunner` (`app/demo.py`) extends it for `--show-score`: gesture flow,
   several attempts per recording, result cards, replay, label videos.
3. `app/screen.py`: draws from the runner's state and runs the window loop (`run_window`). Camera and pose
   run in the `PoseWorker` thread, and every frame reaches the runner in order.

Tests drive a runner with `feed(item)` and `press(key)`, without a window. Do the same for a new feature.
Anything that shows a score, answer or timeline belongs in `DemoRunner`: testing mode is the plain `Runner`
and must stay free of them.

**Saved tries.** `Session.save_try` writes `<child>_task<n>_try<k>_<leg>.json` and a `log.csv` row at once.
`save_try_bundle` then adds a folder with the same name: `summary.txt`, plus `raw.mp4` and `ui.mp4` only
with consent level 3, `stick.mp4` with level 2 or 3. Keep these consent checks when you touch video code.

**CI has no rtmlib or onnxruntime** (`requirements-ci.txt`). Import them inside functions, never at the top
of a module. `python -m app.main --fake` must not import rtmlib or cv2 either.

## Not part of the app

- `scripts/experiments/` and `reports/`: one-off studies and their output. The `CLAUDE.md` files inside
  `reports/` are instructions for teammates who label clips, not guidance for this code.
- `presentation/`: the talk slides, one build script per version.
- `dashboard/`: read-only viewer, `python -m dashboard --runs <folder>`, on localhost:8765.
