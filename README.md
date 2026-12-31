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

## What's where

```
app/        window, result cards, replay, label videos, saving, main pipeline
live/       webcam + RTMPose, Halpe-26 -> BODY_25, tracking, gestures, attempt cutting
features/   timeline and movement clues per task
model/      code: random forest, task classifier, baseline
models/     trained model files (.joblib) that this code writes and the app loads
common/     shared Try format, BODY_25 names, normalisation, picking the child
data/       group B loader
eval/       report and agreement with KEE
viz/        stick figure replay, face blur
dashboard/  local read-only page for saved tries
scripts/    dataset tools, video tools, model comparison
            experiments/  one-off studies, grouped by topic
reports/    saved results of the task 3 studies and the lists they read
examples/   one fake try, to open in the replay
docs/       pose points of our own (adult) practice clips, used by the tests
tests/      contracts/ (fixed interfaces) and behaviour tests
```

More detail: [scripts/experiments/README.md](scripts/experiments/README.md) and
[reports/README.md](reports/README.md).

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

**Windows without an NVIDIA GPU, CPU** (enough for all the results below)

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
findstr /v /b "onnxruntime" requirements.txt > %TEMP%\requirements-cpu.txt
pip install -r %TEMP%\requirements-cpu.txt -r requirements-dev.txt onnxruntime==1.31.1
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

## Reproduce our results

No webcam or GPU is needed. Do the [setup](#setup) first, then run this from the repo root:

1. Download `B_skel.zip` (see [Dataset and training](#dataset-and-training)) into `data/raw/`.
2. Check the download. The first line must be `files: 4661 | children: 106 | attempts: 1555`.
   ```bash
   python scripts/summarize_group_B.py
   ```
3. Build the clue table (3,356 rows).
   ```bash
   python scripts/make_clue_table.py --tasks 1 2 3 --out runs/clue_table.csv
   ```
4. Compare the models, about 7 minutes. This prints the numbers of
   [the model comparison](#random-forest-against-simpler-and-other-models) and of
   [the split by child](#why-we-split-by-child).
   ```bash
   python scripts/compare_models.py --table runs/clue_table.csv
   ```
5. Compare the cleaned training sets of [task 3](#task-3-cleaning-the-training-data), about 5 minutes.
   ```bash
   python scripts/experiments/task3_cleaning/t3_final_compare.py --out runs/t3_final
   ```

These steps train their own forests and do not change the files in `models/`. The task 1 file there is
older than the task 1 results, see [Which model files the app uses](#which-model-files-the-app-uses).

## Dataset and training

Get `B_skel.zip` (CC0) from GigaDB, doi [10.5524/102382](https://doi.org/10.5524/102382), and put
it in `data/raw/` without unzipping it. The zip is not in this repo.

```bash
python scripts/summarize_group_B.py
python scripts/make_clue_table.py --tasks 1 2 3 --out runs/clue_table.csv
python -m model.train_rf --table runs/clue_table.csv              # cross-validation only
python -m model.train_rf --table runs/clue_table.csv --task 1 --save
python -m eval.report --table runs/clue_table.csv
```

Training splits by child, never by file or attempt. `--save` replaces `models/task1_rf.joblib`; it
is not needed for the results below. The clue table has 3,356 rows: 3 of the 3,359 files have fewer
than 30 frames and are left out.

## Results

All numbers are on group B, 5-fold cross-validation split by child: a child is never in train and test
at the same time. Labels are the expert scores of the dataset. Make `runs/clue_table.csv` first (see
above). There are two kinds of kappa here, so compare a kappa only with one of the same kind:

- **quadratic**: weighted, Bad called Perfect costs more than Bad called Good. Printed by
  `model.train_rf` and `eval.report`.
- **plain**: unweighted, every mistake costs the same. Used in the task 3 cleaning study.
- `scripts/compare_models.py` prints both.

### Random forest against simpler and other models

```bash
python scripts/compare_models.py --table runs/clue_table.csv   # about 7 minutes
```

Macro-F1, mean over the 5 folds and seeds 0 to 4 (± sd over the folds). Default settings, not tuned.

| Model | Task 1, stand | Task 2, hop | Task 3, jump |
|---|---|---|---|
| Always guessing the most common score | 0.185 ± 0.017 | 0.203 ± 0.033 | 0.260 ± 0.023 |
| One-clue rule | 0.587 ± 0.089 | 0.611 ± 0.036 | 0.514 ± 0.030 |
| Logistic regression | 0.623 ± 0.075 | 0.664 ± 0.052 | 0.543 ± 0.054 |
| SVM (RBF) | 0.646 ± 0.074 | 0.668 ± 0.040 | 0.520 ± 0.048 |
| Gradient boosting | 0.628 ± 0.060 | 0.648 ± 0.040 | 0.558 ± 0.027 |
| **Random forest** | 0.646 ± 0.058 | 0.678 ± 0.013 | 0.558 ± 0.056 |

The one-clue rule is a decision tree of depth 2 on `one_foot_s`, `hops` or `jump_size`. The forest is
equal to the SVM on task 1 and to gradient boosting on task 3.

Random forest in more detail. TPR = share of the Bad files that the model calls Bad; TNR = share of the
Good and Perfect files that it does not call Bad.

| Task | Files | Children | Kappa (quadratic) | Kappa (plain) | TPR Bad | TNR Bad |
|---|---|---|---|---|---|---|
| 1 stand | 1,205 | 98 | 0.614 | 0.477 | 0.654 | 0.913 |
| 2 hop | 1,055 | 96 | 0.709 | 0.543 | 0.805 | 0.846 |
| 3 jump | 1,096 | 103 | 0.528 | 0.360 | 0.717 | 0.885 |

Confusion matrices of the random forest, share of each expert score (the script prints them for all six
models):

| Task | Expert | called Bad | called Good | called Perfect |
|---|---|---|---|---|
| 1 stand | Bad | 0.654 | 0.291 | 0.055 |
| | Good | 0.147 | 0.617 | 0.236 |
| | Perfect | 0.029 | 0.231 | 0.740 |
| 2 hop | Bad | 0.805 | 0.169 | 0.027 |
| | Good | 0.244 | 0.531 | 0.224 |
| | Perfect | 0.076 | 0.187 | 0.737 |
| 3 jump | Bad | 0.717 | 0.152 | 0.131 |
| | Good | 0.215 | 0.295 | 0.490 |
| | Perfect | 0.085 | 0.174 | 0.742 |

### Why we split by child

Same command. With files split at random, the same child is in train and test and the forest looks better
than it is:

| Random forest | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| Macro-F1, split by child | 0.646 | 0.678 | 0.558 |
| Macro-F1, files split at random | 0.696 | 0.713 | 0.654 |
| Kappa (quadratic), split by child | 0.614 | 0.709 | 0.528 |
| Kappa (quadratic), files split at random | 0.658 | 0.734 | 0.614 |

### Task 3: cleaning the training data

```bash
python scripts/experiments/task3_cleaning/t3_final_compare.py --out runs/t3_final
```

Without `--out` the script replaces the report in `reports/` and `models/task3_rf_v1.joblib`. Every
version is tested on all 1,096 files with the original expert labels: 10 repeats of 5 folds by child,
forest seeds 1 to 5. The range comes from drawing the children again (bootstrap). **Kappa here is
plain.**

| Training data | Files | Macro-F1 | Change (95% range) | Kappa (plain) | AUC for Bad |
|---|---|---|---|---|---|
| R0: all files | 1,096 | 0.557 | | 0.361 | 0.874 |
| F4: without lifted clips | 1,060 | 0.560 | +0.004 (-0.005 to +0.012) | 0.363 | 0.880 |
| V1: F4 + slow clips corrected | 1,060 | 0.567 | +0.010 (-0.003 to +0.027) | 0.376 | 0.879 |
| V1L: V1 without 17 label errors | 1,009 | 0.567 | +0.010 (-0.005 to +0.029) | 0.375 | 0.879 |
| M1: without filter 1 | 862 | 0.559 | +0.002 (-0.006 to +0.012) | 0.360 | 0.876 |

Every range includes 0, so the gain from cleaning is small and not certain. Full report:
[t3_final_compare_2026-12-20.txt](reports/t3_final_compare_2026-12-20.txt). The other files in
`reports/` are what the script reads: the filter lists, the review answers and the runs of two earlier
studies that it checks itself against.

Three more task 3 studies started from V1: [other models, tuned](reports/t3_model_search.txt),
[clues from the child's other attempts](reports/t3_child_context.txt) and
[fewer clues](reports/t3_fewer_clues.txt). None of them passed the rule that was fixed before the run,
so nothing was changed. These reports are from December 2026 and were not run again for this README. All
experiments: [scripts/experiments/README.md](scripts/experiments/README.md).

### Which model files the app uses

| File | Status |
|---|---|
| `models/task1_rf.joblib` | Used by the app. Trained on 2026-11-21 and not trained again after the task 1 clues changed on 2026-12-23, so the task 1 results above are for a forest trained on the new clues, not for this file. |
| `models/task2_rf.joblib` | Used by the app. |
| `models/task3_rf.joblib` | Used by the app. Trained on all files (R0). |
| `models/task3_rf_v1.joblib` | The cleaned version (V1). Not used by the app. |

## Development

```bash
ruff format . && ruff check .
pytest
```

CI runs the same checks. Team rules and file owners: [AGENTS.md](AGENTS.md).

## Team

Daryn (lead), Marty, Louise, Revallo, Freya, Theresia.

## License

Our code is under the [MIT License](LICENSE). The fonts in `app/fonts/` have their own license (SIL OFL
1.1, files next to them). The dataset is CC0 and is not in this repo.

## References

- Kim H. H. et al. (2023). GigaScience 12, giad039.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10220505
- Dataset authors' code: https://github.com/DigitalHealthcareLab/22ActionRecognitionTool
- rtmlib: https://github.com/Tau-J/rtmlib
