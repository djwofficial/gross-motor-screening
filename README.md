# Gross motor screening

NTHU ML final project, Group 11, together with KEE, the Department of Early Childhood Education.

A laptop webcam records a preschool child (36-53 months) doing one of three tasks:

1. stand on one leg
2. hop on one leg
3. standing long jump

RTMPose finds the body points. From them the app builds a timeline of what happened and 28 movement
clues (8 for the stand, 3 for the hop, 17 for the jump), and one random forest per task gives a score:
0 Bad, 1 Good or 2 Perfect. Below a confidence of 0.55 the score is marked as unsure and left to the
teacher. Next to the score, the app answers 15 questions of an observation sheet with YES or NO, or
with `?` when an answer is not reliable enough. These answers never change the score.

The models are trained on group B of the Korean multiview child motor development dataset
(Kim et al. 2023): 3,356 clips of 106 children.

This is the code of our final report, *Live Analysis of Gross Motor Performance in Preschool Children
Using Pose Estimation and Interpretable Movement Clues*.

## Screenshots

**Result cards**, one per attempt: the score, how sure the app is, and the YES / NO answers. A confidence
below 0.55 is red (middle card), and an answer that is not reliable enough has a `?`.

![Result cards of the app for a stand, a hop and a long jump](docs/images/result_cards.png)

**Label videos** of the jump on the right: one slow-motion video per question, with heat on the body part that
was measured.

![Label videos of the app for a long jump, one stick figure per question](docs/images/label_videos.png)

These three attempts are from the public dataset (CC0), which has body points and no video. The children are
also in the training data, so the cards do not show how accurate the app is.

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
docs/       pose points of our own (adult) practice clips, used by the tests, and the README pictures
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

## Reproduce our main results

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
   [the split by child](#why-we-split-by-child). The table
   [Where each result comes from](#where-each-result-comes-from) lists the script of every other result.
   ```bash
   python scripts/compare_models.py --table runs/clue_table.csv
   ```
5. Make the other numbers of Sections VI-A to VI-E of the report, with Tables IV and V and Figs. 5 and 6.
   ```bash
   python -m eval.paper_numbers --table runs/clue_table.csv --out runs/paper
   ```
6. Compare the cleaned training sets A to E of [task 3](#task-3-cleaning-the-training-data), about 5 minutes.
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

These are the numbers of the final report. All of them except the [live session](#live-session) are on
group B, with 5-fold cross-validation split by child: a child is never in train and test at the same time.
Labels are the expert scores of the dataset. Two child IDs, B245 and B249, share the same hop recording and
were not merged here, so training and test data may overlap for these hops. An earlier run of
`compare_models.py` differed from the report by at most 0.002, so expect small differences in the third
decimal.

### Where each result comes from

| Result | In the report | In this repo |
|---|---|---|
| Model comparison | Table IV | `eval/paper_numbers.py`, also `scripts/compare_models.py` |
| Confusion matrices | Fig. 5 | `eval/paper_numbers.py`, also `scripts/compare_models.py` |
| Bad clips found, others cleared | Table V | `eval/paper_numbers.py` |
| Random split | Section VI-D | `eval/paper_numbers.py`, also `scripts/compare_models.py` |
| Gain over the one-clue rule, score per camera | Section VI-A | `eval/paper_numbers.py` |
| Importance of the clues | Section VI-C | `eval/paper_numbers.py` |
| Confidence limit | Section VI-E, Fig. 6 | `eval/paper_numbers.py` |
| Task recognition (stand, hop or jump) | Section IV-E | `model/task_classifier.py` |
| Yes/no answers | Table VI | `scripts/experiments/questions/`; the answer files are not in the repo |
| Observation labels as extra inputs | Section VI-G | `t3_labels_as_inputs.py`; the label file is not in the repo, because it has people's names |
| TabPFN v2 | Section VI-G | `t3_tabpfn.py`; needs the extra package `tabpfn` |
| Fewer children | Section VI-G | `t3_fewer_children.py` |
| Cleaning, versions A to E | Table VII | `t3_final_compare.py`, saved in [reports/](reports/README.md) |
| Cleaning, versions F and G | Table VII | `t3_combo_compare.py`, saved in [reports/](reports/README.md) |
| Live session | Section VI-I | not public, recordings of children |

There are two kinds of kappa, so compare a kappa only with one of the same kind. The report uses
**quadratic** kappa: Bad called Perfect costs more than Bad called Good. The saved files of the task 3
cleaning study use **plain** kappa, where every mistake costs the same.

### Random forest against simpler and other models

```bash
python scripts/compare_models.py --table runs/clue_table.csv   # about 7 minutes
```

Mean over 5 folds and 5 seeds, ± is the standard deviation between folds, κ is the quadratic kappa. The
settings are fixed and were not tuned for this comparison.

| Model | Stand: macro-F1 | κ | Hop: macro-F1 | κ | Jump: macro-F1 | κ |
|---|---|---|---|---|---|---|
| Most common score | 0.185 ± 0.017 | 0.000 | 0.203 ± 0.033 | 0.000 | 0.260 ± 0.023 | 0.000 |
| One-clue rule | 0.587 ± 0.089 | 0.553 | 0.611 ± 0.036 | 0.647 | 0.514 ± 0.030 | 0.505 |
| Logistic regression | 0.623 ± 0.075 | 0.596 | 0.664 ± 0.052 | 0.679 | 0.543 ± 0.054 | 0.489 |
| SVM (RBF) | 0.646 ± 0.074 | 0.605 | 0.668 ± 0.040 | 0.696 | 0.520 ± 0.048 | 0.476 |
| Gradient boosting | 0.628 ± 0.060 | 0.586 | 0.648 ± 0.040 | 0.670 | 0.558 ± 0.027 | 0.515 |
| **Random forest** | 0.646 ± 0.060 | 0.614 | 0.678 ± 0.013 | 0.709 | 0.558 ± 0.055 | 0.528 |

The one-clue rule is a decision tree of depth 2 on `one_foot_s`, `hops` or `jump_size`. The forest is the
best or tied for the best in every task, but the other models with the same clues are close. Its gain
over the one-clue rule, with the 95% range when the children are drawn again:

| | Stand | Hop | Jump |
|---|---|---|---|
| Gain in macro-F1 | +0.052 (+0.013 to +0.090) | +0.064 (+0.025 to +0.102) | +0.040 (-0.016 to +0.096) |

For the jump the range includes zero, so a gain there is not certain. The gain is measured on
the clips of all folds together, so it differs a little from the difference between the fold means above.

Confusion matrices of the random forest, share of each expert score:

| Task | Expert | called Bad | called Good | called Perfect |
|---|---|---|---|---|
| Stand | Bad (182) | 65% | 29% | 5% |
| | Good (504) | 15% | 62% | 24% |
| | Perfect (519) | 3% | 23% | 74% |
| Hop | Bad (470) | 80% | 17% | 3% |
| | Good (270) | 24% | 53% | 22% |
| | Perfect (315) | 8% | 19% | 74% |
| Jump | Bad (179) | 72% | 15% | 13% |
| | Good (212) | 21% | 30% | 49% |
| | Perfect (705) | 8% | 17% | 74% |

### Finding the Bad clips

The same predictions as an answer to "Bad or not Bad?". In brackets: 95% range when the children are
drawn again.

| | Stand | Hop | Jump |
|---|---|---|---|
| Bad clips found (sensitivity) | 65% (53-76) | 80% (74-87) | 72% (59-82) |
| Other clips cleared (specificity) | 91% (88-94) | 85% (79-90) | 89% (85-92) |
| Bad calls that are right (precision) | 57% (41-72) | 81% (73-88) | 55% (39-68) |
| Others cleared if 90% of Bad are found | 61% | 59% | 71% |

Between 20% and 35% of the Bad clips are missed, so the scores alone are not enough as a screen.

### Why we split by child

With clips split at random, the same child is in train and test and the forest looks better than it is:

| Macro-F1 of the random forest | Stand | Hop | Jump |
|---|---|---|---|
| Split by child | 0.646 | 0.678 | 0.558 |
| Clips split at random | 0.695 | 0.713 | 0.655 |

### Confidence limit

| Limit 0.55, as in the app | Stand | Hop | Jump |
|---|---|---|---|
| Clips that get a score | 74% | 87% | 65% |
| Of these, same as the expert | 72% | 74% | 74% |
| Same as the expert without a limit | 68% | 71% | 65% |

### Yes/no answers

On the front camera of group B. "Shown" is the share of answers without `?`. YES and NO say how often
such an answer was right, for children the rule had not seen. "People" is the share of shown answers that
match the answers of people alone (number of clips). The measures were chosen on the same clips, so these
shares are somewhat too high.

Most questions about hops and jumps were checked against one answer key. It combines three sources: the
answers of our members and KEE, a blind reading of the stick figures by Claude, an AI model, and 3D
measurements from the three cameras. It is not a set of expert labels. The details are at the top of
`app/observe.py` and `scripts/experiments/questions/key_rules.py`.

| Question | Shown | YES | NO | People |
|---|---|---|---|---|
| Stand: foot up for 3 s or more | 100% | 91% | 99% | |
| Stand: raised foot touched the floor | 100% | 90% | 90% | 90% (30) |
| Stand: arms waved a lot | 100% | 76% | 91% | 87% (60) |
| Stand: body clearly tipped | 100% | 71% | 90% | 84% (45) |
| Hop: 3 or more hops | 100% | 99% | 75% | |
| Hop: raised foot touched the floor | 80% | 96% | 89% | 83% (40) |
| Hop: stopped between hops | 64% | 92% | 84% | 87% (62) |
| Hop: arms swung forward to help | 58% | 84% | 86% | 89% (18) |
| Hop: free leg swung to help | 70% | 84% | 82% | 67% (27) |
| Jump: both knees bent before | 88% | 91% | 100% (few clips) | 91% (35) |
| Jump: both arms swung | 80% | 93% | 88% | 86% (22) |
| Jump: both feet took off together | 90% | 98% | 27% (always `?`) | 96% (290) |
| Jump: both feet landed together | 92% | 95% | 73% | 87% (266) |
| Jump: stayed balanced after landing | 67% | 88% | 91% | 81% (150) |
| Jump: more than one jump | 91% | 88% | 95% | 90% (277) |

### Task 3: cleaning the training data

```bash
python scripts/experiments/task3_cleaning/t3_final_compare.py --out runs/t3_final
```

Without `--out` the script replaces the report in `reports/` and `models/task3_rf_v1.joblib`. Every
version is tested on all 1,096 clips with the original expert scores: 10 repeats of 5 folds by child, so
version A differs slightly from the table above. The range comes from drawing the children again.

| Training data | Name in the scripts | Clips | Macro-F1 | Change (95% range) |
|---|---|---|---|---|
| A: all clips | R0 | 1,096 | 0.557 | |
| B: A without broken and feet out | M1 | 862 | 0.559 | +0.002 (-0.006 to +0.012) |
| C: A without lifted | F4 | 1,060 | 0.560 | +0.004 (-0.005 to +0.012) |
| D: C, slowed clips corrected | V1 | 1,060 | 0.567 | +0.010 (-0.003 to +0.027) |
| E: D without doubtful | V1L | 1,009 | 0.567 | +0.010 (-0.005 to +0.029) |
| F: D without broken and feet out | V1F | 854 | 0.567 | +0.011 (-0.003 to +0.029) |
| G: D without broken, feet estimated | V1GR | 989 | 0.575 | +0.018 (+0.001 to +0.039) |

Cleaning helped only a little. Version D is the one we would choose, and its range includes zero. G gains
the most, but we do not rely on it, because it is the best of nine versions compared on the same children.
The app still uses the forest trained on all clips.

Full output: [A to E](reports/t3_final_compare_2026-12-20.txt) and
[F and G](reports/t3_combo_compare_2026-12-20.txt). The
other files in `reports/` are listed in [reports/README.md](reports/README.md). Three more studies started
from version D: [other models, tuned](reports/t3_model_search.txt),
[clues from the child's other attempts](reports/t3_child_context.txt) and
[fewer clues](reports/t3_fewer_clues.txt). None of them passed the rule that was fixed before the run, so
nothing was changed. All experiments: [scripts/experiments/README.md](scripts/experiments/README.md).

### Live session

On 29 November 2026 we used the app live with 23 children, together with KEE. This was an earlier version of
the app, without the YES / NO answers and the label videos, which we added in December 2026. It ran at a
median of 22.6 frames per second, gave a score for 64 of 98 attempts and left the other 34 to the teacher. We
did not compare these scores with scores of a teacher or an expert, so they do not say how accurate the app
was. This data was never used for training. No recordings of the children are published, so this part cannot
be reproduced.

### Which model files the app uses

| File | Status |
|---|---|
| `models/task1_rf.joblib` | Used by the app. Trained on 2026-11-21 and not trained again after the task 1 clues changed on 2026-12-23, so the stand results above are for a forest trained on the new clues, not for this file. |
| `models/task2_rf.joblib` | Used by the app. |
| `models/task3_rf.joblib` | Used by the app. Trained on all clips (version A). |
| `models/task3_rf_v1.joblib` | The cleaned version D (V1 in the scripts). Not used by the app. |

## Development

```bash
ruff format . && ruff check .
pytest
```

CI runs the same checks. Team rules and file owners: [AGENTS.md](AGENTS.md).

## Team

Daryn James Welling (lead), Amartyananda (Marty) Chang, Louise Davise, Revallo, Freya Neysa Theodora and
Theresia Mulyadi, National Tsing Hua University.

## License

Our code is under the [MIT License](LICENSE). The fonts in `app/fonts/` have their own license (SIL OFL
1.1, files next to them). The dataset is CC0 and is not in this repo.

## References

- Kim H. H. et al. (2023). GigaScience 12, giad039.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10220505
- Dataset authors' code: https://github.com/DigitalHealthcareLab/22ActionRecognitionTool
- rtmlib: https://github.com/Tau-J/rtmlib
