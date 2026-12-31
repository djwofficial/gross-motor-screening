# Experiments

One-off studies on group B, kept so that every decision can be traced. The app uses none of them
directly. The docstring at the top of each script has the method and the command.

`t3_final_compare.py` can be run again from this repo, see Results in the main
[README](../../README.md). The scripts marked * read only `data/raw/B_skel.zip`. The others also read
files that are not in the repo: in-between results in `reports/`, or the team's answers in
`runs/labels/` and `docs/`.

| Folder | What is in it |
|---|---|
| [`task3_cleaning/`](task3_cleaning) | Finding and removing bad training data for the jump |
| [`task3_models/`](task3_models) | Other models and clues for the jump |
| [`questions/`](questions) | Rules behind the YES / NO answers on the result card |
| [`label_check/`](label_check) | Tools for checking labels by eye |

Run every script from the repo root. The two task 3 folders import from each other, so keep them
side by side.

## Task 3: cleaning the training data

Folder: `task3_cleaning/`

| Script | What it does |
|---|---|
| `t3_final_compare.py` | Final comparison of the cleaned training sets R0, F4, V1, V1L and M1; writes `task3_rf_v1.joblib` |
| `t3_suspects.py` | Ranks attempts whose expert label may be wrong, for a blind check by eye |
| `view_glitch.py` | Finds camera views with broken body points |
| `glitch_al.py` | Filter 1: active learning for broken or cut-off camera views, one review round at a time |
| `bias_al.py` | Filter 2: active learning for labels carried over from the child's other attempts |
| `filter3_takeoff.py` | Filter 3: attempts that do not take off with both feet |
| `filter3_r2.py` | Filter 3, round 2: looks for more attempts like the ones found |
| `takeoff_predict.py` | Tests if a skeleton clue predicts the reviewer's take-off answer |
| `filter4_levitating.py` | Filter 4: attempts where the body rises like a lift, not like a jump |
| `t3_repair.py` | Estimates the clues of views whose feet leave the picture |
| `feet_out_detector.py` | Rule that says if the feet left the picture during the jump |
| `feet_out_test.py` | Tests that rule, and a "feet visible" clue in the forest |
| `t3_slow_video.py` | Finds slow-motion clips and corrects their timing |
| `t3_filter_compare.py` | Does training without the filter 1 views help? |
| `t3_clean_compare.py` | Does training without the confirmed label errors help? |
| `t3_filter4_compare.py` | Does training without the filter 4 attempts help? |
| `t3_combo_compare.py` | Combines filter 1 and the repaired clues with the final data V1 |

## Task 3: models and clues

Folder: `task3_models/`

| Script | What it does |
|---|---|
| `t3_model_search.py` | Seven model types on four data versions, tuned with nested cross-validation (`reports/t3_model_search.txt`) |
| `t3_child_context.py` | Adds clues from the child's other attempts (`reports/t3_child_context.txt`) |
| `t3_fewer_clues.py` | Selects fewer than the 17 clues (`reports/t3_fewer_clues.txt`) |
| `t3_decision_weights.py` | Weights per score on the forest's probabilities |
| `t3_settled_landing.py` | Measures the landing after the feet have settled |
| `t3_more_clues.py` * | First test of the 13 extra clues that are now in `features/clues.py` |
| `exp_t3_best.py` | The 13 extra clues and a knee fallback in the jump finder, separately and together |
| `exp_t3_model_swap.py` * | Other models against the forest on the task 3 clues |
| `exp_t3_stagger.py` | Time between the two feet at take-off and landing as a clue |
| `exp_t3_feet.py` * | "Feet in the picture" clues |
| `t3_feet_out.py` * | Do the feet leave the picture in jumps that the finder misses? |
| `exp_kee_t3.py` | Are KEE's own task 3 answers useful for the app? |
| `t3_labels_as_inputs.py` | Do the yes/no labels of people help the forest? With shuffled labels as a control |
| `t3_tabpfn.py` * | TabPFN v2 in place of the forest (needs the extra package `tabpfn`) |
| `t3_fewer_children.py` * | Trains on 20, 40, 60 and 80 children |

## YES / NO questions on the result card

Folder: `questions/`

| Script | What it does |
|---|---|
| `label_rules.py` | How well one clue and one limit answer each question of the observation sheet |
| `key_rules.py` | Learns the rules for questions 2.2, 2.4, 2.5, 3.3, 3.4, 3.6 to 3.8 and the arm swing |
| `one_leg_rule.py` | Learns questions 1.3 and 1.5 (`app/one_leg.py`) |
| `arms_legs_rule.py` | Learns the limit of question 1.4 |
| `foot_up_rule.py` | Checks questions 1.1 and 1.2 |
| `stops_rule.py` | Learns question 2.3 (`app/stops.py`) and checks 1.2 and 2.2 |
| `knee_rule.py` | Learns the knee question (`app/knees.py`) |
| `swing_measure.py` | Arm swing numbers for every jump |
| `jump_distance.py` * | Are jumps far from the camera scored too low? (`features/distance.py`) |
| `heat_scales.py` * | Range of the heat colours in the label videos |
| `front_rules.py` | How often the result card is right, seen from the front camera |
| `label_scoreboard.py` | How far each YES or NO can be trusted |

## Checking labels by eye

Folder: `label_check/`

| Script | What it does |
|---|---|
| `label_check_page.py` | Builds the offline page on which a person answers the doubtful questions again |
| `label_check_page.html` | Template of that page |
| `label_check_marks.py` | Measuring help drawn on that page |
| `label_check_server.py` | Serves the page on this computer only and saves the answers |
| `label_check_merge.py` | Joins the answer files and reports how far people agree |
| `label_check_next.py` | Picks the next few clips to check |
| `label_check_retrain.py` | Learns one person's answers in rounds of ten clips |
