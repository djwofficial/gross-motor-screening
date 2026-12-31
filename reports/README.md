# Reports

Saved results of the task 3 (standing long jump) studies, all on group B (CC0 dataset). Nothing here is
from testing day. The scripts are in [scripts/experiments/](../scripts/experiments/README.md) and find
these files by name, so do not rename or move them.

The results for all three tasks are in the main [README](../README.md#results).

## Results to read

| File | Written by | What it says |
|---|---|---|
| `t3_final_compare_2026-12-20.txt` | `task3_cleaning/t3_final_compare.py` | Does cleaning the training data help? |
| `t3_combo_compare_2026-12-20.txt` | `task3_cleaning/t3_combo_compare.py` | More cleaning versions, F and G in the final report |
| `t3_model_search.txt` | `task3_models/t3_model_search.py` | Seven tuned model types on four data versions |
| `t3_child_context.txt` | `task3_models/t3_child_context.py` | Clues from the child's other attempts |
| `t3_fewer_clues.txt` | `task3_models/t3_fewer_clues.py` | Fewer than the 17 clues |

The scripts were sorted into folders after these reports were written, so the script path in line 2 of
each report misses the folder name.

## Files the scripts read

| File | Written by | What it is |
|---|---|---|
| `filter1_t3_v2_drop_2026-12-20.csv` | `task3_cleaning/glitch_al.py` | Filter 1: camera views with broken or cut-off points |
| `bias_labels_t3.csv` | `task3_cleaning/bias_al.py` | Filter 2: review answers on carried-over labels |
| `filter3_labels_t3.csv` | `task3_cleaning/filter3_takeoff.py`, `filter3_r2.py` | Filter 3: review answers on the two-foot take-off |
| `filter4_labels_t3.csv` | `task3_cleaning/filter4_levitating.py` | Filter 4: review answers on lifted attempts |
| `filter4_cues.csv` | `task3_cleaning/filter4_levitating.py` | Filter 4: measured cues per camera view |
| `t3_filter4_compare_2026-12-20_seeds.csv` | `task3_cleaning/t3_filter4_compare.py` | Scores per run, used as a check |
| `t3_slow_video_2026-12-20.csv` | `task3_cleaning/t3_slow_video.py` | Scores per run, used as a check |
| `t3_slow_video_2026-12-20_children.csv` | `task3_cleaning/t3_slow_video.py` | Clip speed per child |
