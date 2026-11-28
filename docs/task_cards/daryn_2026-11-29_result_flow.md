# Task card: Daryn, 2026-11-29: IDLE, result cards, and startup

Requested and planned with Daryn on 2026-11-29; no GitHub issue is assigned.

**Goal:** Keep the cyber GUI and show IDLE between movements, a card-filling verdict followed
by measured statistics, a startup splash, and clickable consent choices.

**Input → output:** Runner state and computed clues → the shared OpenCV window. A recording
still saves its separate task segments only on X/Stop.

**Signature (don't change):** `render`, `buttons`, `hit`, `run_window`, `score_try`,
`Session.save_try`, and the JSON/CSV formats.

**Files you may change:** `app/screen.py`, `app/demo.py`, `app/ui.py`,
`scripts/preview_cyber_ui.py`, GUI/gesture behaviour tests in `tests/`, and this card.

**Steps:**
1. Separate the activity panel from recording status and clear stale evaluation while IDLE.
2. Retain computed clues in presentation results and queue verdict → statistics → sidebar.
3. Show a skippable splash once per window and replace the consent textbox with choices.
4. Test with synthetic poses, render previews, and run repository checks.

**Done when:** All four verdicts fit the card; duration, confidence and task-specific clues
appear afterward; cards queue without blocking capture; consent works with mouse/keyboard;
testing mode shows no scores; X/Stop still writes one record per completed segment.

**Watch out:** Two visible feet do not mean inactivity. A jump and a brief touch-down must
remain part of the current bout. Existing local changes must be preserved. No child data.

**Tests:** GUI and gesture behaviour tests, full pytest, Ruff, fake pipeline, and synthetic
preview inspection. Timing defaults are design guesses: splash 2 s; card opening 0.6 s,
verdict 1 s, crossfade 0.2 s, statistics 1.7 s, flight 0.5 s, number reveal 0.45 s.

**Evidence, 2026-11-29, macOS, repository Python 3.12:**

- `.venv/bin/ruff check .`: all checks passed. `.venv/bin/ruff format --check .`:
  154 files already formatted. `git diff --check`: passed.
- `.venv/bin/python -m pytest -o addopts='' -q
  --junitxml=/tmp/gross_motor_result_flow_tests_20261129.xml`: **383 passed, 2 skipped**
  in 56.83 s. The report records 385 tests, zero failures and zero errors.
- Behaviour tests cover all four verdicts, later task-specific statistics, confidence from the
  scoring model, absent versus zero wobble, queued results, stream-time jumps, late results,
  deferred summaries, clearing on a new recording, IDLE during recording, grounded frames
  inside a bout, mouse/keyboard consent, splash timeout/skip, and Next child.
- The gesture pipeline test saves three separate synthetic tasks on X and verifies that the
  presentation clues equal the saved JSON clues. Presentation results do not retain raw bouts.
- `.venv/bin/python -m app.main --fake
  --out /tmp/gross_motor_result_flow_fake_20261129`: one synthetic JSON and one log row saved.
- The preview script rendered **79 PNGs each** at 1512×982 and 1280×720 in
  `runs/result_flow_preview_2026-11-29/` and `runs/result_flow_preview_1280_2026-11-29/`.
  Visually checked splash, consent selection, large Perfect/Bad/teacher-check labels,
  statistics, sidebar landing, summary, and score-free testing mode.
- `runs/result_flow_preview_2026-11-29/result_flow.gif`: 56 synthetic frames show the full
  opening → verdict → statistics → sidebar animation.
- Window interactions were tested with mocked OpenCV window calls; a live webcam check on
  the target Mac/Windows laptop remains a manual verification step. No child data was used.
