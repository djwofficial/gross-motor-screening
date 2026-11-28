# Task card: Daryn, 2026-11-29: Stop confirmation, consent views, and support-leg labels

Requested by Daryn on 2026-11-29. No GitHub issue is assigned.

**Goal:** Confirm keyboard/button Stop with Y/N, show the support leg throughout the score
GUI, enlarge the meter and card header, lighten the card background, and enforce consent views.

**Input → output:** Controller actions, consent level, and live/saved task and support leg →
the shared GUI. Capture continues during the Stop dialog. Y ends at confirmation; N/Esc resumes.

**Signature (don't change):** `render`, `buttons`, `hit`, `run_window`, `predict_task`,
`score_try`, `Session.save_try`, and JSON/CSV formats.

**Files you may change:** `app/ui.py`, `app/screen.py`, `app/demo.py`, GUI/gesture behaviour
tests in `tests/`, `scripts/preview_cyber_ui.py`, and this card.

**Steps:**
1. Add a Stop-request flag without changing Controller states; X and automatic end stay direct.
2. Propagate support leg into live results and use it in the panel, result, sidebar and summary.
3. Make the card header horizontal and larger, enlarge meter labels, and lighten card fills.
4. Apply consent view limits in one rendering decision and verify with synthetic data.

**Done when:** Space/click Stop needs Y, N does not change child or split capture, labels use
anatomical support L/R regardless of display mirroring, level 1 is neutral, level 2 cannot show
camera, and level 3 keeps the requested view with video still requiring V.

**Watch out:** Task 3 has no single-leg label. Task/model confidence is not leg confidence.
Keep score-free testing mode and existing local changes. Use no child data.

**Tests:** Controller and real synthetic Runner flows, consent rendering/video checks, all
task/leg labels, full pytest, Ruff, fake pipeline, and previews at 1280×720 and 1512×982.
Design defaults (guesses): meter 34/20, header 30/22, result fill opacity 0.60, inner panels 0.18.

**Evidence, 2026-11-29, macOS, repository Python 3.12:**

- `.venv/bin/python -m pytest -o addopts='' -q
  --junitxml=/tmp/gross_motor_stop_consent_legs_tests_20261129.xml`:
  **419 passed, 2 skipped** in 65.20 s. All contract tests remain unchanged.
- The new behaviour suite has 36 passing cases. It checks capture continuity and a single
  save in manual/auto/gesture mode, Y/N mouse clicks, Esc, ignored accidental keys, natural
  X/automatic end, consent limits on actual camera/skeleton drawing, recorded consent,
  labels throughout live/card/sidebar/summary, mirror independence, and support-leg inference
  for pinned tasks with operator override in all three modes.
- Existing video tests still verify that level 3 plus V writes a playable video, levels 1–2
  cannot write video, and video errors do not lose points. Existing crash-safety and
  score-free testing-mode tests also pass with the explicit Y step.
- `.venv/bin/ruff check .`: clean. `.venv/bin/ruff format --check .`: 157 files already
  formatted. `git diff --check`: passed.
- `.venv/bin/python -m app.main --fake
  --out /tmp/gross_motor_stop_consent_legs_fake_20261129`: one synthetic JSON and one log row.
- The preview script rendered **104 PNGs each** at 1512×982 and 1280×720 in
  `runs/stop_consent_legs_2026-11-29/` and `runs/stop_consent_legs_1280_2026-11-29/`.
  Visually checked the horizontal left/right header, enlarged meter, transparent result
  and statistics panels, long teacher-check verdict, summary, Stop dialog, and consent views.
- `runs/stop_consent_legs_2026-11-29/revision_preview.gif` shows the result transition,
  the Stop confirmation, and N continuing the same recording, using synthetic data.
- No live webcam or Windows hardware check was performed; window interaction tests use
  mocked OpenCV window calls or synthetic frame input. No child data was used.
