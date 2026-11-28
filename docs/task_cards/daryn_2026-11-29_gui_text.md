# Task card: Daryn, 2026-11-29: remove GUI disclaimer text

Requested by Daryn on 2026-11-29. There is no GitHub issue for this change.

**Goal:** Remove "Screening aid" and "Reference only, not a diagnosis" text from the GUI, saved-tries dashboard, auxiliary FPS window, and application command help.

**Input and output:** The Runner state produces the shared GUI with a shorter window title and no disclaimer text.

**Signature:** Keep `render`, `buttons`, `hit`, and `run_window` unchanged.

**Files you may change:** `app/screen.py`, `app/main.py`, `app/demo.py`, `app/ui.py`, `dashboard/page.html`, `live/measure_video_fps.py`, `tests/test_app_screen.py`, `tests/test_app_cyber_hud.py`, and this card. Daryn requested the additional dashboard and GUI text cleanup on 2026-11-29.

**Steps:**

1. Remove the disclaimer from the window title, header, attempt sidebar, and recording summary.
2. Update the existing display assertions.
3. Run the repository checks and render previews with synthetic data.

**Done when:** Both GUI modes omit the disclaimer, previews render, and the repository checks pass.

**Watch out:** Testing mode must continue to hide scores. Use synthetic data for previews.

**Tests:** Run `ruff format .`, `ruff check .`, `pytest`, and `python -m app.main --fake` with the repository virtual environment.

**Evidence, 2026-11-29, macOS, repository Python 3.12:**

- `.venv/bin/ruff format .`: 152 files unchanged. `.venv/bin/ruff check .`: all checks passed.
- `.venv/bin/pytest`: 367 passed, 2 skipped in 44.41 seconds.
- `.venv/bin/python -m app.main --fake --out runs/gui_text_fake_2026-11-29`: one synthetic try and one log row saved.
- `.venv/bin/python scripts/preview_cyber_ui.py --out runs/ui_preview_2026-11-29 --size 1512x982`: 60 previews rendered.
- Visually checked `09_sidebar_flash.png`, `10_summary.png`, and `t_05_detect_settled.png` in that preview folder. The header, sidebar, and summary omit the disclaimer. Testing mode hides scores.
- GitHub issue #10 remains open because its live laptop check is still pending.

**Follow-up evidence, 2026-11-29: dashboard and remaining window/help text**

- Removed the dashboard header disclaimer and its unused `.note` style, the FPS measurement window subtitle, and the disclaimer in `app.main`, `app.ui`, and `app.demo` command help.
- Parsed visible dashboard HTML text, inspected runtime string literals in the GUI entry points and FPS window, and ran `--help` for `app.main`, `app.ui`, `app.demo`, and `dashboard`: no screening-aid, reference-only, or diagnosis wording remains in these displays.
- `.venv/bin/ruff format --check .`: 152 files already formatted. `.venv/bin/ruff check .`: all checks passed.
- `.venv/bin/pytest`: 367 passed, 2 skipped in 54.96 seconds.
- `.venv/bin/python -m app.main --fake --out /tmp/gross_motor_gui_text_check_20261129`: one synthetic try and one log row saved.
- `git diff --check`: passed. GitHub issue lookup was unavailable because this session could not connect to api.github.com.
