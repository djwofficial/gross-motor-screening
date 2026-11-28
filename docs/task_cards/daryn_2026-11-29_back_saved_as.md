# Task card: Daryn, 2026-11-29: Back and live SAVED AS preview

**Goal:** Reopen child details for editing; keep the main webcam for every consent level and
show the level 1/2 output format live in a lower-left SAVED AS panel.

**Input → output:** Existing child details → prefilled setup; current BODY_25 pose → live
points-only or stick preview. Export follows consent: 1 points, 2 stick, 3 camera allowed.

**Signature:** Preserve public GUI and Session signatures and JSON/CSV columns.

**Files you may change:** `app/ui.py`, `app/screen.py`, `app/session.py`, related behaviour
tests, `scripts/preview_cyber_ui.py`, and this card. Preserve concurrent output-bundle work.

**Steps:** Add B/Back in readiness and idle; preserve saved records when correcting details;
separate main view from output preview; enforce consent in bundle exports; verify synthetic UI.

**Done when:** Back preloads all three fields and cannot interrupt an open try; the webcam
is visible for all confirmed levels; level 1 preview has points without bones; level 2 shows
stick without camera; low-consent exports never write raw/UI camera clips, even with force_videos.

**Watch out:** SAVED AS describes the live output format, not confirmation of a completed
save. The main camera is mirrored for display only. Output previews follow unmirrored saved
coordinates. Never retroactively rename or rewrite already saved child data.

**Tests:** Back/edit flows; camera plus independent output preview; missing/moving poses;
all consent exports including forced exports; existing Stop/saving tests; full pytest, Ruff,
fake pipeline and previews. Panel sizes are presentation guesses.

**Evidence, 2026-11-29, macOS, repository Python 3.12:**

- `.venv/bin/python -m pytest -o addopts='' -q
  --junitxml=/tmp/gross_motor_back_saved_as_tests_20261129.xml`: **436 passed, 2 skipped**
  in 79.90 s. A focused Back/output-bundle/screen/Stop run also passed (60 tests).
- Tests cover prefilled editing from readiness/idle/ready, applying all three corrected
  fields, blocking edits during open tries, preserving saved JSON bytes, and blank Next child.
- Preview tests verify live pose changes, no raw-camera pixels in the output preview, points
  without bones for level 1, stick for level 2, no inset for level 3, and missing-pose handling.
- Bundle tests cover levels 1/2/3 and unset consent with real synthetic camera frames plus
  `force_videos=True`: level 1/unset write no MP4, level 2 writes only stick.mp4, and level 3
  retains raw/ui/stick output. Low-consent camera frames are not retained in the frame log.
- Ruff lint/format checks and `git diff --check` pass. The fake CLI pipeline writes one
  synthetic JSON and one log row under `/tmp/gross_motor_back_saved_as_fake_20261129`.
- Rendered 107 synthetic PNGs at each of 1512×982 and 1280×720 in
  `runs/back_saved_as_2026-11-29/` and `runs/back_saved_as_1280_2026-11-29/`. Visually checked
  camera plus points/stick inset, the meter above the inset, and the prefilled Edit child form.
- `runs/back_saved_as_2026-11-29/saved_as_preview.gif` shows moving points/stick previews
  followed by Back opening the edit form. No child data or live webcam was used.
