# Task card: Daryn, 2026-11-29: export the actual live UI

**Goal:** Replace the separate header/footer UI-video renderer with the shared live renderer.
New GUI recordings must export the actual images sent to the window, including the live
task/leg panel, meter, buttons and overlays shown during each task segment. Include the result
card as it is displayed and preserve earlier gesture attempts through long sessions.

**Cause:** `app.session.render_ui_video` previously drew a separate OpenCV banner layout.

**Files:** `app/ui.py`, `app/screen.py`, `app/session.py`, related behaviour tests, and this card.

**Interfaces:** Preserve existing GUI/Session signatures; allow an optional captured-UI
frame argument on the bundle exporter. Keep JSON/CSV columns and consent rules unchanged.

**Steps:** Capture displayed composites with wall/stream timestamps; retain compressed
snapshots rather than uncompressed full-screen copies; align them to each saved try; encode
without adding another mirror or overlay. Use the shared GUI renderer for offline exports
that have no live capture, with scores enabled only for the demo. Retain each gesture attempt's
movement frames when it closes. Join those frames to the displayed verdict, stats and sidebar
frames, trimming the wait between the movement and its card. Save points immediately and send
the bundle to the writer when the card lands or the operator leaves the presentation.

**Done when:** Encoder input from live capture matches displayed UI content; playback timing
uses captured UI timestamps; long gesture sessions keep early clips; the result tail belongs to
the right attempt. Offline rendering uses the shared layout and follows score visibility. Consent
1/2 never capture or export camera UI video. Existing raw/stick exports and point saving work.

**Watch out:** Old clips do not contain their original live UI history. Never inspect real
children's output through AI tools; reproduce and verify with synthetic data only.

**Evidence (synthetic data only):**

- `tests/test_live_ui_export.py` covers the same composite reaching display and capture,
  window resolution, orientation, playback timing, the final snapshot, per-task selection,
  compressed retention, actual save/export without reconstruction, shared-renderer replay,
  and consent 1/2 restrictions (13 cases).
- A synthetic gesture recording with a 95-second gap between attempts exports both clips.
  Next child flushes the visible portion of the first result card and clears the live buffer
  before consent 1 is confirmed. Background output retains the two correct clips.
- Manual and gesture integration tests compare decoded output to the actual rendered verdict,
  statistics and sidebar frames. JSON exists before the video is finalized. Separate tests cover
  score visibility in reconstructed UI and concurrent live/replay canvas drawing.
- `/tmp/verify_gross_motor_live_ui_export_20261129.py` generated a real bundle through
  `DemoRunner`, using `FakePoseStream` and a generated room. The exported `ui.mp4` is
  1512×982 at 30 fps (106 frames). Its final decoded frame has mean absolute pixel
  difference 3.32/255 against the displayed composite after JPEG/MP4 compression.
- Visually compared `runs/live_ui_export_2026-11-29/live_reference.png` with
  `runs/live_ui_export_2026-11-29/exported_ui.png`: task/leg, meter, buttons, orientation,
  and final recording time agree. The bundle is
  `runs/live_ui_export_2026-11-29/SYNTH01_task1_try2_R/`; measured results are in
  `runs/live_ui_export_2026-11-29/verification.json`.
- `.venv/bin/ruff check .`, `.venv/bin/ruff format --check .`, and `git diff --check` pass.
- `.venv/bin/python -m app.main --fake --out
  /tmp/gross_motor_ui_result_export_fake_20261129` saved one synthetic try and its log.
- `runs/demo_f2fysiuo/SYNTH01_task1_try1_R/ui.mp4` contains synthetic movement followed by
  the displayed verdict, stats and sidebar, at 1280×720 and 30 fps (203 frames, 6.77 seconds).
  The final decoded frame differs from the displayed sidebar composite by a mean absolute
  pixel difference of 3.70/255.
- `.venv/bin/python -m pytest -o addopts='' -q
  --junitxml=/tmp/gross_motor_ui_result_export_tests_20261129.xml`: 455 passed,
  2 skipped in 76.78 seconds.

**Limits:** Verification used synthetic data and did not require a physical webcam. Existing
MP4 files are not rewritten. If the operator hides the UI or leaves the presentation early, the
video contains only the result frames that actually appeared. Reconstructed video cannot recover
historical animations or interactions that were never recorded. Raw camera retention is separate
from the gesture UI clips and still uses a rolling buffer.
