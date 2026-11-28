# Feature: Desktop output bundle + Hide UI button / H key shortcut

- [x] 1. Trace the affected subsystem (`app/ui.py`, `app/screen.py`, `tests/test_app_screen.py`).
- [x] 2. `architect` for the shape (`Controller.hide_ui` boolean state + `_ui_hidden(c)` predicate in `app/screen.py`).
- [x] 3. Write the throughput checkpoint as four todo items:
  - **Blocking first steps.** Verified all existing button and keyboard tests in `tests/test_app_screen.py` and `tests/test_app_demo_auto.py`.
  - **Independent workstreams.** `n/a: tightly coupled Controller key handler in app/ui.py and HUD render/buttons in app/screen.py.`
  - **Shared mutable state.** `Controller.hide_ui` is owned solely by `Controller` on the main GUI thread and read by `app/screen.py`.
  - **Smallest safe decomposition.** Single subagent owner for `app/ui.py`, `app/screen.py`, and tests.
- [x] 4. Delegate code-writing to a subagent using your configured feature model.
- [x] 5. Verify on the matching surface.
- [x] 6. Rebase into small, ordered commits. Stack follow-ups. (`skip: user has uncommitted local UI changes in working tree; do not commit or rebase unless asked`)
- [x] 7. If the design is contested, `interrogate` before shipping. (`skip: design settled with user via /grill-me`)
- [x] 8. Run **Opening a PR**. (`skip: local workspace change; no PR requested yet`)
