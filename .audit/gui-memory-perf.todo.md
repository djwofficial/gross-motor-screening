# Perf issue: GUI memory and render efficiency

1. [x] Capture a baseline trace via the matching driver skill. Vet the baseline, and each later number, with the **benchmark-checklist** skill.
2. [x] Trace the code to ground hypotheses. Don't claim a perf ceiling without running it first.
3. [x] Plan the fix from the trace. If it crosses a function boundary, `architect` first. Delegate implementation to a subagent using your configured perf-issue model (default in poteto-mode's Models section). Pick each subagent's reasoning level for the job, per the Subagents section. Review the diff. Capture a post-fix trace.
   Apply the **sequence-verifiable-units** principle skill, verifying each attempt before trying the next.
4. [x] Parse and compare the artifacts (JSON to sqlite, diff). "Inconclusive" or wrong-surface is not a pass. Flag it.
5. [x] skip: local uncommitted working tree; user has not asked to open a PR yet (Cite the measurement in the PR).
6. [x] skip: local uncommitted working tree; user has not asked to open a PR yet (Run **Opening a PR**).
