# N3.1 tasks

1. [done] Spec, criteria, tasks, RUN-STATE; dated sources for each T4 and vLLM 0.34 claim; open owner decisions OD-1 to OD-10.
2. [done; notebook, land-sweep and report tests written after their modules, see RUN-STATE] Tests first (CPU, mock engine): plan and grid expansion, estimates and session packing, per-session manifests, TP=2 / prefix-cache / quantisation / speculative-config plumbing with a run.json fixture per field, the N3.1 prereg guard, per-session notebooks, `ibench land-sweep`, `ibench sweep report`.
3. [done] Code: `ibench.sweep`, `ibench.sweep_notebook`, `ibench.sweep_land`, `ibench.sweep_report`; bench and server plumbing; ibench 0.3.0 (additive run.json field `speculative_config`).
4. [done: 224 of 224 caught at 26b6b6a] Single-key mutation check of every new refusal and guard (harness/mutate_n31.py, committed, reproducible).
5. [todo] Gates: tests, ruff, node_converge N3.1.
6. [owner] Answer OD-1 to OD-10; fill prereg amendment 2 (docs/prereg-n31-draft.md -> docs/prereg.md).
7. [builder, after 6] Fill the plan, re-render the notebooks with the prereg sha256, pre-run review (L-9), then the owner's go for the push and the tag.
8. [owner] Run each session's notebook on Kaggle (free tier), hand back each zip.
9. [builder] `ibench land-sweep` each zip, compute-log rows, `ibench sweep report`, converge, verifier.
