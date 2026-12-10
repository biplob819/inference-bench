# N3.1 tasks

1. [done] Spec, criteria, tasks, RUN-STATE; dated sources for each T4 and vLLM 0.34 claim; open owner decisions OD-1 to OD-10.
2. [done; notebook, land-sweep and report tests written after their modules, see RUN-STATE] Tests first (CPU, mock engine): plan and grid expansion, estimates and session packing, per-session manifests, TP=2 / prefix-cache / quantisation / speculative-config plumbing with a run.json fixture per field, the N3.1 prereg guard, per-session notebooks, `ibench land-sweep`, `ibench sweep report`.
3. [done] Code: `ibench.sweep`, `ibench.sweep_notebook`, `ibench.sweep_land`, `ibench.sweep_report`; bench and server plumbing; ibench 0.3.0 (additive run.json field `speculative_config`).
4. [done: 224 of 224 caught at 26b6b6a; after D-10, 237 of 237 at 3412664] Single-key mutation check of every new refusal and guard (harness/mutate_n31.py, committed, reproducible).
5. [done] Gates: tests, ruff, node_converge N3.1 (again after 6 and 7; lines in RUN-STATE).
6. [done 2026-12-09, D-10] Owner: answer OD-1 to OD-10 (option (a) for each). Builder: fill prereg amendment 2 in docs/prereg.md from the plan (`ibench sweep prereg`), remove the draft.
7. [done] Builder, after 6: fill the plan, re-render the notebooks with the prereg sha256, create annotated tag v0.3.0 locally. The pre-run review (L-9) followed (7b); main and the tag were pushed after its READY re-check (7b).
7b. [done 2026-12-09, D-11] Fix the pre-run review of v0.3.0 (B1, M1, minors 1-3; minor 4 open), tests first, re-render, recreate the local tag. Re-check at ace837e READY; main and tag v0.3.0 pushed under the owner's standing go (D-12); its two procedure rules added to RUN-STATE (2a, 2b).
8. [done 2026-12-10, D-13, D-14] Run each session's notebook on Kaggle (free tier), hand back each zip.
9. [builder; done to the verifier] `ibench land-sweep` each zip, compute-log rows, `ibench sweep report`; precision and cell levers and the FAIL summary in the report (tests first); results section in RUN-STATE; IB-03 proof cell; converge.
10. [done 2026-12-10, D-17] Fresh verifier PASS (no blockers). The owner's D-9 answer recorded and disclosed; the verifier's minors closed tests first (decode ITL check and notes, D-13 and D-14 in the compute-log rows, report.md pinned to report.json); IB-03 green; converge.
