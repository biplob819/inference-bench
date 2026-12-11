# N4.1 tasks

1. [done 2026-12-10] `node_start.py N4.1 --mark-building`; spec, criteria, tasks, RUN-STATE.
2. [done 2026-12-10] Read SGLang at tag v1.0.0 (release notes v0.5.17 to v1.0.0) for T4 (sm75) support per precision and feature; findings with files in spec.md.
3. [done 2026-12-10] Owner decisions OD-1 to OD-12 with options and recommendations in spec.md; draft prereg amendment 3 (docs/prereg-n41-draft.md, every slot `OWNER TO SET`); GPU-hour estimate per option from N3.1's measured minutes (`ibench.n41.estimate`).
4. [done 2026-12-10, first slice] Tests first, then code: the SGLang launch command and its reserved flags (`ibench.server`), `ibench bench --engine sglang`, the N4.1 prereg guard (`ibench.prereg.n41_prereg_unfilled`), the refusal of every measured SGLang run until the N4.1 plan exists.
5. [done 2026-12-10, D-16] Owner: answer OD-1 to OD-12 ("Accept all (Recommended)"; start check "This week, when a slot frees (Recommended)"). A paid L4 (OD-1 b or c, OD-12) would need its own go each time; none is planned.
6. [done 2026-12-11, D-19, except the report and the break check] Fill amendment 3 into docs/prereg.md; the N4.1 plan (`src/ibench/sweeps/n41.yaml`) with an `engine` key, built on `ibench.sweep` (blocks, sessions, manifests, notebooks), SGLang's speculative config if OD-6 keeps it; `ibench land-sweep` and `ibench sweep report` for engine sglang; the engine-comparison table against results/n31-*; break check (harness/mutate_n31.py extended); gates.
7. [done 2026-12-11: s1 0 of 6 on the libcuda link (L-18); s2 6 of 6; OD-6 a, D-19] The T4 start check notebook (no timed runs): notebooks/kaggle/n41/n41_start_check.ipynb, `ibench start-check`, tests/test_n41_start_check.py. v0.4.0 ran as session s1 (results/n41-start-check/s1). v0.4.1 links libcuda and takes the review's minors, worst case 3.08 h. Next: pre-run review and tag v0.4.1 (orchestrator), session s2 this week, landed in results/n41-start-check/s2 and logged; amendment 3 and the plan written from what started, before any measured run.
8. [review] Pre-run review of the tagged notebooks (L-9).
9. [running since 2026-12-10: s1 landed; s2 running] Run the sessions on Kaggle; hand back each zip.
10. [builder] Land each session, compute-log rows, report, converge, verifier.
6b. [done 2026-12-11] Break check (harness/mutate_n41.py, 86 of 86); `ibench sweep report --plan n41` and the engine-comparison table against results/n31-* (results/n41-report/).
6c. [done 2026-12-11, D-19.8] Pre-run review of cebcda7: NOT READY (B1); B1, S1, S2 and the minors fixed tests first; amendment 3 restated; re-review next.
