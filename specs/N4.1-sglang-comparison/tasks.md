# N4.1 tasks

1. [done 2026-12-10] `node_start.py N4.1 --mark-building`; spec, criteria, tasks, RUN-STATE.
2. [done 2026-12-10] Read SGLang at tag v1.0.0 (release notes v0.5.17 to v1.0.0) for T4 (sm75) support per precision and feature; findings with files in spec.md.
3. [done 2026-12-10] Owner decisions OD-1 to OD-12 with options and recommendations in spec.md; draft prereg amendment 3 (docs/prereg-n41-draft.md, every slot `OWNER TO SET`); GPU-hour estimate per option from N3.1's measured minutes (`ibench.n41.estimate`).
4. [done 2026-12-10, first slice] Tests first, then code: the SGLang launch command and its reserved flags (`ibench.server`), `ibench bench --engine sglang`, the N4.1 prereg guard (`ibench.prereg.n41_prereg_unfilled`), the refusal of every measured SGLang run until the N4.1 plan exists.
5. [owner] Answer OD-1 to OD-12. A paid L4 (OD-1 b or c, OD-12) needs its own go each time.
6. [builder, after 5] Fill amendment 3 into docs/prereg.md; the N4.1 plan (`src/ibench/sweeps/n41.yaml`) with an `engine` key, built on `ibench.sweep` (blocks, sessions, manifests, notebooks), SGLang's speculative config if OD-6 keeps it; `ibench land-sweep` and `ibench sweep report` for engine sglang; the engine-comparison table against results/n31-*; break check (harness/mutate_n31.py extended); gates.
7. [builder, after 5, if OD-2 a] The T4 start check notebook (no timed runs), run on Kaggle, its log committed; amendment 3 and the plan adjusted to what started, before any measured run.
8. [review] Pre-run review of the tagged notebooks (L-9).
9. [owner] Run the sessions on Kaggle; hand back each zip.
10. [builder] Land each session, compute-log rows, report, converge, verifier.
