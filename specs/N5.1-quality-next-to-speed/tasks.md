# N5.1 tasks

1. [builder] `node_start.py N5.1 --mark-building`; spec, criteria, tasks, RUN-STATE.
2. [builder] EvalKit pin (`ibench[quality]`, dev group, uv.lock); DATA_CARD row for PubMedQA PQA-L with the licence read at the source.
3. [builder] Tests first, then `ibench.quality` (prompts, explicit sampling, records, scoring with EvalKit, paired difference, verdict rules) and `ibench quality run|score`.
4. [builder] OD-1 to OD-11 in spec.md; the plan (`src/ibench/evals/n51.yaml`) with owner slots `OWNER TO SET` and the proposal; the draft amendment (docs/prereg-n51-draft.md); the N5.1 prereg guard; the estimate and sessions from N3.1's measured minutes; `ibench quality budget`.
5. [builder] Session notebooks (draft, from the proposal), a CPU run of them end to end; `ibench quality land`; `ibench quality report` (quality next to N3.1's speed); the IB-05 proof cell.
6. [builder] Break check (harness/mutate_n51.py), single key per refusal set (L-11); gates.
7. [owner] Answer OD-1 to OD-11.
8. [builder] Write the amendment into docs/prereg.md from the answers; fill the plan's owner slots and its prereg pin; re-render the notebooks; tag named, not created.
9. [review] Pre-run review of the tagged notebooks (L-9).
10. [owner] Run the sessions on Kaggle as the quota allows; hand back each zip.
11. [builder] Land each session, compute-log rows, report, converge, verifier.
