# N5.1 run state

**Now:** ready for the pre-run review (2026-12-11). The owner answered OD-1 to OD-11 "Accept all (Recommended)"
(D-21). The plan's owner slots hold those answers; amendment 4 is in docs/prereg.md (sha256 through it
541a6a31a4bf852debb63839cb54f77844731549e09a995b04c599dffbdf76e3, pinned in the plan; N3.1's and N4.1's pins through
their own amendments unchanged); the draft is removed; ibench is 0.6.0 and the two session notebooks
(notebooks/kaggle/n51/n51_s1, n51_s2) are rendered from the owner's answers and pinned to tag **v0.6.0** (not created
here). Every committed configuration passes `ibench quality run`'s guard under the committed prereg. Before the bump,
N4.1's finished start check was pinned to v0.4.1 (6753c78) and N4.1's plan tests were made to hash the prereg
through amendment 3 (261ed93, with s7/s8 pinned to v0.5.1 and D-19.9's post-s3 hours), both on the orchestrator's
call, so every notebook `--check` and the suite stay green; the N2.1 fixture zips are regenerated for 0.6.0. Next: the pre-run
review (L-9), the tag, then the sessions as the quota allows (after N4.1's). IB-05 is building; its contract proof
skips until sessions land.

## The sessions (the owner's answers, D-21: OD-2 a, OD-4 a, OD-5 a, OD-9 a, OD-11 a)
`uv run ibench quality budget` (estimates from N3.1's measured minutes and tokens/s on the same T4s;
expected = measured fetch, engine start and the eval at 150 output tokens, x 1.5; worst case = every step at its full
budget, the eval at the 512-token cap, capped at Kaggle's 9 h).

| Session | Configurations | Expected (GPU h) | Worst case (GPU h) |
| --- | --- | --- | --- |
| s1 | 0.5B and 1.5B: fp16 (2 passes), AWQ int4, GPTQ int4, GPTQ int8, each on one T4 (8) | 1.31 | 6.40 |
| s2 | 7B: fp16 on TP 2 (2 passes), AWQ int4, GPTQ int4, GPTQ int8 on one T4 (4) | 1.97 | 7.11 |
| Total | 12 configurations, 1,000 PQA-L questions each, 15 passes | 3.28 | 13.51 |

Procedure before each session (D-14's rule; amendment 4's Kaggle-hours slot): land every finished session first; run
`ibench quality budget --session sN --running <sessions still running, in any repo>`; start only when `kaggle quota`
covers the session's worst case plus 0.5 h after the worst-case remainder of every session still running; s1 before
s2. **Orchestrator's reading of OD-11 (a), not the owner's words (2026-12-11):** "after N4.1's sessions still running"
means N5.1's s1 waits only for the N4.1 sessions that are running when it would start, not for all of N4.1's s4 to s8;
N4.1 sessions not yet started do not hold it back, and the quota rule above covers whatever runs beside it. Free tier;
no paid GPU; no API key.

## Owner decisions (answered 2026-12-11, D-21)
"Accept all (Recommended)": option (a) of OD-1 to OD-11 (spec.md). Amendment 4 in docs/prereg.md holds them.

## Break check (L-2, L-11)
harness/mutate_n51.py: one break per key of every refusal set and per guard (240 breaks): the amendment's slots, the
plan's owner slots and decisions, the guard on a measured run, the wrapper's pin, sampling fields, scoring and verdict
rules, the run command, the notebook template, landing's session, run-record, record, command and log keys, the
budget and the report.

## Break check results
- Pass 1 (240 breaks): 215 caught, 25 survived. Tests added for 23 (base-prereg placeholders under the amendment, a
  placeholder nested in an owner slot, an unknown role a session places, a session id that is not sN, the 9 h cap, a
  block N3.1 never timed, EvalKit's dataset pin, non-number sampling values, record citations, the bootstrap's seed,
  a missing state, an engine-command value elsewhere on the line, pass counts and record passes, a malformed commit,
  zip members added as regular files so only their path is refused, a partial run left unscored, a failed fp16
  request, a configuration landed twice, the QUALITY schema in the report, the libcuda environment reaching every
  run). Two breaks were dropped as backstopped, with the reason in harness/mutate_n51.py: the loop's fetch
  short-circuit (config_step refuses a later step anyway) and state()'s "missing" case (no score means no
  difference, so the row is unjudged anyway).
- Pass 2 (238 breaks): 237 caught; B-config-isolated survived because its test's step pointed at a folder that does
  not exist off Kaggle; the test now points at a real folder.
- Pass 3 (238 breaks, at 81589a6): **238 caught**, 0 survived, 0 errors, 0 timeouts; baseline green (`python3 harness/mutate_n51.py --work <scratch>`).

## History
- 2026-12-11: node started (`node_start.py N5.1 --mark-building`); spec, criteria, tasks.
- 2026-12-11: EvalKit pinned; PubMedQA PQA-L licence (MIT) read at the Hugging Face dataset card and the GitHub repo
  and recorded in DATA_CARD.md; the wrapper, the plan and guard, the run command, the notebooks and their CPU run,
  landing, report, budget; D-20.
- 2026-12-11: commit 28d8c3c went in while one landing test was failing on some runs (it picked the first labelled
  record, and records land in completion order, so a flip from wrong to wrong left the score unchanged). Found on the
  re-run before any review; fixed in 0a19e3f (it now flips a right answer). The test runs were piped through `tail`,
  which hid pytest's exit code; later runs print it.
- 2026-12-11: commit 3aed7a5 staged the whole tests/ folder and took in two uncommitted N4.1 test edits
  (tests/test_n31_report.py, tests/test_n41_report.py); left as it is, as the coordinator asked, and recorded in
  N4.1's RUN-STATE. From then on only explicit N5.1 paths are staged, after `git status`.
- 2026-12-11: N4.1's uncommitted work bumps ibench to 0.5.1. The draft notebooks now take `IBENCH_VERSION` from the
  plan's tag (v0.6.0 -> 0.6.0), not from this checkout's version, so they do not drift with N4.1's bumps; a notebook
  rendered from the owner's answers still refuses unless the tag is `v{__version__}` (D-20.8).
- 2026-12-11: the owner answered OD-1 to OD-11, "Accept all (Recommended)" (D-21). On the orchestrator's call, first an
  N4.1 record fix (6753c78): the finished start check pinned to v0.4.1, its notebook byte for byte that tag's. Then the
  plan's owner slots, amendment 4 (`ibench quality prereg --append`; the Kaggle-hours slot now also states the session
  order and the wait for N4.1, as OD-11 a says), the pin, the draft removed, ibench 0.6.0, the notebooks re-rendered
  from the owner's answers; the safety proof is now `test_a_filled_plan_is_refused_while_the_n51_prereg_is_unfilled`.
- 2026-12-11: pre-run review of 23e3a6c: READY, with four fixes, made tests first:
  (1) 23e3a6c had dropped six tests from tests/test_n51_plan.py (cut with the test it replaced), so seven breaks
  survived; the tests are restored unchanged, and `test_an_owner_notebook_needs_the_plans_tag_to_be_this_ibench` now
  renders with other tags and must refuse them (it had passed vacuously once the tag equalled the version).
  (2) setup checks the clone's docs/prereg.md, hashed through amendment 4, against the plan's pin (`PREREG_SHA256`), as
  N3.1 and N4.1 check theirs, so a moved tag stops at setup, recorded; the notebooks are re-rendered (no tag yet).
  (3) the report counts failed requests over every pass of a configuration, the second fp16 pass included; an fp16 row
  with any is unjudged, not the reference, and so are its model's quantised rows. Amendment 4's Unjudged slot ("a
  configuration with any failed request, or that stopped early, or whose fp16 did, is unjudged") already covers pass 1,
  so the amendment is unchanged. Early stops follow the amendment's wording: a run that stops early in any pass has no
  score, so a second fp16 pass that stops early drops the first pass's score too.
  (4) the session order: the orchestrator's reading of OD-11 (a), in the procedure above.
