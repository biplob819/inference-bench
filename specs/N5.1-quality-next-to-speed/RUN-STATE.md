# N5.1 run state

**Now:** IB-05 is green (2026-12-12). Both sessions ran from tag v0.6.0 and are landed (results/n51-s1, n51-s2; 1.897
Kaggle GPU hours, free), all 12 configurations scored and published in results/n51-report/, pass or fail. A fresh
verifier passed N5.1 at 0ed7ff6: it recomputed every number in report.md independently, and the proof mutations failed
as they should. Its minors are closed (history, 2026-12-12, last entry). The one item still open is the low CI
download risk below, for the owner. Setup, for the record: the owner answered OD-1 to OD-11 "Accept all
(Recommended)" (D-21); amendment 4 is in docs/prereg.md (sha256 through it
541a6a31a4bf852debb63839cb54f77844731549e09a995b04c599dffbdf76e3, pinned in the plan); ibench 0.6.0; notebooks
notebooks/kaggle/n51/n51_s1 and n51_s2.

## Results (published as preregistered; both sessions landed)
Source: results/n51-report/report.md and report.json (`uv run ibench quality report`), and the records in
results/n51-s1/ and results/n51-s2/. Rule (amendment 4, docs/prereg.md, "Two-point rule"): on the point estimate, a quantised precision
is acceptable when its score is at least its model's fp16 score minus 2.0, the paired 95% interval published beside it.
The rule is one-sided as amendment 4 writes it: a score above fp16 is acceptable.
- **Session s1** (kernel biplob819/inference-bench-n51-s1, tag v0.6.0 at a2f8104, 01:16:00Z to 01:59:46Z on
  2026-12-12, session_hours **0.729**, $0, against 1.31 h expected and 6.40 h worst case). `kaggle kernels files`
  listed only n51_s1_results.zip (orchestrator, L-16). `ibench quality land --session s1`: PASS, all 8 configurations
  landed. Checked before calling it a pass, because it ran in about half the expected time: every configuration has
  1,000 records with 1,000 distinct questions (fp16 two passes each), every step exited 0, schema errors 1 to 48 per
  configuration, no failed request. The time was short because the answers were short: median 47 to 94 output tokens
  per answer, against the 150 the estimate assumed.
- **Label accuracy x 100, first pass, [95% CI], difference to fp16, verdict**:
  - 0.5B: fp16 10.8 [8.9, 12.7] (reference; it answered "maybe" to 990 of 1,000); awq-int4 53.8 [50.7, 56.9], +43.0,
    acceptable (it answered "yes" to 968); gptq-int4 10.2, -0.6, acceptable (48 schema errors); gptq-int8 10.9, +0.1,
    acceptable.
  - 1.5B: fp16 68.4 [65.5, 71.3] (reference); awq-int4 42.7, -25.7, **not acceptable**; gptq-int4 36.5, -31.9, **not
    acceptable**; gptq-int8 68.3, -0.1, acceptable.
  - Noise floor (two greedy passes of each fp16): 0.5B 0.0 (0 changed answers), 1.5B -0.1 (1 changed).
- The 0.5B fp16 answers almost every question "maybe", so the 0.5B differences say more about which label a
  checkpoint defaults to than about quantisation. The report says so next to the table, derived from the records (an
  fp16 reference that gives one label to 90% or more of the questions). Its AWQ is "acceptable" at +43.0 points under
  amendment 4's one-sided rule; the report's header now quotes that rule.
- **Session s2** (kernel biplob819/inference-bench-n51-s2, tag v0.6.0, pushed 03:03Z, 03:06:07Z to 04:16:13Z on
  2026-12-12, session_hours **1.168**, $0, against 1.97 h expected and 7.11 h worst case). `ibench quality land
  --session s2`: PASS, all 4 configurations landed. Checked before calling it a pass: each has 1,000 records with
  1,000 distinct questions (fp16 two passes), every fetch and run step exited 0 and completed, no failed request,
  schema errors 0 to 2; median 95 to 101 output tokens per answer. Run minutes: fp16 TP 2 21.55, AWQ 13.53, GPTQ int4
  13.63, GPTQ int8 16.58.
  - 7B: fp16 (TP 2) 45.3 [42.2, 48.4] (reference; "maybe" to 512 of 1,000); awq-int4 54.0 [50.9, 57.0], +8.7,
    acceptable; gptq-int4 35.9 [32.9, 38.9], -9.4, **not acceptable**; gptq-int8 45.4 [42.3, 48.4], +0.1, acceptable.
    Noise floor (fp16, two passes): 0.0 [-0.3, 0.3], 2 changed answers.
  - The 7B fp16 scores below the 1.5B fp16 (68.4). The data does not say why; nothing here explains it.
- **All 12 configurations landed**: reference 3, acceptable 6, not acceptable 3, not labelled 0, unjudged 0, not
  landed 0 (results/n51-report/). Kaggle hours: 0.729 + 1.168 = 1.897 h of the 13.51 h amendment 4 allows.
- **IB-05's criteria** (criteria.md), as of this landing: the sessions, the report and their compute-log rows are
  committed, and the contract test now sees every planned session (s1, s2, in order). The other criteria are the code
  and tests already reviewed. Read by the builder; IB-05 stays building until a fresh verifier passes it.

**Known open item (low; for the owner): CI downloads PQA-L.** IB-05's contract test scores the landed records against
the real 1,000 questions, which it loads through EvalKit's loader and cache (~/.cache/evalkit, or EVALKIT_CACHE). On
CI the cache is empty after each fresh `uv sync`, so every run downloads PQA-L from Hugging Face; an outage or a rate
limit there turns CI red with no code change. The test never passes without the data (it fails loudly and never
skips), and the data is never committed (criteria.md, spec.md, DATA_CARD.md). Two ways to close it, both the owner's
call:
- (a) A CI cache step for ~/.cache/evalkit keyed on EvalKit's pinned sha256: a hit never downloads, a miss (first run,
  or after GitHub evicts a cache unused for 7 days) downloads once. It loosens W0.1's CI guard
  (tests/test_w01_harness.py: an exact step list, no `with:` inputs) to allow that one step.
- (b) A committed, byte-identical copy as a test fixture, verified against the same sha256: CI never downloads. It
  amends criteria.md line 7, spec.md line 68 and DATA_CARD.md ("never committed"), and needs PQA-L's MIT notice
  committed beside the copy.
A first draft of the review fixes took (b) without the owner; its review found it NOT READY for those reasons, and the
draft was replaced before any push, so the copy never entered the repo's history.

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
- 2026-12-12: session s1 (from v0.6.0, COMPLETE 01:59Z; session_hours 0.729) landed with `ibench quality land
  --session s1` (PASS; landed by the N4.1 builder on the orchestrator's request); compute-log row pasted from the tool;
  `ibench quality report` written to results/n51-report/. With a session landed, IB-05's contract test ran instead of
  skipping and failed twice, both in the test, not the code: it required every planned session as soon as one had
  landed (it now requires the landed sessions to be the first of the plan's order, none skipped, and every session
  once IB-05 is green), and it rebuilt the report while the module's `landed` fixture still had the 12-question
  stand-in in place of PQA-L (it now pins the real loader). N4.1's s5 and voice-rag's N3.1 were running and are not
  counted as landed.
- 2026-12-12: three findings of an independent review of 10c7e60, 6bded92 and 33b271c, fixed tests first (4 new
  tests failed before the code; log: the builder's scratch folder, n51review-red.txt). (1) The report's header said
  "within 2 points of its model's fp16 (the base prereg)"; it now quotes amendment 4's one-sided rule ("at least its
  model's fp16 score minus 2 points ... on the point estimate"), so the +43.0 "acceptable" row agrees with it. (2) The
  report builder notes, once and next to the table, any fp16 reference whose first pass gives one label to 90% or more
  of the questions (small-fp16-tp1: "maybe" to 990 of 1000), from the records; no verdict changes (a test pins all
  twelve). (3) The CI download risk: see "Known open item" above (a committed copy was drafted and dropped before
  any push). Also: the contract test now compares each session's logged hours with its session.json. The report rebuilt
  with `ibench quality report`.
- 2026-12-12: the review of that first draft was NOT READY on its committed PQA-L copy (no MIT notice beside it; it broke
  criteria.md line 7 and spec.md line 68, "never committed", which needs the owner). Fixed before any push, tests first
  (1 new test failed before the change): the copy is removed and DATA_CARD.md is as at 33b271c; the contract test loads
  PQA-L through EvalKit's cache and fails, never skips, without the 1,000 questions; the CI download risk is the known
  open item above, with both options. The header fix, the one-label note and the hours check stay. The hours check
  compares numbers (n51_land writes str(float), so "2.0" against 2 no longer fails a correct log); the note test now
  proves the note changes no verdict (the same records with the note switched off give the same verdicts and reasons).
- 2026-12-12: session s2 (from v0.6.0, pushed 03:03Z, COMPLETE by 04:16Z; session_hours 1.168) landed with `ibench
  quality land --session s2` (PASS; landed by the N4.1 builder on the orchestrator's request); compute-log row pasted
  from the tool; `ibench quality report` rebuilt (all 12 configurations landed). N4.1's s6 and s7 were running on
  Kaggle and are not counted.
- 2026-12-12: a fresh verifier PASSED N5.1 / IB-05 at 0ed7ff6 (every report.md number recomputed independently; the
  proof mutations failed as they should). Its minors, closed tests first (4 new tests failed before the code; log: the
  builder's scratch folder, n51close-red.txt): (F1) report.md's speed columns now mark with a * each number whose
  N3.1 cell did not pass N3.1's spread rule (small-gptq-int8-tp1 c1, large-fp16-tp2 c1 and c64, and the x fp16
  ratios that use large-fp16-tp2 c64), with one line saying what it means and that the quality verdicts do not depend
  on speed; a test checks report.md is exactly what the report builds from the landed records now (the verifier's
  I2). (F2) this header brought up to date. (F3) docs/compute-log.md's s1 row said "TP=1 and TP=2 configurations";
  s1 ran only TP 1. Corrected, and `ibench quality land` now derives the TP sizes from the session's configurations
  (it had the text fixed); a test checks each row against its session. (I1) the logical proof also builds records
  where fp16's two passes differ and a quantised row sits 8.3 points below fp16, so a score from the wrong pass or a
  shifted threshold fails it. IB-05 flipped to green; converge below.
