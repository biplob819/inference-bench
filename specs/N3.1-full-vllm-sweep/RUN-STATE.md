# N3.1 run state

**Now:** IB-03 is green (2026-12-10): all five sessions are landed (results/n31-s1 to n31-s5), the report is built
(results/n31-report/), and a fresh verifier passed N3.1 with no blockers. The results below are published as
preregistered, pass and fail. The verifier's minors are closed (history, 2026-12-10, last entry) and the owner's
answer on D-9's reopen condition is D-17. Earlier: the pre-run re-check of
v0.3.0 at ace837e came back READY, and main and tag v0.3.0 were pushed (2026-12-09 16:34Z) under the owner's standing
go (D-12). The prereg is unchanged (sha256 2b73b880…a910).

## Results (published as preregistered, pass and fail)
Source: results/n31-report/report.md and report.json (`uv run ibench sweep report`), recomputed independently from
the landed tidy tables by tests/test_n31_results.py. Rule: 5% spread for tokens/s and TTFT at every level (OD-4b a,
D-10); no re-run (OD-6 a). Engine vLLM 0.34.0, tag v0.3.0 (ace837e), prereg sha256 2b73b880…a910 in every session.

**Counts.** 84 planned cells: PASS 67, FAIL 17, UNJUDGED 0, PARTIAL 0, MISSING 0. 21 blocks, 252 timed runs (all
valid: 64 of 64 requests ok in each) and 84 untimed warm-up passes, every planned block landed.

**The FAIL cells.** 17 FAIL cells in 9 of the 21 blocks: 16 on TTFT spread only and 1 on tokens/s spread only. In
the 16 TTFT-only cells the TTFT spread is 5.03% to 22.11% and the tokens/s spread is at most 2.84%
(small-gptq-int4-tp1-short c16). The tokens/s-only cell is large-fp16-tp2-short c1 (tokens/s 5.58%, TTFT 1.96%).
- By level (failed of judged): c1 2 of 21, c4 4 of 21, c16 8 of 21, c64 3 of 21.
- By cell: long 0 of 8; medium 4 of 8 (c4 and c16 of both medium blocks); shared-system-prompt 2 of 8 (the prefix
  cache on block at c16 and c64; the off block passes at all four levels); short 11 of 60.
- By session: s1 10 of 40, s2 2 of 12, s3 3 of 16, s4 0 of 8, s5 2 of 8.
- By block: small-gptq-int4-tp1-short c16; small-gptq-int8-tp1-short c1, c4 and c16; small-fp16-tp1-medium c4 and
  c16; mid-gptq-int4-tp1-short c4 and c16; mid-fp16-tp1-medium c4 and c16; mid-fp16-tp1-shared-system-prompt-pc c16
  and c64; mid-fp16-tp1-short-sd-draft c16; large-fp16-tp2-short c1 and c64; large-awq-int4-tp2-short c16 and c64.
- Every cell of the three 7B blocks at TP 1 (awq-int4, gptq-int4, gptq-int8) passes; each of the two TP 2 blocks has
  2 FAIL cells. Every cell of the two long-cell blocks passes.
- Repeats: in one block, small-fp16-tp1-medium, the same repeat (r2) is farthest from the level's TTFT median at all
  four levels; its TTFT spread at c1 and c64 is 1.00% and 0.70% (PASS). D-9 names this shape as a reason to reopen
  ("r0 consistently off at every level"). The owner's answer: "No reopen, disclose it (Recommended)" (D-17). It is
  disclosed here and in report.md ("Repeat patterns (D-9)"); no cell is re-run and no status changes. In no other
  block is one repeat farthest at every level, for TTFT or tokens/s.
- The data does not say why these cells spread; nothing here explains it.

**Levers** (variant over baseline, ratios of the cells' medians, at c1, c4, c16, c64; report "Levers").
- TP 2 vs TP 1, 7B AWQ-int4, short cell (one session, s5): tokens/s 1.7741, 1.7113, 1.644, 1.5325 against the ideal
  2.0 (scaling efficiency 0.8871, 0.8557, 0.822, 0.7662); TTFT 0.6983, 0.6457, 0.589, 0.6396. The TP 2 block's c16
  and c64 cells FAIL their TTFT spread, so those two ratios rest on FAIL cells.
- Prefix cache on vs off, 1.5B fp16, shared-system-prompt cell (s2): tokens/s 1.1341, 1.488, 2.1653, 2.8164; TTFT
  0.1858, 0.1546, 0.2576, 0.1387. The on block's c16 and c64 cells FAIL (TTFT spread 8.97%, 10.95%).
- Speculative decoding, 1.5B fp16, short cell (s3): ngram tokens/s 4.6215, 2.1425, 1.5395, 0.9244, TTFT 1.052,
  0.7571, 0.5024, 1.0167; draft model (0.5B) tokens/s 2.3687, 1.3234, 1.0353, 0.7773, TTFT 2.0832, 1.4399, 1.0427,
  1.5995. The draft block's c16 cell FAILs (TTFT 11.65%). The baseline mid-fp16-tp1-short c1 runs at 41.258 tokens/s,
  below the same model's medium-cell c1 (56.946) and long-cell c1 (46.411); every c1 ratio against it (speculative,
  the 1.5B precisions, the 1.5B cells) uses that cell. Its decode ITL at c1 is about 24.0-24.2 ms (23.918 to 24.178
  over its three repeats), above its own c4 (16.49-16.56 ms) and above the 17.10-17.90 ms of the same model's four
  other blocks at c1 (report "Decode ITL across levels"), so the c1 tokens/s ratios over it, the ngram 4.6215 among
  them, are likely flattered. The same check lists two more c1 cells: large-fp16-tp2-short c1 (61.01-61.59 ms against
  35.54-35.73 ms at its own c4; no other 7B fp16 block), the baseline of the 7B TP 2 precision ratio 4.7627 at c1;
  and small-fp16-tp1-short c1 (6.00-6.04 ms against 5.96-5.98 ms at its own c4, under 1% apart, and below the
  6.26-6.95 ms of the 0.5B's other blocks). Every lever ratio over these three cells carries a note in the report.
- Precision against fp16 at the same model, cell and TP. 0.5B, short (all in s1): awq-int4 tokens/s 1.5087, 1.4615,
  1.3447, 1.1029; gptq-int4 1.515, 1.4671, 1.3408, 1.1121; gptq-int8 1.321, 1.2734, 1.2322, 1.0533; TTFT ratios 1.0784
  to 1.2295. 1.5B, short (quantised in s1, fp16 in s3, so across sessions): awq-int4 2.9517, 1.9522, 1.6298, 1.2301;
  gptq-int4 2.9956, 1.9733, 1.6374, 1.2303; gptq-int8 2.3627, 1.5567, 1.3934, 1.1253. 7B at TP 2 (awq-int4 in s5,
  fp16 in s3): 4.7627, 2.3597, 1.8649, 1.3093. 7B at TP 1 has no fp16 block (15.2 GB does not fit one T4, D-9.5), so
  it has no precision ratio; its medians are AWQ-int4 41.674, 146.138, 370.914, 584.702 tokens/s, GPTQ-int4 38.487,
  137.627, 342.702, 533.056, GPTQ-int8 26.073, 97.89, 266.965, 462.841. No quality number exists yet (N5.1), so no
  precision is called acceptable here.
- Cells against the short cell, fp16. 0.5B (all in s1): medium tokens/s 0.9488, 0.8576, 0.714, 0.5498, TTFT 2.3269 to
  3.9628; long tokens/s 0.7254, 0.4219, 0.2204, 0.1223, TTFT 11.8633 to 34.4586. 1.5B (medium s1, long s2, short s3,
  so across sessions): medium tokens/s 1.3802, 0.8845, 0.7239, 0.5727; long 1.1249, 0.4587, 0.2312, 0.1321.

**Limits.**
- One host type: every session saw 2x Tesla T4 (15360 MiB, driver 580.178.04, PCIe, `nvidia-smi topo` PHB between
  the two), torch 2.14.0+cu130. Nothing here measures another GPU.
- Each session ran as its own Kaggle session. s1 and s2 ran at the same time (started 08:40:53Z and 08:56:19Z), as
  did s3 and s4, so those pairs ran on different machines; the records do not identify the machine, so every session
  may have had its own. The group levers (TP, prefix cache, speculative) compare blocks of one session. The 1.5B
  precision and cell ratios and the 7B TP 2 precision ratio compare blocks of different sessions, so they also
  compare machines (report column "Same session").
- One repeat set: 3 timed repeats per level, one session per block, no re-run (OD-6 a).
- Synthetic prompts with fixed output lengths (`ignore_eos` true, neutral sampling); one shared prefix in the prefix
  cache cell; speculative acceptance on these prompts is not measured separately.

**Disclosed deviations from prereg amendment 2** (the prereg file is unchanged; its sha256 is pinned).
- D-13: the sweep started on 2026-12-10, not 2026-12-12, on the owner's instruction.
- D-14: the owner removed the 20 h cap; the limit became Kaggle's weekly quota.
- Sessions ran two at a time (s1 with s2, s3 with s4, then s5), each landed on its own. Kaggle refused a third
  concurrent session ("Maximum batch GPU session count of 2 reached").

**Hours.** session_hours from the five session.json files and compute-log rows: s1 2.374, s2 1.891, s3 1.836, s4
1.236, s5 0.82, 8.157 session hours in all, cost 0 (Kaggle free tier), against the plan's estimate of 16.39 h (s1 3.78,
s2 3.03, s3 3.35, s4 3.39, s5 2.84). session_hours leaves out kernel boot, the kill grace and Kaggle's output save
(rule 2b below).

## Procedure rule: the owner's 20 h (OD-10), before every session
1. Land every earlier session first (`ibench land-sweep`).
2. Run `ibench sweep budget --session sN` at the commit that holds the landed sessions. It adds the landed
   `session_hours` to sN's worst case (every step at its full budget, capped at 9 h). Two limits of the check, from
   the pre-run re-check of v0.3.0:
   a. `ibench sweep budget` counts only sessions landed under `results/n31-sN/session.json`. The hours of any session
      that ran but did not land are added by hand, from its session.json or from the Kaggle record, before the check.
   b. `session_hours` leaves out kernel boot, the 30 s kill grace per step and Kaggle's output save. Before each
      session, also check the hours used on Kaggle's quota page, and keep a margin of at least 0.5 h under the
      owner's 20 h.
3. Exit 0 ("OK"), with 2a's hours added and 2b's margin kept: run sN. Exit 1 ("STOP"), or a total that 2a or 2b
   takes past those limits: do not start sN; ask the owner first, with the totals.
4. After the session, list the saved output (`kaggle kernels files`). Anything but the zip and Kaggle's own `__*`
   files is a finding (L-16).

## History
- 2026-12-09: `node_start.py N3.1 --mark-building` (base 6d42ff7). Spec skeleton, criteria, tasks.
- 2026-12-09: vLLM 0.34.0 read at its tag for T4 (sm75) support per precision and feature, and the Hugging Face API
  for licences, revisions and vocabulary sizes; findings and sources in spec.md. Five changed the plan: Qwen2.5-0.5B
  cannot draft for Qwen2.5-7B (vocabulary 151936 vs 152064); `--quantization fp8` errors on a non-FP8 checkpoint;
  `awq`/`gptq` and their Marlin names are one config each in 0.34, Marlin on sm75; bitsandbytes is a plugin;
  `gpu_memory_utilization` defaults to 1.0 (the plan passes 0.85).
- 2026-12-09: tests first for the plan and the bench plumbing: tests/test_n31_sweep.py and tests/test_n31_bench.py
  run against 6d42ff7 before the code errored at collection (ibench.sweep did not exist) and the `OWNER TO SET` case
  of tests/test_n21_claims.py failed (log: the builder's scratch folder, ib-n31/tests-first-step1.log). The notebook,
  land-sweep and report tests (tests/test_n31_notebook.py, test_n31_land.py, test_n31_report.py) were written after
  their modules, in the same session; that is a departure from tests-first, and the break check below is the
  evidence that they bite.
- 2026-12-09: builder calls recorded as D-9. Defects found while building: the estimate first counted a warm-up pass
  as a full timed run and left warm-up passes in the baseline's per-level average (fixed: timed runs only, warm-up at
  20/64 of a run, run time scaled by requests per run; tests updated with an independent recomputation); the setup
  cell could not write the session manifest when results/ did not exist (fixed); `land._check_engine_log` accepted
  only the flag's name for the quantisation kernel, while vLLM 0.34 logs `auto_awq`/`awq_marlin` (fixed, every alias
  tested); a dead re-check of the owner decisions in `land_sweep` (removed).
- 2026-12-09: end to end on the CPU: a filled test plan's session notebook runs cell by cell against stand-ins
  (tests/n31_session.py: a local clone tagged v0.3.0, an `ibench` shim serving the vLLM path from the mock with two
  stand-in T4s and the engine config line vLLM prints, a stand-in nvidia-smi), and its zip lands with
  `ibench land-sweep` (7 blocks: TP 1 and 2 on AWQ, prefix cache off and on, speculative off, ngram and draft).
  A run with one block stopped by its deadline and one failing at start lands as partial (partial and missing).
- 2026-12-09: single-key break check (L-2, L-11): `python3 harness/mutate_n31.py --work <scratch dir>` copies
  the checkout, runs a green baseline, then breaks one key of a refusal set or one guard at a time and runs the
  tests that should notice (each pytest run in its own process group, killed at the timeout; a lock per work
  folder; notebook breaks re-render the copy's notebooks and deselect the byte-for-byte test, so the notebook's
  behaviour must fail; landing and report breaks reuse one session zip made by the unbroken code).
  `--check` confirms each break applies exactly once. First pass (at ce88024 plus the script): 225 breaks, 217
  caught, 7 survived, 1 error (a break that did not compile, fixed in the script). Survivors and what was done:
  `land` N2.1 path with speculative_config set on every run (no test had it: two cases added to
  tests/test_n21_land.py); the drift check's `engine` key (reached only for `--engine vllm`; a direct test of
  `check_bench_against_block` added); the block-id safety check (an unsafe workload cell name: test added);
  `land-sweep` accepting an extra block in session.json (case added); a bench record that says stopped while
  session.json says nothing failed (test added); a failed build not skipping its spread in the notebook (test
  added); `OWNER TO SET` in `sweep._unfilled` (dead: `PLACEHOLDER` already matches it; removed, so that break is
  gone). Counted pass at 26b6b6a: 224 breaks, 224 caught, 0 survived, 0 errors, 0 timeouts (baseline green in
  245 s).
- 2026-12-09: gates at 26b6b6a plus records: full suite `1062 passed, 2 skipped` (the IB-03 contract test, waiting
  for results; one millisecond-timing test, skipped by conftest because the host's socket round trip was over
  1 ms), `ruff check .` clean, `node_converge.py N3.1` PASS (0 failing gates; proofs SKIP, no green row).
- 2026-12-09: the owner's answers (D-10, quoted verbatim there). OD-1 to OD-10 all at option (a): the plan's
  `owner:` filled (equal to the proposal, except `kaggle_hours`, which is now {max_h: 20, from: 2026-12-12} in
  both). Prereg amendment 2 appended to docs/prereg.md, written slot by slot by the new `ibench sweep prereg` from the
  plan; the draft docs/prereg-n31-draft.md removed. New guard: `ibench bench --sweep` also refuses unless each
  amendment 2 slot is exactly what the plan's decisions say (`sweep.prereg_drift`). Before this, nothing tied the
  plan's decision values to the prereg text except the sha256 pin, so a plan edited after the prereg was committed
  would still have run. Every planned block of the built-in plan now passes the guard under the committed prereg,
  and a bench that differs from its block is still refused (tests/test_n31_bench.py). docs/prereg.md only grows, so
  the N2.1 notebook's pin (3cfcbccf...) is the file's head before amendment 2. The N2.1 tests and fixtures now take
  that head (`make_land_fixtures.n21_prereg`) instead of the whole file. Notebooks re-rendered (no draft banner,
  `source: owner decisions`). `ibench sweep plan`: 21 blocks, 5 sessions, 16.39 h, "OD-10 allows up to 20 h from
  2026-12-12: fits".
- 2026-12-09: break check after D-10, with breaks added for the new guard (C-prereg-drift, one W-prereg-slot break per
  slot, W-prereg-high-ttft, W-prereg-no-precisions). Pass 4: 237 breaks, 235 caught, 2 survived. C-plan-decisions
  survived because the test that caught it (the built-in plan refusing) no longer applies; a test now gives an open
  owner slot under a good prereg (3 cases). N-probe-two-gpus survived only because of the break-check script: the
  break keeps the file's size, and written in the same second as the last restore, Python loaded the stale .pyc
  (it was caught when rerun alone). A stale .pyc could also carry a break into the next run and make a later
  break look caught. The script now writes no bytecode in its scratch tree (PYTHONDONTWRITEBYTECODE). Pass 6 at
  3412664: 237 breaks, 237 caught, 0 survived, 0 errors, 0 timeouts (baseline green in 166 s).
- 2026-12-09: gates at 3412664: full suite `1087 passed, 1 skipped` (exit 0; the skip is the IB-03 contract test,
  waiting for the sessions), `ruff check .` clean (exit 0), `node_converge.py N3.1` RESULT: PASS (0 failing gates; exit 0; proofs SKIP, no
  green row).
- 2026-12-09: pre-run review of v0.3.0 (a1569b4): NOT READY. Tests first. On the old code, 18 of the 18 new
  cases failed (notebook: clone, venv and weights outside the saved folder; a session and a failed setup leaving only
  the zip; the fetch step, once per checkpoint and before its bench; a failed fetch; the fetch budget in the clock
  and the limit; the diagnostics; the neutral wording. `ibench sweep budget`: 10 cases). 2 of the 4 changed cases
  failed: the step sequence and the session-clock skip, which now count the fetch step. Fixed as D-11: clone in
  /tmp/ibclone (L-16), `ibench sweep budget` and the procedure rule above, a fetch step sized from the weights,
  session.json diagnostics, neutral wording. Minor 4 (the bench guard checking `--deadline-s`) is open, for the
  reason in D-11. The CPU test runner now moves each notebook path under its real root, so a path under the saved
  folder stays under it in tests. Worst cases: s1 8.55, s2 5.72, s3 6.78, s4 6.35, s5 5.32 h.
- 2026-12-09: break check of the review fixes. New breaks: N-clone-saved, N-fetch-once, N-fetch-clock,
  N-diagnostics, N-fetch-budget-size, B-worst-cap, B-over-limit, B-landed-again, B-hours-type, B-hours-summed. Two
  notebook breaks were repointed at the changed lines. With every other notebook break, 29 ran: 27 caught.
  N-fetch-clock survived; a test now leaves room for the last block's bench, build and spread but not its fetch.
  N-fetch-skip was equivalent and is dropped: `block_step` already refuses any step of a failed block, which
  N-failed-block-stops covers. The script also copies untracked files into its scratch tree; a new test file was
  missing before. Rerun: 28 of 28 caught (every N- and B- break). The other 220 breaks cover code this fix did
  not touch; their last full pass was 237 of 237 at 3412664.
- 2026-12-09: prereg sha256 unchanged (2b73b88095b7e38502750ba1f1cb1a72de30f97170ccff21ed6645ecda81a910);
  `ibench sweep notebooks --check` passes.
- 2026-12-09: gates after the review fixes: full suite `1107 passed, 1 skipped` (exit 0; the skip is the IB-03
  contract test), `ruff check .` (exit 0), `node_converge.py N3.1` RESULT: PASS, 0 failing gates (exit 0).
- 2026-12-09: pre-run re-check of v0.3.0 at ace837e: READY. Main (ace837e) and tag v0.3.0 pushed at 16:34Z (origin
  reflog 22:04:12 +0530) under the owner's standing go of about 15:35Z (D-12), resting on that READY. The re-check's
  two procedure rules are 2a and 2b of the rule above; no code, notebook or prereg changed for them. Push record and
  correction of earlier push records: D-12, L-17.

- 2026-12-10: write-up, tests first. New cases in tests/test_n31_report.py (precision and cell levers, same-session
  flag, TP scaling efficiency, FAIL summary, its markdown) and tests/test_n31_results.py (every report cell, lever
  ratio and FAIL count recomputed from the landed tidy tables; the GPUs each run used; the session hours; the
  write-up's numbers; the repeat pattern). Before the code: 23 of the new cases failed and 19 passed (the
  recomputation of the existing cells, the GPUs and the hours already held). Code: `sweep_report._comparisons`
  (precision, cell, same_session, scaling_efficiency, note) and `sweep_report.fail_summary`; the existing lever test's
  set of lever kinds now includes precision and cell. `ibench sweep report` re-run: counts unchanged (PASS 67, FAIL 17).
  IB-03's proof cell: logical tests/test_n31_results.py "test_every_report_cell_recomputes_from_the_landed_tidy_tables",
  contract tests/test_n31_sweep_run.py "test_the_sweep_is_committed_with_every_planned_cell_in_its_report" (it runs
  now, no skip), safety tests/test_n31_bench.py "test_a_filled_plan_is_refused_while_the_n31_prereg_is_unfilled".
  The row stays building. A dry run of the proofs and proofs-run gates with IB-03 green in memory only: PASS, 3 proof
  tests ran and passed by name. Gates: full suite `1135 passed` (exit 0), `ruff check .` (exit 0),
  `node_converge.py N3.1` RESULT: PASS, 0 failing gates (exit 0; proofs SKIP, no green row). The single-key break
  check (harness/mutate_n31.py) was not re-run for the new report code: it has no refusal set or guard.

## Owner decisions
Answered 2026-12-09: D-10 (the owner's words) and spec.md, "Owner decisions" (the options as shown).
- 2026-12-10: D-13: the owner asked to run the pending Kaggle work in this week's spare hours, so the sweep starts on 2026-12-10, not 2026-12-12; the 20 h cap and the prereg are unchanged (a disclosed deviation from amendment 2's start date). Before s1: `kaggle quota` at 08:04Z: GPU 5.36 h used, 24.64 h remaining (resets 2026-12-12T00:00Z); `ibench sweep budget --session s1`: 0.00 h landed, s1 worst case 8.55 h, OK; no earlier session ran (rule 2a adds nothing). The notebooks, src and prereg are identical to v0.3.0.
- 2026-12-10: D-14: the owner removed the 20 h cap ("There is no 20 hour cap, if possible utilize fully the 30 hours"). The procedure rule's limit is now Kaggle's quota: each session's worst case plus 0.5 h must fit what `kaggle quota` shows, less the worst-case remainder of running sessions. Sessions may run concurrently; each lands on its own. A disclosed deviation from amendment 2's 20 h wording.
- 2026-12-10: session s2 (kernel biplob819/inference-bench-n31-s2 version 1, pushed 08:55Z beside s1 under D-14, COMPLETE 10:52Z; session_hours 1.891). Saved output (L-16): `kaggle kernels files` lists only n31_s2_results.zip. `ibench land-sweep --session s2`: PASS, 36 runs and 12 warm-up passes in results/n31-s2/. Spread: mid-fp16-tp1-long PASS, mid-fp16-tp1-shared-system-prompt PASS, mid-fp16-tp1-shared-system-prompt-pc FAIL (TTFT spread 10.95% against 5%), published as FAIL with no re-run (OD-6 a). Kaggle refused a third concurrent session ("Maximum batch GPU session count of 2 reached"), so s3 was pushed at 10:53Z when s2 finished, after the D-14 check: `kaggle quota` 20.55 h left, less s1's worst case 8.55 h, against s3's 6.78 h + 0.5 h. `ibench sweep report`: 84 planned cells, PASS 10, FAIL 2, MISSING 72 (s1, s3-s5 not landed).
- 2026-12-10: session s1 (kernel biplob819/inference-bench-n31-s1 version 1, pushed 08:04Z, COMPLETE 11:05Z; session_hours 2.374). Saved output (L-16): only n31_s1_results.zip. `ibench land-sweep --session s1`: PASS, 120 runs and 40 warm-up passes in results/n31-s1/, 10 blocks; spread FAIL in 5 (small-gptq-int4-tp1-short, small-gptq-int8-tp1-short, small-fp16-tp1-medium, mid-gptq-int4-tp1-short, mid-fp16-tp1-medium), published as FAIL with no re-run (OD-6 a). s4 pushed at 11:07Z after the D-14 check (`kaggle quota` 20.36 h left, less s3's worst case 6.78 h, against s4's 6.35 h + 0.5 h).
- 2026-12-10: session s3 (kernel biplob819/inference-bench-n31-s3 version 1, pushed 10:53Z, queued at Kaggle for a while, COMPLETE by 13:43Z; session_hours 1.836). Saved output (L-16): only n31_s3_results.zip. `ibench land-sweep --session s3`: session s3, 48 run(s) and 16 warm-up pass(es) landed in results/n31-s3/. Every planned block ran. Spread FAIL in 2 (mid-fp16-tp1-short-sd-draft, large-fp16-tp2-short), published as FAIL with no re-run (OD-6 a).
- 2026-12-10: session s4 (kernel biplob819/inference-bench-n31-s4 version 1, pushed 11:07Z, queued at Kaggle for a while, COMPLETE by 13:27Z; session_hours 1.236). Saved output (L-16): only n31_s4_results.zip. `ibench land-sweep --session s4`: session s4, 24 run(s) and 8 warm-up pass(es) landed in results/n31-s4/. Every planned block ran. Spread FAIL in 0, published as FAIL with no re-run (OD-6 a).
- 2026-12-10: s5 pushed at 14:10Z, after the D-14 check (`kaggle quota` 17.28 h left; s5's worst case 5.32 h and voice-rag-reference N2.1's 8.1 h, both started now, plus 0.5 h, fit).
- 2026-12-10: session s5 (kernel biplob819/inference-bench-n31-s5 version 1, pushed 14:10Z, COMPLETE 15:01Z; session_hours 0.82). Saved output (L-16): only n31_s5_results.zip. `ibench land-sweep --session s5`: PASS, 24 runs and 8 warm-up passes in results/n31-s5/; large-awq-int4-tp1-short spread PASS, large-awq-int4-tp2-short spread FAIL (TTFT 14.98%), published as FAIL with no re-run (OD-6 a). All five sessions are landed. Next: the write-up and a fresh verifier; IB-03 stays building.
- 2026-12-10: a fresh verifier passed N3.1 (no blockers). The owner answered D-9's reopen condition for
  small-fp16-tp1-medium's r2: "No reopen, disclose it (Recommended)" (D-17). The verifier's minors, closed tests
  first: (1) each cell now carries its decode ITL, and a "Decode ITL across levels" check lists a cell whose ITL is
  above its own block's at the next level on every repeat (mid-fp16-tp1-short c1, large-fp16-tp2-short c1,
  small-fp16-tp1-short c1), with a note on every lever ratio over it (the Results "Levers" bullet says the ngram
  4.6215 at c1 is likely flattered); (2) the five N3.1 compute-log rows name D-13 and D-14; (3) report.md is pinned to
  report.json by a test that renders the markdown from report.json alone (the markdown now orders counts and the
  concurrency table itself, so JSON's text key order changes nothing). The report also lists the repeat pattern D-9
  names ("Repeat patterns (D-9)"). Counts unchanged (PASS 67, FAIL 17). IB-03 flipped to green; converge below.
- 2026-12-10: gates after the flip: full suite `1256 passed` (exit 0), `ruff check .` (exit 0, after one style fix:
  itertools.pairwise), `node_converge.py N3.1` RESULT: PASS, 0 failing gates (exit 0): proofs PASS (1 green row,
  every dimension proven), proofs-run PASS (3 proof tests ran and passed, each checked by name). Tests first: the 11
  new cases failed before the code (log: the builder's scratch folder, n31close-red.txt).
- 2026-12-10 (after IB-03 green; from N4.1's start-check review): the report's decode-ITL note calls a baseline slow
  only when it is also above the same model's other blocks at that level, or has none to compare. small-fp16-tp1-short
  c1's note now says "below the same model's other blocks at c1 (6.262-6.952 ms)" and no longer that it raises the
  ratios over it. Tests first (tests/test_n31_report.py); report regenerated; counts and ratios unchanged.
