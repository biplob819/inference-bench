# N3.1 run state

**Now:** the pre-run review of v0.3.0 (a1569b4) came back NOT READY; its findings are fixed (D-11, spec "Pre-run
review of v0.3.0"). The re-check of the fixes at ace837e came back READY, and main and tag v0.3.0 were pushed
(2026-12-09 16:34Z) under the owner's standing go (D-12). The prereg is unchanged (sha256 2b73b880…a910). Next: the
sessions, from 2026-12-10 on the owner's instruction (D-13; the 20 h cap unchanged), under the procedure rule below. IB-03 stays building.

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
