# N3.1 run state

**Now:** the owner answered OD-1 to OD-10 on 2026-12-09, choosing option (a) for each (D-10). The plan is filled,
prereg amendment 2 is in docs/prereg.md (sha256 2b73b88095b7e38502750ba1f1cb1a72de30f97170ccff21ed6645ecda81a910),
and the five session notebooks are re-rendered to pin that sha256 and tag v0.3.0. Annotated tag v0.3.0 is created
locally; nothing is pushed and no Kaggle session has run. Next: the pre-run review (L-9), then the owner's go to push
main and the tag, then the sessions from 2026-12-12 (up to 20 GPU h, 16.39 h estimated). IB-03 stays building; its
contract test skips until the sessions land.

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

## Owner decisions
Answered 2026-12-09: D-10 (the owner's words) and spec.md, "Owner decisions" (the options as shown).
