# N4.1 run state

**Now:** the owner answered OD-1 to OD-12 ("Accept all (Recommended)") and the start check's timing ("This week, when
a slot frees (Recommended)"), recorded as D-16. The OD-2 start check is built: notebooks/kaggle/n41/
n41_start_check.ipynb (rendered by `ibench n41 notebook`, checked by `ibench n41 notebook --check`), pinned to tag
v0.4.0 (ibench 0.4.0; the tag is not created here), worst case 2.88 GPU hours. Next: the pre-run review and the tag
(orchestrator), then the Kaggle run this week when a slot frees and `kaggle quota` covers 2.88 h + 0.5 h. Amendment 3
stays a draft (docs/prereg-n41-draft.md) until the check lands; every measured SGLang run is still refused. IB-04 is
building. No Kaggle or paid GPU time has been used for N4.1.

## Start check (OD-2 a, D-16)
- **What it is**: one Kaggle session on 2x T4, labelled "start check, not scored". Setup installs `sglang==1.0.0`
  (OD-3 a) and this checkout's ibench at tag v0.4.0 into a Python 3.11 venv and refuses any other ibench version.
  Then six starts, each `ibench start-check --start <id>`: launch SGLang with the N4.1 command (triton attention,
  `--sampling-defaults openai`, float16, the pinned revision, context 4096, memory fraction 0.85, the radix flag),
  wait up to 15 min for health, send 3 untimed completions of 16 tokens, stop. Each start writes start.json (started
  or not, each request's HTTP status, text and token count, the engine's exit code, the start error with its log
  tail) and engine.log. No timing is taken or written; no bench, build, spread or land step runs.
- **The six starts** (OD-2's list): small-fp16-tp1 (0.5B fp16), small-awq-int4-tp1 (0.5B AWQ), small-fp16-tp2 (0.5B
  fp16, TP 2), small-fp16-tp1-radix-on (0.5B fp16, radix cache on), mid-fp16-tp1-ngram (1.5B fp16, NGRAM),
  mid-fp16-tp1-standalone (1.5B fp16, STANDALONE with Qwen2.5-0.5B-Instruct fp16 drafting). Checkpoints and revisions
  are N3.1's (src/ibench/sweeps/n31.yaml). The speculative starts pass only `--speculative-algorithm` (and the draft
  path and revision for STANDALONE); SGLang v1.0.0 fills its own step and token counts (docs/docs/advanced_features/
  speculative_decoding.mdx at v1.0.0: STANDALONE 3 steps, top-k 1, 4 draft tokens; NGRAM min(max trie depth 18, 12)
  draft tokens). The engine command in each start.json records what ran.
- **Budgets and worst case** (`ibench.n41_check.BUDGET`, `worst_case_h`): setup 30 min, each start 20 min (health
  15 min inside it), fetch steps sized as N3.1's (0.5B fp16 5 min, 0.5B AWQ 4 min, 1.5B fp16 7 min; the others reuse
  a fetched checkpoint), session record 2 min, package 5 min: 173 min = **2.88 GPU hours**, under Kaggle's 9 h
  session limit. The 1.12 h in the estimate below is the expected time; 2.88 h is the most the session can use.
- **Procedure** (D-16.3, N3.1's rule): before pushing it, `kaggle quota` must show 2.88 h + 0.5 h left after the
  worst-case remainder of every session still running, and one of Kaggle's two session slots must be free. Land the
  zip by hand (no landing tool yet): unzip into results/n41-start-check/, check `kaggle kernels files` lists only
  n41_start_check_results.zip (L-16), log the session in docs/compute-log.md, and write each start's answer here.
- **What it decides** (D-16.2, D-16.4): amendment 3 and the N4.1 plan are written from what started; OD-6 is (a) if
  both speculative starts start, (c) if neither does (one of two goes back to the owner); if fp16 or AWQ does not
  start, OD-1 b or c and OD-12 go back to the owner.
- **Known risk**: the v1.0.0 notes say the PyPI package needs a CUDA 13 toolkit for its JIT kernels; session.json
  records `nvcc --version` and the /usr/local/cuda* folders, so a no-start for that reason shows as such.

## History
- 2026-12-10: `node_start.py N4.1 --mark-building` after N3.1's write-up commit (5243dfc). Spec, criteria, tasks.
- 2026-12-10: SGLang read at tag v1.0.0 (commit 168f85b3a1d85935da845cef2dd7fdd777329db1) through the GitHub API, and
  the release notes v0.5.17 to v1.0.0; findings with files in spec.md, "SGLang on a T4". Three change the plan: GPTQ
  has no path on sm75 (gptq_marlin only, sm80+, since v0.5.20); the AOT kernel wheel has no sm75 code; SGLang's
  `--sampling-defaults` is `model` by default (L-14's trap, again) and its radix cache is on by default (L-9).
- 2026-12-10: tests first: tests/test_n41_sglang.py and tests/test_n41_estimate.py run against 5243dfc plus the spec
  folder errored at collection (ibench.n41 and the SGLang names in ibench.prereg did not exist; log: the builder's
  scratch folder, n41-tests-first.log). After the code, one expectation was wrong, not the code: a slot left
  `OWNER TO SET` is refused by the base prereg guard first ("prereg is not filled (OWNER TO SET)"), as the N3.1 guard
  does; the test now expects that message. The estimate's spec-table test failed until the spec's table was written
  from `ibench.n41.estimate`.
- 2026-12-10: builder calls recorded as D-15. Owner decisions OD-1 to OD-12 open (spec.md); draft amendment 3 in
  docs/prereg-n41-draft.md; docs/prereg.md unchanged (sha256 2b73b880…a910).
- 2026-12-10: gates: full suite `1246 passed` (exit 0), `ruff check .` (exit 0, after two style fixes in
  tests/test_n41_sglang.py), `node_converge.py N4.1` RESULT: PASS, 0 failing gates (exit 0; proofs SKIP, no green row).
  No break check yet for the new refusals (the N4.1 prereg slots, the SGLang reserved flags): it comes with the plan
  (tasks 6), before any claim of a mutation count (L-11).
- 2026-12-10: the owner's answers, at about 16:00Z in the orchestrating session's widget: "Accept all (Recommended)"
  (OD-1 to OD-12) and "This week, when a slot frees (Recommended)" (the start check's timing); recorded as D-16.
- 2026-12-10: the OD-2 start check, tests first (tests/test_n41_start_check.py errored at collection before the code:
  no ibench.n41_check or ibench.n41_check_notebook; log: the builder's scratch folder, n41-check-tests-first.log).
  `ibench start-check` (ibench.n41_check) runs one start against the engine; tests run it against the mock engine, an
  engine that exits, one never healthy and one that answers 500, and check that no record carries a timing. The
  notebook (ibench.n41_check_notebook) reuses the N3.1 session notebook's step helper and folder rules; its cells run
  on the CPU in the tests with the steps stubbed (a failed start, a skipped start, a failed setup). ibench 0.4.0, so
  the notebook's tag v0.4.0 carries its own version. Speculative flags for the check read from SGLang v1.0.0
  (python/sglang/srt/arg_groups/fields/spec.py: `--speculative-algorithm`, `--speculative-draft-model-path`,
  `--speculative-draft-model-revision`).
- 2026-12-10: after the code, 20 of 21 start-check tests passed; the one failure was the test's stand-in HTTP server
  (it read no request body and sent no Content-Length, so the third request's connection reset), fixed in the test;
  the code had recorded the reset as a failed request, not raised. ruff then flagged a `%` format in the notebook's
  session cell (fixed in the template, re-rendered). The ibench 0.4.0 bump changed `ibench_version` in the synthetic
  N2.1 land fixtures (tests/fixtures/land); they were regenerated with tests/fixtures/make_land_fixtures.py, as at the
  0.3.0 bump.
- 2026-12-10: gates: full suite `1277 passed` (exit 0, inside converge), `ruff check .` (exit 0),
  `ibench n41 notebook --check` (exit 0, worst case 2.88 GPU hours), `node_converge.py N4.1` RESULT: PASS, 0 failing
  gates (exit 0; proofs SKIP, no green row). No break check yet for the start check's refusals (unknown start, a start
  checked twice); it comes with the plan's (tasks 6), before any mutation count is claimed (L-11).
