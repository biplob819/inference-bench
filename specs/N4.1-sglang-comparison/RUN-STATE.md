# N4.1 run state

**Now:** started 2026-12-10 on the CPU. Research, the owner decisions (open), a draft prereg amendment 3 and the first
slice of the SGLang plumbing are in; every measured SGLang run is refused. Waiting for the owner's answers to OD-1 to
OD-12 (spec.md). IB-04 is building. No Kaggle or paid GPU time has been used for N4.1.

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
