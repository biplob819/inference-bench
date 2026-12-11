# N5.1 run state

**Now:** the CPU build is done up to the owner's answers (2026-12-11). EvalKit is pinned (`evalkit-harness[openai]
==0.4.1`, D-20.1); `ibench.quality` scores with EvalKit; `ibench quality run|score|budget|prereg|notebooks|land|report`
are built, tests first; the plan (src/ibench/evals/n51.yaml) has every owner slot `OWNER TO SET` and the builder's
proposal; the draft amendment is docs/prereg-n51-draft.md (docs/prereg.md unchanged); two draft session notebooks
(notebooks/kaggle/n51/n51_s1, n51_s2) are rendered from the proposal and refused by `ibench quality run` until the
owner answers. Next: the owner answers OD-1 to OD-11 (spec.md); then the amendment, the plan's pin, the version bump
with N4.1 (D-20.8), the re-rendered notebooks, the pre-run review and tag v0.6.0. IB-05 is building; its contract proof
skips until sessions land, so converge cannot pass before the GPU runs.

## The plan's sessions (proposal: OD-2 a, OD-4 a, OD-5 a, OD-9 a, OD-11 a)
`uv run ibench quality budget --source proposal` (estimates from N3.1's measured minutes and tokens/s on the same T4s;
expected = measured fetch, engine start and the eval at 150 output tokens, x 1.5; worst case = every step at its full
budget, the eval at the 512-token cap, capped at Kaggle's 9 h).

| Session | Configurations | Expected (GPU h) | Worst case (GPU h) |
| --- | --- | --- | --- |
| s1 | 0.5B and 1.5B: fp16 (2 passes), AWQ int4, GPTQ int4, GPTQ int8, each on one T4 (8) | 1.31 | 6.40 |
| s2 | 7B: fp16 on TP 2 (2 passes), AWQ int4, GPTQ int4, GPTQ int8 on one T4 (4) | 1.97 | 7.11 |
| Total | 12 configurations, 1,000 PQA-L questions each, 15 passes | 3.28 | 13.51 |

Each session starts only when `kaggle quota` covers its worst case plus 0.5 h after the worst-case remainder of every
session still running (D-14's rule; `ibench quality budget --session sN --running ...`), after N4.1's running sessions.
Free tier; no paid GPU; no API key.

## Owner decisions open (spec.md, "Owner decisions"; each a slot in docs/prereg-n51-draft.md)
OD-1 task and eval set; OD-2 questions; OD-3 the score; OD-4 configurations; OD-5 decoding; OD-6 how "within 2
points" is judged; OD-7 8-bit; OD-8 when a score is unjudged; OD-9 passes; OD-10 re-run rule; OD-11 Kaggle hours and
sessions. The builder recommends (a) for each and sets no threshold.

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
