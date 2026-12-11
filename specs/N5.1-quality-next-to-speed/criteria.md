# N5.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- IB-05:
  - EvalKit is pinned to one release (`evalkit-harness[openai]==0.4.1`, PyPI, git tag v0.4.1 at commit b4be5a5) in an optional extra and the dev group, never in ibench's core dependencies; every EvalKit name ibench imports is imported by a test, and the installed version is checked against `ibench.quality.EVALKIT_VERSION`.
  - The eval set (PubMedQA PQA-L) has its licence checked at the source and recorded in DATA_CARD.md before any download for a run; the data is verified against EvalKit's pinned sha256 on every load and never committed; no weights are committed.
  - `ibench quality run` sends every question through EvalKit's OpenAI-compatible adapter with every sampling field the plan sets in every request, the plan's structured output and output cap, and writes one record per question (failures kept with their error), the run record with its provenance and the engine log.
  - Scores come from EvalKit's `label_correct` and bootstrap (0-100, 95% interval, paired difference to fp16 on the same questions); a test recomputes them by hand on a fixture.
  - Every owner decision N5.1 needs (OD-1 to OD-11) is an OD with options and a recommendation in spec.md and a slot in a draft prereg amendment (`docs/prereg-n51-draft.md`, every slot `OWNER TO SET`); docs/prereg.md is unchanged until the owner answers; the builder sets no threshold.
  - A measured quality run is refused while the N5.1 amendment is missing from docs/prereg.md, any of its slots or any plan owner slot is unfilled (one refusal test per slot and per placeholder kind), the prereg through the amendment does not hash to the plan's pin, or the configuration is not in the plan's session.
  - The GPU-hour estimate per configuration and session comes from N3.1's measured minutes (results/n31-s*), every assumption named in the plan; a test recomputes it independently; each session's worst case is every step at its full budget.
  - Each session has a Kaggle notebook rendered from the plan and checked byte for byte: a tag-pinned clone outside the saved output, `rm -rf results` after it, only the zip in /kaggle/working, step budgets, the libcuda link of D-18, a session clock, and the session record and zip always written; a CPU run of the notebook leaves only the zip.
  - `ibench quality land` lands one session's zip with ibench.land's safe extraction, checks provenance against the plan, re-scores every record and refuses a mismatch, publishes failed or skipped configurations as missing, never lands over a landed session, and never commits.
  - `ibench quality report` publishes each configuration's score, interval, difference to fp16 and verdict next to N3.1's speed for the same (model, precision, TP), and every missing or unjudged configuration; results/n51-report/quality.parquet passes the shared QUALITY schema.
  - The sessions are committed under results/n51-<session>/ with the report and logged in docs/compute-log.md, pass or fail (the contract test skips, visibly, until they land).
