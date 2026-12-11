# N5.1: Quality next to speed

## Problem
N3.1 measured how fast vLLM 0.34.0 serves three Qwen2.5 models at fp16, AWQ int4, GPTQ int4 and GPTQ int8 on
Kaggle's T4s. A faster precision is only worth having if its answers stay good. The PRD's third goal is a quality
score per precision from EvalKit, so that no speed gain is shown without its accuracy cost, and the base prereg
already says: "4-bit is labelled acceptable only if its EvalKit score is within 2 points (0-100 EvalKit score) of
FP16." N5.1 scores the same checkpoints N3.1 timed, on one fixed eval set, and puts each score next to N3.1's speed.

## Scope
Delivers now (CPU, this build):
- **EvalKit, pinned.** `evalkit-harness[openai]==0.4.1` (below) as ibench's optional extra `quality` and in the dev
  group; `ibench.quality` is the thin wrapper Tech Spec section 2 names.
- **The eval and its records.** `ibench quality run` starts vLLM with N3.1's settings for one (model, precision),
  sends every eval question through EvalKit's OpenAI-compatible adapter with every sampling field explicit, and writes
  one record per question, the run record and the engine log. `ibench quality score` scores them with EvalKit's own
  scorer and bootstrap.
- **The plan** (`src/ibench/evals/n51.yaml`): the configurations, the eval settings, the owner slots (all
  `OWNER TO SET`), the builder's proposal, the estimate and the sessions.
- **Owner decisions** OD-1 to OD-11 (below), each `OWNER TO SET`, with options and a recommendation.
- **A draft prereg amendment** for N5.1 (`docs/prereg-n51-draft.md`), every slot `OWNER TO SET`, outside
  docs/prereg.md, so the file N3.1 and N4.1 pin keeps its bytes (as D-9.7 and D-15.1). Replaced by amendment 4 in
  docs/prereg.md once the owner answered (D-21).
- **Refusal first.** A measured quality run is refused while the amendment is missing from docs/prereg.md, while any
  of its slots or any owner slot is unfilled, while the prereg through the amendment does not hash to the plan's
  pin, and for any configuration the plan's session does not list.
- **Kaggle notebooks** (draft, from the proposal), the landing tool `ibench quality land`, the report
  `ibench quality report` (quality next to N3.1's speed), the IB-05 proof cell, and a single-key break check
  (harness/mutate_n51.py).

Delivers later (after the owner's answers): the amendment in docs/prereg.md, the plan's owner slots filled, the
notebooks re-rendered and pinned to it, the pre-run review, the tag, the sessions, landing, the report, converge
and the verifier.

Does not deliver: paid judges or any paid API call (OD-3 b would need its own go); SGLang quality (N4.1 is speed
only); cost (N5.2).

## EvalKit: what it is and how it is pinned
- **What it is.** A separate repo of the owner's, github.com/biplob819/evalkit (MIT), published on PyPI as
  `evalkit-harness`. Not a sibling in this workspace. Version 0.4.1 is the latest on PyPI (wheel uploaded
  2026-11-18T14:20:32Z) and is git tag v0.4.1 at commit b4be5a5d4252043ed8bcccfd9fbd22dc333ed020 (read in a local
  clone on 2026-12-11; `pyproject.toml` at the tag says `version = "0.4.1"`).
- **How it is pinned.** The workspace's git-tag rule is for `ibench`, the shared library the other repos pin. EvalKit
  is a released package, so ibench pins the exact release, `evalkit-harness[openai]==0.4.1`, and uv.lock records the
  wheel's hash. It sits in an optional extra (`ibench[quality]`) so the three repos that pin ibench do not inherit it,
  and in the dev group so the tests run it. `ibench.quality.EVALKIT_VERSION` is checked against the installed
  distribution at import and in every run record (D-20.1).
- **What ibench uses.** Public in 0.4.1 (docs/versioning.md): `evalkit.tasks.builtin_task` and `render_prompt`, the
  `pubmedqa` task YAML, `evalkit.scorers.label_correct` and `citation_valid`, `evalkit.stats.Resamples`, `interval`
  and `paired`, `evalkit.schemas` (`Case`, `Completion`, `Answer`). Internal, used through the exact pin:
  `evalkit.datasets.pubmedqa.load_pqa_l` (download, checksum, parse), `evalkit.sampling.stratified_sample`,
  `evalkit.pipeline.answer.answer_schema` and `parse_answer`, `evalkit.adapters.openai.OpenAICompatibleAdapter`. A
  test imports each name, so an upgrade that moves one fails here first.
- **What ibench does not use.** `evalkit run`: it needs an extractor and at least one judge, which are paid Claude or
  OpenAI calls (`run.py`, "judges need at least one"). EvalKit's headline ("correct and fully grounded") is therefore
  out unless the owner chooses OD-3 b.
- **Sampling.** EvalKit's adapters send no sampling fields (its D-22, written for hosted models). A local vLLM then
  samples with its own defaults (temperature 1.0 under `--generation-config vllm`). ibench's adapter subclass sends
  every sampling field the plan sets in every request, as every ibench request does (L-14), and the run record keeps
  them.

## The eval set
- **PubMedQA PQA-L**: 1,000 research questions, each with a PubMed abstract (its conclusion removed) and an expert
  yes / no / maybe label (552 / 338 / 110). Licence MIT: the Hugging Face dataset card (`license:mit`, dataset sha
  9001f2853fb87cab8d220904e0de81ac6973b318) and github.com/pubmedqa/pubmedqa's LICENSE, both read 2026-12-11; recorded
  in DATA_CARD.md. EvalKit downloads it from the Hugging Face datasets server and refuses any copy whose canonical
  JSON is not sha256 2f5f7fa1355bf5e577e29eb150dd9802687c193a24e48cbc21387e7d0a244911 (pinned in EvalKit
  2026-11-14). ibench records that sha256 in every run and checks it at landing. The data is never committed here;
  each Kaggle session and the landing machine download it.
- **The task**: EvalKit 0.4.1's built-in `pubmedqa`: the question, the abstract as numbered sentences, and a reply
  in JSON (`label`, `answer`, `citations`). Rendered prompts are 919 to 3,430 characters (median 2,014), about 230
  to 860 tokens at 4 characters a token (measured on the local copy, 2026-12-11), inside N3.1's 4,096-token context.
- **Contamination.** PubMedQA has been public since 2019 and is likely in Qwen2.5's training data (EvalKit's data card
  says so for every model). Absolute accuracy may be inflated; the precision comparison is within one model, so it
  compares like with like, but the report says this.

## Design
- **Same checkpoints, same engine as the speed numbers.** Each configuration is an N3.1 (model, precision) with its
  pinned revision (copied from src/ibench/sweeps/n31.yaml; a test checks they match), vLLM 0.34.0 from PyPI,
  `--dtype float16`, `--quantization` explicit, prefix caching off, `--generation-config vllm`, max model length 4096
  and GPU memory 0.85, as N3.1's blocks. The 7B at fp16 needs TP 2 (D-9.5); every other configuration runs on one T4.
- **One engine start per configuration**, then every question at a fixed concurrency through EvalKit's
  OpenAI-compatible adapter (chat completions). No warm-up is needed: nothing here is timed for a verdict. Request
  latency is recorded per question, labelled not a speed result.
- **Records.** Per configuration and pass: `run.json` (provenance: commit, tag, engine and version, model, revision,
  precision, TP, GPU, the engine command, sampling, max tokens, structured output, concurrency, the dataset sha256,
  EvalKit's version, the task's prompt-template sha256, the selected case ids' sha256, the prereg sha256 through the
  amendment, started and finished times), `records.jsonl` (per question: case id, the raw reply, the parsed label or
  the error, tokens, latency, finish reason), and the engine log. Nothing is dropped: a failed request is a record
  with its error.
- **Scoring.** EvalKit's `label_correct` per question (a schema error, a missing answer or a failed request scores
  0, EvalKit's rule), the score is the mean x 100 on the 0-100 scale the prereg names, with EvalKit's percentile
  bootstrap 95% interval (10,000 resamples, seed 7). Each quantised precision gets the paired difference to its
  model's fp16 on the same questions (`evalkit.stats.paired`, the same resamples), with its interval. Citation
  validity (EvalKit's deterministic `citation_valid`), the schema-error share and the failed-request count are
  published beside it, not judged.
- **Verdict.** Per the owner's rule (OD-6, OD-7, OD-8): "acceptable" or "not acceptable" per quantised precision, or
  "unjudged" with the reason. fp16 is the reference and gets no verdict.
- **Quality next to speed.** `ibench quality report` joins each configuration's score with N3.1's speed for the
  same (model, precision, TP) on the short cell (results/n31-report/report.json: tokens/s at c1 and c64, TTFT p50 at
  c1, each cell's spread verdict) and the speed ratio to fp16. It writes results/n51-report/quality.parquet (ibench's
  shared QUALITY schema), report.json and report.md.
- **Landing.** `ibench quality land <zip> --session sN` treats the zip as untrusted (ibench.land's safe extraction
  and caps), checks every planned configuration's provenance against the plan, re-selects the questions from the
  verified dataset, re-scores every record and refuses a mismatch, publishes a failed or skipped configuration as
  missing, refuses to land over a landed session, and drafts the compute-log row. It never commits.
- **The notebooks** follow N3.1's and N4.1's: a tag-pinned clone into /tmp/ibclone, `rm -rf results` after it (L-15),
  the venv and the weights under /tmp, only the zip in /kaggle/working (L-16, L-18), the step helper (own process
  group, a time budget per step, SIGTERM then SIGKILL, engine groups killed after every step), a fetch step before a
  checkpoint's first use, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, the libcuda link of D-18 (below), a session clock that
  skips a configuration it cannot finish, and the session record and zip always written, never raising.
- **libcuda.** vLLM 0.34.0 ran N3.1 without a JIT link against `-lcuda`. N5.1 adds structured output (vLLM's
  grammar backend applies a token mask on the GPU), which N3.1 never ran. Setup links the driver's libcuda.so.1 as
  /tmp/iblibcuda/libcuda.so and exports LIBRARY_PATH as N4.1's start check does (D-18, `ibench.n41_check.link_libcuda`,
  reused, not changed). With none found it records that and goes on: vLLM did not need it in N3.1. session.json
  records `nvcc --version`, `$CUDA_HOME` and `ldconfig -p | grep libcuda` (L-18).

### Only the GPU will show
- Whether vLLM 0.34.0's structured output (`response_format` json_schema) runs on sm75 with every quantised
  kernel, and its speed there.
- How long replies are (the estimate assumes 150 output tokens; the cap is the owner's, OD-5).
- Whether greedy decoding repeats exactly across two passes at the same concurrency (OD-9 measures it).

## Owner decisions (answered 2026-12-11: option (a) for each, D-21)
Answered 2026-12-11 at about 08:00Z: "Accept all (Recommended)", every recommended option below (D-21, the owner's
words and the orchestrator's reading). Amendment 4 in docs/prereg.md holds them; the draft is gone.

Each is a slot in amendment 4 (drafted in docs/prereg-n51-draft.md, now removed) or a process call. The recommendation is (a) unless marked. The base
prereg's threshold, "within 2 points (0-100 EvalKit score) of FP16" for 4-bit, is the owner's already and is not an
open slot; OD-6 and OD-7 ask only how it is applied.

- **OD-1 Task and eval set.** (a) PubMedQA PQA-L (MIT) through EvalKit 0.4.1's built-in `pubmedqa` task, as above.
  (b) EvalKit's built-in `scifact` task (SciFact claims; its data licence must be checked before use, and it is not
  done here). (c) Both, scored separately (twice the GPU time). **Recommended: (a)**: the licence is checked, the
  loader verifies a pinned checksum, and it is EvalKit's flagship task.
- **OD-2 Questions per configuration.** (a) All 1,000. (b) 500, EvalKit's label-stratified sample at seed 7. (c) 200,
  the same sampler. **Recommended: (a)**: the 2-point rule needs it. With 1,000 paired questions, if quantisation
  changes the answer on about 10% of them, the paired difference has a standard error of about 1 point; at 200 it is
  about 2.2 points, the size of the threshold.
- **OD-3 The score ("0-100 EvalKit score").** (a) Label accuracy x 100 (EvalKit's `label_correct`; errors count as
  wrong), with EvalKit's deterministic citation validity published beside it, not judged; no model judges, $0.
  (b) EvalKit's headline, correct and fully grounded, with its claim extractor and judges: paid Claude and OpenAI
  calls, API keys in the run, a money go from the owner; not sized here. (c) (a) now, (b) later on a subset if the
  owner wants groundedness. **Recommended: (a)**.
- **OD-4 Configurations.** (a) Every (model, precision) N3.1 timed: 3 models x fp16, AWQ int4, GPTQ int4, GPTQ int8,
  12 configurations, on one T4 except the 7B at fp16 on TP 2, vLLM 0.34.0. (b) As (a), plus the 7B AWQ at TP 2 too,
  to check that splitting the model does not change answers (one more configuration). (c) The 0.5B and 1.5B only (8
  configurations). **Recommended: (a)**.
- **OD-5 Decoding and request settings.** (a) Greedy: temperature 0, top_p 1, top_k -1, min_p 0, repetition penalty
  1, presence and frequency penalty 0, seed 0, sent in every request; EvalKit's answer schema sent as structured
  output (`response_format` json_schema, strict), as EvalKit's own PubMedQA config does (`structured_output: true`);
  at most 512 output tokens; 16 requests in flight. (b) As (a) without structured output: free text, parsed by
  EvalKit's strict parser, so a format slip counts as wrong and the score mixes format-following into quality.
  (c) As (a) with at most 1,024 output tokens. **Recommended: (a)**.
- **OD-6 How "within 2 points" is judged** (the threshold is the base prereg's). (a) On the point estimate: a 4-bit
  precision is acceptable when its score is at least its model's fp16 score minus 2.0, with the paired 95% interval
  published beside it. (b) On the interval: acceptable only when the lower end of the paired 95% interval of (4-bit
  minus fp16) is at least -2.0. With 1,000 questions that interval is about 2 points either side, so (b) can call a
  precision with no measured loss "not acceptable". (c) Both published, (a) as the label, (b) as a second column.
  **Recommended: (a)**, the prereg sentence as written; the interval is always shown.
- **OD-7 8-bit.** The prereg rule names 4-bit only. (a) Apply the same 2-point rule to GPTQ int8 and label it, said in
  the amendment as an extension of the prereg's wording. (b) Publish int8's score and difference with no label.
  **Recommended: (a)**, so every row of the table reads the same way; (b) if the owner wants the prereg's words
  kept literally.
- **OD-8 When a score is not judged.** (a) A configuration with any failed request (no reply: transport error or
  timeout), or that stopped early, is unjudged and published with the reason; schema errors (a reply that is not
  the answer JSON) count as wrong, as EvalKit scores them, and their share is published beside the score. (b) As
  (a), and a configuration whose schema-error share is above a level the owner sets is also unjudged. **Recommended:
  (a)**: a malformed answer is part of what quantisation can break.
- **OD-9 Passes.** (a) One pass per configuration, plus a second pass of each fp16 configuration, to measure how far
  two greedy passes of the same model disagree (published as the noise floor next to every difference; the first
  pass is the score). (b) One pass each. (c) Three passes each, the mean as the score. **Recommended: (a)**: three
  extra fp16 passes cost about 0.5 GPU h and show whether a 2-point difference is above run-to-run noise.
- **OD-10 Re-run rule.** (a) None: a configuration that fails, is skipped or is unjudged is published as such and not
  re-run. (b) One re-run in a later session, both published. **Recommended: (a)**, as N3.1 and N4.1.
- **OD-11 Kaggle hours and sessions.** The free tier's weekly quota (about 30 h a week, reset 2026-12-12T00:00Z and weekly after) is shared
  with N4.1's sessions. (a) The plan's two sessions (below), each started only when `kaggle quota` covers its worst
  case plus 0.5 h after the worst-case remainder of every session still running (D-14's rule), smallest first,
  after N4.1's running sessions; up to the plan's worst-case total. (b) One session with all 12 configurations.
  **Recommended: (a)**.

## GPU-hour estimate
From N3.1's measured minutes on the same Kaggle T4s (`ibench.n51.estimate`, tests/test_n51_plan.py): per
configuration, the checkpoint's fetch minutes and the engine start (bench start to its first run's sampler start)
measured in results/n31-s*, plus the eval: questions x passes x (output tokens + 0.1 x prompt tokens) / N3.1's
median tokens/s at concurrency 16 on the short cell for that block, x 1.2 for structured output. Assumed, named in
the plan: 530 prompt tokens per question (2,014 characters median at 4 per token, plus the chat template), 150
output tokens expected, the 512-token cap for the worst case, 0.1 prefill weight (N3.1's), 1.2 for structured output.
Each session adds its setup (the largest measured, 3.9 min). Expected = those numbers x 1.5 safety (D-9.3).
Worst case = every step at its full budget (as N3.1 and N4.1), capped at Kaggle's 9 h session limit. The plan's
numbers (proposal, OD-2 a, OD-4 a, OD-5 a, OD-9 a) are in RUN-STATE.md and printed by `ibench quality budget`.

## Risks
- Structured output may not run on sm75 under a quantised kernel; that configuration then fails its first requests
  and is published as unjudged (OD-8), not scored on errors.
- PubMedQA may be in the training data (above); a precision difference is still within one model.
- Greedy decoding on a GPU is not bit-exact across batch shapes; OD-9 a measures how much that moves the score.
- EvalKit's internal names used here can change in a later release; the exact pin and the import test hold them.
