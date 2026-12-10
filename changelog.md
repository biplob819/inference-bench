# Changelog

<!-- One entry per node, tagged with the node id: the records gate looks for [<node>]. -->

## [W0.1] Repository and harness

- Build Harness installed: graph, catalog, gates, specs, decisions and lessons.
- 2026-12-05: PRD, Tech Spec, build graph seeded from the Tech Spec milestones, prereg template, Apache-2.0 licence and project docs.
- 2026-12-05: Prereg thresholds set by the owner: 3-run spread within 5%, held-out cost prediction within 15%, 4-bit acceptable within 2 points of FP16.
- 2026-12-05: Tests for the harness self-tests, the pre-push hook, a clean secret scan and CI running ruff and pytest.
- 2026-12-05: Verifier found four weak tests; all fixed and proven by breaking the guarded thing (L-2). W0.1 green.

## [N1.1] Harness on CPU (ibench 0.1.0)

- `ibench` library:
  - versioned workload grid (`configs/workloads/v1.yaml`) with seeded prompt synthesis
  - asyncio + httpx streaming load generator, closed loop and Poisson open loop
  - OpenAI-compatible mock server with injected TTFT and inter-token delay
  - shared schemas (runs, requests, gpu_samples, quality, cost) checked with pandera
  - raw → tidy parquet + manifest builder
  - `ibench mock | run | build`
- Against the mock, the load generator reproduces the injected TTFT and inter-token latency within 5 ms.
- Failed and timed-out requests are recorded with ok=false. Every mock run is marked simulated.
- `ibench run` refuses a measured run while docs/prereg.md has an unfilled threshold.
- Design calls recorded as D-2.
- Verifier FAIL fixed (D-3, L-3):
  - The API key is checked and scrubbed, and never written.
  - The mock runs in its own process, and timing tests skip visibly on a saturated host.
  - Raw JSON types are checked before the build converts anything.
  - Mid-stream errors and malformed chunks mark the request failed.
  - `tpot_ms` added.
  - A mock reached by URL is always recorded as simulated.
  - The v1 grid ships in the package.
- Verifier re-check PASS. Last 4 findings fixed (probe in its own process, open-loop cap, two guard tests, D-2.3 wording). IB-01 green; ibench v0.1.0.
- 2026-12-05: L-4: the hook test now requires a runnable hook; new `proofs-run` gate fails runtime-skipped proofs; prereg pattern widened; CI checked for `shell:`/`PYTEST_ADDOPTS`; PRDs quote prereg values; DATA_CARD filled from the owner's data choices.
- 2026-12-05: L-5: the hook test runs the real hook; proofs-run overrides addopts and counts passes; the owner's thresholds are checked verbatim in prereg and PRD; LICENSE pinned; data-card rows need https, a known licence and no weights; CI bans GITHUB_ENV/defaults.
- 2026-12-05 [N2.1] (building): GPU sampler, engine server, spread report (D-4), `ibench bench` / `ibench spread`, Kaggle notebook; ibench 0.2.0.
- 2026-12-05: L-6: proofs-run checks each cited test by name (JUnit); test command pinned to `-c pyproject.toml -o addopts=`; exact CI steps; exact licences.
- 2026-12-05: L-7: `conftest` gate pins every conftest.py by sha256; CI `runs-on` pinned; stricter licence notes.
- 2026-12-05: L-8: pytest plugin autoload off in every test command; pytest11 entry points banned.
- 2026-12-05 [N2.1]: pre-run review fixes (prefix caching off explicitly, cu129 wheel fallback, null GPU readings, engine never orphaned, strict-JSON spread, session.json); L-9.
- 2026-12-07 [N2.1]: `ibench land` (D-5): validates the owner's Kaggle zip against the contract and lands it in results/ (partial runs labelled), drafting the compute-log row; synthetic fixture zips in tests/fixtures/land.
- 2026-12-07 [N2.1]: claims tests (tests/test_n21_claims.py) and the spec's "Metrics on retry, timeout and error"; L-10..L-13 carried over from gpu-cluster-scheduler.
- 2026-12-07 [N2.1]: pre-run review 2 fixes for v0.2.1 (ibench 0.2.1; D-6, D-7, L-14):
  - every request sends explicit neutral sampling and vLLM gets `--generation-config vllm`, so nothing comes from the model's generation_config.json (Qwen's repetition_penalty 1.1); the model revision is pinned (`--revision 7ae5576...`)
  - a failed or timed-out measured request makes its run invalid; a configuration is judged only with 3 valid repeats; `all_pass` needs every expected level (1, 4, 16); spread.json publishes judged and unjudged counts and failures per run (D-6, engineering-manager)
  - `gpu_count` is the GPUs used (CUDA_VISIBLE_DEVICES), apart from `host_gpu_count`; only those GPUs are sampled; Tech Spec section 6 prices the GPUs used
  - `ibench bench` checks the engine is alive before each run, stops after 3 failed requests in a row or at `--deadline-s`, records why in run.json and a bench record next to the engine log, and exits non-zero
  - run.json records max-model-len, GPU memory utilisation, the prefix-cache flag passed, generation config, API, sampling, warm-up and request counts, revision, warm-up failures, sampler errors, and the measured window on the sampler's clock; config_hash is recomputable from run.json
  - the notebook runs every step through train-to-serve's `run()` / `measured()` helper (exit code, time budget, process-group kill), always writes session.json (`failed_step`, `error`, `error_tail`, `prereg_sha256`, the engine command, duration) and the zip, and raises only at the end; vLLM pinned to 0.34.0 on CUDA 13; tag v0.2.1
  - `ibench land` takes the expected commit from the notebook's tag (or `--tag` / `--sha`) and checks every new field; the contract test checks GPU samples per run, the engine log and all 3 x 3 runs; the spec documents the replayed fields' units and origins
- 2026-12-07 [N2.1]: re-review minors before v0.2.1 (D-7.6, D-7.9, D-7.10 amended): a bench cut short (deadline, 3 failures in a row, engine dead) lands as partial, its cut-short run published with warnings (three fixture zips); a bench record that stopped early makes the session partial; failed GPU reads are a warning up to 5% of a run's reads; `ibench bench` stops its engine on SIGTERM and names the engine's process group in its record as soon as it is spawned; the notebook's budget kill sends SIGTERM, then SIGKILL to the step and to any engine group left running; the last cell prints a FAILED banner instead of raising; "Save Version → Save & Run All" and the saved version's Output tab; a bench-level test for a deadline passing while the last run's requests are in flight; land compares the bench record's run ids in any order (bench writes them in the order they ran).
- 2026-12-09 [N2.1]: first Kaggle GPU run landed (free tier, T4, tag v0.2.1, 0.142 h, $0; 9 runs, every request ok): spread FAIL at the prereg's 5% (c1 tokens/s 6.07%, c16 TTFT 15.31%; c4 passes), published as preregistered; IB-02 stays building pending the verifier and the owner.
- 2026-12-09 [N2.1]: rerun prepared (D-8, the owner's decision; ibench 0.2.2, tag v0.2.2 local): prereg amendment 1 (one untimed warm-up pass per level before the 3 timed repeats, same 5%); `ibench bench --warmup-pass` writes warm-up passes under warmup/, listed in manifest.json `warmup_runs`, never in the tidy tables or the spread; `ibench land` checks, lands and counts them and lands a second session with `--dest results/<name>`; the notebook moves to TAG v0.2.2 and pins the prereg's sha256. criteria.md, Tech Spec M2, graph.md and catalog IB-02 now all say N2.1 closes on the second run, published pass or fail; IB-02's contract proof is the rerun's test. The first run's FAIL stays published. Not run, not pushed.
- 2026-12-09 [N2.1]: `ibench land` pre-run review 3 fixes (c6e715d): run ids must carry their level, repeat or warm-up label and hash; a warm-up pass must start before its level's r0; the bench record's run_ids in start order; reserved --dest names matched case-insensitively; a warm-up pass over the failed GPU-read limit is a warning (D-8.4); the rerun contract test requires each level's config_hash to equal the first run's.
- 2026-12-09 [N2.1]: `ibench land` lands only this session's runs (bebcf57, L-15): run folders the checkout already held must be byte-identical to the committed ones and are set aside; tables, manifest and spread are rebuilt from this session alone; the zip's mixed spread is kept as kaggle-spread-mixed-sessions.json, never the result. The notebook now empties results/ after the clone.
- 2026-12-09 [N2.1]: rerun with warm-up landed (Kaggle free tier, T4, tag v0.2.2, 0.158 h, $0; 9 timed runs, 3 untimed warm-up passes, every request ok): spread FAIL at the prereg's 5% (c1 tokens/s 0.69% / TTFT 1.00% PASS, c4 0.09% / 1.01% PASS, c16 0.10% / 16.31% FAIL), published as preregistered. N2.1 closes on this run (D-8.6).
- 2026-12-09 [N2.1]: IB-02 green after a fresh verifier PASS. N2.1 closes on the rerun (D-8.6), published as a spread FAIL at c16 TTFT 16.31%.

## [N3.1] Full vLLM sweep (ibench 0.3.0)

- 2026-12-09 [N3.1] (building, CPU only; nothing run on a GPU, nothing pushed, no tag):
  - the sweep plan `src/ibench/sweeps/n31.yaml`: models pinned to Hugging Face commits with licences, Kaggle limits, the estimate's named assumptions, owner decisions OD-1 to OD-10 all `OWNER TO SET`, and the builder's proposal (sizing and draft notebooks only); `ibench sweep plan | manifest | notebooks [--check] | report`
  - grid expansion into blocks (one engine start each) and cells; GPU-time estimates from N2.1's measured rerun; Kaggle sessions packed under a 4 h cap with comparison groups kept together (proposal: 21 blocks, 5 sessions, 16.39 GPU h estimated)
  - `ibench bench`: `--tp 2` on both T4s, explicit prefix-cache flag, quantised precisions `awq-int4`, `gptq-int4`, `gptq-int8`, `--spec-decode` with `--speculative-config`, `--sweep --block`; any measured N3.1 configuration is refused unless it is exactly a planned block of a filled plan under a filled prereg amendment 2 (docs/prereg-n31-draft.md, all slots `OWNER TO SET`)
  - run.json and tidy runs gain optional `speculative_config`, hashed only when set (earlier config hashes unchanged); ibench 0.3.0, schema_version "1"
  - one Kaggle notebook per session under notebooks/kaggle/n31/, rendered from the plan (drafts, pinned to the uncreated tag v0.3.0, prereg pin `OWNER TO SET`)
  - `ibench land-sweep`: one session's zip into results/n31-<session>/, `ibench land`'s rules per block; failed or skipped blocks published as missing, early stops as partial
  - `ibench sweep report`: every planned cell, PASS / FAIL / UNJUDGED / PARTIAL / MISSING under the owner's spread rule, lever ratios
  - builder calls D-9; DATA_CARD rows for the N3.1 candidate models
  - `harness/mutate_n31.py`: single-key break check of every new refusal and guard (224 of 224 caught at 26b6b6a; first pass and fixes in the N3.1 RUN-STATE)
- 2026-12-09 [N3.1] the owner's decisions (D-10: option (a) for OD-1 to OD-10, quoted verbatim): the plan's `owner:` filled; prereg amendment 2 appended to docs/prereg.md (sha256 2b73b88095b7e38502750ba1f1cb1a72de30f97170ccff21ed6645ecda81a910), written by the new `ibench sweep prereg`; the draft docs/prereg-n31-draft.md removed; the five session notebooks re-rendered from the owner's decisions, pinning that sha256 and tag v0.3.0; `ibench bench --sweep` now also refuses unless every amendment 2 slot is exactly what the plan's decisions say; `ibench sweep plan` checks the total against OD-10's 20 h (16.39 h estimated, fits); the N2.1 tests pin the prereg N2.1 ran under (the file's head before amendment 2); break check 237 of 237 caught at 3412664 (no bytecode in the scratch tree, so a same-size break never loads a stale .pyc)
- 2026-12-09 [N3.1] pre-run review fixes (D-11): the session notebooks clone into /tmp/ibclone, so only the zip is in Kaggle's saved output (L-16); `ibench sweep budget --session sN` stops a session whose worst case would take the landed hours past the owner's 20 h; a fetch step downloads each new checkpoint before its block's bench, its budget sized from the weights; session.json `diagnostics` (nvidia-smi topo -m, /dev/shm); neutral tag wording; prereg unchanged
- 2026-12-09 [N3.1] records: the pre-run re-check of v0.3.0 is READY; main (ace837e) and tag v0.3.0 pushed under the owner's standing go to push after a READY review or a verifier pass (D-12, the owner's widget answer, quoted); D-12 also lists every earlier push of main with its go, three of them made by Claude without one, and the records that said otherwise are corrected (L-8, N2.1 tasks step 7; lesson L-17); the RUN-STATE procedure rule gains the re-check's two limits of `ibench sweep budget` (unlanded sessions added by hand; Kaggle's quota page and a 0.5 h margin). No code, notebook or prereg change
- 2026-12-10 [N3.1] the five Kaggle sessions landed (results/n31-s1 to n31-s5; 8.157 session hours, free tier, D-13, D-14) and the write-up: `ibench sweep report` adds precision levers (each quantised block against fp16 at the same model, cell and TP, or a note where none exists), cell levers (medium and long against short), a same-session flag per comparison, TP scaling efficiency and a FAIL summary by metric, level, cell and session; tests/test_n31_results.py recomputes every quoted number from the landed tidy tables; results section in the N3.1 RUN-STATE (84 cells: PASS 67, FAIL 17, published as preregistered); IB-03 proof cell filled, row still building
- 2026-12-10 [N3.1] IB-03 green after a fresh verifier PASS: the owner's answer on D-9's reopen condition recorded (D-17, "No reopen, disclose it (Recommended)") and disclosed in the report ("Repeat patterns (D-9)") and the RUN-STATE; the verifier's minors closed: each report cell carries its decode ITL and a "Decode ITL across levels" check notes every lever ratio over a baseline cell slower per decode step than at its next level (mid-fp16-tp1-short c1 among three), the N3.1 compute-log rows name D-13 and D-14, and a test pins report.md to report.json; counts unchanged (PASS 67, FAIL 17). The owner's N4.1 setup answers are recorded as D-16

## [N4.1] SGLang comparison

- 2026-12-10 [N4.1] started on the CPU: SGLang v1.0.0 read at its tag for T4 (sm75) support per precision and feature (fp16 and AWQ allowed on sm75, AWQ on the dequantize path; GPTQ only through gptq_marlin, sm80+, since v0.5.20; no sm75 code in the AOT kernel wheel; radix cache on by default; `--sampling-defaults model` by default); owner decisions OD-1 to OD-12 open with recommendations; draft prereg amendment 3 (docs/prereg-n41-draft.md, every slot `OWNER TO SET`); `ibench bench --engine sglang` builds SGLang's launch command with every recorded setting explicit and refuses every measured SGLang run until amendment 3 is filled and the N4.1 plan exists; GPU-hour estimate per grid option from N3.1's measured block minutes (`ibench.n41`); builder calls D-15
- 2026-12-10 [N4.1] the owner's answers recorded (D-16: "Accept all (Recommended)" for OD-1 to OD-12; the start check "This week, when a slot frees (Recommended)"); the OD-2 start check: `ibench start-check` (six SGLang 1.0.0 starts on the T4, each recording start or no start, three untimed requests and the engine log, no timing) and its Kaggle notebook (notebooks/kaggle/n41/n41_start_check.ipynb, `ibench n41 notebook [--check]`), pinned to tag v0.4.0, worst case 2.88 GPU hours; ibench 0.4.0; amendment 3 stays a draft until the check lands
- 2026-12-10 [N4.1] start-check session s1 landed (results/n41-start-check/s1; a start check, not scored; 0.122 h, free): 0 of 6 starts counted, every engine dead at flashinfer's JIT link, `cannot find -lcuda`, an image fault, not a finding about SGLang on sm75 (L-18). Fix (D-18): `ibench start-check --link-libcuda` links the driver's libcuda.so.1 as libcuda.so under /tmp and the notebook exports LIBRARY_PATH and FLASHINFER_EXTRA_LDFLAGS to every start, or stops, recorded; SGLang health on /health; GPU memory free before each start; CUDA_HOME and its nvcc recorded; the intro names its tag; `--speculative-draft-model-revision` reserved; the N3.1 ITL note no longer calls small-fp16-tp1-short's c1 baseline slow. ibench 0.4.1, notebook pinned to v0.4.1, worst case 3.08 GPU hours
