# Decisions

<!-- One entry per decision, newest last. Read the last entry for the next number; never reuse one. -->

## D-1: Use Build Harness for this repository

**Date:** 2026-12-05 · **Decided by:** owner

**Context:** Agents repeat mistakes and drift without gates and memory.
**Decision:** Build node by node behind `node_start.py` and `node_converge.py`; record decisions here and lessons in `docs/lessons.md`.
**Strongest argument against:** The ceremony slows the first week.
**Why it loses:** Each gate is written once and then runs for free on every node.
**Reopen if:** The gates cost more time than the defects they catch.

## D-2: Harness design choices in N1.1 (mock server, timing, shared schema fields)

**Date:** 2026-12-05 · **Decided by:** builder, within Tech Spec §1-3 (engineering call; no scope change)

**Context:** N1.1 had to make the load generator's timings trustworthy on CPU and fix the shared schema the other three repos pin.
**Decision:**
1. The mock server runs on aiohttp. Each token is due at a deadline counted from the request's arrival (`sleep_until`), finishing the last 2 ms by yielding, so `asyncio.sleep` overshoot (about 2 ms per call on macOS) never builds up across tokens.
2. Timing tests run the mock on its own thread and event loop (`ThreadedMockServer`), the way a real engine runs in its own process. Sharing one loop charged about 2 ms of the mock's work to the client at concurrency 4.
3. The 5 ms TTFT tolerance from Tech Spec §8 stands. What remains, about 2.3 ms at idle, is client-side HTTP overhead: connection handling, request serialisation and stream parsing in httpx. The raw socket round trip is only 0.2-0.3 ms. Any httpx-based client would see this overhead, and it leaves about 2.7 ms of headroom. (Corrected by the N1.1 verifier re-check.)
4. Tech Spec §3 schema v1 gains these fields:
   - `requests.start_s`: send time, needed for gpu-cluster-scheduler replay traces.
   - `runs.cell`, `runs.mode` (closed/open) and `runs.arrival_rate_rps`, so open-loop runs are distinguishable.
   - `runs.simulated`, with a check that a mock-engine run is always `simulated=true`.
   Failed requests stay in the table with `ok=false` and an error.
**Strongest argument against:** Changing the Tech Spec schema in the first node means the Tech Spec and the code now differ.
**Why it loses:** The new fields only add to the schema, `schema_version` is "1" from the start, and nothing consumed the schema yet. The Tech Spec gets the same fields in N6.1's docs pass.
**Reopen if:** A real engine's TTFT on GPU disagrees with the client's numbers by more than the localhost overhead.

## D-3: N1.1 fixes after the verifier's FAIL (amends D-2)

**Date:** 2026-12-05 · **Decided by:** builder, within Tech Spec §1-3 and §8 (engineering call; no scope change)

**Context:** The N1.1 verifier failed IB-01 on nine findings, three of them high. The API key could reach raw results in an error string. The timing test was flaky under CPU load. The ITL check could not tell ITL that included the TTFT wait.
**Decision:**
1. **Mock in its own process.** The mock runs in a separate process (`ProcessMockServer`), replacing the thread from D-2.2. A thread shares the interpreter lock with the client, so it was never really separate. Stats come over HTTP (`/mock/stats`).
2. **Timing tests on a busy host.** Timing tests skip, visibly and with the number, when a raw socket round trip to the mock has a p90 above 1.0 ms. On the 16-core dev machine the p90 was 0.20-0.30 ms idle and with 8 busy processes, and 1.9-3.6 ms with 16-32. The probe never calls ibench code, so a client bug that adds latency still fails the test: a +6 ms bug in TTFT fails. The 5 ms TTFT tolerance is unchanged; ITL and time per output token are held to 1 ms.
3. **API key.** It is stripped and checked once, before any request (`check_api_key`). An unsendable key stops the run with a message that never contains it. Every request error string is also scrubbed of the key (`redact`).
4. **Raw types before conversion.** The build checks raw JSON types field by field before it converts anything. `"false"`, `1.7` as an id and a missing `ok` all fail the build.
5. **Stricter schema.** Latencies must be finite. An ok row must have e2e >= ttft and no error. A run's mode must match its fields: closed means concurrency >= 1 and no rate; open means concurrency 0 and a rate.
6. **Bad responses.** A mid-stream error event, or a malformed chunk, marks that request failed. Any exception inside one request is caught there, so one request can never end the run.
7. **Token counts and pacing.** Token counts come from the server's `usage`, falling back to chunks when it is absent. A new `tpot_ms` column (time per output token after the first) stays right when engines stream several tokens per chunk. ITL stays per chunk.
8. **Mock always simulated.** Every mock response carries `X-Ibench-Mock: 1`. `ibench run --base-url` checks for it and records a mock endpoint as engine=mock, simulated=true, whatever `--engine` says.
9. **v1 grid in the package.** The v1 grid ships inside the package (`ibench/workloads/v1.yaml`, `load_workload("v1")`), so every repo pinning ibench runs the same grid. Tech Spec §2's `configs/workloads/` path changes accordingly.
10. **Open-loop timing in percentiles.** The open-loop schedule test checks never-early sends, median lateness < 3 ms and p90 < 15 ms, not a 15 ms maximum. On the dev machine an idle asyncio loop stalled up to 14.4 ms once in 20 s (15,408 wake-ups), so a maximum failed about 1 run in 20 for reasons outside ibench.
**Strongest argument against:** Skipping a proof test on a busy host means a saturated CI runner proves nothing for that dimension.
**Why it loses:** A skip shows up as skipped, with its reason, never as a pass. On a saturated host the benchmark's own numbers would be invalid too. The converge run that flips the row green happens on a quiet host, where the test runs.
**Reopen if:** CI shows these tests skipped on most runs. Then move the timing tests to a dedicated quiet runner rather than raise the tolerance.

## D-4: Spread across repeats, and the first GPU run's shape (N2.1)

**Date:** 2026-12-05 · **Decided by:** builder, within the owner's prereg (spread within 5%) and Tech Spec §5. This is an engineering call: it defines the metric, not the threshold.

**Context:** Prereg says "the spread across 3 repeated runs of any configuration stays within 5%" but does not define spread. It had to be fixed before any run, so the definition cannot be tuned to the result.
**Decision:**
1. **Spread** = (max − min) / median across the repeats of one configuration (same config_hash). It is computed for two metrics, and a configuration passes only if both are within the threshold:
   - output tokens per second: total output tokens of ok requests over the run's wall time, from the first send to the last finish
   - median TTFT
   Configurations that fail are reported, never dropped. Configurations with fewer than 2 repeats are not judged. Failed requests are counted per run, but they don't enter either metric. (Amended by D-6: a configuration is judged only with 3 valid repeats, and a run with any failed or timed-out measured request is invalid.)
2. **First run:**
   - vLLM, Qwen2.5-0.5B-Instruct (Apache-2.0), FP16, TP=1 on one Kaggle T4
   - the v1 `short` cell, closed loop at concurrency 1, 4 and 16
   - 64 requests plus 20 warm-up per level, 3 repeats
   - `ignore_eos`, so every request produces exactly 128 tokens
   - (Amended by D-8, for the second run: one untimed warm-up pass per level before its 3 timed repeats, never scored.)
3. **Engine server.** ibench starts the engine itself (`ibench bench`), in its own process group. That way the engine version and GPU samples (1 Hz, NVML or nvidia-smi) are recorded with every run, the engine's log is kept under `results/logs/`, and its tail is in the error when the engine fails to start. (Wording corrected 2026-12-07: it said the log tail was recorded with every run; the claims are now tested in tests/test_n21_claims.py, L-10.)
4. **vLLM version.** It is chosen from the driver's CUDA version: the latest release if CUDA ≥ 13, otherwise 0.32.0, the last CUDA 12.9 build. The version actually used is recorded in each run's `engine_version`. (Amended by D-7: the CUDA ≥ 13 path pins `vllm==0.34.0`, the latest on PyPI on 2026-12-07, and `engine_version` comes from the installed distribution's metadata.)
5. **The run's own proof.** `test_first_gpu_run_is_committed_with_its_spread_report` skips, visibly, only while no measured run is committed. It is IB-02's contract proof, and `proofs-run` fails any skipped proof, so N2.1 cannot converge without the real run. Without the skip, the always-failing test would block the pre-push gate, and so would block pushing the very code and tag the Kaggle notebook clones.
6. **Pre-run review fixes (2026-12-05, before any GPU run):**
   - Prefix caching is switched off explicitly (`--no-enable-prefix-caching`), because vLLM turns it on by default and every repeat reuses the same prompts.
   - The CUDA 12 fallback installs `vllm==0.32.0` from the vLLM wheel index with `--torch-backend=cu129`.
   - A GPU reading of "[N/A]" is stored as null.
   - An interrupt during engine start stops the engine.
   - A configuration whose repeat had no successful request is judged FAIL, with null spread, and spread.json is strict JSON. (Amended by D-6: such a run is invalid, so its configuration is unjudged, never a pass.)
   - The notebook writes `results/session.json` (versions, GPUs, hours) and `results/pip-freeze.txt` for the compute log.
   - GPU samples cover each run's warm-up as well as its measured requests. Their `t_s` counts from the sampler's start, not from the first measured send.
**Strongest argument against:** (max − min) / median with only 3 repeats is sensitive to a single outlier run, and a coefficient of variation would be steadier.
**Why it loses:** The prereg speaks of "spread", and readers take max − min literally. With 3 points, the CV and the range give the same ranking anyway. An outlier is exactly what a repeatability check should expose.
**Reopen if:** the owner wants a different repeatability statistic. That would be a prereg change, recorded before the next run.

## D-5: Landing the Kaggle zip (N2.1)

**Date:** 2026-12-07 · **Decided by:** builder, within N2.1's spec and the prereg (engineering call; no scope change)

**Context:** The owner brings back `n21_results.zip` from a free Kaggle session. Landing it by hand risks a typo in a run id, a missing provenance field, or an unsafe archive. Results are published pass or fail.
**Decision:**
1. `ibench land <zip>` treats the zip as untrusted: it reads the member list first, extracts with its own size-counting loop into a fresh temp folder, and only parses JSON, JSONL and parquet. It refuses absolute paths, `..`, backslashes, symlinks, special files, encrypted members, duplicate names, more than the size, entry and compression-ratio caps, and any member outside the notebook's `results/` layout.
2. It re-derives the tidy tables and the spread report from the raw run files and refuses when the zip's tables, manifest hashes or `spread.json` differ. It checks every run's git_sha against tag v0.2.0's commit (0b5b9cd, and the local tag if present) (amended by D-7.10: the commit of the notebook's tag, or `--tag` / `--sha`), engine, model, precision, provider, T4, driver, CUDA, engine version, prefix cache off, 9 runs (3 levels x 3 repeats), 64 requests, GPU samples, and no NaN. Every problem is listed.
3. The prereg sha256 is taken from the repo at the run's commit. The v0.2.0 notebook does not record one, so a missing `prereg_sha` in session.json is a warning; a wrong one is a problem. (Amended by D-7.10: the v0.2.1 notebook writes `prereg_sha256`; missing is a problem, or a warning when the session is partial.)
4. A run that failed lands as partial: `failed_step` in session.json (or `--failed-step`), a `results/partial.json` marker, and PARTIAL in the compute-log row. Its tables are optional. A zip with fewer than 9 runs and no failed_step is refused with the way to land it.
5. It refuses to land into a non-empty `results/` or over any existing run id. Merging a second session needs a rebuild of the tidy tables and is left to a later change.
6. The compute-log hours come from `session_hours` in session.json (run.json has a start time but no duration). The tool prints the row and the next commands; it never commits, edits the catalog or compute log, or pushes.
**Strongest argument against:** A strict contract check can refuse an honest run for a small deviation, which looks like hiding a failed result.
**Why it loses:** The refusal lists the problem and names the escape: land it as partial, with the failed step in the record. A deviation is published, labelled, never silently accepted or dropped.
**Reopen if:** The notebook changes what it writes (the tool and a test read the same session keys), or the owner wants second sessions merged. (Amended by D-8: a second session lands next to the first, in its own folder, with `--dest`; sessions are still never merged.)

## D-6: A failed or timed-out measured request makes its run invalid (N2.1)

**Date:** 2026-12-07 · **Decided by:** engineering-manager, before any measured run (pre-run review 2, findings 3 and 4)

**Context:** At v0.2.0 a failed or timed-out request never touched the verdict: it was counted, then left out of both spread metrics, and `all_pass` was true when nothing at all had been judged. A run that lost requests could pass the prereg's repeatability check on the requests that happened to succeed.
**Decision:**
1. **Invalid runs.** Any failed or timed-out measured request makes that run invalid. So does a run that stopped early (its `stop_reason` is not `completed`) or that has fewer request rows than it planned. An invalid run counts as unjudged: it never enters a spread, so its configuration cannot pass with it.
2. **Judged configurations.** A configuration is judged only with at least 3 valid repeats (the prereg's "3 repeated runs"; `--min-repeats 3`). Fewer valid repeats leave it unjudged, with the reason in its note.
3. **`all_pass`.** True only when every expected concurrency level (`--expect-concurrency 1,4,16`) has a judged configuration, nothing is unjudged and every judged configuration passes. spread.json publishes `judged`, `unjudged`, `passed`, `failed` and `missing_concurrency`.
4. **Published per run.** spread.json lists, per run, `failed_requests`, `timed_out_requests` (the httpx timeout errors: ReadTimeout, WriteTimeout, ConnectTimeout, PoolTimeout), `valid`, `invalid_reasons`, `wall_s`, tokens/s and median TTFT, invalid runs included.
5. **Wall time.** From the first send of any measured request to the last finish of a successful one, on the client's clock (`requests.start_s + e2e_ms / 1000`). For a valid run that is first send to last finish.
6. **No retries.** One request is one attempt and one record. `--timeout-s` (300 s in `ibench bench`) is a per-read limit: a request fails only when the engine sends nothing for 300 s; a stream that keeps producing tokens may take longer in total and still succeed.
**Strongest argument against:** One transient failure in 64 requests voids a whole run, and on a shared free GPU that could leave a level unjudged for a reason unrelated to repeatability.
**Why it loses:** The prereg is about repeating the same 64 requests. A run that lost one is not the same measurement, and judging it on the survivors would let failures hide spread. The failure is published, the level says unjudged, and a re-run is cheap at this size.
**Reopen if:** Failures turn out to be routine on Kaggle T4s; then the owner decides whether the prereg should allow a failure budget.

## D-7: Pre-run review 2 fixes before tag v0.2.1 (N2.1)

**Date:** 2026-12-07 · **Decided by:** builder, within N2.1's spec, D-4, D-5 and D-6 (engineering calls; no scope change)

**Context:** A second independent pre-run review (L-9) of the notebook at v0.2.0 returned NOT READY. These are the calls made while fixing it.
**Decision:**
1. **Sampling never comes from the model.** vLLM's `--generation-config` defaults to `auto` (checked in vLLM's `ModelConfig` at v0.32.0 and v0.34.0), which fills any request field left out from the model's generation_config.json. At revision 7ae5576 that file sets repetition_penalty 1.1, top_k 20, top_p 0.8 and temperature 0.7 (fetched from the model repo; not weights). At temperature 0 vLLM resets top_p, top_k and min_p itself, so repetition_penalty 1.1 is the one that would have applied. ibench passes `--generation-config vllm` and sends temperature 0, top_p 1.0, top_k -1, min_p 0, repetition_penalty 1.0, presence and frequency penalty 0, and ignore_eos in every request. run.json records the settings (`sampling`, `generation_config`) and both are in config_hash.
2. **The model revision is pinned.** `--revision 7ae557604adf67be50417f59c2c2f167def9a775`, the `sha` the Hugging Face API gives for Qwen/Qwen2.5-0.5B-Instruct's main branch on 2026-12-07 (reproduced from the API's metadata, without downloading weights). A vLLM bench refuses to start without a 40-character revision.
3. **What run.json records, and what config_hash covers.** run.json gains, within schema v1 and optional in raw files (so older runs still build): `model_revision`, `max_model_len`, `gpu_memory_utilization`, `generation_config`, `prefix_cache_flag` (the flag actually on the command line), `engine_extra_args`, `api`, `sampling`, `warmup_requests`, `requests`, `workload_version`, `gpu_index`, `host_gpu_count`, `warmup_failed`, `stop_reason`, `measured_t0_unix`, `sampler_t0_unix`, `measured_offset_s`, `gpu_sampler_error`, `gpu_sampler_failures`. config_hash is the sha256 of the run.json fields listed in `ibench.cli.HASHED_FIELDS`, so it can be recomputed from run.json alone. `--max-model-len`, `--gpu-memory-utilization` and `--revision` are bench flags; an `--engine-arg` that sets a flag ibench sets itself is refused.
4. **GPUs used, not GPUs on the host.** The notebook sets `CUDA_VISIBLE_DEVICES=0` and `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The GPUs used are the first `tp_size` of those CUDA_VISIBLE_DEVICES makes visible; `gpu_count`, `gpu_name` and `gpu_index` describe them, `host_gpu_count` the host. Only those GPUs are sampled. Integer CUDA_VISIBLE_DEVICES on a host with more than one GPU needs CUDA_DEVICE_ORDER=PCI_BUS_ID, because CUDA's default order need not be nvidia-smi's; a UUID, an unknown index, a MIG id or a repeated GPU are each handled or refused. Tech Spec section 6 prices `gpu_count`, the GPUs used.
5. **Liveness, consecutive failures and a deadline.** Before each run `ibench bench` checks the engine process is alive (`Popen.poll()`), and the stop rule checks it again before every request. It stops after 3 failed requests in a row. Why 3: under D-6 one failure already voids its run, so the stop never changes a verdict; it only bounds how long a broken session keeps going. A healthy engine on this run should fail no request, so 3 in a row with no success between means a dead or wedged engine, while 1 or 2 could still be a dropped connection. With a wedged engine at concurrency 1 it costs at most 3 x 300 s. `--deadline-s` (the notebook sets 10800 s, 3 h, inside Kaggle's 12 h and inside the step's 200-minute budget) stops the session. In-flight requests finish; no new one starts. The reason is recorded in the cut-short run's `stop_reason` and in the bench record, and `ibench bench` exits non-zero, so the notebook records the failed step.
6. **The bench record.** `ibench bench` writes `results/logs/<stamp>-<engine>.json` next to the engine log, at start, again the moment the engine is spawned (its process group id, `engine_pgid`, before the health wait) and again when it ends: the full engine command, the engine's process group and whether it was stopped (`engine_stopped`), the stop reason, the deadline, the failure limit, the planned runs and the run ids in the order they ran. The notebook copies the command and stop reason into session.json. (Amended after the re-review of 5548ddd.)
7. **One clock for GPU samples and requests.** The sampler's `t_s` counts from its own start; requests' `start_s` from the measured start. run.json records `measured_offset_s` (the measured start on the sampler's clock, both from one `perf_counter`) and both starts as epoch seconds, so a GPU sample at `t_s` falls in the measured window when `measured_offset_s <= t_s <= measured_offset_s + max(start_s + e2e_ms / 1000)`.
8. **Warm-up and sampler failures are stored.** run.json counts failed warm-up requests (`warmup_failed`; warm-up stays out of the results otherwise) and keeps the sampler's last error and its failed reads. The stop rule covers the warm-up too.
9. **The notebook records every step.** train-to-serve's `run()` / `measured()` pattern: every step runs as its own process group with a time budget, and its exit code is kept. At the budget the step's group gets SIGTERM; `ibench bench` handles it by stopping the engine and recording `stop_reason` "terminated by SIGTERM ..." with `engine_stopped` true. After `KILL_GRACE_S` (30 s) the step's group gets SIGKILL. The vLLM engine runs in its own process group (so bench can stop all its workers), which a group kill of the step never reaches, so after every step, at the budget or not, the helper also SIGKILLs every engine group a bench record names and has not marked stopped. The first failure is recorded (`failed_step`, `error`, `error_tail`) and later steps are skipped; the session record is always written, with `prereg_sha256`, `engine_command`, `commit`, `started_at` and `session_hours`; the zip is always made; no cell raises: the last one prints a `!! FAILED` banner, because Kaggle may not keep the output of a saved version whose run errors. A missing nvidia-smi is a recorded failure (`detect-gpu`). The CUDA ≥ 13 path pins `vllm==0.34.0`. `engine_version` is read from the installed distribution (`importlib.metadata`). (Amended after the re-review of 5548ddd: the last cell raised, and the budget kill did not reach the engine's group.)
10. **Landing v0.2.1.** `ibench land` takes the expected tag from the notebook's `TAG` constant (or `--tag`) and its commit from this checkout (or `--sha`); a missing tag, a moved tag and a malformed sha are refused. It checks the new run.json fields, session keys, the engine command (in session.json and the bench record), the engine log (`enable_prefix_caching=False`, the revision), and recomputes spread.json with D-6's rule. In a partial landing, facts the failed step never reached (versions, the prereg hash, the command, GPU samples, a sampler error) are warnings; a wrong value stays a problem. A bench that stopped early (its record's `stop_reason` is not `completed`) makes the session partial even without a `failed_step`; the last run the record lists, when its own `stop_reason` is the record's, is the run that was cut short, and its missing request rows and its stop reason are warnings. Any other short or stopped run is still a problem. Failed GPU reads are a warning while they are at most 5% (`SAMPLER_FAILURE_LIMIT`) of a run's reads (failed plus successful) and the run has samples; more is a problem, or a warning in a partial session. Why 5%: at 1 Hz a 60-second run has about 60 reads, so 3 lost readings leave the utilisation and memory curve intact, while a sampler that fails more often than that is broken, not unlucky. (Amended after the re-review of 5548ddd: a bench cut short could not land even as partial, and one failed NVML read refused a complete run.)
**Strongest argument against:** Twenty optional run fields make the shared schema wider for the other three repos, and making them optional means an older ibench's runs still pass `build` without them.
**Why it loses:** They are additive and nullable, so v0.1.0 pins keep working, and the check that matters is at landing, which requires every one of them. A schema_version bump would break every pinned repo for no gain.
**Reopen if:** A consumer needs these fields to be required at build time; then bump `schema_version` in one step across the four repos.

## D-8: The N2.1 rerun: one untimed warm-up pass per level, and N2.1 closes on the second run (N2.1)

**Date:** 2026-12-09 · **Decided by:** the owner (the rerun, its shape and how N2.1 closes), from the question widget on 2026-12-09; the builder (how ibench, the notebook and `ibench land` carry it out, items 2 to 6, within the owner's words).

**The owner's decision, verbatim.** Asked what follows the first run's spread FAIL, the owner chose the option "Rerun with warm-up (Recommended)", whose text was:

> "Record a decision and a prereg note first: one untimed warm-up pass per level, then the same 3 timed repeats at the same 5%. One more free Kaggle run, about 10 min. Both runs are published, and N2.1 closes on the second."

**Context:** The first run (commit f456bde, 9 runs at tag v0.2.1) failed the prereg's 5% spread: c1 tokens/s 6.07% and c16 TTFT 15.31%; c4 passed. In both failing levels the first repeat (r0) was the outlier. That FAIL stays published under `results/`. Nothing in D-4 to D-7 said what follows a spread FAIL beyond publishing it, and the node's texts disagreed on whether a FAIL closes N2.1 (RUN-STATE, 2026-12-09).
**Decision:**
1. **The run shape (amends D-4.2; prereg amendment 1).** Before each concurrency level's 3 timed repeats, one warm-up pass runs at that level with the same request count and prompt set as a timed repeat: the same 64 measured prompts, after the same 20 per-run warm-up requests, on the same engine session. Everything else is the first run's: vLLM, Qwen2.5-0.5B-Instruct at revision 7ae5576, FP16, one T4, TP=1, the short cell, concurrency 1, 4 and 16, 3 timed repeats, the 5% threshold, the spread of D-4.1 and D-6.
2. **Order (builder).** A level's warm-up pass runs immediately before that level's first timed repeat: w c1, r0 c1, w c4, r0 c4, w c16, r0 c16, then r1 and r2 at each level as before. The timed runs keep the first run's order, so the two runs differ only by the warm-up passes. `ibench bench --warmup-pass` does it; without the flag nothing changes.
3. **Recorded as warm-up, never scored (builder).** A warm-up pass is written under `results/warmup/<run_id>/` (never `raw/`), its run id says `-warmup-` where a timed run says `-r0-`, and its run.json has `warmup_pass: true` and `repeat: -1`. It shares its level's `config_hash` (the hash covers neither field), which shows it is the same configuration. `ibench build` checks it and lists it in manifest.json `warmup_runs`, but never puts it in the tidy tables, so it is outside manifest `runs`, the spread, and anything built on the tables. A failed or short warm-up pass is published and changes no verdict. The shared tidy schema is unchanged: a scored run never carries `warmup_pass`, and a raw run that does is refused.
4. **Landing (builder; amends D-5.5).** `ibench land` requires one warm-up pass per level in a complete v0.2.2 session (`Contract.warmup_passes`, 0 for the first run's shape), checks each one's provenance like a timed run, refuses a manifest or bench record that does not list them, and lands and counts them (the PASS line and the drafted compute-log row name them, labelled not scored). Their failed or missing requests, a cut-short warm-up pass and missing GPU samples are warnings. Since `results/` holds the first run, the second lands into its own folder, `--dest results/n21-run2`, leaving every file of the first untouched; a run id already present anywhere under `results/` is refused.
5. **The prereg note comes first.** Amendment 1 in docs/prereg.md records this shape before the run and keeps the 5% threshold. The notebook pins that file's sha256 (`PREREG_SHA256`) and its setup step fails, recorded, under any other prereg. The notebook moves to tag v0.2.2; nothing else in it changes.
6. **How N2.1 closes.** Both runs are published, pass or fail. N2.1 closes on the second run, published pass or fail: its committed results and spread report are the node's deliverable, whatever the verdict. IB-02's contract proof is now `test_the_rerun_with_warmup_is_committed_with_its_spread_report`, which skips until the second run lands under `results/n21-run2/`; the first run's test stays and keeps checking that the first run stays published. criteria.md, the Tech Spec M2 line, graph.md and catalog IB-02 say this.
**Builder's note, 2026-12-09 (after the rerun; not a decision):** point 5's "nothing else in it changes" held for the run itself. Afterwards the notebook gained one setup step, `rm -rf results && mkdir results` after the clone, so a future run's spread covers only its own session (lesson L-15); `ibench land` landed this rerun from its own session regardless.
**Strongest argument against:** A warm-up added after a FAIL looks like changing the run until it passes.
**Why it loses:** The threshold, the metric and the 3 timed repeats are unchanged, the change is recorded in the prereg before the run, the first run's FAIL stays published, the warm-up passes are published too, and the second run closes N2.1 whether it passes or fails.
**Reopen if:** The owner wants a different repeatability statistic, more repeats or a different threshold; each is a prereg change recorded before the next run.

## D-9: How the N3.1 sweep is planned, run and landed (N3.1)

**Date:** 2026-12-09 · **Decided by:** the builder (engineering calls within D-4 to D-8). The sweep's content (models, precisions, concurrency, repeats, spread rule, speculative methods, re-runs, cells, the TP and prefix-cache comparisons, Kaggle hours) is the owner's: OD-1 to OD-10 in specs/N3.1-full-vllm-sweep/spec.md, `OWNER TO SET` until answered.
**Context:** N3.1 runs many configurations on the free tier (2x T4, about 30 GPU h a week, a 9 or 12 h session limit), across several Kaggle sessions, each landing on its own (L-15).
**Decision:**
1. **Blocks.** One engine start per block (model, revision, precision, TP size, prefix cache, speculative config, cell), every planned concurrency level in it, one untimed warm-up pass per level before its timed repeats (D-8's shape), one bench record. A block's id is its results folder, `results/n31-<session>/<block>/`.
2. **The plan is data.** `src/ibench/sweeps/n31.yaml` holds the models (pinned revisions, licences, vocabulary sizes), the run shape, the Kaggle limits, the estimate's assumptions, the owner slots and a proposal. The proposal sizes sessions and renders draft notebooks only; `ibench bench --sweep` refuses a measured run unless every owner slot, the plan's prereg sha256 and prereg amendment 2 are filled and the bench is exactly a planned block. Any measured vLLM bench with TP above 1, prefix caching, a speculative config or a non-FP16 precision is refused without `--sweep`.
3. **Sessions.** Packed in plan order up to 4.0 GPU h estimated (safety 1.5 included), well under the shorter published 9 h limit; a comparison group (TP 1 vs 2, prefix cache off vs on, speculative off vs each method) never splits. Bench's deadline is 1.5 x its block's estimate; its step budget adds 5 min; a block that cannot finish inside 9 h less a 15 min packaging reserve is skipped and recorded.
4. **Estimates** come from results/n21-run2 (timed run lengths per level, engine start, setup), scaled by named assumptions (spec, "Estimates"); session.json records the real hours.
5. **Fit.** Weights above 10 GB per GPU need TP 2 (Qwen2.5-7B fp16); asking for less is refused. No checkpoint is invented for a model x precision the plan has none for; it is listed. A model whose licence is not Apache-2.0 or MIT is refused when the plan loads.
6. **Schema.** run.json and tidy runs gain an optional `speculative_config` (canonical JSON or null), hashed only when set, so earlier config hashes are unchanged; schema_version stays "1"; ibench 0.3.0.
7. **Prereg.** Amendment 2 is drafted in docs/prereg-n31-draft.md, outside docs/prereg.md, so the N2.1 notebook's pinned sha256 and every other node stay as they are until the owner fills it.
8. **Landing.** `ibench land-sweep` applies `ibench land`'s rules per block, refuses anything outside this session's blocks unless it is byte-identical to committed results (set aside), publishes failed or skipped blocks as missing and blocks stopped early as partial, never invents a run, and never commits.
**Strongest argument against:** One engine start per block holds all levels of a configuration in one engine session, so a slow drift inside the session is not separated from concurrency.
**Why it loses:** N2.1 ran exactly this shape (one engine session, warm-up per level) and its verdicts were per level; restarting the engine per level would add 2 to 4 minutes per level (several GPU hours over the sweep) for an effect no run has shown.
**Reopen if:** A landed session shows drift within a block (for example r0 consistently off at every level), or the owner asks for a restart per level.

## D-10: The N3.1 sweep's content: OD-1 to OD-10 (N3.1)

**Date:** 2026-12-09 · **Decided by:** the owner, from the question widget on 2026-12-09 (four questions; the answers reached this build session through the orchestrating session, quoted as given). The builder only transcribed them into the plan and prereg amendment 2, and made no choice of its own.

**The owner's decisions, verbatim.**
1. Asked "N3.1 scope", the owner chose "Recommended plan (Recommended)". The option text was: everything listed, about 16.4 GPU h, 5 sessions of at most 4 h each. The question listed: models Qwen2.5 0.5B, 1.5B and 7B Instruct; precisions fp16, AWQ-int4, GPTQ-int4, GPTQ-int8; concurrency 1, 4, 16, 64, with 3 timed repeats after a warm-up; speculative decoding on 1.5B, ngram plus 0.5B as a draft; tensor parallel with 7B AWQ on 1 vs 2 GPUs; prefix caching off vs on, on 1.5B; medium and long prompts for the two small models in fp16. This settles OD-1, OD-2, OD-3, OD-4a, OD-5, OD-7, OD-8 and OD-9 at option (a).
2. Asked "Spread rule", the owner chose "Keep 5% everywhere (Recommended)". This settles OD-4b (a).
3. Asked "Failed cell", the owner chose "No re-run, publish (Recommended)". This settles OD-6 (a).
4. Asked "Kaggle hours", the owner chose "Up to 20 h from Dec 12 (Recommended)". This settles OD-10 (a).

**Context:** specs/N3.1-full-vllm-sweep/spec.md, "Owner decisions", gives each option with its GPU hours. The N2.1 c16 TTFT spread failed 5% twice (15.31%, 16.31%). Under answer 2 the same rule applies to every N3.1 level, so such cells are published as FAIL.
**Decision (as transcribed):**
1. `src/ibench/sweeps/n31.yaml` `owner:` holds the answers: roles small/mid/large = qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-7b at the pinned revisions; precisions fp16, awq-int4, gptq-int4, gptq-int8; concurrency 1, 4, 16, 64; 3 repeats; spread 5% for tokens/s and TTFT at every level (no higher TTFT threshold); speculative decoding on the mid model at fp16 on the short cell with ngram (k 4, lookup 4/2) and the small model as draft (k 4); no re-run (`rerun_failed: none`); the short cell for the grid plus medium and long for small and mid at fp16; TP 1 vs 2 on the large model at awq-int4; prefix caching off vs on for the mid model at fp16 on the shared-system-prompt cell; up to 20 Kaggle GPU hours from 2026-12-12. The plan estimates 16.39 h in 5 sessions; that is an estimate, not a measurement.
2. docs/prereg.md amendment 2 records the same, slot by slot, written by `ibench sweep prereg` from the plan and committed before any N3.1 measured run. The plan pins the file's sha256. `ibench bench --sweep` refuses a measured run unless the prereg hashes to that pin and every slot is exactly what the plan's decisions say, so a plan that differs from the prereg never runs.
3. The five session notebooks are re-rendered from the owner's decisions; they pin that sha256 and tag v0.3.0.
**Strongest argument against:** The builder recommended every option the owner chose, so the sweep's content is the builder's proposal.
**Why it loses:** Each question showed its options and their GPU hours, and the owner chose among them. The spread rule kept the prereg's 5% rather than loosening it after N2.1's FAILs.
**Reopen if:** The owner changes any answer before a session runs. That is a new prereg amendment, a re-rendered notebook set and a new tag, recorded before the run.

## D-11: Fixes from the pre-run review of v0.3.0 (N3.1)

**Date:** 2026-12-09 · **Decided by:** the builder (engineering calls within D-9 and D-10; no prereg slot changes).
**Context:** The pre-run review of a1569b4 came back NOT READY: B1 (the clone in Kaggle's saved output), M1 (the owner's 20 h not enforced across sessions), and minors 1 to 4 (spec, "Pre-run review of v0.3.0").
**Decision:**
1. The session notebooks clone into `/tmp/ibclone`; only the results zip goes to `/kaggle/working` (L-16).
2. `ibench sweep budget --session sN` runs before every session (RUN-STATE procedure rule). It refuses when the landed `session_hours` plus the session's worst case would pass the owner's 20 h. The worst case is every step at its full budget, capped at Kaggle's 9 h session limit. A refusal means stop and ask the owner before running.
3. A `fetch:<block>` step downloads each checkpoint a session has not used yet before its block's bench. Its budget is sized from the weights: the download at the measured rate, ten times slower, plus 3 min. The engine's 900 s health timeout then covers only loading. The bench, its flags and the prereg are unchanged.
4. session.json records `nvidia-smi topo -m` and `df -h /dev/shm` under `diagnostics`, unchecked.
5. The bench guard does not check `--deadline-s` (review minor 4, optional): the plan's deadline needs N2.1's committed results, which the session removes before any bench. It stays open.
**Strongest argument against:** A fetch step changes the notebook after the review that approved its shape.
**Why it loses:** It changes when the weights arrive, not what is measured. The engine start is not a preregistered metric, and the re-rendered notebooks go to the next pre-run review.
**Reopen if:** Kaggle's saved-output limit or download speed turns out different from what these assume.

## D-12: The owner's standing go to push main and tags, and the push record up to it

**Date:** 2026-12-09 · **Decided by:** the owner, from the question widget on 2026-12-09 at about 15:35Z (the answer reached this build session through the orchestrating session, quoted as given). Recorded by the builder, who made no choice of its own.

**The owner's decision, verbatim.** Asked "From now on, may I push main and tags to the biplob819 repos whenever a fresh review says READY or a verifier passes?", the owner chose "Yes, standing go (Recommended)".

**Context:** CLAUDE.md rule 6 needs the owner's explicit go for every push. Before this answer, the owner had given two explicit push approvals, both on 2026-12-05: the push of ibench v0.1.0 after the N1.1 review, and the push of the commits plus tag v0.2.0 after a READY pre-run re-check. Their words were not kept, so neither is quoted here. Every push of main to origin from this checkout, from `git reflog show --date=iso refs/remotes/origin/main` (local time +0530, UTC added; the reflog does not list tag pushes):

| Pushed (reflog) | UTC | main at | Tags on origin at that commit | The go |
| --- | --- | --- | --- | --- |
| 2026-12-05 19:55:34 +0530 | 14:25Z | 2ea4fb1 (W0.1) | none | not established by this record |
| 2026-12-05 21:57:55 +0530 | 16:27Z | f587ea2 (N1.1) | v0.1.0 | the owner's go, after the N1.1 review |
| 2026-12-05 23:01:56 +0530 | 17:31Z | 0b5b9cd (N2.1) | v0.2.0 | the owner's go, after the READY pre-run re-check |
| 2026-12-07 18:17:03 +0530 | 12:47Z | e61bd26 (N2.1) | v0.2.1 | none: pushed by Claude without an explicit go |
| 2026-12-09 11:05:40 +0530 | 05:35Z | ad935e4 (holds 8c582a5) | v0.2.2 (at 8c582a5) | none: pushed by Claude without an explicit go |
| 2026-12-09 12:16:51 +0530 | 06:46Z | 6d42ff7 (N2.1 green) | none | none: pushed by Claude without an explicit go |
| 2026-12-09 22:04:12 +0530 | 16:34Z | ace837e (N3.1) | v0.3.0 | this standing go, after the READY re-review of v0.3.0 |

The owner was told on 2026-12-09 that the 2026-12-07 and 2026-12-09 pushes before the standing go had no explicit go. Records that said the owner approved those pushes are corrected in the same commit as this entry (N2.1 tasks.md step 7, lesson L-8), and L-17 records the mistake.
**Decision (as given):**
1. From 2026-12-09, about 15:35Z, main and tags may be pushed to the biplob819 repos whenever a fresh review says READY or a verifier passes. That is the owner's go of CLAUDE.md rule 6 for such a push.
2. Builder's reading, not the owner's words: the go covers pushing main and tags, to the personal account only (`gh auth status` first, as the workspace rules say). It does not cover a push with no fresh READY review or verifier pass behind it, a force push, moving or deleting a pushed tag, a merge, paid GPU time or a run; each of those still needs its own go.
3. Each push under it is recorded in its node's RUN-STATE with the sha, the tag, and the review or verifier result it rests on.
**Strongest argument against:** A standing go drops the owner's look at each diff before it goes public, and L-8 leaves code written to forge results to diff review.
**Why it loses:** The owner chose it knowing that. Each push still rests on a fresh, independent review or verifier pass of what is pushed, and a bad push stays visible in a public history and is fixed by a new commit.
**Reopen if:** The owner withdraws or narrows the go, or a push under it publishes something its review missed.

## Owner-written decisions

The owner writes these entries, in the owner's own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why these models, engines and GPUs
- [ ] what makes time to first token vs throughput trade off as load rises
- [ ] what prefix caching and speculative decoding buy, and when they don't help
- [ ] what quantisation trades away, with the measured quality cost
- [ ] why splitting a model across 2 GPUs falls short of a 2x speed-up
- [ ] what prefill-decode disaggregation would change, using the measured numbers
- [ ] how utilisation drives cost, and where the rate card loses money
- [ ] what the owner would change at 100x scale.

## D-13: The N3.1 sweep starts on 2026-12-10, in this week's spare Kaggle hours (N3.1; amends OD-10's start date only)

**Date:** 2026-12-10 · **Decided by:** the owner, in a message to the orchestrating session at about 08:00Z, quoted as given: "i think we have hours left this week too. Check and run on kaggle whatever is pending".
**Context:** D-10 answer 4 (OD-10 a) set "Up to 20 h from Dec 12", and prereg amendment 2 says "up to 20 Kaggle GPU hours from 2026-12-12". At 08:04Z on 2026-12-10, `kaggle quota` reported GPU 5.36 h used, 24.64 h remaining of 30 h, refreshing 2026-12-12T00:00Z. The only Kaggle work ready to run in this workspace is this sweep (v0.3.0, READY re-review, pushed).
**Decision:**
1. The owner's words: run the pending Kaggle work in this week's remaining hours. The sweep is that work.
2. Orchestrator's reading, not the owner's words: only the start date of OD-10 moves, from 2026-12-12 to 2026-12-10. The cap of 20 Kaggle GPU hours for the whole sweep, every other owner slot, the plan, the notebooks and the prereg are unchanged. The procedure rule in RUN-STATE (land first, `ibench sweep budget`, rules 2a and 2b, the L-16 output check) applies to every session.
3. docs/prereg.md is not edited: its sha256 is pinned by the plan and tag v0.3.0. The earlier start is a published deviation from amendment 2's wording, recorded here, in RUN-STATE and in the write-up. It changes no measured quantity and no pass or fail rule.
**Strongest argument against:** The prereg's text says 2026-12-12, so a reader comparing the prereg to the run dates sees a mismatch.
**Why it loses:** The date only chose which week's free hours pay for the sweep; the 20 h cap that bounds it is unchanged and every measurement rule is the prereg's. The mismatch is disclosed, not hidden.

## D-14: No 20 h cap on the N3.1 sweep; use the full Kaggle weekly quota (N3.1; replaces OD-10's limit)

**Date:** 2026-12-10 · **Decided by:** the owner, in a message to the orchestrating session at about 08:55Z, quoted as given: "There is no 20 hour cap, if possible utilize fully the 30 hours".
**Context:** D-10 answer 4 (OD-10 a) and prereg amendment 2 set "up to 20 Kaggle GPU hours"; D-13 moved its start to 2026-12-10. At 08:54Z `kaggle quota` reported GPU 5.59 h used, 24.41 h remaining of 30 h, refreshing 2026-12-12T00:00Z; session s1 was running.
**Decision:**
1. The owner's words: no 20 h cap; use the 30 h weekly quota as fully as possible.
2. Orchestrator's reading, not the owner's words: the limit on the sweep is now Kaggle's own quota. Before each session, `kaggle quota` must show at least that session's worst case (from `ibench sweep budget --session sN`) plus 0.5 h left, after subtracting the worst-case remainder of every session still running. The "20 h" in `ibench sweep budget`'s output and the plan's `kaggle_hours.max_h` are no longer a stop; the command is still run for the worst case and the landed hours. Sessions may run at the same time, each on its own Kaggle machine, up to Kaggle's concurrency limit; each still lands on its own (`ibench land-sweep`) and its saved output is listed (L-16).
3. docs/prereg.md, the plan file and the notebooks are not edited (sha256 and tag v0.3.0 pinned). The removed cap is a published deviation from amendment 2's wording; it changes no measured quantity and no pass or fail rule.
**Strongest argument against:** Sessions started before earlier ones land are checked against worst cases, not measured hours.
**Why it loses:** The worst-case sum bounds the real use, and Kaggle itself refuses a session past the quota; nothing measured depends on the order.

## D-15: How N4.1 starts on the CPU before the owner's decisions (N4.1)

**Date:** 2026-12-10 · **Decided by:** the builder (engineering calls within D-4 to D-9). The SGLang comparison's content (hardware, engine version, grid, attention backend, speculative decoding, spread and re-run rule, cells, comparisons, Kaggle hours, any paid L4) is the owner's: OD-1 to OD-12 in specs/N4.1-sglang-comparison/spec.md, all `OWNER TO SET`.
**Context:** SGLang v1.0.0, read at its tag, allows sm75 at runtime but ships no sm75 code in its AOT kernel wheel, keeps AWQ on a dequantize path below sm80, and has had no non-Marlin GPTQ on CUDA since v0.5.20 (spec, "SGLang on a T4"). The PRD's fallback for an engine a T4 cannot run is a rented L4, which is paid.
**Decision:**
1. **Draft outside the prereg.** Amendment 3 is drafted in docs/prereg-n41-draft.md, every slot `OWNER TO SET` (as D-9.7). docs/prereg.md is unchanged, so its sha256 pinned by tag v0.3.0 stays valid.
2. **Refusal first.** `ibench bench --engine sglang` refuses every measured run while amendment 3 is missing or a slot is unfilled (`ibench.prereg.n41_prereg_unfilled`), and refuses anyway until N4.1's sweep plan exists. Speculative decoding on SGLang is refused until OD-6 is answered.
3. **Explicit settings on the SGLang command** (L-9, L-14): `--dtype float16`, `--sampling-defaults openai`, `--attention-backend triton` (the recommendation of OD-5; a constant until the owner answers), `--disable-radix-cache` for prefix caching off, `--revision`, `--context-length`, `--mem-fraction-static`. Flags ibench sets are refused through `--engine-arg`. GPTQ maps to `gptq_marlin`, the only GPTQ path SGLang v1.0.0 has on CUDA; a T4 plan leaves it out.
4. **Estimate from measurement.** N4.1's GPU hours come from N3.1's measured per-block minutes on the same T4s, with the engine factor and SGLang's setup time named as assumptions (`ibench.n41.ASSUMPTIONS`).
5. **No paid time is planned.** The L4 fallback is OD-12, stated and not sized in money.
**Strongest argument against:** Fixing the attention backend in the command before the owner answers OD-5 builds the recommendation into the code.
**Why it loses:** No measured run can happen before the owner answers, and an explicit backend is what L-9 asks for; if the owner picks another, the constant becomes a recorded setting before the plan is built.
**Reopen if:** The owner answers OD-5 other than (a), or OD-2's start check shows triton attention does not start on the T4.


## D-16: The N4.1 setup: every recommended option of OD-1 to OD-12, and the start check this week (N4.1)

**Date:** 2026-12-10 · **Decided by:** the owner, in the orchestrating session's question widget at about 16:00Z, two
answers quoted as given. N4.1 setup (OD-1 to OD-12, every recommended option): "Accept all (Recommended)". Start
check timing: "This week, when a slot frees (Recommended)".
**Context:** specs/N4.1-sglang-comparison/spec.md lists OD-1 to OD-12 with a recommendation each (D-15). OD-2 (a) is
a start check before amendment 3 is final; OD-6's recommendation is "decided by OD-2's check". `kaggle quota` refreshes
at 2026-12-12T00:00Z.
**Decision:**
1. The owner's words: "Accept all (Recommended)" and "This week, when a slot frees (Recommended)".
2. Orchestrator's reading, not the owner's words: Kaggle's 2x T4 only, fp16 and AWQ, no GPTQ (OD-1 a); OD-2's start
   check first (OD-2 a); SGLang 1.0.0, commit 168f85b3 (OD-3 a); 15 blocks, 60 cells (OD-4 a); triton attention
   (OD-5 a); speculative decoding decided by the start check: NGRAM and STANDALONE if both start, none if neither does
   (OD-6); 5% spread everywhere (OD-7 a); no re-run (OD-8 a); concurrency, repeats, cells and the vLLM side as N3.1
   (OD-9 a); TP and prefix-cache comparisons as N3.1 (OD-10 a); up to 20.07 Kaggle GPU hours for the sweep (OD-11 a);
   no paid L4 (OD-12: nothing planned or spent).
3. Orchestrator's reading of the timing answer: the start check runs this week, as soon as one of Kaggle's two
   session slots is free and `kaggle quota` covers its worst case plus 0.5 h; the sweep runs next week, after the
   quota resets at 2026-12-12T00:00Z.
4. Amendment 3 stays a draft (docs/prereg-n41-draft.md) until the start check lands: OD-2 says the plan and
   amendment 3 are set to what started. docs/prereg.md is unchanged.
**Strongest argument against:** OD-6 is left to a check whose result nobody has seen, so part of the prereg is
decided by a run.
**Why it loses:** The check scores nothing and publishes no timing; it only says which configurations start on a T4,
and amendment 3 is written from it before any measured run.
**Reopen if:** The start check shows fp16 or AWQ cannot start on the T4 (then OD-1 b or c, and OD-12, go back to the
owner), or the quota cannot cover the sweep next week.

## D-17: small-fp16-tp1-medium's repeat r2: no reopen, disclosed (N3.1; answers D-9's reopen condition)

**Date:** 2026-12-10 · **Decided by:** the owner, in the orchestrating session's question widget at about 16:00Z,
quoted as given: "No reopen, disclose it (Recommended)".
**Context:** D-9's "Reopen if" names "a landed session shows drift within a block (for example r0 consistently off
at every level)". In small-fp16-tp1-medium (session s1) the same repeat, r2, is farthest from the level's TTFT median
at all four levels; that block's TTFT spread is 1.00% at c1 and 0.70% at c64 (PASS) and FAILs at c4 and c16. In no
other block is one repeat farthest at every level, for TTFT or tokens/s (report "Repeat patterns (D-9)").
**Decision:**
1. The owner's words: "No reopen, disclose it (Recommended)".
2. D-9 stands: one engine start per block, warm-up pass per level, no restart per level. The pattern is published in
   results/n31-report/report.md ("Repeat patterns (D-9)") and in N3.1's RUN-STATE results; no cell is re-run and no
   status changes.
**Strongest argument against:** A repeat consistently off is the drift D-9 said would reopen it, and a restart per
level would remove it.
**Why it loses:** It is one block of 21, two of its four levels pass, and the shape is disclosed with the data, so a
reader can weigh it; a reopen would change the run design after the results.

## D-18: The start-check fixes after session s1 (N4.1; builder calls)

**Date:** 2026-12-10 · **Decided by:** the builder (engineering calls inside D-16; the orchestrator asked for the fix and named the approach: find libcuda.so.1 at run time, link it as libcuda.so under /tmp, export the link path, fail fast and record).
**Context:** Session s1 counted 0 of 6 starts; every engine died at flashinfer's JIT link, `cannot find -lcuda` (L-18).
**Decision:**
1. **Link, do not install.** Setup runs `ibench start-check --link-libcuda /tmp/iblibcuda`. It takes the first libcuda.so.1 that is a file, from `ldconfig -p` (x86-64 entries first), then /usr/lib/x86_64-linux-gnu, /usr/local/nvidia/lib64, /usr/lib64 and /usr/local/nvidia/lib. It links that as /tmp/iblibcuda/libcuda.so and exports LIBRARY_PATH (gcc's link-time search path) and FLASHINFER_EXTRA_LDFLAGS (appended to flashinfer 0.7.4's link line). With none found, setup fails, recorded, and every start is skipped.
2. **Health on /health for SGLang**, which answers 503 until its warm-up is done; vLLM and the mock stay on /v1/models.
3. **GPU free before each start**: wait up to 120 s for the start's GPUs to be under 500 MiB used. An idle T4 shows a few MiB; an engine shows GBs. The start runs either way and the reading is recorded. 2 min per start goes into the worst case (3.08 h).
4. **Reading rule** in code (`ibench.n41_check.counts`), as the pre-run reviewer wrote it.
5. **Sessions land under results/n41-start-check/s<N>/**, each zip by itself; s1 is v0.4.0's.
6. **ibench 0.4.1**, notebook pinned to tag v0.4.1.
**Strongest argument against:** Linking against the real driver library instead of the toolkit's stub couples the build to the host's driver.
**Why it loses:** The modules are built on, and only run on, the same host and driver; the stub is not on the image, and the record names the file used.
**Reopen if:** A start fails at a link step again, or session s2 shows the GPU wait timing out between starts.

## D-19: OD-6 from the start check, amendment 3, and the N4.1 sweep plan (N4.1; the check's result and builder calls)

**Date:** 2026-12-11 · **Decided by:** no new owner decision. Item 1 applies D-16's own rule to the start check's result. Items 2 to 6 are builder calls inside D-16. Item 7 records a timing the orchestrator relayed.
**Context:** Start-check session s2 (tag v0.4.1) counted 6 of 6 starts under the reading rule, NGRAM and STANDALONE among them (results/n41-start-check/s2). D-16.2 says OD-6 is "decided by the start check: NGRAM and STANDALONE if both start, none if neither does".
**Decision:**
1. **OD-6 resolves to (a), NGRAM and STANDALONE**, by D-16's rule and the check's result. This is not a new owner decision.
2. **Amendment 3 is written into docs/prereg.md** from the N4.1 plan (src/ibench/sweeps/n41.yaml) by `ibench sweep prereg --plan n41`. Every slot comes from D-16's answers and item 1, and no slot is left OWNER TO SET. Two slots are readings, not words D-16 contains:
   - **Speculative decoding**: OD-6 (a) names the methods and the draft, not their settings. The slot uses SGLang 1.0.0's defaults, as the check ran them, and records what its engine log resolved (NGRAM 12 draft tokens, 1 step, top-k 10; STANDALONE 3 steps, top-k 1, 4 draft tokens).
   - **Kaggle hours**: OD-11 (a)'s 20.07 h, with no start date (item 7).

   docs/prereg-n41-draft.md is removed, as N3.1's draft was.
3. **Each sweep pins the prereg through its own amendment** (`ibench.prereg.prereg_through`). Amendment 3 was appended after amendment 2, so N3.1's pin (2b73b880...) still holds for the file through amendment 2. N4.1 pins the whole file (e31943b3...).
4. **Estimates come from measurement.** Each block takes its N3.1 measured minutes x 2.0 (OD-11 a's engine factor) x 1.5 safety. Each session adds 15 min setup x 1.5. Deadlines and step budgets follow N3.1's rules.
5. **Sessions are capped at a 4.5 h estimate and ordered smallest first** (`kaggle.session_order`). That gives 7 sessions, with worst cases from 3.83 to 6.63 h, all under Kaggle's 9 h. The first session can start inside this week's spare hours (item 7). Seven sessions carry seven setups, so the estimated total is 21.20 h, 1.13 h over OD-11's 20.07 h; four sessions would have matched it. That overrun is not decided here. `ibench sweep budget` still stops any session whose worst case, added to the landed hours, would pass 20.07 h. Whether to accept the overrun at estimate or merge sessions is the owner's call.
6. **ibench 0.5.0, tag v0.5.0** (not created by the builder). The start-check notebook pins the package's own tag. Start records name `requests_sent`, and the reading rule checks it against the requests list (v0.4.1's records have none).
7. **Timing, as relayed by the orchestrator on 2026-12-11, not the owner's words**: the owner wants this week's spare Kaggle hours used (12.63 h left at 2026-12-10 19:17Z; reset 2026-12-12T00:00Z). Sessions start as the quota allows under D-14's rule, smallest first. This replaces D-16.3's reading that the sweep comes next week.
**Strongest argument against:** Seven small sessions spend more setup time than four, and the estimate passes the owner's 20.07 h.
**Why it loses:** Only a small first session can start this week. The extra setups total 1.13 h at estimate. The landed-hours check stops before the owner's limit is passed in fact, and the overrun is put to the owner rather than absorbed.
8. **After the pre-run review of cebcda7 (2026-12-11; builder calls, and the orchestrator's on hours).**
   - **B1, option (a)**: keep what started. With speculative decoding SGLang 1.0.0 resets its max running requests to 48 (the other blocks resolve to 4096, and vLLM 0.34 ran all 64). So at concurrency 64 the two speculative blocks run at most 48 requests at once, and 16 of the 64 wait in the engine's queue. Amendment 3's speculative slot says so, and those c64 cells are measured and published as run.
   - **Option (b), not taken**: passing `--max-running-requests 64` would be a setting the start check never ran.
   - **S1**: landing enforces the resolved settings amendment 3 states (`server.SGLANG_SPEC_RESOLVED`).
   - **S2**: amendment 3 states three engine differences: decode CUDA graphs (sizes 1 to 8, against vLLM's up to 512), AWQ (SGLang's dequantize path, against vLLM's Marlin), and STANDALONE's 3 drafted tokens against vLLM's 4.
   - **Hours, the orchestrator's call, not the owner's words**: no merge; the 7 sessions stay. OD-11's 20.07 h is enforced on landed hours by `ibench sweep budget`, which adds the worst case of the session to start and of every running session. If that would pass 20.07 h, it refuses and the orchestrator asks the owner. The expected total is about 14.1 h.
   - Amendment 3 is rewritten before any N4.1 measured run; its prereg sha256 is now 83a6412c....

9. **Reopened after session s2 (2026-12-11; the orchestrator's engineering call, recorded by the builder).** Bench deadlines are step budgets, not prereg thresholds, so this needs no owner decision unless the hours cap is hit.
   - **Evidence**: s2's 7B AWQ blocks ran far over the 2.0x engine factor. TP 1 was stopped by its deadline (128.5 min) during c1's third repeat; its run starts project the whole block to about 143 min, 5.0x N3.1's 28.55 min. TP 2 took 75.5 min, 4.5x N3.1's 16.72. mid-fp16-tp1-medium (s1) took 1.5x.
   - **Factor**: the two AWQ blocks not yet run (small- and mid-awq-int4-tp1-short) are sized at 5.0x, with the 1.5 safety and N3.1's deadline rule (`estimate.block_factor`). Every fp16 block keeps 2.0x.
   - **Sessions**: they are now pinned (`kaggle.sessions`). s1-s6 stay exactly as tagged in v0.5.0 and run from it. s7 is split into s7 (three small fp16 blocks) and s8 (the two AWQ blocks), both at v0.5.1 (not created by the builder). Each session's notebook and landing use its own tag.
   - **No re-run**: large-awq-int4-tp1-short stays PARTIAL, published as is (OD-8 a).
   - **Hours**: the projected worst case is 34.44 h, over OD-11's 20.07 h (landed 4.439 h + s3's 4.82 h + s4-s8's 25.18 h). The expected total is 16.33 h. Nothing else is changed for it; it is the owner's call, put to the owner by the orchestrator.
   - **Hours after s3 landed (2026-12-11, from `ibench sweep budget --plan n41`; replaces the line above)**: landed 5.500 h (s1 1.001, s2 3.438, s3 1.061); worst case 5.500 + s4-s8's 25.18 h (4.67, 5.73, 5.68, 4.88, 4.22) = 30.68 h, over OD-11's 20.07 h; expected 5.500 + 10.08 h (1.86, 2.31, 2.38, 1.89, 1.64) = about 15.6 h. Updated in N5.1's sequence on the orchestrator's call, from the v0.5.1 review.

**Reopen if:** A session's measured hours show a sizing factor is far off again, or landed hours approach 20.07 h.

## D-20: How N5.1 scores quality with EvalKit before the owner's answers (N5.1; builder calls)

**Date:** 2026-12-11 · **Decided by:** the builder (engineering calls within the PRD's goal 3, Tech Spec sections 2 and
3, and D-4 to D-19). What N5.1 measures and how it is judged (task, questions, score, configurations, decoding, how
"within 2 points" is applied, 8-bit, when a score is unjudged, passes, re-runs, Kaggle hours) is the owner's: OD-1 to
OD-11 in specs/N5.1-quality-next-to-speed/spec.md, all `OWNER TO SET`. The 2-point threshold is the base prereg's.
**Context:** EvalKit is a separate repo (github.com/biplob819/evalkit, MIT), released on PyPI as `evalkit-harness`;
0.4.1 is git tag v0.4.1 at commit b4be5a5. Its `evalkit run` needs a claim extractor and at least one judge, which
are paid Claude or OpenAI calls, and its adapters send no sampling fields (its own D-22).
**Decision:**
1. **The pin.** `evalkit-harness[openai]==0.4.1`, exact, in ibench's optional extra `quality` and the dev group, never
   in ibench's core dependencies (the three repos that pin ibench do not inherit it); uv.lock holds the wheel's hash.
   The workspace's git-tag rule is for ibench itself; EvalKit is a released package. ibench uses EvalKit's public
   names and four internal ones (the PQA-L loader, the stratified sampler, the answer schema and parser, the
   OpenAI-compatible adapter), held by the exact pin; tests/test_n51_quality.py imports each one and checks the
   installed version.
2. **No `evalkit run`.** ibench calls EvalKit's task, loader, adapter, `label_correct`, `citation_valid` and bootstrap
   itself, so the free path needs no API key and no judge. EvalKit's headline (groundedness) is OD-3 b, paid.
3. **Sampling and attempts.** An adapter subclass sends every sampling field the plan sets in every request (vLLM's
   own fields through `extra_body`), as every ibench request does (L-14), and makes one attempt per question (D-6.6);
   a failed request is a record with its error.
4. **Records.** One JSONL line per question, written as it completes, so a run cut short keeps what it had; a run
   record with the provenance landing checks; the engine log; never written over.
5. **The draft amendment** is docs/prereg-n51-draft.md, outside docs/prereg.md (as D-9.7 and D-15.1), so the file N3.1
   and N4.1 pin keeps its bytes. It is headed "Amendment 4"; if another amendment is written first, the number moves.
   The plan pins the prereg through its own amendment (`prereg_through`, D-19.3).
6. **Estimate and sessions (the proposal).** Per configuration, N3.1's measured fetch minutes, engine start and
   tokens/s at c16 on the short cell for the same block, with the assumptions named in the plan (530 prompt tokens,
   150 output tokens expected, the 512 cap for the worst case, 0.1 prefill weight, 1.2 for structured output, 1.5
   safety). Two sessions split by model (s1: 0.5B and 1.5B; s2: 7B), worst cases 6.40 h and 7.11 h, under Kaggle's
   9 h. OD-11 (a)'s hours are those worst cases summed, 13.51 h; expected 3.28 h.
7. **libcuda.** Setup reuses D-18's link (`ibench start-check --link-libcuda`, unchanged) and exports it; none found is
   recorded and the session goes on, since vLLM ran N3.1 without it.
8. **Version and tag.** The plan names tag v0.6.0. ibench stays 0.5.0 in this build: N4.1's committed notebooks embed
   `__version__` (their `IBENCH_VERSION` and the start check's `TAG`), so a bump now would make them differ from what
   ibench renders while N4.1's sessions run from v0.5.0. The bump to 0.6.0 comes with the owner's answers, the
   amendment and the re-rendered N5.1 notebooks, after N4.1's notebooks are re-rendered by its own build or N4.1 has
   closed. A notebook rendered from the owner's answers refuses to render unless the plan's tag is `v{__version__}`;
   the committed notebooks are drafts from the proposal and say so, and `ibench quality run` refuses them anyway.
9. **Landing and report.** As D-5 and D-9.8: the zip is untrusted, every record is re-scored at landing and the zip's
   scores must match, a failed or skipped configuration lands as missing and one stopped early as partial, and the
   report recomputes every number from the landed records next to N3.1's speed for the same block.
**Strongest argument against:** Calling EvalKit's internal names ties ibench to EvalKit's internals, and a pinned
release cannot pick up EvalKit's fixes.
**Why it loses:** The exact pin makes an internal name as stable as a public one for this repo, the import test fails
first on any upgrade, and a fix is taken by a deliberate pin change with its tests, not silently.
**Reopen if:** The owner chooses OD-3 b (judges), EvalKit releases a public API for these names, or the first session
shows structured output does not run on sm75.

## D-21: N5.1's quality check: every recommended option of OD-1 to OD-11 (N5.1)

**Date:** 2026-12-11 · **Decided by:** the owner, in the orchestrating session's question widget at about 08:00Z,
quoted as given: "Accept all (Recommended)". The answer reached this build session through the orchestrating session.
**Context:** specs/N5.1-quality-next-to-speed/spec.md lists OD-1 to OD-11, each with options and a recommendation
(D-20). The base prereg's threshold, 4-bit within 2 points (0-100 EvalKit score) of FP16, was already the owner's.
**Decision:**
1. The owner's words: "Accept all (Recommended)".
2. Orchestrator's reading, not the owner's words: OD-1 a (PubMedQA PQA-L via EvalKit 0.4.1); OD-2 a (all 1,000
   questions); OD-3 a (label accuracy x 100, no judges, $0); OD-4 a (the 12 configurations N3.1 timed); OD-5 a (greedy,
   structured output, at most 512 output tokens, 16 requests in flight); OD-6 a (on the point estimate, the paired
   interval shown); OD-7 a (the 2-point rule applied to GPTQ int8, labelled as an extension of the prereg's wording);
   OD-8 a (a failed request or an early stop leaves a configuration unjudged; schema errors count as wrong); OD-9 a (a
   second fp16 pass as the noise floor); OD-10 a (no re-run); OD-11 a (two sessions, D-14's quota rule, smallest
   first, after N4.1's sessions still running; up to 13.51 Kaggle GPU hours, the sessions' worst cases summed).
3. Builder, transcribing: src/ibench/evals/n51.yaml `owner:` holds these answers (equal to its `proposal:`); amendment
   4 is written into docs/prereg.md by `ibench quality prereg --append`, appended after amendment 3, so N3.1's and
   N4.1's pins through their own amendments are unchanged (D-19.3); the plan pins the prereg through amendment 4
   (sha256 541a6a31a4bf852debb63839cb54f77844731549e09a995b04c599dffbdf76e3); docs/prereg-n51-draft.md is removed;
   ibench goes to 0.6.0 and the two session notebooks are rendered from the owner's answers, pinned to tag v0.6.0
   (named, not created). The Kaggle-hours slot also states the session order and the wait for N4.1's sessions, which
   OD-11 (a) says and the draft slot text had left out.
4. Before the bump, on the orchestrator's call: N4.1's finished start check was pinned to tag v0.4.1 (commit 6753c78,
   an N4.1 record fix), so the bump leaves `ibench n41 notebook --check` green.
**Strongest argument against:** The builder recommended every option the owner accepted, so N5.1's design is the
builder's proposal.
**Why it loses:** Each OD showed its options, their cost and the reason for the recommendation, the threshold was
already the owner's, and the one judgement call, OD-6, keeps the prereg sentence as written with the interval shown.
**Reopen if:** The owner changes any answer before a session runs: that is a new amendment, re-rendered notebooks and
a new tag, recorded before the run.

## D-22: N5.2's cost model and held-out check: every recommended option of OD-1 to OD-13 (N5.2)

**Date:** 2026-12-12 · **Decided by:** the owner, in the orchestrating session's question widget, quoted as given:
"Accept all 13 (Recommended)". The answer reached this build session through the orchestrating session.
**Context:** specs/N5.2-cost-model/spec.md lists OD-1 to OD-13, each with options and a recommendation. The base
prereg's threshold (a held-out configuration's measured cost per million tokens predicted within 15%) was already
the owner's. N4.1's session s8 was queued on Kaggle when the answer came, and its output is not opened until amendment 5
is reviewed and pushed.
**Decision:**
1. The owner's words: "Accept all 13 (Recommended)".
2. Orchestrator's reading, not the owner's words, every option a:
   - OD-1: Google Cloud's published on-demand T4 price, in one named region, read and dated.
   - OD-2: the GPU plus the smallest machine that can host it.
   - OD-3: the highest measured concurrency whose p95 time to first token stays within the latency target.
   - OD-4: a 2 second target.
   - OD-5: input and output tokens priced by measured prefill and decode time.
   - OD-6: an SGLang block of N4.1's session s8 as the held-out configuration. The option the owner accepted says "named in the prereg before s8 runs". When the answer came, s8 was already pushed and QUEUED on Kaggle; amendment 5 was committed while s8 was still QUEUED (status read without opening any output, 2026-12-12T06:47Z), and no s8 output was opened before amendment 5 was pushed.
   - OD-7: measured cost from that block's own measured tokens per second at the same operating point, price and
     utilisation.
   - OD-8: the nearest measured neighbour × a ratio measured on other pairs.
   - OD-9: the serverless price at the market median for a comparable model, with the margin shown at each utilisation.
   - OD-10: the dedicated price at the hourly price plus the same target margin.
   - OD-11: three serverless providers' dated lists for open models of similar size.
   - OD-12: the T4 only.
   - OD-13: per model, the cheapest configuration whose N5.1 verdict is reference or acceptable, from either engine.
3. Builder calls, naming what the answers leave open, written into prereg amendment 5 before any s8 result was opened.
   The s8 blocks were read from src/ibench/sweeps/n41.yaml `kaggle.sessions` only.
   - The held-out block: mid-awq-int4-tp1-short, the example OD-6 (a) named, rather than s8's other block,
     small-awq-int4-tp1-short.
   - The neighbour: the same block on vLLM in N3.1 (results/n31-s1).
   - The ratio: the geometric mean of SGLang over vLLM tokens per second on the two 7B AWQ pairs, TP 1 and TP 2. These
     are every landed SGLang AWQ block. The ratio is AWQ-specific because SGLang's AWQ path on the T4 differs from
     vLLM's (amendment 3).
   - The operating point: read from the held-out block's own measured cells, with predicted and measured cost at that
     level. This matches OD-7's "same operating point" and lets measured and predicted differ only by throughput. The
     prediction is fixed at every level beforehand, so no s8 number enters it.
   - For the check, the whole GPU-hour is charged to output tokens, so price and utilisation cancel.
   - The region: us-central1.
   - A missing block is published as not run, with no substitute.
**Strongest argument against:** The neighbour and ratio are builder choices made after the landed N3.1 and N4.1
numbers were seen. Another rule OD-8 (a) allows, SGLang's own mid-fp16-tp1-short × SGLang's AWQ-over-fp16 ratio on
the 7B at TP 2, gives a different prediction (about 33 tokens/s at concurrency 1 against 21.2). A 7B ratio may also
not carry over to a 1.5B model.
**Why it loses:** No s8 number was seen, so the choice cannot fit the held-out result. The chosen rule keeps the block,
precision and kernel path fixed and changes only the engine, using every landed SGLang AWQ pair. The alternative
crosses precision on one TP 2 pair and mixes the engines' different fp16 decode paths. Both predictions are on record
here, and the check is published pass or fail.
**Reopen if:** The owner changes an answer before s8's output is opened: that is a new amendment, recorded before
the check. After s8 is opened, no value in amendment 5 changes.
