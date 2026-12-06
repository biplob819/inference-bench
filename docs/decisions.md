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
   Configurations that fail are reported, never dropped. Configurations with fewer than 2 repeats are not judged. Failed requests are counted per run, but they don't enter either metric.
2. **First run:**
   - vLLM, Qwen2.5-0.5B-Instruct (Apache-2.0), FP16, TP=1 on one Kaggle T4
   - the v1 `short` cell, closed loop at concurrency 1, 4 and 16
   - 64 requests plus 20 warm-up per level, 3 repeats
   - `ignore_eos`, so every request produces exactly 128 tokens
3. **Engine server.** ibench starts the engine itself (`ibench bench`), in its own process group. That way the engine version and GPU samples (1 Hz, NVML or nvidia-smi) are recorded with every run, the engine's log is kept under `results/logs/`, and its tail is in the error when the engine fails to start. (Wording corrected 2026-12-07: it said the log tail was recorded with every run; the claims are now tested in tests/test_n21_claims.py, L-10.)
4. **vLLM version.** It is chosen from the driver's CUDA version: the latest release if CUDA ≥ 13, otherwise 0.32.0, the last CUDA 12.9 build. The version actually used is recorded in each run's `engine_version`.
6. **Pre-run review fixes (2026-12-05, before any GPU run):**
   - Prefix caching is switched off explicitly (`--no-enable-prefix-caching`), because vLLM turns it on by default and every repeat reuses the same prompts.
   - The CUDA 12 fallback installs `vllm==0.32.0` from the vLLM wheel index with `--torch-backend=cu129`.
   - A GPU reading of "[N/A]" is stored as null.
   - An interrupt during engine start stops the engine.
   - A configuration whose repeat had no successful request is judged FAIL, with null spread, and spread.json is strict JSON.
   - The notebook writes `results/session.json` (versions, GPUs, hours) and `results/pip-freeze.txt` for the compute log.
   - GPU samples cover each run's warm-up as well as its measured requests. Their `t_s` counts from the sampler's start, not from the first measured send.
5. **The run's own proof.** `test_first_gpu_run_is_committed_with_its_spread_report` skips, visibly, only while no measured run is committed. It is IB-02's contract proof, and `proofs-run` fails any skipped proof, so N2.1 cannot converge without the real run. Without the skip, the always-failing test would block the pre-push gate, and so would block pushing the very code and tag the Kaggle notebook clones.
**Strongest argument against:** (max − min) / median with only 3 repeats is sensitive to a single outlier run, and a coefficient of variation would be steadier.
**Why it loses:** The prereg speaks of "spread", and readers take max − min literally. With 3 points, the CV and the range give the same ranking anyway. An outlier is exactly what a repeatability check should expose.
**Reopen if:** the owner wants a different repeatability statistic. That would be a prereg change, recorded before the next run.

## D-5: Landing the Kaggle zip (N2.1)

**Date:** 2026-12-07 · **Decided by:** builder, within N2.1's spec and the prereg (engineering call; no scope change)

**Context:** The owner brings back `n21_results.zip` from a free Kaggle session. Landing it by hand risks a typo in a run id, a missing provenance field, or an unsafe archive. Results are published pass or fail.
**Decision:**
1. `ibench land <zip>` treats the zip as untrusted: it reads the member list first, extracts with its own size-counting loop into a fresh temp folder, and only parses JSON, JSONL and parquet. It refuses absolute paths, `..`, backslashes, symlinks, special files, encrypted members, duplicate names, more than the size, entry and compression-ratio caps, and any member outside the notebook's `results/` layout.
2. It re-derives the tidy tables and the spread report from the raw run files and refuses when the zip's tables, manifest hashes or `spread.json` differ. It checks every run's git_sha against tag v0.2.0's commit (0b5b9cd, and the local tag if present), engine, model, precision, provider, T4, driver, CUDA, engine version, prefix cache off, 9 runs (3 levels x 3 repeats), 64 requests, GPU samples, and no NaN. Every problem is listed.
3. The prereg sha256 is taken from the repo at the run's commit. The v0.2.0 notebook does not record one, so a missing `prereg_sha` in session.json is a warning; a wrong one is a problem.
4. A run that failed lands as partial: `failed_step` in session.json (or `--failed-step`), a `results/partial.json` marker, and PARTIAL in the compute-log row. Its tables are optional. A zip with fewer than 9 runs and no failed_step is refused with the way to land it.
5. It refuses to land into a non-empty `results/` or over any existing run id. Merging a second session needs a rebuild of the tidy tables and is left to a later change.
6. The compute-log hours come from `session_hours` in session.json (run.json has a start time but no duration). The tool prints the row and the next commands; it never commits, edits the catalog or compute log, or pushes.
**Strongest argument against:** A strict contract check can refuse an honest run for a small deviation, which looks like hiding a failed result.
**Why it loses:** The refusal lists the problem and names the escape: land it as partial, with the failed step in the record. A deviation is published, labelled, never silently accepted or dropped.
**Reopen if:** The notebook changes what it writes (the tool and a test read the same session keys), or the owner wants second sessions merged.

## Owner-written decisions

The owner writes these entries himself, in his own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why these models, engines and GPUs
- [ ] what makes time to first token vs throughput trade off as load rises
- [ ] what prefix caching and speculative decoding buy, and when they don't help
- [ ] what quantisation trades away, with the measured quality cost
- [ ] why splitting a model across 2 GPUs falls short of a 2x speed-up
- [ ] what prefill-decode disaggregation would change, using the measured numbers
- [ ] how utilisation drives cost, and where the rate card loses money
- [ ] what he would change at 100x scale.
