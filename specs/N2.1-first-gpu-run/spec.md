# N2.1: First GPU run

## Problem
The harness is proven against a mock. The first real number has to show that the same harness drives a real engine on a free GPU, records the GPU's state, and repeats closely enough to trust: within the owner's prereg spread of 5%.

## Scope
Delivers:
- `gpu.py`: a 1 Hz GPU sampler, using NVML when `pynvml` is installed and `nvidia-smi` otherwise, plus GPU detection (name, count, index, driver, CUDA) of the GPUs used, honouring CUDA_VISIBLE_DEVICES, apart from the GPUs on the host. Only the GPUs used are sampled (D-7.4). On a CPU machine it reports no GPU.
- `server.py`: start and stop an engine as a subprocess (vLLM first; any command, so the mock tests it), wait until healthy, record the engine version (installed distribution), keep the engine log. vLLM gets `--generation-config vllm` and the pinned `--revision` (D-7.1, D-7.2).
- `spread.py`: per configuration, the spread across valid repeats of output tokens/s and median TTFT, checked against the prereg threshold (D-4), judged only with 3 valid repeats, with `all_pass` only when every expected level passes (D-6).
- `ibench bench`: start the engine, detect the GPUs used, run the workload cell at each concurrency for N repeats with GPU sampling, write raw results (GPU samples included) and a bench record, stop the engine. It checks the engine is alive before each run and stops at its deadline or after 3 failed requests in a row, recording why (D-7.5).
- `ibench spread`: the spread report from tidy results, written to `results/spread.json`.
- `notebooks/kaggle/n21_first_gpu_run.ipynb`: clone the repo at a tag (so docs/prereg.md is present), install, run `ibench bench` for one model in FP16 on one T4, build, check the spread, and always write `results/session.json` and zip `results/`; every step goes through a helper that records its exit code, with a time budget and a process-group kill (D-7.9).
- `ibench land <zip>`: checks the owner's `n21_results.zip` against the contract (the commit of the notebook's tag, or `--tag` / `--sha`) and copies it into `results/`, or lists every problem (D-5, D-7.10). It never commits, edits a catalog row, edits the compute log or pushes.
- The first measured run, done by the owner on Kaggle, with results committed and logged in docs/compute-log.md.
- The second measured run (D-8): after the first run's spread FAIL, the owner chose a rerun with one untimed warm-up pass per level before its 3 timed repeats (`ibench bench --warmup-pass`; prereg amendment 1, same 5%). Warm-up passes are written under `warmup/` (`warmup_pass: true`, repeat -1), listed in manifest.json `warmup_runs`, landed and counted, and never scored. The second run lands in `results/n21-run2/` (`ibench land --dest`); the first stays in `results/`. Both are published, and N2.1 closes on the second, pass or fail.

Does not deliver: other models, precisions, tensor parallel, SGLang (N3.1, N4.1).

## Design
- The engine is a subprocess with its own process group, so stopping it also stops its workers. If it does not become healthy before the timeout, the run fails with the tail of the engine log. It is never treated as zero throughput.
- GPU samples are written per run (`gpu.jsonl`), so every measured run carries its GPU utilisation and memory, and run.json places the measured window on the sampler's clock (`measured_offset_s`, D-7.7).
- Every request sends explicit neutral sampling (temperature 0, top_p 1.0, top_k -1, min_p 0, repetition_penalty 1.0, presence and frequency penalty 0, ignore_eos), so nothing comes from the model's generation_config.json (D-7.1).
- Spread (D-4, D-6): for each configuration (config_hash) with at least 3 valid repeats, compute output tokens/s per repeat (output tokens over the run's wall time) and median TTFT per repeat. Spread = (max - min) / median, for each metric. The configuration passes only when both are at or under the threshold. A failing or unjudged configuration is reported and kept, never dropped (prereg: results are published pass or fail).
- Rejected alternative: coefficient of variation. It is less readable for 3 repeats and is not the "spread" the prereg names.

## Metrics on retry, timeout and error (L-13)
Each claim has a test in `tests/test_n21_claims.py` or `tests/test_n21_review2.py` unless another file is named.
- **Retry:** there are no retries. One request is one attempt and one record; a failed attempt is a failed record, and the server sees exactly one request per record. Warm-up requests are also single attempts.
- **Timeout:** `--timeout-s` (300 s in `ibench bench`) is a per-read limit (httpx), not an end-to-end limit. A request fails with a timeout error (ReadTimeout, WriteTimeout, ConnectTimeout or PoolTimeout) only when the engine sends nothing for 300 s; a stream that keeps producing tokens may run longer than 300 s in total and still be `ok` (tests/test_n11_loadgen.py for the hang case).
- **Per-request fields on failure** (`ok=false`, `error` set; tests/test_n11_loadgen.py and tests/test_n21_claims.py): `output_tokens` is 0 even if some tokens arrived; `ttft_ms` is kept when a first token arrived before the failure and is null otherwise; `itl_ms_*`, `tpot_ms` and `e2e_ms` are null. The row stays in `requests`.
- **Run validity** (D-6): any failed or timed-out measured request makes its run invalid, and so does a run that stopped early or has fewer request rows than planned. An invalid run is unjudged: it never enters a spread, so its configuration cannot pass. spread.json publishes per run `failed_requests`, `timed_out_requests`, `valid`, `invalid_reasons` and `wall_s`.
- **Per-run metrics** (D-4.1, D-6.5): output tokens/s and median TTFT use ok requests only (published for invalid runs too). Wall time runs from the first send of any request to the last finish of an ok request, on the client's clock, so a failed request starts the clock but never extends it.
- **Judged and passed** (D-6.2, D-6.3): a configuration is judged with at least 3 valid repeats; `all_pass` is true only when every expected level (1, 4, 16) is judged, nothing is unjudged, and every judged configuration passes.
- **Warm-up pass** (D-8): a level's untimed warm-up pass is a whole run before its first timed repeat, published under `warmup/` and never scored: its failed or missing requests change no verdict and are warnings when landing.
- **Warm-up:** warm-up requests are discarded from the results; failed ones are counted in run.json `warmup_failed` and do not make the run invalid. The stop rule covers them: 3 failed warm-up requests in a row stop the session.
- **GPU samples:** one row per second per GPU used. A reading the GPU cannot give is stored as null (D-4.6). A sampler that fails stores its last error and failed-read count in run.json (`gpu_sampler_error`, `gpu_sampler_failures`). `ibench land` accepts failed reads with a warning while they are at most 5% of a run's reads and the run has samples (D-7.10); more, or a run with no samples, is refused unless the session lands as partial.
- **Engine dying mid-run** (D-7.5): the stop rule sees the engine process gone, or 3 failed requests in a row, and stops sending; the cut-short run is written with its `stop_reason`, no later run starts, the bench record says why, and `ibench bench` exits non-zero. The same happens at `--deadline-s`. `ibench land` lands such a session as partial: the cut-short run (the bench record's last) is published with its missing rows and stop reason as warnings (D-7.10). A run whose last requests are still in flight when the deadline passes is complete: only a request still to be sent is stopped.
- **Step budget** (D-7.9): at the notebook's budget, bench gets SIGTERM and stops its engine before exiting; 30 s later SIGKILL goes to the step and to any engine group the bench record names that was not stopped. A run interrupted this way is not written; the bench record says `terminated by SIGTERM`.

## Results fields replayed downstream
gpu-cluster-scheduler builds its replay traces from these fields (Tech Spec section 3 lists the schema). `tests/test_n21_review2.py` checks that every field below is in the table it names, as `ibench bench` and `ibench build` write it.

| Field | Table | Unit | Origin | On failure |
| --- | --- | --- | --- | --- |
| `start_s` | `requests` | seconds | send time, from the run's measured start (`time.perf_counter()` when the measured pool starts) | kept: a failed request still has its send time |
| `e2e_ms` | `requests` | milliseconds | send to the end of the stream (`[DONE]`), client side | null when the request failed |
| `ttft_ms` | `requests` | milliseconds | send to the first text chunk, client side | kept if a first token arrived before the failure, else null |
| `tpot_ms` | `requests` | milliseconds per token | (last chunk - first chunk) / (output_tokens - 1) | successful requests only; null when the request failed |
| `output_tokens` | `requests` | tokens | the server's `usage.completion_tokens`, else the chunk count | 0 when the request failed (successful requests only) |
| `ok` | `requests` | bool | false on any HTTP error, stream error, malformed chunk, timeout or connection error | false; `error` says why |
| `cell` | `runs` | name | the workload cell (`short` for N2.1; prompt and output lengths in the v1 grid) | n/a: a run property |
| `mode` | `runs` | `closed` or `open` | closed loop (fixed concurrency) or open loop (Poisson arrivals) | n/a: a run property |
| `concurrency` | `runs` | requests in flight | the closed-loop level; 0 for open loop | n/a: a run property |
| `arrival_rate_rps` | `runs` | requests per second | the open-loop Poisson rate; null for closed loop | n/a: a run property |
| `simulated` | `runs` | bool | true for any mock-engine run (D-3.8); false for a real engine | n/a: a run property |
| `measured_offset_s` | `runs` | seconds | the measured start on the GPU sampler's clock (`gpu_samples.t_s`), D-7.7 | null when no sampler ran |
| `t_s` | `gpu_samples` | seconds | from the sampler's start, which comes before the run's warm-up | no row for a failed read; the error is in run.json |
