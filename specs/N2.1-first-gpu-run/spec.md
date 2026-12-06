# N2.1: First GPU run

## Problem
The harness is proven against a mock. The first real number has to show that the same harness drives a real engine on a free GPU, records the GPU's state, and repeats closely enough to trust: within the owner's prereg spread of 5%.

## Scope
Delivers:
- `gpu.py`: a 1 Hz GPU sampler, using NVML when `pynvml` is installed and `nvidia-smi` otherwise, plus GPU detection (name, count, driver, CUDA). On a CPU machine it reports no GPU.
- `server.py`: start and stop an engine as a subprocess (vLLM first; any command, so the mock tests it), wait until healthy, record the engine version, keep the engine log.
- `spread.py`: per configuration, the spread across repeats of output tokens/s and median TTFT, checked against the prereg threshold (D-4).
- `ibench bench`: start the engine, detect the GPU, run the workload cell at each concurrency for N repeats with GPU sampling, write raw results (GPU samples included), stop the engine.
- `ibench spread`: the spread report from tidy results, written to `results/spread.json`.
- `notebooks/kaggle/n21_first_gpu_run.ipynb`: clone the repo at a tag (so docs/prereg.md is present), install, run `ibench bench` for one model in FP16 on one T4, build, check the spread, zip `results/` for download.
- `ibench land <zip>`: checks the owner's `n21_results.zip` against the contract and copies it into `results/`, or lists every problem (D-5). It never commits, edits a catalog row, edits the compute log or pushes.
- The first measured run, done by the owner on Kaggle, with results committed and logged in docs/compute-log.md.

Does not deliver: other models, precisions, tensor parallel, SGLang (N3.1, N4.1).

## Design
- The engine is a subprocess with its own process group, so stopping it also stops its workers. If it does not become healthy before the timeout, the run fails with the tail of the engine log. It is never treated as zero throughput.
- GPU samples are written per run (`gpu.jsonl`), so every measured run carries its GPU utilisation and memory.
- Spread (D-4): for each configuration (config_hash) with 2 or more repeats, compute output tokens/s per repeat (output tokens over the run's wall time) and median TTFT per repeat. Spread = (max - min) / median, for each metric. The configuration passes only when both are at or under the threshold. A failing configuration is reported and kept, never dropped (prereg: results are published pass or fail).
- Rejected alternative: coefficient of variation. It is less readable for 3 repeats and is not the "spread" the prereg names.

## Metrics on retry, timeout and error (L-13)
Each claim has a test in `tests/test_n21_claims.py` unless another file is named.
- **Retry:** none. One request is one attempt and one record; a failed attempt is a failed record, and the server sees exactly one request per record. Warm-up requests are also single attempts.
- **Timeout:** `--timeout-s` is a per-read limit (httpx), not an end-to-end limit. A stream that keeps producing tokens may run longer than the timeout and still be `ok`; silence for longer than the timeout fails the request with a `Timeout` error (tests/test_n11_loadgen.py for the hang case).
- **Per-request fields on failure** (`ok=false`, `error` set; tests/test_n11_loadgen.py and this file): `output_tokens` is 0 even if some tokens arrived; `ttft_ms` is kept when a first token arrived before the failure and is NaN otherwise; `itl_ms_*`, `tpot_ms` and `e2e_ms` are NaN. The row stays in `requests`.
- **Per-run metrics** (D-4.1): output tokens/s and median TTFT use ok requests only. Wall time runs from the first send of any request to the last finish of an ok request, so a failed request starts the clock but never extends it. Failed requests are counted per run (`failed_requests` in spread.json) and never dropped.
- **Warm-up:** warm-up requests are discarded, failures included; a failed warm-up neither stops the run nor appears in the results.
- **GPU samples:** one row per second per GPU. A reading the GPU cannot give is stored as null (D-4.6). A sampler that cannot read at all leaves its run with no samples; the reason is printed during the run and is not stored in the results (open gap).
- **Engine dying mid-run:** later requests fail with connection errors and are recorded as failed; `ibench bench` does not stop early (open gap).

