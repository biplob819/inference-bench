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
