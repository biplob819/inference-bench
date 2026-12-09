# N2.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- IB-02:
  - The GPU sampler produces schema-valid gpu_samples rows at about 1 Hz from NVML or nvidia-smi output, and none on a machine without a GPU.
  - The engine server starts a command, waits for health, records the engine version, stops the whole process group, and fails with the log tail when the engine never becomes healthy.
  - `ibench bench` runs N repeats per concurrency with GPU samples attached, and refuses to run while prereg is unfilled.
  - The spread report computes (max - min) / median of output tokens/s and median TTFT per configuration, and flags any configuration over the threshold without dropping it.
  - A run with any failed or timed-out measured request is invalid; a configuration is judged only with 3 valid repeats, and `all_pass` holds only when every expected level (1, 4, 16) is judged and passes (D-6).
  - `ibench bench` sends explicit neutral sampling, passes `--generation-config vllm` and the pinned revision, records the GPUs used apart from the host's, checks the engine is alive before each run, stops at its deadline or after 3 failed requests in a row, and records why (D-7).
  - The notebook runs every step through a helper that records its exit code under a time budget with a process-group kill, always writes session.json and the zip, and raises only at the end (D-7.9).
  - The second real run (vLLM, one model, FP16, Kaggle T4, 3 timed repeats, each level after one untimed warm-up pass; D-8) is committed under results/n21-run2/ with its spread report, and logged in docs/compute-log.md: N2.1 closes on the second run, published pass or fail. The first run (tag v0.2.1, spread FAIL) stays committed under results/ with its spread report, pass or fail.
  - `ibench bench --warmup-pass` runs one warm-up pass per level, just before its first timed repeat, with the same requests and prompts; it is written under warmup/ (warmup_pass true, repeat -1), listed in manifest.json `warmup_runs`, and never enters the tidy tables or the spread (D-8).
  - `ibench land` refuses an unsafe zip (path traversal, absolute paths, symlinks, special files, encrypted members, size and compression limits, unexpected layout), checks the zip against the contract (the commit of the notebook's tag or `--tag` / `--sha`, prereg sha256, engine and model versions, the pinned model revision, neutral sampling, one GPU used, driver, NaN, the engine command and log, the bench record, failed_step) and lists every problem. On PASS it copies the results to results/, never over an existing run id, marks a failed_step run partial, and drafts the compute-log row and the next commands. It checks one warm-up pass per level like a timed run, lands and counts it, never scores it, and lands a second session into its own folder with `--dest results/<name>`, leaving the first untouched (D-8). It never commits, edits the catalog or compute log, or pushes.
