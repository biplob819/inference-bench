# N2.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- IB-02:
  - The GPU sampler produces schema-valid gpu_samples rows at about 1 Hz from NVML or nvidia-smi output, and none on a machine without a GPU.
  - The engine server starts a command, waits for health, records the engine version, stops the whole process group, and fails with the log tail when the engine never becomes healthy.
  - `ibench bench` runs N repeats per concurrency with GPU samples attached, and refuses to run while prereg is unfilled.
  - The spread report computes (max - min) / median of output tokens/s and median TTFT per configuration, and flags any configuration over the threshold without dropping it.
  - The first real run (vLLM, one model, FP16, Kaggle T4, 3 repeats) is committed under results/ with its spread report, and logged in docs/compute-log.md, pass or fail.
  - `ibench land` refuses an unsafe zip (path traversal, absolute paths, symlinks, special files, encrypted members, size and compression limits, unexpected layout), checks the zip against the contract (tag v0.2.0's commit, prereg, engine and model versions, GPU, driver, NaN, failed_step) and lists every problem. On PASS it copies the results to results/, never over an existing run id, marks a failed_step run partial, and drafts the compute-log row and the next commands. It never commits, edits the catalog or compute log, or pushes.
