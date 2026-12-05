# N2.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- IB-02:
  - The GPU sampler produces schema-valid gpu_samples rows at about 1 Hz from NVML or nvidia-smi output, and none on a machine without a GPU.
  - The engine server starts a command, waits for health, records the engine version, stops the whole process group, and fails with the log tail when the engine never becomes healthy.
  - `ibench bench` runs N repeats per concurrency with GPU samples attached, and refuses to run while prereg is unfilled.
  - The spread report computes (max - min) / median of output tokens/s and median TTFT per configuration, and flags any configuration over the threshold without dropping it.
  - The first real run (vLLM, one model, FP16, Kaggle T4, 3 repeats) is committed under results/ with its spread report, and logged in docs/compute-log.md, pass or fail.
