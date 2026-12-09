# N3.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- IB-03:
  - The sweep plan (`src/ibench/sweeps/n31.yaml`) lists every owner decision (OD-1 to OD-10) as `OWNER TO SET` until the owner answers, and expands into blocks (one engine start each: model, revision, precision, tensor parallel size, prefix caching, speculative decoding, cell) and cells (block x concurrency level), with one untimed warm-up pass per level before its 3 timed repeats (the N2.1 rerun's shape, D-8).
  - The planner estimates each block's GPU time from N2.1's measured run times (results/n21-run2: run.json start times, the bench record and session.json), with every scaling assumption named in the plan, and packs the blocks into Kaggle sessions that each fit the session cap; the plan's total is set against the free tier's 30 GPU hours a week.
  - Every session has a manifest (`ibench sweep manifest`) with its blocks, the exact `ibench bench` command of each, the GPUs it uses and its estimate.
  - `ibench bench` plumbs tensor parallel 2 (both T4s used, both sampled, `gpu_count` 2), prefix caching on or off (the flag always explicit), quantised precisions (`--quantization` explicit) and the speculative config (`--speculative-config` JSON, recorded in run.json `speculative_config` and in config_hash); a test fixture checks each run.json field a block sets.
  - A measured sweep run is refused while any N3.1 prereg slot or owner decision is unfilled (`OWNER TO SET` or any placeholder kind), one refusal test per slot and per placeholder kind.
  - Each session has its own Kaggle notebook, rendered from the plan and checked byte-for-byte against the renderer, built from the N2.1 notebook and its fixes (the step helper, `rm -rf results` after the clone, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, the prereg sha256 pin), pinned to a tag not yet created.
  - `ibench land-sweep` lands one session's zip with `ibench land`'s rules applied per block (safe extraction, provenance against the block's contract, the bench record, the engine log, tables and spread recomputed, the L-15 rule), never over an existing run id, and partial sessions are labelled; it never commits, edits the catalog or compute log, or pushes.
  - `ibench sweep report` publishes tables per model x precision x concurrency, the spread per cell under the owner's spread rule, and every failed, unjudged or missing cell; nothing is dropped.
  - The sweep's measured sessions are committed under results/n31-<session>/ with their spread reports and logged in docs/compute-log.md, pass or fail (the contract test skips, visibly, until they land).
