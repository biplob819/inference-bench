# N5.2 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- IB-06:
  - Every owner decision N5.2 needs (OD-1 to OD-13 in spec.md) is answered by the owner and recorded before the code that depends on it (answered 2026-12-12, D-22: every option a); the builder sets no threshold, price, margin or latency target.
  - Every GPU and market price lives in configs/prices/<yyyy-mm>.yaml with its source URL, region, what it covers and the date it was read; a test refuses a price without them; no provider's internal cost is guessed.
  - `ibench.cost` computes cost per million input and output tokens with the Tech Spec formula (gpu_count = the GPUs the run used, never the host's), at 30%, 60% and 90% utilisation, break-even utilisation and margin for the serverless and dedicated offers; each function is tested against hand-worked examples.
  - The operating point and the input/output split follow the owner's answers (OD-3 to OD-5) and are read from the committed results only (results/n31-*, results/n41-*), every number tracing to a results file.
  - results/tidy/cost.parquet passes the shared `cost` schema; the rate card and docs/rate-card.md are written by `ibench cost` from committed results and prices.
  - The held-out check (OD-6 to OD-8) is written into the prereg before the held-out measurement lands or the check is computed (amendment 5: SGLang's mid-awq-int4-tp1-short of N4.1 session s8, predicted from vLLM's same block times the SGLang-over-vLLM ratio on the two 7B AWQ pairs, at the block's own 2 s operating point), the cost code reproduces the predicted tokens per second amendment 5 records, and the result is published pass or fail against the base prereg's 15%.
  - The rate card never offers a precision whose N5.1 verdict is not acceptable or reference (if OD-13 a), and states every extrapolated number as such (OD-12).
