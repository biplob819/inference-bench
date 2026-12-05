# Changelog

<!-- One entry per node, tagged with the node id: the records gate looks for [<node>]. -->

## [W0.1] Repository and harness

- Build Harness installed: graph, catalog, gates, specs, decisions and lessons.
- 2026-12-05: PRD, Tech Spec, build graph seeded from the Tech Spec milestones, prereg template, Apache-2.0 licence and project docs.
- 2026-12-05: Prereg thresholds set by the owner: 3-run spread within 5%, held-out cost prediction within 15%, 4-bit acceptable within 2 points of FP16.
- 2026-12-05: Tests for the harness self-tests, the pre-push hook, a clean secret scan and CI running ruff and pytest.
- 2026-12-05: Verifier found four weak tests; all fixed and proven by breaking the guarded thing (L-2). W0.1 green.

## [N1.1] Harness on CPU (ibench 0.1.0)

- `ibench` library:
  - versioned workload grid (`configs/workloads/v1.yaml`) with seeded prompt synthesis
  - asyncio + httpx streaming load generator, closed loop and Poisson open loop
  - OpenAI-compatible mock server with injected TTFT and inter-token delay
  - shared schemas (runs, requests, gpu_samples, quality, cost) checked with pandera
  - raw → tidy parquet + manifest builder
  - `ibench mock | run | build`
- Against the mock, the load generator reproduces the injected TTFT and inter-token latency within 5 ms.
- Failed and timed-out requests are recorded with ok=false. Every mock run is marked simulated.
- `ibench run` refuses a measured run while docs/prereg.md has an unfilled threshold.
- Design calls recorded as D-2.
- Verifier FAIL fixed (D-3, L-3):
  - The API key is checked and scrubbed, and never written.
  - The mock runs in its own process, and timing tests skip visibly on a saturated host.
  - Raw JSON types are checked before the build converts anything.
  - Mid-stream errors and malformed chunks mark the request failed.
  - `tpot_ms` added.
  - A mock reached by URL is always recorded as simulated.
  - The v1 grid ships in the package.
- Verifier re-check PASS. Last 4 findings fixed (probe in its own process, open-loop cap, two guard tests, D-2.3 wording). IB-01 green; ibench v0.1.0.
