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
- 2026-12-05: L-4: the hook test now requires a runnable hook; new `proofs-run` gate fails runtime-skipped proofs; prereg pattern widened; CI checked for `shell:`/`PYTEST_ADDOPTS`; PRDs quote prereg values; DATA_CARD filled from the owner's data choices.
- 2026-12-05: L-5: the hook test runs the real hook; proofs-run overrides addopts and counts passes; the owner's thresholds are checked verbatim in prereg and PRD; LICENSE pinned; data-card rows need https, a known licence and no weights; CI bans GITHUB_ENV/defaults.
- 2026-12-05 [N2.1] (building): GPU sampler, engine server, spread report (D-4), `ibench bench` / `ibench spread`, Kaggle notebook; ibench 0.2.0.
- 2026-12-05: L-6: proofs-run checks each cited test by name (JUnit); test command pinned to `-c pyproject.toml -o addopts=`; exact CI steps; exact licences.
- 2026-12-05: L-7: `conftest` gate pins every conftest.py by sha256; CI `runs-on` pinned; stricter licence notes.
- 2026-12-05: L-8: pytest plugin autoload off in every test command; pytest11 entry points banned.
- 2026-12-05 [N2.1]: pre-run review fixes (prefix caching off explicitly, cu129 wheel fallback, null GPU readings, engine never orphaned, strict-JSON spread, session.json); L-9.
- 2026-12-07 [N2.1]: `ibench land` (D-5): validates the owner's Kaggle zip against the contract and lands it in results/ (partial runs labelled), drafting the compute-log row; synthetic fixture zips in tests/fixtures/land.
- 2026-12-07 [N2.1]: claims tests (tests/test_n21_claims.py) and the spec's "Metrics on retry, timeout and error"; L-10..L-13 carried over from gpu-cluster-scheduler.
