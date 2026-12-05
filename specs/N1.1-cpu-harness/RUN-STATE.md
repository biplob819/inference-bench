# N1.1 run state

**Now:** green. ibench v0.1.0 tagged.

## History
- 2026-12-05: spec written.
- 2026-12-05: node started after W0.1 went green; failing tests written first (collection errors: no code).
- 2026-12-05: code in; TTFT test failed (56.6 ms vs 50 injected). Cause: mock sleep overshoot accumulating and mock sharing the client's event loop. Fixed in the mock (deadline scheduling, own thread), tolerance unchanged. D-2.
- 2026-12-05: 52 tests pass 3 runs in a row; each proof test shown to fail under a deliberate break (6 breaks).
- 2026-12-05: verifier FAIL with 9 findings, 3 high: API key leak via error text, timing flaky under load, ITL check blind to the TTFT gap. All fixed (D-3, L-3).
- 2026-12-05: 78 tests pass 10 of 10 idle. With every core busy, the 4 timing tests skip, citing the measured round trip, and the rest pass. 7 deliberate breaks each fail a test.
- 2026-12-05: verifier re-check PASS, with 4 smaller findings, all fixed and break-checked:
  - the busy-host probe now runs in a separate process (a busy thread in the client fails the test, never skips it)
  - the open-loop test keeps a 50 ms cap
  - a test now covers the finite-latency check and the catch-all
  - the D-2.3 wording is corrected
- 2026-12-05: IB-01 green.
