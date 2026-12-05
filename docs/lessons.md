# Lessons

<!-- One entry per mistake that reached review. Say what happened, why, and the control that now prevents it (a gate, a test, a principle). A lesson without a control is a wish. -->

## L-1: (example) A test passed because it was skipped

**What happened:** A row flipped green while its proof test carried a skip marker.
**Why:** Nothing checked that a cited test actually runs.
**Control:** `node_converge.py` gate `proofs` fails any skipped test it is pointed at.

## L-2: A guard test passed because its condition was never true

**What happened:** In W0.1 the only prereg check asserted only when `results/raw/` had files, so putting `[X]` back into prereg still passed every test. The test cited as its safety proof checked the helpers, not the guard. Two more tests (hook installed, CI triggers) passed on a hidden `return` in CI and on substring matches that a commented-out line still satisfied. The verifier caught all four by breaking the guarded thing and re-running.
**Why:** The tests were written to pass, not run against a broken input to see them fail.
**Control:** Every proof test is checked against a deliberate break before its row flips green: break the guarded thing, confirm the test fails, restore. Conditional guards get an unconditional twin (`test_prereg_has_no_placeholders_now`), and environment exits use `pytest.skip` so they show as skipped, never as passed.

## L-3: Secrets leak through error strings; timing tests need a separate process and a quiet host

**What happened:** In N1.1 the verifier found three problems.
- An API key with a trailing `\r` (common when a key comes from a `.env` file) went into an httpx error message, and from there into raw results.
- The "separate" mock was a thread sharing the interpreter lock with the client, so TTFT drifted past 5 ms under load.
- Several tests passed against broken code, because the mock's usage always equalled its chunk count and the ITL tolerance hid an extra gap.
**Why:** Error text was treated as safe to store. The mock was too well behaved to tell a correct client from a sloppy one.
**Control:**
- Keys are checked before the first request and scrubbed from every stored error. `test_api_key_never_reaches_disk_or_output` greps every result file for the key.
- Timing tests use `ProcessMockServer` plus `require_quiet_host`.
- The mock has switches that make a careless client visible: tokens per chunk, no usage, mid-stream errors, malformed chunks.

