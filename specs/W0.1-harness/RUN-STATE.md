# W0.1 run state

**Now:** green. Verifier PASS after one round of fixes (lesson L-2).

## History
- 2026-12-05: spec written.
- 2026-12-05: owner set prereg thresholds (spread 5%, cost model 15%, 4-bit within 2 points of FP16); node started.
- 2026-12-05: tests added for HAR-01 (self-tests, pre-push hook, secret scan) and IB-00 (CI runs ruff and pytest).
- 2026-12-05: verifier FAIL (prereg check conditional, guard test tested helpers only, hidden CI skip, substring CI check); fixed, recorded as L-2.
- 2026-12-05: verifier re-check PASS; CI test also rejects continue-on-error and job-level if. Rows green.
