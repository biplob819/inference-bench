# N2.1 run state

**Now:** spec written; CPU parts being built; waits for the model choice and the owner's Kaggle run.

## History
- 2026-12-05: spec written.
- 2026-12-05: tests written first (failing), then gpu.py, server.py, spread.py, `ibench bench`, `ibench spread`, Kaggle notebook. D-4 records the spread definition and run shape. All CPU tests pass; test_first_gpu_run_is_committed_with_its_spread_report fails by design until the Kaggle results land.
- 2026-12-05: pre-run review NOT READY (cu129 wheel, prefix cache default-on, NaN GPU reading, orphaned engine, NaN spread, session record); all fixed with tests that fail on the old code (L-9). Re-check pending, then push + tag v0.2.0 (owner approved after READY).
- 2026-12-05: pre-run re-check READY (cu129 resolution and prefix-cache flag confirmed on 0.32-0.34); minors fixed. Pushed with tag v0.2.0 for the owner's Kaggle run.
