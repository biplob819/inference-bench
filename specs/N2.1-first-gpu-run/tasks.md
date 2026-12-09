# N2.1 tasks

1. [done] Write the failing tests: sampler parsing (NVML and nvidia-smi fixtures), server lifecycle against the mock as the engine command, health timeout, bench end to end against the mock as the engine, spread maths on hand-made runs.
2. [done] Build gpu.py, server.py, spread.py, `ibench bench` and `ibench spread`, and the Kaggle notebook.
3. [done] Owner: model chosen (Qwen2.5-0.5B-Instruct for the first run; DATA_CARD lists it). Owner approves the push and the v0.2.0 tag, runs notebooks/kaggle/n21_first_gpu_run.ipynb on Kaggle, and downloads n21_results.zip.
4. [done] Land the zip: `uv run ibench land path/to/n21_results.zip` (D-5), paste the drafted row into docs/compute-log.md, run the contract test, commit the results. The zip already carries the build and spread output; `land` re-derives both from the raw files and refuses on any difference.
5. [done for the first run up to the verifier; IB-02 stayed building; superseded by 8] Run `python3 harness/node_converge.py N2.1`, hand off to the verifier, flip IB-02 green, commit.
6. [done] 2026-12-09, after the first run's spread FAIL (D-8, the owner's decision): prereg amendment 1, `ibench bench --warmup-pass`, warm-up passes landed and counted but never scored, `ibench land --dest`, notebook at TAG v0.2.2 with the prereg's sha256 pinned. Tag v0.2.2 made locally.
7. [done] Owner: approve the push of main and tag v0.2.2, run the notebook on Kaggle (free tier), download n21_results.zip.
8. [done 2026-12-09: landed 547d56c, records 62657c7, verifier PASS, IB-02 green] Land it next to the first run: `uv run ibench land n21_results.zip --dest results/n21-run2 --check-only`, then without `--check-only`; paste the drafted row into docs/compute-log.md; commit. N2.1 closes on this run, published pass or fail: run `python3 harness/node_converge.py N2.1`, hand off to the verifier, then flip IB-02 green.
