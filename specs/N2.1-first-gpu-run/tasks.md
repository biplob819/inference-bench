# N2.1 tasks

1. [done] Write the failing tests: sampler parsing (NVML and nvidia-smi fixtures), server lifecycle against the mock as the engine command, health timeout, bench end to end against the mock as the engine, spread maths on hand-made runs.
2. [done] Build gpu.py, server.py, spread.py, `ibench bench` and `ibench spread`, and the Kaggle notebook.
3. Owner: model chosen (Qwen2.5-0.5B-Instruct for the first run; DATA_CARD lists it). Owner approves the push and the v0.2.0 tag, runs notebooks/kaggle/n21_first_gpu_run.ipynb on Kaggle, and downloads n21_results.zip.
4. Land the zip: `uv run ibench land path/to/n21_results.zip` (D-5), paste the drafted row into docs/compute-log.md, run the contract test, commit the results. The zip already carries the build and spread output; `land` re-derives both from the raw files and refuses on any difference.
5. Run `python3 harness/node_converge.py N2.1`, hand off to the verifier, flip IB-02 green, commit.
