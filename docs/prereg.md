# Pre-registration

Written and committed before the first measured run. Values are filled by the owner; the build does not start measured runs until every threshold below is a number.

- Repeatability: the spread across 3 repeated runs of any configuration stays within 5%.
- The cost model predicts a held-out configuration's measured cost per million tokens within 15%.
- Every published speed number has a quality number next to it; 4-bit is labelled acceptable only if its EvalKit score is within 2 points (0-100 EvalKit score) of FP16.
- If a threshold fails, the page says so.

Committed on: 2026-12-05 · git SHA of this commit is the prereg reference.

## Amendment 1: the N2.1 rerun's shape

Written and committed on 2026-12-09, before the N2.1 rerun and after the first run (tag v0.2.1) failed the repeatability threshold. It is the owner's decision, recorded in docs/decisions.md as D-8. No threshold above changes: the spread across 3 repeated runs of any configuration stays within 5%, with the spread defined as in D-4 and D-6.

- Before each concurrency level's 3 timed repeats, one untimed warm-up pass runs at that level, with the same request count (64, after the same 20 warm-up requests) and the same prompt set as a timed repeat.
- A warm-up pass is recorded as warm-up: under `results/.../warmup/`, with `warmup_pass` true and repeat -1 in its run.json. It is never scored and never part of the spread; it is published and counted.
- Everything else is the first run's shape: vLLM, Qwen2.5-0.5B-Instruct at the pinned revision, FP16, one Kaggle T4, TP=1, the short cell, closed loop at concurrency 1, 4 and 16, 3 timed repeats.
- Both runs are published, pass or fail. The first run's FAIL stays published. N2.1 closes on the second run, published pass or fail.

The Kaggle notebook pins this file's sha256 and refuses to run under any other prereg.

## Amendment 2: the N3.1 sweep

Written and committed on 2026-12-09, before any N3.1 measured run. The values are the owner's decisions of 2026-12-09, recorded in docs/decisions.md as D-10; each slot is what the sweep plan (src/ibench/sweeps/n31.yaml) says, written by `ibench sweep prereg`. `ibench bench --sweep` refuses a measured run unless this file hashes to the plan's prereg_sha256 and every slot below is exactly the plan's. The thresholds above stay unchanged: the spread across 3 repeated runs of any configuration stays within 5%, with the spread defined as in D-4 and D-6. Results are published pass or fail.

- **Models**: small Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775; mid Qwen/Qwen2.5-1.5B-Instruct at 989aa7980e4cf806f80c7fef2b1adb7bc71aa306; large Qwen/Qwen2.5-7B-Instruct at a09a35458c702b33eeacc393d103063234e8bc28 (each quantised precision from the checkpoint the plan pins)
- **Precisions**: fp16, awq-int4, gptq-int4, gptq-int8
- **Concurrency levels**: 1, 4, 16, 64 (closed loop)
- **Repeats**: 3 timed repeats per level of 64 requests after 20 warm-up requests, after one untimed warm-up pass per level
- **Spread rule**: 5% for tokens/s and for TTFT at every concurrency level, the spread as in D-4 and D-6
- **Speculative decoding**: on the mid model at fp16, short cell: ngram (num_speculative_tokens 4, prompt_lookup_max 4, prompt_lookup_min 2) and draft_model with the small model Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775 as the draft (num_speculative_tokens 4, draft_tensor_parallel_size 1), each against the same block with speculative decoding off
- **Re-run rule**: none: a cell that fails its spread is published as FAIL and not re-run
- **Workload cells**: short for every block; medium and long also for the small and mid models at fp16
- **Tensor parallel comparison**: the large model at awq-int4, short cell, tensor parallel 1 vs 2
- **Prefix caching comparison**: the mid model at fp16, shared-system-prompt cell, prefix caching off vs on

Run shape for every block, as in amendment 1: one untimed warm-up pass per concurrency level before its timed repeats, with the same 64 requests after the same 20 warm-up requests. Warm-up passes are published and never scored. Neutral sampling is sent in every request. The sweep uses up to 20 Kaggle GPU hours from 2026-12-12 (OD-10). A block that fails, is skipped or stops early is published as missing or partial, never invented.

The session notebooks pin this file's sha256 and refuse to run under any other prereg.
