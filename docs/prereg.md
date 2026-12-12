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

## Amendment 3: the N4.1 SGLang comparison

Written and committed on 2026-12-11, before any N4.1 measured run. The values are the owner's answers of 2026-12-10, recorded in docs/decisions.md as D-16 (every recommended option of OD-1 to OD-12), with OD-6 set by the start check's result as D-16 says (D-19: NGRAM and STANDALONE both started on the T4, results/n41-start-check/s2). Each slot is what the sweep plan (src/ibench/sweeps/n41.yaml) says, written by `ibench sweep prereg --plan n41`. `ibench bench --sweep n41` refuses a measured run unless this file, hashed through this amendment, is the plan's prereg_sha256 and every slot below is exactly the plan's. Amendments 1 and 2 are unchanged, and so is the N3.1 sweep's pin: each sweep plan pins the prereg through its own amendment. The thresholds above stay unchanged: the spread across 3 repeated runs of any configuration stays within 5%, with the spread defined as in D-4 and D-6. Results are published pass or fail. Revised on 2026-12-11, still before any N4.1 measured run, after the pre-run review of v0.5.0 (D-19): the engine version, precisions and speculative decoding slots now also state what the comparison with vLLM carries (decode CUDA graphs, the AWQ kernel, STANDALONE's drafted tokens) and the 48-request cap SGLang puts on the speculative blocks.

- **Hardware**: Kaggle's free tier, 2x Tesla T4 (sm75, 15 GB each), the host type N3.1 ran on; no paid GPU (OD-12)
- **Engine version**: SGLang 1.0.0 (PyPI sglang==1.0.0, tag v1.0.0, commit 168f85b3a1d85935da845cef2dd7fdd777329db1), --dtype float16, --sampling-defaults openai; on the T4 it captures decode CUDA graphs only for batch sizes 1 to 8 (1, 2, 4 and 8; every size 1 to 8 with speculative decoding), so it decodes without CUDA graphs at c16 and c64, where vLLM 0.34 in N3.1 captured up to 512 (start check s2 and N3.1 engine logs)
- **Models**: small Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775; mid Qwen/Qwen2.5-1.5B-Instruct at 989aa7980e4cf806f80c7fef2b1adb7bc71aa306; large Qwen/Qwen2.5-7B-Instruct at a09a35458c702b33eeacc393d103063234e8bc28 (each quantised precision from the checkpoint the plan pins)
- **Precisions**: fp16, awq-int4 (AWQ as SGLang's awq, the dequantize path on sm75, against vLLM 0.34's Marlin kernel on the same T4 in N3.1, results/n31-s1 engine logs; GPTQ left out: SGLang 1.0.0 has no GPTQ path below sm80)
- **Attention backend**: triton (--attention-backend triton) for every block
- **Speculative decoding**: on the mid model at fp16, short cell: NGRAM (SGLang 1.0.0's defaults, as the start check's engine log resolved them: 12 draft tokens, 1 step, top-k 10) and STANDALONE with the small model Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775 as the draft (SGLang 1.0.0's defaults, as the start check's engine log resolved them: 3 steps, top-k 1, 4 draft tokens, so 3 drafted tokens per step against vLLM's 4 in N3.1), each against the same block with speculative decoding off; both started on the T4 in the start check (results/n41-start-check/s2). With speculative decoding SGLang resets its max running requests to 48 (the other blocks resolve to 4096; vLLM 0.34 ran all 64), so these two blocks run at most 48 requests at once: at concurrency 64, 16 of the 64 wait in the engine's queue, and their c64 cells are measured and published as run, with this cap
- **Spread rule**: 5% for tokens/s and for TTFT at every concurrency level, the spread as in D-4 and D-6
- **Re-run rule**: none: a cell that fails its spread is published as FAIL and not re-run
- **Concurrency levels**: 1, 4, 16, 64 (closed loop)
- **Repeats**: 3 timed repeats per level of 64 requests after 20 warm-up requests, after one untimed warm-up pass per level
- **Workload cells**: short for every block; medium and long also for the small and mid models at fp16; each SGLang cell is compared with the same vLLM 0.34.0 cell in results/n31-* (a different session, so possibly a different machine)
- **Tensor parallel comparison**: the large model at awq-int4, short cell, tensor parallel 1 vs 2
- **Prefix caching comparison**: the mid model at fp16, shared-system-prompt cell, radix (prefix) cache off vs on
- **Kaggle hours**: up to 20.07 Kaggle GPU hours across the sessions (OD-11 a); each session starts only when `kaggle quota` covers its worst case plus 0.5 h, after the worst-case remainder of every session still running

Run shape for every block, as in amendments 1 and 2: one untimed warm-up pass per concurrency level before its timed repeats, with the same 64 requests after the same 20 warm-up requests, neutral sampling sent in every request, and the engine's own sampling defaults turned off (`--sampling-defaults openai`). Warm-up passes are published and never scored. A block that fails, is skipped or stops early is published as missing or partial, never invented.

The N4.1 session notebooks pin this file's sha256 (with this amendment) and refuse to run under any other prereg.

## Amendment 4: the N5.1 quality check

Written and committed before any N5.1 measured run. Each slot is the owner's answer to the OD it names (specs/N5.1-quality-next-to-speed/spec.md), as src/ibench/evals/n51.yaml `owner:` says, written by `ibench quality prereg`. `ibench quality run` refuses a measured run unless this file, hashed through this amendment, is the plan's prereg_sha256 and every slot below is exactly the plan's. The base threshold above is unchanged: 4-bit is labelled acceptable only if its EvalKit score is within 2 points (0-100 EvalKit score) of FP16. Results are published pass or fail.

- **Task and eval set**: EvalKit 0.4.1 (PyPI evalkit-harness 0.4.1 with its openai extra, git tag v0.4.1) built-in `pubmedqa` task on PubMedQA PQA-L (MIT), verified against sha256 2f5f7fa1355bf5e577e29eb150dd9802687c193a24e48cbc21387e7d0a244911; prompt template sha256 3c5531734481ff4fdf775f8b8700c2092426d35d24e66bedc394589feac9216c
- **Questions**: all 1000 PQA-L questions, the same questions for every configuration
- **Score**: label accuracy x 100 (EvalKit's label_correct; a failed request or a reply that is not the answer JSON counts as wrong), with EvalKit's percentile bootstrap 95% interval (10000 resamples, seed 7); citation validity published beside it, not judged; no model judges
- **Configurations**: small-fp16-tp1 (Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf), small-awq-int4-tp1 (Qwen/Qwen2.5-0.5B-Instruct-AWQ at db09cd27ead7), small-gptq-int4-tp1 (Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 at c34a4a91629f), small-gptq-int8-tp1 (Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8 at c68601e5424e), mid-fp16-tp1 (Qwen/Qwen2.5-1.5B-Instruct at 989aa7980e4c), mid-awq-int4-tp1 (Qwen/Qwen2.5-1.5B-Instruct-AWQ at 3ecffa0ceb27), mid-gptq-int4-tp1 (Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4 at 4f5a0e31008e), mid-gptq-int8-tp1 (Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8 at a4d4d713148f), large-fp16-tp2 (Qwen/Qwen2.5-7B-Instruct at a09a35458c70), large-awq-int4-tp1 (Qwen/Qwen2.5-7B-Instruct-AWQ at b25037543e93), large-gptq-int4-tp1 (Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 at e9c932ac1893), large-gptq-int8-tp1 (Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8 at 6711f2b6fc95)
- **Engine**: vllm==0.34.0, --dtype float16, --quantization explicit, prefix caching off, --generation-config vllm, max model length 4096, GPU memory 0.85, chat completions
- **Decoding**: temperature 0.0, top_p 1.0, top_k -1, min_p 0.0, repetition_penalty 1.0, presence_penalty 0.0, frequency_penalty 0.0, seed 0, sent in every request; structured output on (EvalKit answer schema, strict); at most 512 output tokens; 16 requests in flight
- **Two-point rule**: on the point estimate: acceptable when the score is at least its model's fp16 score minus 2.0, the paired 95% interval published beside it
- **8-bit**: GPTQ int8 is labelled by the same rule (an extension of the prereg's 4-bit wording)
- **Unjudged**: a configuration with any failed request, or that stopped early, or whose fp16 did, is unjudged and published with the reason; schema errors count as wrong and their share is published
- **Passes**: 2 pass(es) of each fp16 configuration, 1 of each other; the first pass is the score, a second fp16 pass is the noise floor
- **Re-run rule**: none: a configuration that fails, is skipped or is unjudged is published as such
- **Kaggle hours**: up to 13.51 Kaggle GPU hours (the sessions' worst cases: s1: small, mid; s2: large); each session starts only when `kaggle quota` covers its worst case plus 0.5 h after the worst-case remainder of every session still running; sessions in the order s1, s2 (smallest first), after N4.1's sessions still running

## Amendment 5: the N5.2 held-out cost check

Written and committed on 2026-12-12, before any result of N4.1's session s8 was opened, unzipped or landed, and before the check is computed. The values are the owner's answers of 2026-12-12, recorded in docs/decisions.md as D-22 (every recommended option of N5.2's OD-1 to OD-13, specs/N5.2-cost-model/spec.md). Where an answer leaves a value to name (the block, the neighbour, the ratio's pairs, the region), the builder names it here before s8 is seen, and D-22 lists those calls. The base threshold is unchanged: the cost model predicts a held-out configuration's measured cost per million tokens within 15%. Amendments 1 to 4 are unchanged, and so is each plan's pin through its own amendment. The result is published pass or fail.

- **Held-out configuration**: the N4.1 block `mid-awq-int4-tp1-short` on SGLang 1.0.0. That is Qwen/Qwen2.5-1.5B-Instruct-AWQ at 3ecffa0ceb27851800f45519bab9c457a04405e1, awq-int4, tensor parallel 1, the short cell, prefix caching off, no speculative decoding, run as amendment 3 says. It is planned in session s8: src/ibench/sweeps/n41.yaml `kaggle.sessions` lists s8 with tag v0.5.1 and the blocks small-awq-int4-tp1-short and mid-awq-int4-tp1-short. No s8 number, from either block, enters the prediction.
- **Tokens per second**: a cell's tokens per second is the median, over its valid timed repeats, of output tokens per second over each repeat's wall time (ibench.spread.run_metrics, as at tag v0.5.1 and unchanged at this amendment's commit; a repeat is valid only when it has no failed request). This is the sweep reports' "Tokens/s (median)"; warm-ups are excluded.
- **Operating point**: the highest of the concurrency levels 1, 4, 16 and 64 whose p95 time to first token is at most 2 seconds (2000 ms). p95 time to first token is the 95th percentile of time to first token over the ok requests of the cell's valid timed repeats, as the sweep report's ttft_ms_p95 computes it. For the check, it is read from the held-out block's own measured cells, and the predicted and measured cost are both taken at that level. Any cell with at least one valid timed repeat counts, whatever its spread verdict; the verdict is published beside it. If no level qualifies, level 1 is used, and the check says the target was missed at every level.
- **Prediction**: the held-out block's predicted tokens per second at concurrency c = its neighbour's measured tokens per second at c × the ratio at c.
  - Neighbour: the same block on vLLM 0.34.0 in N3.1, mid-awq-int4-tp1-short (results/n31-s1).
  - Ratio: the geometric mean of the two SGLang-over-vLLM tokens-per-second ratios at c, on the pairs large-awq-int4-tp1-short (SGLang results/n41-s2, partial with 2 valid repeats per level; vLLM results/n31-s5) and large-awq-int4-tp2-short (SGLang results/n41-s2; vLLM results/n31-s5). These are every landed SGLang AWQ block; none is selected out.
  - Applied on 2026-12-12 to the committed reports (results/n31-report/report.json, results/n41-report/report.json at commit 615c9cd), the rule gives:

    | Concurrency | Neighbour tokens/s | Ratio | Predicted tokens/s |
    | --- | --- | --- | --- |
    | 1 | 121.783 | 0.1743 (TP 1: 0.1707, TP 2: 0.1780) | 21.2 |
    | 4 | 452.171 | 0.2048 (TP 1: 0.1918, TP 2: 0.2187) | 92.6 |
    | 16 | 1139.104 | 0.2895 (TP 1: 0.2648, TP 2: 0.3165) | 329.8 |
    | 64 | 1689.93 | 0.5169 (TP 1: 0.4551, TP 2: 0.5872) | 873.6 |

    These predicted values are the prediction, taken at full precision from the rule above (the table rounds them for display); the cost code must reproduce them from the same results. No later recalculation replaces them.
- **Measured cost**: the held-out block's cost per million output tokens from its own measured tokens per second at the operating point, with the same price, GPU count (1) and utilisation as the prediction: price × 1 / (tokens/s × 3600 × utilisation) × 1,000,000. For this check the whole GPU-hour is charged to output tokens, before the rate card's split of input and output by measured time. Predicted and measured cost therefore differ only by the throughput prediction. Engine start-up, model fetch and warm-ups are left out.
- **Check**: error = |predicted cost − measured cost| / measured cost, which equals |measured tokens/s ÷ predicted tokens/s − 1| at the operating point. The error is computed at full precision and not rounded before the comparison. PASS when the error is at most 15%, otherwise FAIL. Price and utilisation cancel, so the verdict is the same at 30%, 60% and 90% utilisation. It is reported at all three. The error at every other measured level is published beside the verdict, labelled as not part of it.
- **Price source**: Google Cloud's published on-demand price, in region us-central1 (Iowa), for one NVIDIA T4 GPU (two for a TP 2 block) plus the smallest N1 machine type Google Cloud's GPU documentation allows with that GPU count. It is read from cloud.google.com/compute/gpus-pricing and cloud.google.com/compute/vm-instance-pricing, dated when read, and kept in configs/prices/2026-12.yaml with its URLs and date. Disk and network egress are not included.
- **No substitute**: a cell with no valid timed repeat is not measured. If s8 measures no cell of mid-awq-int4-tp1-short, the check is published as not run, with the reason, and the level-1 fallback does not apply. Only the first s8 session landed counts; a second push of s8 after a failure does not replace it. No other block replaces it, and nothing is re-run for the check. A partial block is judged at the levels it measured.
