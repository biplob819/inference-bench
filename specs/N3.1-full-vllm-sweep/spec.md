# N3.1: Full vLLM sweep

## Problem
N2.1 showed that the harness drives vLLM on a free Kaggle T4 and repeats within (or, at c16 TTFT, outside) the
prereg's 5% spread. N3.1 runs the full grid: 3 models x precisions x concurrency, tensor parallel 1 vs 2 on Kaggle's
2x T4, prefix caching on vs off, and speculative decoding on vs off. All of it runs on the free tier (2x T4, a
shared quota of about 30 GPU hours a week), so the sweep has to be planned, split into sessions that fit, and landed
session by session without mixing sessions (L-15). Every number has to trace to committed results.

## Scope
Delivers (CPU side, this build):
- **The plan**, `src/ibench/sweeps/n31.yaml`: models with pinned revisions and licences, the run shape, the Kaggle
  limits, the estimate's assumptions, the owner's decisions (OD-1 to OD-10: `OWNER TO SET` until the owner answered
  on 2026-12-09, now D-10) and the builder's proposal, which the owner chose.
  `ibench sweep plan [--proposal]` prints blocks, sessions and estimates.
- **Grid expansion** (`ibench.sweep.expand`): a *block* is one engine start (model, revision, precision, TP size,
  prefix cache, speculative config, cell), run at each concurrency level with one untimed warm-up pass per level
  before its timed repeats (D-8's shape). A *cell* is a block x a level. Comparison blocks (TP 1 vs 2, prefix cache
  off vs on, speculative off vs each method) form a group that always runs in one session, on one host.
- **Estimates and sessions** (`ibench.sweep.estimate`, `sessions`), from N2.1's measured rerun (below).
- **Per-session manifests** (`ibench sweep manifest --session sN`): each block's exact `ibench bench` arguments,
  GPUs, deadline, step budget and estimate.
- **Bench plumbing** (`ibench bench`): `--tp 2` (both T4s used and sampled, `gpu_count` 2, `gpu_index` "0,1"),
  `--prefix-cache` (the flag is always explicit), the quantised precisions `awq-int4`, `gptq-int4`, `gptq-int8`
  (`--quantization awq|gptq --dtype float16`), `--spec-decode off|ngram|draft` with `--speculative-config <json>`
  (passed to vLLM as `--speculative-config`, recorded in run.json `speculative_config`, in config_hash), and
  `--sweep n31 --block <id>`: a measured run with any N3.1 feature is refused unless it is exactly a planned block
  of a filled plan under a filled N3.1 prereg whose sha256 the plan pins.
- **The N3.1 prereg guard** (`ibench.prereg.n31_prereg_unfilled`): docs/prereg.md must hold "Amendment 2: the N3.1
  sweep" with its 10 slots filled, and each slot must say exactly what the plan's decisions say
  (`ibench.sweep.prereg_slots`; `ibench sweep prereg` prints the section). Until the owner answered, the amendment
  was a draft (`docs/prereg-n31-draft.md`, every slot `OWNER TO SET`, removed once filled) and docs/prereg.md was
  unchanged. Amendment 2 was appended on 2026-12-09 (D-10). The file only grows, so the N2.1 notebook's pin is the
  file's head before amendment 2 (tests/fixtures/make_land_fixtures.py `n21_prereg`).
- **One Kaggle notebook per session**, `notebooks/kaggle/n31/n31_sN.ipynb` plus its manifest, rendered by
  `ibench sweep notebooks` and checked byte-for-byte (`--check`, and tests/test_n31_notebook.py). Rendered from the
  owner's decisions (D-10): each pins docs/prereg.md's sha256 and tag v0.3.0. Before the answers they were drafts
  from the proposal (`PREREG_SHA256 = "OWNER TO SET"`), which a `--proposal` render still produces.
- **`ibench land-sweep <zip> --session sN`**: lands one session into `results/n31-sN/`, block by block, under
  `ibench land`'s rules (below).
- **`ibench sweep report`**: `results/n31-report/report.json` and `report.md`.

Delivers later (after the owner's answers): the filled plan and prereg amendment 2, re-rendered notebooks, the tag
v0.3.0, the Kaggle sessions (owner), each session landed and logged, the report, converge and verifier.

Does not deliver: SGLang (N4.1), quality scores (N5.1), cost (N5.2), FP8, bitsandbytes, EAGLE (see the owner
decisions). Every N3.1 number comes from vLLM on Kaggle's T4s: no output of an NVIDIA-hosted endpoint is published,
and no NIM container is benchmarked.

## Design
- **Blocks, not runs, are the unit.** One engine start per block keeps engine start (123 s measured for the 0.5B)
  out of every run, and one bench record per block keeps `ibench land`'s one-session-one-record rule. A block's id
  names it: `{role}-{precision}-tp{N}-{cell}[-pc][-sd-{method}]`, and is its results folder.
- **Models fit or go TP 2.** A model whose weights (params x bytes per parameter) exceed `fit_gb_per_gpu` (10 GB on
  a 15 GB T4, leaving KV cache and activations) gets TP 2; asking for TP 1 is refused. Qwen2.5-7B fp16 (15.2 GB) is
  TP 2 only; its AWQ/GPTQ checkpoints fit one T4.
- **No invented checkpoints.** A model x precision without an official checkpoint in the plan is skipped and listed
  (`missing_variants`), e.g. Phi-3.5-mini has none, Qwen3-4B has AWQ only.
- **The bench refuses drift.** `--sweep n31 --block <id>` recomputes the block from the plan and refuses any
  setting that differs (`check_bench_against_block`: 17 settings plus `--engine-arg`, which a block never sets).
- **Sessions are packed in order** (blocks are ordered by model so a session downloads each model once), each up to
  `session_cap_h` 4.0 h estimated, safety included. A group never splits. A block that alone exceeds the cap gets its
  own session and is reported (`over_cap`).
- **The notebook** is the N2.1 notebook's step helper and fixes (own process group per step, SIGTERM at the budget
  then SIGKILL after 30 s, engine groups named in bench records killed after every step, `rm -rf results` after the
  clone, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, prereg sha256 pin, session.json and the zip always written, no raising
  cell). New for a sweep: per block a bench, build and spread step into `results/<block>/`; a block's failure is
  recorded in session.json `blocks.<id>` and the next block runs; a block that cannot finish inside Kaggle's 9 h
  (minus a 15 min packaging reserve) is skipped and recorded; model weights live in `HF_HOME=/tmp/hf` (never saved
  output) and are deleted after their last block in the session. Each bench command narrows
  `CUDA_VISIBLE_DEVICES` to its block's GPUs ("0" or "0,1").
- **Landing** (`ibench.sweep_land`): the zip is inspected before extraction with land's header rules and a sweep
  layout (`results/<block>/{raw,warmup,tidy,logs}/...`); top-level entries other than this session's blocks must be
  byte-identical to committed `results/` entries and are set aside (L-15), otherwise refused; session.json is checked
  (provider, sweep, session, tag, commit of the tag, PCI order, prereg sha256, two T4s, every block key);
  sweep-manifest.json must equal the plan's; each block gets `ibench land`'s contract set to the block (model,
  revision, precision and the kernel vLLM logs, TP size and GPUs, prefix cache flag, speculative config, run shape,
  neutral sampling, warm-up passes, config hashes, bench record, engine log, tables and spread recomputed); a run
  folder the block's bench record does not list is refused; a run id present anywhere under `results/` or in the
  compute log is refused. A block that failed or was skipped is published as missing; one that stopped early lands
  as partial; `partial.json` labels them. It drafts the compute-log row and never commits, edits the catalog or the
  log, or pushes.
- **The report** lists every planned cell (block x level) with median output tokens/s and median TTFT over valid
  repeats, p95 TTFT over the valid repeats' requests, both spreads, valid repeats, and a status: PASS or FAIL under
  the owner's spread rule, UNJUDGED (too few valid repeats), PARTIAL (the block landed partial), MISSING (not
  landed), each with its reason. Lever tables give tokens/s and TTFT ratios: TP 2 over TP 1 next to the ideal 2.0,
  prefix cache on over off, each speculative method over off. Nothing is dropped.

## Kaggle limits (sources)
- GPU: 2x Tesla T4 (sm75, 15 GB each), PCIe, no NVLink; N2.1's runs saw two T4s (results/n21-run2/session.json).
- Weekly GPU quota about 30 h; GPU session limit 9 h or 12 h (sources disagree). Kaggle's own page,
  https://www.kaggle.com/docs/notebooks, is JavaScript-rendered and returned no text (fetched 2026-12-09). Secondary:
  aicreditmart.com "Kaggle free GPU/TPU 30 hours a week, access guide 2026" and Packt, *The Kaggle Book*, "Getting the
  most out of notebooks" (both fetched 2026-12-09). The plan uses the shorter 9 h and a 4 h session cap; the owner's
  quota page is the truth. The quota resets 2026-12-12 and is shared with the other three repos.

## Estimates (from N2.1's measured rerun)
Baseline: `results/n21-run2` (Qwen2.5-0.5B fp16, TP 1, short cell, 64 requests): seconds per timed run 65.667 (c1),
17.0 (c4), 6.667 (c16), from consecutive run.json `started_at` and the bench record's `finished_at`; engine start
123 s (bench start to the first run); setup 83.4 s (session.json). N2.1's 9 runs plus 3 warm-up passes took 0.142 h
(first run) and the rerun about 0.15 h, which these figures reproduce. A block's estimate:
- runs: sum over levels of the baseline run time (log-log interpolated between measured levels, flat above c16) x
  repeats, plus one warm-up pass per level at warm-up/requests of a run, all x requests/64, x a factor:
  params / 0.494 B x precision factor (fp16 1.0, int4 0.7, int8 0.85; assumed), / (TP x 0.6) for TP 2 (assumed),
  floored at 1, x a cell factor (output tokens + 0.1 x prompt and prefix tokens, relative to the short cell;
  assumed);
- start: 123 s + 5 s per GB above the baseline's weights (assumed) + download at 0.151 GB/s (measured in the N2.1
  log: 0.99 GB in 6.54 s) for a model's first block in a session + 60 s for TP 2 (assumed);
- + 30 s per block (build, spread, copies; about 2 s measured, padded); everything x 1.5 safety.
Bench's `--deadline-s` is 1.5 x the block's estimate; its step budget adds 5 min. Every assumption is a named key in
the plan; tests/test_n31_sweep.py recomputes the baseline independently and checks each formula.

## Session plan (the proposal; not a decision)
`uv run ibench sweep plan --proposal`: 21 blocks, 252 timed runs, 84 warm-up passes, 5 sessions, **16.39 GPU h**
estimated (safety included) of the 30 h week.

| Session | Est. h | Blocks (est. h) |
| --- | --- | --- |
| s1 | 3.78 | small fp16/awq/gptq-int4/gptq-int8 short (0.20 each); small fp16 medium (0.35), long (0.50); mid awq, gptq-int4 short (0.35 each), gptq-int8 short (0.42); mid fp16 medium (0.98) |
| s2 | 3.03 | mid fp16 long (1.43); prefix cache group: mid fp16 shared-system-prompt off (0.78), on (0.78) |
| s3 | 3.35 | speculative group: mid fp16 short off (0.49), ngram (0.48), draft 0.5B (0.48); large fp16 TP 2 short (1.86) |
| s4 | 3.39 | large gptq-int4 (1.52), gptq-int8 (1.84) short |
| s5 | 2.84 | TP group: large awq-int4 short TP 1 (1.52), TP 2 (1.29) |

Alternatives, same estimator: concurrency 1..64 full grid 24.21 h (8 sessions, one over the cap); 1/4/16 only
15.37 h; 5 repeats 25.35 h (9 sessions); fp16 + AWQ only 11.83 h; short cell only 13.10 h; every cell for every
block 60.01 h (over a week's quota); ngram only 15.90 h; TP comparison on 1.5B fp16 15.54 h; Qwen3-4B as mid
24.24 h. These are estimates for sizing; the sessions' session.json records the real hours.

## T4 (sm75) and vLLM 0.34.0, per precision and feature
Source: vLLM at tag v0.34.0 (commit 62d4bc3c, 2026-11-14; release 2026-11-16), read 2026-12-09 at
https://github.com/vllm-project/vllm/blob/v0.34.0/ (files named below) and the release notes v0.28.0 to v0.35.0.
- **FP16**: supported; the plan's precision.
- **bf16**: refused on sm75 (`platforms/cuda.py` `check_if_supports_dtype`: "Bfloat16 is only supported on GPUs with
  compute capability of at least 8.0"); `--dtype auto` falls back to fp16. ibench always passes `--dtype float16`.
- **FP8**: weight-only through Marlin (`quantization/fp8.py` min capability 75, `utils/marlin_utils_fp8.py`); W8A8
  FP8 needs 8.9. `--quantization fp8` on a non-FP8 checkpoint errors since v0.31.0 (#53585; use `fp8_per_tensor`).
  Not in this sweep (not plumbed; OD-2).
- **AWQ int4**: supported. `awq`, `awq_marlin` and `auto_awq` all map to `AutoAWQConfig` (`quantization/__init__.py`),
  min capability 75, Marlin on sm75 (`utils/marlin_utils.py`, `kernels/linear/mixed_precision/marlin.py`). The engine
  log may name any of the three; `ibench land-sweep` accepts each.
- **GPTQ int4 / int8**: supported. `gptq`, `gptq_marlin`, `auto_gptq` map to `AutoGPTQConfig` (min 60), Marlin with
  uint4b8 and uint8b128, group sizes -1/32/64/128; symmetric only; `g_idx` ignored since v0.30.0 (#54809). The Qwen
  GPTQ configs are `sym: true`, `desc_act: false`, `group_size: 128`.
- **INT8 other routes**: compressed-tensors W8A8 int8 min capability 75; bitsandbytes is an out-of-tree plugin since
  v0.28.0 (#43529). Neither is in this sweep.
- **Deprecation**: only `fbgemm_fp8` is in `DEPRECATED_QUANTIZATION_METHODS`; v0.35.0 (2026-12-08) deprecates
  torchao, not AWQ/GPTQ.
- **Attention on sm75**: TRITON_ATTN (FlashAttention needs 8.0; FlashInfer is floored at 8.0, "broken on SM75").
- **Speculative decoding**: methods include `ngram` and `draft_model` (`config/speculative.py`); JSON keys `method`,
  `model`, `num_speculative_tokens` (>0), `draft_tensor_parallel_size` (1 or the target's TP), `prompt_lookup_max`,
  `prompt_lookup_min`. Target and draft must have the same vocabulary size
  (`verify_equal_vocab_size_if_draft_model`): Qwen2.5-0.5B/1.5B have 151936, Qwen2.5-7B 152064 (HF config.json), so
  0.5B can draft for 1.5B, not for 7B. The planner refuses a mismatched pair.
- **Prefix caching**: on by default (`config/cache.py`); `--enable-prefix-caching` / `--no-enable-prefix-caching`
  are both valid; the engine config line prints `enable_prefix_caching=`; metrics `vllm:prefix_cache_queries` and
  `vllm:prefix_cache_hits`. ibench always passes one of the two flags.
- **TP 2 without NVLink**: custom all-reduce supports world size 2; at TP 2 it runs a P2P test and disables itself
  with a warning if it fails; no flag needed.
- **gpu_memory_utilization** defaults to 1.0 in 0.34 (#56492); the plan passes 0.85 explicitly.
- **Hugging Face metadata** (https://huggingface.co/api/models/<id>, 2026-12-09): licences and revisions in the plan
  and DATA_CARD.md; Qwen2.5-3B and its quants are "qwen-research" (not Apache), so they are not candidates.

### Only the GPU will show
- Whether P2P works between Kaggle's two T4s (custom all-reduce on or off) and what TP 2 really buys.
- Marlin speed on sm75 for AWQ and GPTQ int4/int8 against fp16; which kernel name the log prints.
- Whether TRITON_ATTN and CUDA-graph capture behave on sm75 with CUDA 13 and torch 2.14, and their start time.
- Real KV headroom at 0.85 for 7B AWQ on one T4 and 7B fp16 on two, at c64 and on the long cell.
- fp16 numerics of models shipped as bf16 (overflow, quality drift; N5.1 measures quality).
- Speculative acceptance on the synthetic prompts (likely low for ngram on random words).
- Every estimate above: download speed for 7B, load time, the precision and TP factors.
- The Kaggle session limit (9 h or 12 h) and the quota left in the week of the run.

## Owner decisions (answered 2026-12-09: option (a) for each, D-10)
The owner chose option (a), the recommendation, for every decision below (D-10 quotes the answers). The plan's
`owner:` and prereg amendment 2 hold them. The options are kept here as the owner saw them. The recommendation is the
proposal the session table above is sized on.

- **OD-1 Models (three roles).** (a) Qwen2.5-0.5B / 1.5B / 7B Instruct: Apache-2.0, official AWQ, GPTQ-Int4 and
  GPTQ-Int8 for all three, one family so precision and size effects compare; 7B fp16 needs TP 2. (b) Qwen2.5-0.5B /
  Qwen3-4B / Qwen2.5-7B: Qwen3-4B (Apache-2.0) has AWQ but no GPTQ, so the grid has holes; 24.24 h. (c) Phi-3.5-mini
  (MIT) as mid: no official quantised checkpoints, fp16 only. **Recommended: (a).**
- **OD-2 Precisions.** (a) fp16, AWQ-int4, GPTQ-int4, GPTQ-int8 (all Marlin on sm75 per source). (b) fp16 + AWQ-int4
  only, 11.83 h. (c) add FP8 weight-only (`fp8_per_tensor`): not plumbed, would need a code change and checkpoint
  choice. bf16 is impossible on T4. **Recommended: (a).**
- **OD-3 Concurrency.** (a) 1, 4, 16, 64 (1/4/16 match N2.1; 64 shows saturation), 16.39 h. (b) the workload's full
  1, 2, 4, 8, 16, 32, 64, 24.21 h, one block over the session cap. (c) 1, 4, 16, 15.37 h. **Recommended: (a).**
- **OD-4a Repeats.** (a) 3, as N2.1 and the prereg. (b) 5: firmer medians, 25.35 h (9 sessions). **Recommended: (a).**
- **OD-4b Spread rule.** N2.1's c16 TTFT failed 5% twice: 15.31% (first run) and 16.31% (rerun with warm-up), while
  tokens/s passed (0.95%, 0.10%). (a) The same rule: 5% for tokens/s and TTFT at every level. Comparable with N2.1
  and the prereg as written; c16 and c64 TTFT will likely FAIL, and are published. (b) A different rule set now,
  before the sweep: 5% for tokens/s, a higher TTFT threshold (e.g. 20%) from c16 on. It would pass what N2.1
  failed, and it is set after seeing those FAILs, so it must say so in the prereg; N2.1's verdicts do not change.
  (c) A different statistic (e.g. IQR over 5 repeats): a new metric and more GPU time. **Recommended: (a)**, because
  a threshold loosened exactly where two runs failed reads as moving the goalposts; the report already shows each
  cell's spread next to its verdict. The report applies whichever rule is written (tests/test_n31_report.py).
- **OD-5 Speculative decoding.** (a) On the mid model (1.5B fp16, short cell): ngram (k 4, lookup 4/2) and a draft
  model, Qwen2.5-0.5B (k 4), each against the same block with it off. 0.5B cannot draft for 7B (vocabulary 151936 vs
  152064). (b) ngram only, 15.90 h. (c) EAGLE heads for 7B (third-party, Apache-2.0, e.g.
  leptonai/EAGLE-Qwen2.5-7B-Instruct): not plumbed, unverified on TRITON_ATTN, 7B fp16 needs TP 2. **Recommended:
  (a).** The prompts are synthetic, so acceptance may be low; that is a result.
- **OD-6 A cell that fails its spread.** (a) No re-run: the FAIL is published (as N2.1, where a rerun took a
  recorded decision). (b) Re-run the block once in a later session, both published; the owner also says which run
  the report judges. Not built yet: built after the answer. **Recommended: (a).**
- **OD-7 Workload cells.** (a) The grid on the short cell; medium and long for the small and mid models at fp16,
  16.39 h. (b) Short only, 13.10 h. (c) Every cell for every block, 60.01 h, over a week's quota. **Recommended: (a).**
- **OD-8 Tensor parallel comparison.** (a) 7B AWQ-int4 at TP 1 vs TP 2 (it fits both ways and is the largest).
  (b) 1.5B fp16 at TP 1 vs TP 2, 15.54 h (a small model, where TP is expected to lose). (c) None (7B fp16 still runs
  TP 2). **Recommended: (a).**
- **OD-9 Prefix caching comparison.** (a) 1.5B fp16 on the shared-system-prompt cell (1024 shared prefix tokens),
  off vs on. (b) Also on 7B AWQ (more GPU time). **Recommended: (a).**
- **OD-10 Kaggle hours for N3.1.** The quota is shared with the other three repos and resets 2026-12-12. (a) Up to
  20 h of the week from 2026-12-12 (the plan needs 16.39 h estimated). (b) Split over two quota weeks. **Recommended:
  (a)**, after checking the quota page.

## Pre-run review of v0.3.0 (2026-12-09): findings and fixes
The review of a1569b4 found it not ready. Each fix below came with tests written first; RUN-STATE records how many
failed on the old code.
- **B1 (blocker), the saved output.** The notebooks cloned into `/kaggle/working`, which Kaggle saves as the output:
  `.git` and an unlanded `results/` would sit next to the zip, about 700 items for s1. A cap of about 500 items is
  possible but unconfirmed, so the zip could be lost. Fixed: `REPO = "/tmp/ibclone"`; only the zip is written to
  `/kaggle/working` (lesson L-16). The N2.1 notebook is closed and left as it ran.
- **M1, the owner's 20 h across sessions.** Nothing enforced OD-10 across sessions. Fixed:
  `ibench sweep budget --session sN` adds the landed sessions' `session_hours` to the session's worst case: every
  step at its full budget, the fetch step included, capped at Kaggle's 9 h limit. It stops when the total would
  pass 20 h. Worst cases: s1 8.55, s2 5.72, s3 6.78, s4 6.35, s5 5.32 h, 32.72 h in all, against an estimate of
  16.39 h. RUN-STATE's procedure rule runs it before every session.
- **Minor 1, the 7B download inside the engine's 900 s health timeout.** Fixed without touching the prereg: before a
  block's bench, a `fetch:<block>` step downloads each checkpoint (model and draft) that the session has not used
  yet, with `huggingface_hub.snapshot_download` at the pinned revision. So the engine start only loads from the
  cache. The fetch budget is the download at the measured rate (0.151 GB/s), ten times slower, plus 3 min (plan
  `kaggle.fetch_slowdown`, `fetch_floor_min`). A failed fetch fails its block, recorded, and the next block runs.
  The estimate already counted the download, so it is unchanged.
- **Minor 2, wording.** The tag message and the notebooks' `TAG` comment are neutral.
- **Minor 3, diagnostics.** session.json gains `diagnostics`: `nvidia-smi topo -m` and `df -h /dev/shm`. They are
  recorded and never checked by landing.
- **Minor 4, the deadline against the plan (optional): not done, open.** A block's `--deadline-s` comes from the
  estimate, which needs N2.1's committed results. The session empties `results/` before any bench (L-15), so the bench
  guard cannot recompute it there. The committed manifests and `test_each_bench_command_is_exactly_its_block...`
  pin each deadline to the plan instead.
The prereg is unchanged: none of these touches a slot (sha256 2b73b880…a910).

## Metrics on retry, timeout and error (L-13)
As N2.1 (D-6, D-7): no retries; a failed or timed-out measured request makes its run invalid, excluded from the
spread and the medians, published. Per block: a bench stopped by its deadline, by 3 failed requests in a row or by
the engine dying is partial; its bench record says why. Per session: session.json records every step's minutes and
exit code, and per block `failed_step`, `error`, `error_tail`, `skipped`, `bench_stop_reason`, `engine_command`.
A block that failed or was skipped is MISSING in the report, never invented; a partial block's levels without runs
are PARTIAL. The report's medians and p95 use valid repeats only.

## Schema change: ibench 0.3.0
run.json and the tidy runs table gain one optional field, `speculative_config` (the canonical JSON passed to vLLM,
or null). It is hashed only when set, so every existing config_hash is unchanged. `schema_version` stays "1". This
is additive: data written by 0.2.x reads in 0.3.0. ibench 0.2.x refuses a run that carries the new field, so a
consumer that reads N3.1 results pins ibench 0.3.x. The other repos pin v0.2.x and read none of these results
today. The tag v0.3.0 is not created in this build.

## Risks
- Free-tier capacity: a session that hits the 9 h limit loses its tail; blocks that cannot fit are skipped and
  recorded, and the zip is still written.
- The estimates are assumptions on one 0.5B measurement; 7B blocks may run longer or shorter by a large factor.
- Disk: 7B fp16 weights are about 15 GB; the notebook deletes a model's cache after its last block in a session.
- Synthetic prompts flatter neither prefix caching (one shared prefix, by design) nor speculative decoding.

## Results (2026-12-10)
All five sessions ran on Kaggle's free tier and landed (results/n31-s1 to n31-s5); the report is
results/n31-report/report.md. 84 planned cells: PASS 67, FAIL 17, UNJUDGED 0, PARTIAL 0, MISSING 0; 16 of the 17 FAIL
cells are on TTFT spread only, 1 on tokens/s spread only. 8.157 session hours against the 16.39 h estimate. The
write-up (published as preregistered, pass and fail: the FAIL pattern by level, cell, session and block, the lever
ratios, the limits and the disclosed deviations D-13 and D-14) is in RUN-STATE.md, "Results". The report gained two
lever kinds for it, each quantised precision against fp16 at the same model, cell and TP, and each extra cell against
the short cell, plus a "same session" flag per comparison, TP scaling efficiency and a FAIL summary
(`sweep_report.fail_summary`); tests/test_n31_results.py recomputes every quoted number from the landed tidy tables.
