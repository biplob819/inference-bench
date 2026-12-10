# N4.1: SGLang comparison

## Problem
N3.1 measured vLLM 0.34.0 on Kaggle's 2x T4 over 21 blocks (84 cells). The PRD's first goal is the same harness on
two engines, with a day-1 check that both run on a T4 (Turing, sm75), and a rented L4 or A10 if SGLang does not. N4.1
runs N3.1's grid on SGLang, cell for cell, and sets each SGLang cell next to the same vLLM cell. Before any of that,
it has to establish from SGLang's own source what SGLang can run on sm75, because the answer decides the hardware,
and a rented GPU is paid time that needs the owner's go.

## Scope
Delivers now (CPU, this build):
- **The research**, below: SGLang v1.0.0 read at its tag for each precision and feature N3.1 used, with files.
- **Owner decisions** OD-1 to OD-12 (below), each `OWNER TO SET`, with options and a recommendation.
- **A draft prereg amendment 3**, `docs/prereg-n41-draft.md`, every slot `OWNER TO SET`, outside docs/prereg.md (as
  N3.1 did, D-9.7), so the prereg N2.1 and N3.1 ran under keeps its sha256 until the owner answers.
- **The first slice of the SGLang plumbing** (`ibench.server`, `ibench bench --engine sglang`): SGLang's launch
  command with every recorded setting explicit, its reserved flags, and the N4.1 prereg guard
  (`ibench.prereg.n41_prereg_unfilled`). Every measured SGLang run is refused: while amendment 3 is missing or
  unfilled, and, until N4.1's sweep plan exists, anyway.
- **The GPU-hour estimate** per grid option (`ibench.n41.estimate`), from N3.1's measured per-block minutes.

Delivers later (after the owner's answers): amendment 3 in docs/prereg.md, the N4.1 plan on `ibench.sweep` (an
`engine` key, blocks, sessions, manifests, notebooks), SGLang's speculative config if OD-6 keeps it, `land-sweep` and
`sweep report` for SGLang, the engine-comparison table, the break check, the pre-run review, the sessions, landing,
converge and verifier.

Does not deliver: a rented-GPU run without the owner's go (OD-12); quality scores (N5.1); cost (N5.2).

## SGLang on a T4 (sm75): what the source says
Source: SGLang at tag v1.0.0 (tag object c7703591, commit 168f85b3a1d85935da845cef2dd7fdd777329db1, tagged
2026-12-01, released 2026-12-04; PyPI `sglang` 1.0.0, Python >= 3.11), read 2026-12-10 through the GitHub API
(`repos/sgl-project/sglang/contents/<path>?ref=v1.0.0`) and the release notes v0.5.17 to v1.0.0. v1.0.0 is the latest
release on 2026-12-10.
- **Runtime floor**: sm75 is allowed. `model_runner_components/load_model_utils.py`: below sm80 the dtype falls back to
  float16 ("Compute capability below sm80. Use float16 due to lack of bfloat16 support"); only below sm75 does it raise
  ("SGLang only supports sm75 and above"). ibench passes `--dtype float16`.
- **Install**: the v1.0.0 notes say the PyPI package "needs a CUDA 13 driver and a CUDA toolkit 13.0 or newer on the
  system". Kaggle's driver is 580.178.04 (CUDA 13.0, every N3.1 session.json); whether its image has a 13.x toolkit
  (`nvcc`) for SGLang's JIT kernels is not in any committed record. Pins: torch 2.14.1, flashinfer_python[cu13] 0.7.4,
  sglang-kernel 0.4.11 (`python/pyproject.toml`). N3.1's vLLM ran torch 2.14.0+cu130.
- **AOT kernels**: `python/sglang/kernels/aot/CMakeLists.txt` compiles sglang-kernel for sm_80 and sm_89 (when
  `ENABLE_BELOW_SM90`, on by default on x86_64), sm_90, sm_90a, sm_100f and sm_120a; the release workflow
  (`.github/workflows/release-whl-kernel.yml`) builds it with CUDA 13.0 and those defaults. There is no sm_75 code and
  no compute_75 PTX, so any AOT sglang-kernel op on a T4's path fails there. Many hot-path ops have JIT or FlashInfer
  versions compiled for the running GPU: SiLU-and-mul uses the JIT kernel when the hidden size is a multiple of 8
  (`srt/layers/activation.py`; Qwen2.5's are), RMSNorm uses FlashInfer (`srt/layers/layernorm.py`), and AWQ dequantize
  is a JIT kernel (`kernels/ops/quantization/awq_dequantize.py`). Which AOT ops a Qwen2.5 run still reaches on sm75 is
  not settled by reading.
- **Attention**: the default for an MHA model is FlashInfer when available, else triton (`arg_groups/
  model_override_base.py` `get_default_attn_backend`). SGLang's install guide (docs/docs/get-started/install.mdx) says
  FlashInfer "only supports sm75 and above" and, on FlashInfer issues on sm75+ devices "(e.g., T4 ...)", to use
  `--attention-backend triton --sampling-backend pytorch`. vLLM 0.34 floors FlashInfer at sm80 ("broken on SM75",
  N3.1 spec). At v1.0.0 `sampling_backend` is `no_cli` (`arg_groups/fields/exec_.py`), so only the attention backend
  can be set on the command line. ibench passes `--attention-backend triton` (OD-5).
- **fp16**: supported on this reading (floor above).
- **AWQ int4**: `AWQConfig.get_min_capability` 75 ("The AWQ kernel only supports Turing or newer GPUs");
  `AWQMarlinConfig` 80, and `query_marlin_supported_quant_types` returns nothing below 80
  (`srt/layers/quantization/awq/awq.py`, `marlin_utils.py`). So a T4 gets `awq`: JIT dequantize, then a float16 GEMM;
  vLLM on the same T4 used Marlin. An SGLang-vs-vLLM AWQ ratio compares two kernels as well as two engines.
- **GPTQ int4 and int8: not runnable on a T4 with v1.0.0.** v0.5.20 (2026-09-18, #32114) deleted "the non-Marlin `gptq`
  quantization choice ... GPTQ checkpoints continue through `gptq_marlin`". At v1.0.0, `GPTQLinearScheme._init_kernel`
  raises "The non-Marlin GPTQ CUDA kernel has been removed" (`gptq/schemes/gptq_linear.py`); `GPTQMarlinConfig`
  needs 80 (`gptq/gptq.py`); the Triton GPTQ scheme is chosen only on HIP and is 4-bit only
  (`hardware_backend/gpu/quantization/gptq_triton_kernels.py`). v0.5.19 is the last release with a non-Marlin GPTQ path
  on CUDA (OD-3 b).
- **Tensor parallel 2**: `--tp-size`; nothing in the files read limits it on sm75. Without NVLink, its all-reduce on
  Kaggle's PCIe pair is for the GPU to show.
- **Prefix caching**: the radix cache is on by default and has only `--disable-radix-cache` (`arg_groups/fields/
  memory.py`). ibench passes it for "off" and records "on" as SGLang's default (L-9).
- **Sampling defaults**: `--sampling-defaults` defaults to `model`, which takes the model's generation_config.json
  (`arg_groups/fields/serving.py`), as vLLM's `--generation-config auto` did (L-14). ibench passes `openai` and still
  sends every sampling field; `/v1/completions` accepts `ignore_eos`, `repetition_penalty`, `top_k`, `min_p`
  (`srt/entrypoints/openai/protocol.py`).
- **Speculative decoding**: built-ins EAGLE, EAGLE3, NEXTN, STANDALONE (a draft model), NGRAM, DFLASH, DSPARK, UNO
  (`arg_groups/fields/spec.py`). SGLang's NGRAM is a trie with BFS breadth and depth settings, not vLLM's prompt lookup
  (`prompt_lookup_max/min`), so no setting is the same as N3.1's. Part of its kernels are AOT
  (`kernels/aot/csrc/speculative/eagle_utils.cu`, `ngram_utils.cu`, `speculative_sampling.cu`), part JIT
  (`kernels/jit/csrc/speculative/`); with no sm75 code in the AOT wheel, speculative decoding on a T4 is doubtful.
- **Model revision and context**: `--revision`, `--context-length`, `--mem-fraction-static` (`arg_groups/fields/
  model.py`, `memory.py`).

### Only the GPU will show
- Whether SGLang 1.0.0 installs on Kaggle's image (CUDA 13 toolkit for the JIT kernels) and how long the first JIT
  compiles take.
- Whether a Qwen2.5 forward pass on sm75 reaches an AOT sglang-kernel op (no sm75 code): fp16, AWQ, TP 2.
- Triton attention and CUDA-graph capture on sm75; KV headroom at the same memory fraction as N3.1 (0.85).
- AWQ speed on SGLang's dequantize path against vLLM's Marlin on the same T4.
- Whether NGRAM or STANDALONE start on sm75 at all.
- Every engine factor in the estimate below.

## Design
- **Same grid, same cells, same harness.** N4.1 reuses N3.1's blocks (model, revision, precision, TP, prefix cache,
  cell), workload v1, run shape (one untimed warm-up pass per level, 3 timed repeats of 64 requests after 20 warm-up
  requests), spread rule, landing (one session per zip, L-15) and report. The plan becomes `src/ibench/sweeps/n41.yaml`
  with an `engine: sglang` key; the planner leaves out what OD-4 drops, as N3.1 left out missing checkpoints.
- **Explicit engine settings.** The SGLang command always carries `--dtype float16`, `--sampling-defaults openai`,
  `--attention-backend triton`, `--revision`, `--context-length`, `--mem-fraction-static`, and
  `--disable-radix-cache` for "off". Flags ibench sets are refused through `--engine-arg`
  (`server.SGLANG_RESERVED_ENGINE_ARGS`, one test per flag). run.json's `generation_config` records
  `sglang:sampling-defaults=openai`; `prefix_cache_flag` records `--disable-radix-cache` or SGLang's default.
- **Refusal first.** Until amendment 3 is in docs/prereg.md with every slot filled, and the N4.1 plan exists, every
  measured SGLang run is refused before anything starts or is written (tests/test_n41_sglang.py).
- **The comparison.** For each cell, SGLang over vLLM for tokens/s and TTFT, with both cells' verdicts and a flag when
  the two ran in different sessions (always, here: N3.1's sessions are done). Every N4.1 cell runs in a different
  Kaggle session from its vLLM cell, so possibly on a different machine, and an engine ratio may also compare
  machines; OD-9 c is the option that reruns vLLM beside SGLang.

## Owner decisions (all OWNER TO SET)
Answered 2026-12-10: "Accept all (Recommended)", every recommended option below (D-16, the owner's words and the
orchestrator's reading). The slots in docs/prereg-n41-draft.md stay `OWNER TO SET` until the start check lands, as
OD-2 says; they are then written from D-16 and what started. Each is a slot in docs/prereg-n41-draft.md (amendment 3)
or a process call. Recommendations come first in each option list as (a) unless marked.

- **OD-1 Hardware.** (a) Kaggle's 2x T4 (free), on the grid SGLang v1.0.0 can run on sm75: fp16 and AWQ, no GPTQ.
  The PRD's "same grid" then has holes, published as such. (b) A rented L4 (sm89) for the full grid, GPTQ Marlin
  included: paid, the owner's go each time, within the PRD's $15 for this repo; it compares SGLang on an L4 with vLLM
  on a T4, so a vLLM rerun on the same L4 would be needed for an engine comparison (more paid time). (c) T4 for fp16
  and AWQ, plus an L4 only for the GPTQ blocks (paid; those rows have no T4 vLLM counterpart on the same hardware).
  **Recommended: (a)**, with OD-2's start check first; (b) or (c) only if the check fails and the owner gives a go.
- **OD-2 A start check before amendment 3 is final.** (a) One short Kaggle session (free) that installs SGLang
  v1.0.0 and starts it on the T4 for: 0.5B fp16, 0.5B AWQ, 0.5B fp16 TP 2, 0.5B fp16 with radix cache on, and NGRAM
  and STANDALONE on 1.5B fp16 (6 starts), triton attention; each start sends a few untimed requests and records start
  or no start and the engine log. No timing is published as a result; it is labelled a start check, not scored. The
  plan and amendment 3 are then set to what started. Estimated 1.12 h (below). (b) No check: the sweep runs as
  planned and what fails is published as MISSING. **Recommended: (a)**: GPU hours spent on blocks that cannot start
  are lost, and the answer changes what the prereg should say.
- **OD-3 Engine version.** (a) SGLang 1.0.0 (PyPI, tag v1.0.0, commit 168f85b3), the release read above. (b) v0.5.19,
  the last release with non-Marlin GPTQ on CUDA: it might run GPTQ on a T4, but it is an older engine than the vLLM it
  is compared with and needs its own source read. (c) The latest 1.0.0.postN at run time (the notes allow post
  releases): unread code. **Recommended: (a)**.
- **OD-4 Grid.** (a) N3.1's 21 blocks less the 6 GPTQ blocks: 15 blocks, 60 cells (fp16 and AWQ on every model, the
  medium and long cells, the TP group, the prefix-cache group, the speculative group if OD-6 keeps it). (b) fp16
  blocks and the 7B AWQ TP 1 vs 2 group only: 11 blocks, 44 cells. (c) All 21 blocks: needs OD-1 b. **Recommended:
  (a)**.
- **OD-5 Attention backend.** (a) triton, passed explicitly (SGLang's own fallback advice for sm75; vLLM's TRITON_ATTN
  on the same T4). (b) flashinfer, SGLang's default where available: unverified on sm75, and vLLM 0.34 refuses it there.
  **Recommended: (a)**.
- **OD-6 Speculative decoding.** (a) NGRAM and STANDALONE (Qwen2.5-0.5B drafting for 1.5B fp16, short cell), each
  against the same block with it off; SGLang's NGRAM settings are not vLLM's, so the ratio compares methods, not one
  config. (b) STANDALONE only (a draft model is the closest to N3.1's draft block). (c) None on SGLang. **Recommended:
  decided by OD-2's check: (a) if both start on the T4, (c) if neither does**; not plumbed until then.
- **OD-7 Spread rule.** (a) As N3.1 (D-10): 5% for tokens/s and TTFT at every level. (b) A different rule, written in
  amendment 3 before any run and saying it was set after N3.1's TTFT FAILs. **Recommended: (a)**, for the same reason
  as N3.1's OD-4b: comparable with N3.1 and the prereg as written.
- **OD-8 Re-run rule.** (a) None: a cell that fails its spread is published as FAIL, as N3.1. (b) One re-run in a later
  session, both published. **Recommended: (a)**.
- **OD-9 Concurrency, repeats, cells and the vLLM side.** (a) As N3.1: concurrency 1, 4, 16, 64, closed loop; 3 timed
  repeats; short for every block, medium and long for the 0.5B and 1.5B at fp16; vLLM numbers from results/n31-*.
  (b) As (a), but 5 repeats (firmer medians, more time). (c) As (a), and rerun each vLLM block in the same session as
  its SGLang block, so each engine pair shares a machine (about twice the hours). **Recommended: (a)**; the report flags
  every cross-session comparison.
- **OD-10 TP and prefix-cache comparisons.** (a) As N3.1: 7B AWQ at TP 1 vs 2 on the short cell; 1.5B fp16 radix cache
  off vs on on the shared-system-prompt cell. (b) Drop the TP comparison (7B AWQ on SGLang's dequantize path may be
  slow on a T4). **Recommended: (a)**.
- **OD-11 Kaggle hours.** The quota (about 30 h a week, reset 2026-12-12) is shared with the other three repos. (a) Up
  to the estimate's 2.0 x case for the chosen grid (20.07 h for OD-4 a), from the week the owner picks, the procedure
  rule of N3.1's RUN-STATE (worst case plus 0.5 h against `kaggle quota`) before each session. (b) Split over two
  quota weeks. **Recommended: (a)** after checking the quota page; the hours are the owner's.
- **OD-12 The paid fallback (L4).** Only if OD-1 b or c, or if OD-2's check shows SGLang cannot run on the T4: a rented
  L4, logged in docs/compute-log.md. It is paid time within the PRD's $15 for this repo and needs the owner's go each
  time; nothing in this build plans or spends it. Its price is to be sourced, with a date, when asked. **No
  recommendation to spend**: the T4 path comes first.

## GPU-hour estimate
From N3.1's measured minutes per block on the same Kaggle T4s (`ibench.n41.estimate`, tests/test_n41_estimate.py):
the block's fetch, bench, build and spread minutes from results/n31-s*/session.json, x an engine factor (SGLang over
vLLM, not measured: 1.0, 1.5 and 2.0 shown), + 15 min setup per session (assumed: SGLang's install and first JIT
compiles; vLLM's measured setup was 1.18 to 3.9 min), x 1.5 safety (as D-9.3). Sessions keep N3.1's split, so an
option needs as many sessions as N3.1 sessions it keeps blocks of. N3.1 measured: 8.157 session hours for all 21
blocks (480.21 block minutes).

| Option | Blocks | Cells | Sessions | Hours at 1.0 | Hours at 1.5 | Hours at 2.0 |
| --- | --- | --- | --- | --- | --- | --- |
| full | 21 | 84 | 5 | 13.88 | 19.88 | 25.89 |
| t4 | 15 | 60 | 4 | 10.79 | 15.43 | 20.07 |
| t4-no-sd | 13 | 52 | 4 | 10.22 | 14.58 | 18.95 |
| t4-fp16-tp | 11 | 44 | 4 | 9.81 | 13.96 | 18.11 |

`full` is OD-4 c (on a T4 it cannot run GPTQ; on an L4 the T4 minutes do not apply, so it is a sizing reference
only). `t4` is OD-4 a, `t4-no-sd` OD-4 a with OD-6 c, `t4-fp16-tp` OD-4 b. OD-2's start check: 1.12 h (15 min setup +
6 starts x 5 min, x 1.5; assumed). OD-9 c would add the vLLM minutes again, about 1.0 x the block minutes. These are
estimates for sizing; each session's session.json records the real hours.

## Risks
- SGLang may not start on the T4 at all (no sm75 AOT code, a missing CUDA 13 toolkit for JIT): OD-2 finds it out for
  about 1 h of free time instead of a sweep's worth.
- AWQ on SGLang's dequantize path may be far slower than vLLM's Marlin; the 7B AWQ blocks dominate the hours.
- Every engine ratio may compare two Kaggle machines as well as two engines (N3.1's limits apply).
- SGLang moves fast (v0.5.20 deleted a GPTQ path); the pin (OD-3) is read at its tag and not changed after the
  pre-run review.
