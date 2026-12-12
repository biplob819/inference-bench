# N4.1 run state

**Now:** the start check is done: session s2 (tag v0.4.1, 2026-12-10, 0.232 h, free) counted 6 of 6 starts under the
reading rule, landed in results/n41-start-check/s2/ (s1, 0 of 6 on the libcuda link, L-18, is in s1/). OD-6 resolves
to (a), NGRAM and STANDALONE, as D-16 says it would (D-19). Amendment 3 is in docs/prereg.md, written from the N4.1
plan (src/ibench/sweeps/n41.yaml); the draft is gone. The sweep plan, its 7 session notebooks (notebooks/kaggle/n41/
n41_s1..s7) and `ibench land-sweep --plan n41` are built, tests first, pinned to tag **v0.5.0** (ibench 0.5.0; not
created here). Sessions are ordered smallest first so one can start this week as the quota allows (D-19, the
orchestrator's relay of 2026-12-11); the table below gives each one's estimate and worst case. The pre-run review
of cebcda7 was NOT READY (B1: the speculative blocks' 48-request cap unstated); fixed, with its S1, S2 and minors
(history, 2026-12-11), amendment 3 restated (prereg sha256 through it 83a6412c...). Next: the pre-run review
and the tag (orchestrator), then the sessions, each after the quota check. IB-04 is building.

## Results so far (published as preregistered, pass and fail; the sweep is running)
Source: results/n41-report/report.md and report.json (`uv run ibench sweep report --plan n41`), recomputed from the
tidy tables by tests/test_n41_report.py. Rule: 5% spread for tokens/s and TTFT at every level (amendment 3); no re-run.
- **Session s1** (kernel biplob819/inference-bench-n41-s1 version 1, tag v0.5.0 at 14a43a9, 22:20:39Z to 23:20:44Z
  on 2026-12-10, session_hours **1.001**, $0; sglang 1.0.0, sglang-kernel 0.4.11, flashinfer 0.7.4, torch
  2.14.1+cu130; libcuda linked from /usr/local/nvidia/lib64). `kaggle kernels files` listed only n41_s1_results.zip
  (L-16). `ibench land-sweep --plan n41 --session s1`: PASS, 12 runs and 4 warm-up passes, one block,
  mid-fp16-tp1-medium. Its bench took 58.3 min; N3.1's vLLM block took 39.43 min in all (s1 estimate 2.35 h, worst
  case 3.83 h).
- **mid-fp16-tp1-medium**: c1 PASS (spread tokens/s 0.81%, TTFT 0.24%), c4 PASS (0.36%, 0.41%), **c16 FAIL** (tokens/s
  1.27%, TTFT 15.25%), c64 PASS (0.26%, 1.05%). Counts over the plan: PASS 3, FAIL 1, MISSING 56 (not landed yet).
- **SGLang against vLLM, same cell** (ratios SGLang over vLLM; n41-s1 against n31-s1, so two different Kaggle
  sessions and possibly two machines): tokens/s 0.6404, 0.8678, 0.6447, 0.6588 at c1, c4, c16, c64 (36.471 against
  56.946; 177.796 against 204.875; 326.159 against 505.932; 518.416 against 786.853); TTFT 2.1503, 2.3283, 2.5796,
  2.2247 (session s1). Verdicts SGLang / vLLM: c1 PASS / PASS, c4 PASS / FAIL, c16 FAIL / FAIL, c64 PASS / PASS. Amendment 3's
  engine differences apply (decode CUDA graphs only to batch 8 on SGLang, so c16 and c64 decode without them).
- **Session s2** (kernel biplob819/inference-bench-n41-s2 version 1, tag v0.5.0, 02:26:43Z to 05:53:00Z on
  2026-12-11, session_hours **3.438**, $0, against 2.64 h estimated, 1.76 h expected and 4.50 h worst case). `kaggle
  kernels files` listed only n41_s2_results.zip (L-16). `ibench land-sweep --plan n41 --session s2`: PASS (PARTIAL),
  21 runs and 8 warm-up passes. Where the time went: large-awq-int4-tp1-short's bench ran 128.7 min (fetch 0.6 min)
  and was stopped by its deadline (7709 s, 128.5 min, sized at the 2.0x engine factor) during c1's third repeat (47 of
  64 requests), so 9 of its 12 timed runs completed; N3.1's vLLM block took 28.55 min in all.
  large-awq-int4-tp2-short's bench ran 75.43 min against vLLM's 16.72 min block. The rest was setup and packaging.
- **large-awq-int4-tp1-short**: PARTIAL at every level (2 valid repeats of 3 planned; its build and spread steps never
  ran, so the report builds its tables from the landed raw runs in a scratch folder). Not judged.
- **large-awq-int4-tp2-short**: PASS at every level (spread tokens/s 0.04%, 0.02%, 0.11%, 0.93%; TTFT 0.39%, 1.03%,
  4.18%, 2.35%).
- **SGLang against vLLM, 7B AWQ** (n41-s2 against n31-s5): TP 1, tokens/s 0.1707, 0.1918, 0.2648, 0.4551 at c1, c4,
  c16, c64 (7.114 against 41.674 at c1; from 2 repeats, PARTIAL), TTFT 2.1692, 1.7478, 1.6773, 1.3751. TP 2,
  tokens/s 0.1780, 0.2187, 0.3165, 0.5872 (13.16 against 73.932 at c1; 526.135 against 896.049 at c64), TTFT 1.5898,
  1.2319, 1.3048, 1.1837; verdicts SGLang / vLLM c1 PASS / PASS, c4 PASS / PASS, c16 PASS / FAIL, c64 PASS / FAIL.
  Amendment 3 states the kernel difference: SGLang's AWQ dequantize path against vLLM's Marlin kernel on the T4.
  SGLang's TP 2 over TP 1 (report "Levers", over a PARTIAL baseline): 1.8499, 1.9514, 1.9649, 1.9773.
- **Session s3** (kernel biplob819/inference-bench-n41-s3 version 1, tag v0.5.0, 05:54:08Z to 06:57:47Z on
  2026-12-11, session_hours **1.061**, $0, against 2.72 h estimated, 1.81 h expected and 4.82 h worst case). `kaggle
  kernels files` listed only n41_s3_results.zip (L-16). `ibench land-sweep --plan n41 --session s3`: PASS, 36 runs
  and 12 warm-up passes; bench minutes 24.78 (speculative off), 13.26 (NGRAM), 23.61 (STANDALONE). The first landing
  of the speculative blocks: each engine log's server_args shows the settings amendment 3 states (NGRAM 1 step, top-k
  10, 12 draft tokens; STANDALONE 3, 1, 4; max_running_requests 48 on both, None on the off block), checked by the
  landing contract (S1) and read from the zip.
- **mid-fp16-tp1-short**: c1 PASS (0.65%, 1.40%), c4 PASS (0.09%, 0.97%), c16 PASS (2.57%, 2.69%), **c64 FAIL**
  (tokens/s 3.38%, TTFT 5.25%). **sd-ngram**: PASS at every level (worst tokens/s 1.51%, TTFT 3.10%). **sd-draft**:
  c1, c4, c16 PASS, **c64 FAIL** (tokens/s 0.07%, TTFT 21.59%).
- **SGLang against vLLM, same cell** (n41-s3 against n31-s3), tokens/s ratio at c1 and c64: speculative off 1.1068 and
  0.8757 (45.665 against 41.258 at c1, vLLM's c1 the slow baseline N3.1's report flags); NGRAM 1.1906 and 0.2548;
  STANDALONE 0.7682 and 0.2028 (at c64 both speculative blocks ran at most 48 requests at once, 16 of 64 queued).
  TTFT ratios at c1 and c64: off 1.1612, 1.2025; NGRAM 1.8665, 1.9871; STANDALONE 1.1088, 1.0485.
- **Speculative against its own off block, SGLang** (report "Levers"): NGRAM tokens/s 4.9712 at c1, 0.2690 at c64;
  STANDALONE 1.6441 at c1, 0.1801 at c64. For comparison, vLLM in N3.1: ngram 4.6215 and 0.9244, draft model 2.3687
  and 0.7773. SGLang's NGRAM block plateaus at 290-327 tokens/s from c4 on.
- **Session s4** (kernel biplob819/inference-bench-n41-s4, tag v0.5.0, 00:04:41Z to 01:13:59Z on 2026-12-12,
  session_hours **1.155**, $0, against 1.86 h expected and 4.67 h worst case). `ibench land-sweep --plan n41 --session
  s4`: PASS, 24 runs and 8 warm-up passes; bench minutes 44.63 (radix cache off) and 22.03 (on). One warning: the
  checkout's docs/prereg.md differs from the one at the run's commit 14a43a9 (N5.1's amendment 4 was appended
  after it); the prereg at the run's commit is the plan's pin, which landing checks.
- **mid-fp16-tp1-shared-system-prompt** (radix off): PASS at every level (worst tokens/s 0.78%, TTFT 1.42%).
  **-pc** (radix on): c1 and c4 PASS, **c16 FAIL** (tokens/s 21.68%, TTFT 31.21%), **c64 FAIL** (tokens/s 0.49%,
  TTFT 5.15%).
- **SGLang against vLLM, same cell** (n41-s4 against n31-s2), tokens/s at c1 and c64: radix off 0.8228 and 0.4413,
  TTFT 2.6837 and 2.7557; radix on 1.0189 and 0.7246, TTFT 1.8014 and 2.3836. SGLang's radix-off block reaches 110.297
  tokens/s at c64 with a 33.3 s median TTFT.
- **Radix cache on against off, SGLang** (report "Levers"): tokens/s 1.4044, 2.2764, 3.3121, 4.6245 at c1 to c64;
  TTFT 0.1247 to 0.1404. vLLM in N3.1: 1.1341 to 2.8164.
- **Session s5** (kernel biplob819/inference-bench-n41-s5, tag v0.5.0, 02:02:09Z to 02:59:53Z on 2026-12-12,
  session_hours **0.962**, $0, against 2.31 h expected and 5.73 h worst case). `ibench land-sweep --plan n41 --session
  s5`: PASS, 12 runs and 4 warm-up passes; fetch 1.52 min, bench 54.32 min (N3.1's vLLM block: 61.93 min in all).
  Same warning as s4 (the checkout's prereg has amendment 4 appended since the run's commit).
- **large-fp16-tp2-short**: c1 PASS (tokens/s 2.57%, TTFT 2.92%), c4 PASS (0.51%, 0.57%), **c16 FAIL** (0.73%,
  TTFT 7.11%), c64 PASS (2.05%, 3.18%).
- **SGLang against vLLM, same cell** (n41-s5 against n31-s3): tokens/s 1.1779, 1.0649, 0.9584, 1.0056 at c1, c4, c16,
  c64 (18.284 against 15.523 at c1, 688.174 against 684.365 at c64); TTFT 0.9730, 0.7613, 1.1052, 1.1613. Verdicts
  SGLang / vLLM: c1 PASS / FAIL, c4 PASS / PASS, c16 FAIL / PASS, c64 PASS / FAIL. On the 7B at fp16, TP 2, the two
  engines are within about 18% of each other at every level.
- **SGLang 7B AWQ over fp16 at TP 2** (report "Levers"; s2 against s5, different sessions): tokens/s 0.7198, 0.4847,
  0.6158, 0.7645. vLLM's was 4.7627 at c1 to 1.3093 at c64 (N3.1): with SGLang's AWQ dequantize path on the T4, AWQ is
  slower than fp16 here.
- **Session s7** (kernel biplob819/inference-bench-n41-s7, tag v0.5.1, 04:19:52Z to 05:50:09Z on 2026-12-12,
  session_hours **1.505**, $0, against 1.89 h expected and 4.88 h worst case). `ibench land-sweep --plan n41 --session
  s7`: PASS against s7's own tag, 36 runs and 12 warm-up passes; bench minutes 10.93 (short), 19.12 (medium), 58.55
  (long). The same prereg warning as s4 (the checkout's prereg has amendment 4 appended since the run's commit).
- **small-fp16-tp1-short**: c1, c4, c16 PASS, **c64 FAIL** (tokens/s 7.70%). **-medium**: c1, c4, c64 PASS, **c16
  FAIL** (TTFT 5.37%). **-long**: PASS at every level.
- **SGLang against vLLM, same cell** (n41-s7 against n31-s1), tokens/s at c1, c4, c16, c64: short 0.9780, 0.9687,
  0.3081, 0.4542; medium 0.9450, 0.8381, 0.3489, 0.4984; long 0.6020, 0.4035, 0.2938, 0.2928. SGLang's short block
  runs 542.3 tokens/s at c16, below its 617.6 at c4.
- **The 2.0x engine factor is far off for AWQ**: SGLang's 7B AWQ blocks took 4.5x (TP 2) and more than 4.5x (TP 1,
  stopped) vLLM's minutes; mid-fp16-tp1-medium took 1.5x. D-19's "Reopen if" is met. Session s7 holds two more AWQ
  blocks (small- and mid-awq-int4-tp1-short), whose deadlines are sized at 2.0x too; resizing them is not done here
  (flagged to the orchestrator). The other sessions (s3-s6) are fp16.
- **Decode ITL**: SGLang's c1 decode ITL (26.24-26.46 ms) is above its own c4 (18.41-18.52 ms) on every repeat, the
  shape N3.1's report lists for vLLM's mid-fp16-tp1-short c1; the report lists it ("Decode ITL across levels"). No
  repeat pattern (D-9).
- The data does not say why SGLang is slower here or why c16 spreads; nothing here explains it.

## The N4.1 sweep plan (D-16, D-19)
15 blocks, 60 cells (OD-4 a): N3.1's blocks without GPTQ, on SGLang 1.0.0 with triton attention, the same models,
revisions, run shape, cells, TP and radix-cache comparisons, NGRAM and STANDALONE on the 1.5B fp16 short cell.
Estimates: each block's measured N3.1 minutes (fetch, bench, build, spread; results/n31-s*/session.json) x 2.0 (the
engine factor OD-11 a sizes the sweep at; not measured) x 1.5 safety, plus 15 min setup per session x 1.5. Deadlines
and step budgets as N3.1 (deadline 1.5 x the block's estimate); the worst case is every step at its full budget.
"Expected" is the estimate without the 1.5 safety (still at 2.0x); N3.1 used 8.16 h against its 16.39 h estimate.

| Session | Blocks | Estimate (h) | Worst case (h) | Quota needed (h) | Expected (h) | Tag | Blocks in it |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s1 | 1 | 2.35 | 3.83 | 4.33 | 1.56 | v0.5.0 | mid-fp16-tp1-medium (landed: 1.001 h) |
| s2 | 2 | 2.64 | 4.50 | 5.00 | 1.76 | v0.5.0 | large-awq-int4-tp1-short, large-awq-int4-tp2-short (landed: 3.438 h) |
| s3 | 3 | 2.72 | 4.82 | 5.32 | 1.81 | v0.5.0 | mid-fp16-tp1-short, mid-fp16-tp1-short-sd-ngram, mid-fp16-tp1-short-sd-draft (running) |
| s4 | 2 | 2.79 | 4.67 | 5.17 | 1.86 | v0.5.0 | mid-fp16-tp1-shared-system-prompt, mid-fp16-tp1-shared-system-prompt-pc |
| s5 | 1 | 3.47 | 5.73 | 6.23 | 2.31 | v0.5.0 | large-fp16-tp2-short |
| s6 | 1 | 3.58 | 5.68 | 6.18 | 2.38 | v0.5.0 | mid-fp16-tp1-long |
| s7 | 3 | 2.83 | 4.88 | 5.38 | 1.89 | v0.5.1 | small-fp16-tp1-short, small-fp16-tp1-medium, small-fp16-tp1-long |
| s8 | 2 | 2.46 | 4.22 | 4.72 | 1.64 | v0.5.1 | small-awq-int4-tp1-short, mid-awq-int4-tp1-short (AWQ at 5.0x, D-19.9) |

**After session s2 (D-19.9)**: s7 was split into s7 (the three small fp16 blocks) and s8 (the two AWQ blocks, sized
at 5.0x N3.1's minutes, measured in s2), both at tag v0.5.1; s1-s6 are pinned exactly as tagged in v0.5.0 (their
notebooks render byte for byte as at 14a43a9), so s3-s6 run as planned. s3-s6 are fp16 and keep their deadlines:
they are sized at 2.0x x 1.5 safety x 1.5 deadline factor, 4.5x N3.1's minutes, against the 1.5x mid-fp16-tp1-medium
measured. **Hours now** (2026-12-11): landed 4.439 h (s1, s2) + s3 running (worst case 4.82 h) + s4-s8 worst cases
25.18 h = **34.44 h projected at worst case, over OD-11's 20.07 h**; expected 4.439 + 1.81 + 10.08 = **16.33 h**. Not
changed here: the owner's call (the orchestrator asks). The per-session `ibench sweep budget` check refuses any
session whose worst case, added to the landed hours and the running sessions' worst cases, passes 20.07 h.

Plan totals before the split: estimate 21.20 h (safety included), expected about 14.1 h, worst cases 35.87 h. The estimate is 1.13 h over
OD-11's 20.07 h (seven sessions carry seven setups; the four-session split behind 20.07 h carried four). The
orchestrator's call after the pre-run review (2026-12-11, D-19.8): no merge, keep the 7 sessions. OD-11's 20.07 h is
enforced on landed hours by `ibench sweep budget`, which refuses the next session if the landed hours plus the worst
cases of it and of every session still running would pass 20.07 h; the orchestrator then asks the owner. Every worst
case is under Kaggle's 9 h session limit.

**Procedure before each session** (D-14's rule, as N3.1's RUN-STATE): (1) `ibench sweep budget --plan n41 --session
sN --running <every n41 session still running, comma list>` says OK: landed n41 hours, plus the worst case of each
running n41 session, plus sN's worst case, within 20.07 h; (2) `kaggle quota` shows at least the "Quota needed"
column (worst case + 0.5 h) left after subtracting the worst-case remainder of every session still running, in any
repo; (3) one of Kaggle's two session slots is free. On 2026-12-10 at 19:17Z the quota showed 12.63 h left with
voice-rag-reference's re-run running (worst case 8.1 h): 12.63 - 8.1 = 4.53 h, enough for s1 (4.33 h) now, and for
s2-s4 once that run lands. After each session: `kaggle kernels files` lists only n41_sN_results.zip (L-16), then
`ibench land-sweep <zip> --plan n41 --session sN`, paste its compute-log row, commit.

## Start-check session s2 (published as run; a start check, not scored)
Source: results/n41-start-check/s2/, copied unchanged from n41_start_check_results.zip (`kaggle kernels files` listed
only it, L-16). Kernel biplob819/inference-bench-n41-start-check version 2, tag v0.4.1 at 63daa1c, 19:03:47Z to
19:17:44Z, session_hours 0.232, $0; sglang 1.0.0, sglang-kernel 0.4.11, flashinfer 0.7.4, torch 2.14.1+cu130.
- **libcuda**: found at /usr/local/nvidia/lib64/libcuda.so.1 (-> libcuda.so.580.178.04) after checking
  /usr/lib/x86_64-linux-gnu; linked as /tmp/iblibcuda/libcuda.so; every start ran with LIBRARY_PATH
  /tmp/iblibcuda:/usr/local/cuda/lib64/stubs and FLASHINFER_EXTRA_LDFLAGS -L/tmp/iblibcuda. `ldconfig -p` lists no
  libcuda.so.1 on this image.
- **Reading rule** (started, 3 of 3 requests ok, engine alive before stop; `ibench.n41_check.counts`): 6 of 6 count:
  small-fp16-tp1, small-awq-int4-tp1, small-fp16-tp2, small-fp16-tp1-radix-on, mid-fp16-tp1-ngram,
  mid-fp16-tp1-standalone. Every request returned HTTP 200 with 16 tokens of text; each engine log reaches "The server
  is fired up and ready to roll!". engine_exit_code -9 in each is the stop (SIGTERM, then SIGKILL after 30 s, or
  SGLang's own tree kill), after the requests; engine_alive_before_stop is true in each.
- **requests_sent**: v0.4.1's start.json has no such field. The reading rule counts the `requests` list (3 in each)
  and `requests_ok`; from v0.5.0 each record also names `requests_sent`, and the rule checks it agrees with the list.
- **What SGLang resolved** (each engine log's server_args line): every start dtype float16, attention_backend triton,
  sampling_defaults openai, context_length 4096, mem_fraction_static 0.85, the pinned revision; AWQ as `awq`;
  disable_radix_cache False only for the radix-on start; NGRAM with 1 step, top-k 10, 12 draft tokens; STANDALONE with
  Qwen/Qwen2.5-0.5B-Instruct at 7ae5576 as the draft, 3 steps, top-k 1, 4 draft tokens. Amendment 3's speculative
  slot records these as SGLang 1.0.0's defaults.
- **What it does not say**: anything about speed. No timing was taken; the step minutes are compute accounting.

## Start-check session s1 (published as run; a start check, not scored, no start judged)
Source: results/n41-start-check/s1/ (session.json, manifest.json, pip-freeze.txt, each start's start.json,
engine.log and logs/engine.json), copied unchanged from n41_start_check_results.zip; `kaggle kernels files` listed
only that zip (L-16). Kernel biplob819/inference-bench-n41-start-check version 1, tag v0.4.0 at bb0cef3, 17:09:52Z to
17:17:13Z, session_hours 0.122, $0. sglang 1.0.0, sglang-kernel 0.4.11, flashinfer 0.7.4, torch 2.14.1+cu130 (CUDA
13.0), venv Python 3.11.18; 2x Tesla T4 (compute capability 7.5), driver 580.178.04; nvcc 13.0.88 at /usr/local/cuda.
- **Reading rule** (the pre-run reviewer's): a start counts only if it started, 3 of 3 requests came back ok, and the
  engine was alive before ibench stopped it (`ibench.n41_check.counts`). Under it, 0 of 6 count.
- **What happened**, the same in all six: setup and every fetch passed (exit 0). Each engine loaded and then
  JIT-compiled flashinfer 0.7.4's norm module for sm_75 with /usr/local/cuda/bin/nvcc. The compile passed and the link
  failed: `c++ ... -shared -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs -lcudart -lcuda -o .../norm.so` ->
  `/usr/bin/ld: cannot find -lcuda: No such file or directory`. The scheduler raised, the server got sigquit from its
  child and killed its tree; started false, no request sent, engine_exit_code -9 and engine_alive_before_stop false
  in every start.json.
- **What it does not say**: anything about fp16, AWQ, TP 2, the radix cache, NGRAM or STANDALONE on sm75. No start
  got as far as a forward pass. D-16's "Reopen if" (fp16 or AWQ cannot start) is not met.
- **The cause**: a toolkit is present (nvcc 13.0 and /usr/local/cuda*); a linkable `libcuda.so` is not. flashinfer
  links `-lcuda` from `$cuda_home/lib64` and `$cuda_home/lib64/stubs` (flashinfer/jit/cpp_ext.py at v0.7.4, commit
  3294368e), and neither has one on this image; the driver's libcuda.so.1 lives outside them.

## Start check (OD-2 a, D-16)
- **What it is**: one Kaggle session on 2x T4, labelled "start check, not scored". Setup installs `sglang==1.0.0`
  (OD-3 a) and this checkout's ibench at tag v0.4.0 into a Python 3.11 venv and refuses any other ibench version.
  Then six starts, each `ibench start-check --start <id>`: launch SGLang with the N4.1 command (triton attention,
  `--sampling-defaults openai`, float16, the pinned revision, context 4096, memory fraction 0.85, the radix flag),
  wait up to 15 min for health, send 3 untimed completions of 16 tokens, stop. Each start writes start.json (started
  or not, each request's HTTP status, text and token count, the engine's exit code, the start error with its log
  tail) and engine.log. No timing is taken or written; no bench, build, spread or land step runs.
- **The six starts** (OD-2's list): small-fp16-tp1 (0.5B fp16), small-awq-int4-tp1 (0.5B AWQ), small-fp16-tp2 (0.5B
  fp16, TP 2), small-fp16-tp1-radix-on (0.5B fp16, radix cache on), mid-fp16-tp1-ngram (1.5B fp16, NGRAM),
  mid-fp16-tp1-standalone (1.5B fp16, STANDALONE with Qwen2.5-0.5B-Instruct fp16 drafting). Checkpoints and revisions
  are N3.1's (src/ibench/sweeps/n31.yaml). The speculative starts pass only `--speculative-algorithm` (and the draft
  path and revision for STANDALONE); SGLang v1.0.0 fills its own step and token counts (docs/docs/advanced_features/
  speculative_decoding.mdx at v1.0.0: STANDALONE 3 steps, top-k 1, 4 draft tokens; NGRAM min(max trie depth 18, 12)
  draft tokens). The engine command in each start.json records what ran.
- **Budgets and worst case** (`ibench.n41_check.BUDGET`, `worst_case_h`): setup 30 min (the libcuda link inside
  it), each start a GPU wait of up to 2 min plus 20 min (health 15 min inside it), fetch steps sized as N3.1's (0.5B
  fp16 5 min, 0.5B AWQ 4 min, 1.5B fp16 7 min; the others reuse a fetched checkpoint), session record 2 min, package
  5 min: 185 min = **3.08 GPU hours** (v0.4.1; v0.4.0's was 2.88 h), under Kaggle's 9 h session limit. The 1.12 h in
  the estimate below is the expected time; 3.08 h is the most the session can use. Session s1 used 0.122 h.
- **Procedure** (D-16.3, N3.1's rule): before pushing it, `kaggle quota` must show 3.08 h + 0.5 h left after the
  worst-case remainder of every session still running, and one of Kaggle's two session slots must be free. Land the
  zip by hand (no landing tool yet): unzip into results/n41-start-check/s<N>/ (s1 is taken), check `kaggle kernels files` lists only
  n41_start_check_results.zip (L-16), log the session in docs/compute-log.md, and write each start's answer here.
- **What it decides** (D-16.2, D-16.4): amendment 3 and the N4.1 plan are written from what started; OD-6 is (a) if
  both speculative starts start, (c) if neither does (one of two goes back to the owner); if fp16 or AWQ does not
  start, OD-1 b or c and OD-12 go back to the owner.
- **Known risk**: the v1.0.0 notes say the PyPI package needs a CUDA 13 toolkit for its JIT kernels; session.json
  records `nvcc --version` and the /usr/local/cuda* folders, so a no-start for that reason shows as such.

## History
- 2026-12-10: `node_start.py N4.1 --mark-building` after N3.1's write-up commit (5243dfc). Spec, criteria, tasks.
- 2026-12-10: SGLang read at tag v1.0.0 (commit 168f85b3a1d85935da845cef2dd7fdd777329db1) through the GitHub API, and
  the release notes v0.5.17 to v1.0.0; findings with files in spec.md, "SGLang on a T4". Three change the plan: GPTQ
  has no path on sm75 (gptq_marlin only, sm80+, since v0.5.20); the AOT kernel wheel has no sm75 code; SGLang's
  `--sampling-defaults` is `model` by default (L-14's trap, again) and its radix cache is on by default (L-9).
- 2026-12-10: tests first: tests/test_n41_sglang.py and tests/test_n41_estimate.py run against 5243dfc plus the spec
  folder errored at collection (ibench.n41 and the SGLang names in ibench.prereg did not exist; log: the builder's
  scratch folder, n41-tests-first.log). After the code, one expectation was wrong, not the code: a slot left
  `OWNER TO SET` is refused by the base prereg guard first ("prereg is not filled (OWNER TO SET)"), as the N3.1 guard
  does; the test now expects that message. The estimate's spec-table test failed until the spec's table was written
  from `ibench.n41.estimate`.
- 2026-12-10: builder calls recorded as D-15. Owner decisions OD-1 to OD-12 open (spec.md); draft amendment 3 in
  docs/prereg-n41-draft.md; docs/prereg.md unchanged (sha256 2b73b880…a910).
- 2026-12-10: gates: full suite `1246 passed` (exit 0), `ruff check .` (exit 0, after two style fixes in
  tests/test_n41_sglang.py), `node_converge.py N4.1` RESULT: PASS, 0 failing gates (exit 0; proofs SKIP, no green row).
  No break check yet for the new refusals (the N4.1 prereg slots, the SGLang reserved flags): it comes with the plan
  (tasks 6), before any claim of a mutation count (L-11).
- 2026-12-10: the owner's answers, at about 16:00Z in the orchestrating session's widget: "Accept all (Recommended)"
  (OD-1 to OD-12) and "This week, when a slot frees (Recommended)" (the start check's timing); recorded as D-16.
- 2026-12-10: the OD-2 start check, tests first (tests/test_n41_start_check.py errored at collection before the code:
  no ibench.n41_check or ibench.n41_check_notebook; log: the builder's scratch folder, n41-check-tests-first.log).
  `ibench start-check` (ibench.n41_check) runs one start against the engine; tests run it against the mock engine, an
  engine that exits, one never healthy and one that answers 500, and check that no record carries a timing. The
  notebook (ibench.n41_check_notebook) reuses the N3.1 session notebook's step helper and folder rules; its cells run
  on the CPU in the tests with the steps stubbed (a failed start, a skipped start, a failed setup). ibench 0.4.0, so
  the notebook's tag v0.4.0 carries its own version. Speculative flags for the check read from SGLang v1.0.0
  (python/sglang/srt/arg_groups/fields/spec.py: `--speculative-algorithm`, `--speculative-draft-model-path`,
  `--speculative-draft-model-revision`).
- 2026-12-10: after the code, 20 of 21 start-check tests passed; the one failure was the test's stand-in HTTP server
  (it read no request body and sent no Content-Length, so the third request's connection reset), fixed in the test;
  the code had recorded the reset as a failed request, not raised. ruff then flagged a `%` format in the notebook's
  session cell (fixed in the template, re-rendered). The ibench 0.4.0 bump changed `ibench_version` in the synthetic
  N2.1 land fixtures (tests/fixtures/land); they were regenerated with tests/fixtures/make_land_fixtures.py, as at the
  0.3.0 bump.
- 2026-12-10: gates: full suite `1277 passed` (exit 0, inside converge), `ruff check .` (exit 0),
  `ibench n41 notebook --check` (exit 0, worst case 2.88 GPU hours), `node_converge.py N4.1` RESULT: PASS, 0 failing
  gates (exit 0; proofs SKIP, no green row). No break check yet for the start check's refusals (unknown start, a start
  checked twice); it comes with the plan's (tasks 6), before any mutation count is claimed (L-11).
- 2026-12-10: start-check session s1 ran (tag v0.4.0, 17:09:52Z to 17:17:13Z, 0.122 h, free) and was landed by hand in
  results/n41-start-check/s1/ (files copied unchanged from the zip, read as data only; `kaggle kernels files` listed
  only the zip). 0 of 6 starts counted: every engine died at flashinfer's JIT link, `cannot find -lcuda` (section
  above, L-18). Compute-log row added.
- 2026-12-10: the fix and the review's minors, tests first (24 cases failed before the code; log: the builder's
  scratch folder, s1fix-red.txt): `ibench start-check --link-libcuda DIR` finds the driver's libcuda.so.1 (`ldconfig -p`,
  x86-64 entries first, then /usr/lib/x86_64-linux-gnu, /usr/local/nvidia/lib64, /usr/lib64, /usr/local/nvidia/lib),
  links it as DIR/libcuda.so and records the path and the environment to export (LIBRARY_PATH, which gcc reads at
  link time, and FLASHINFER_EXTRA_LDFLAGS, which flashinfer 0.7.4 appends to its link line), exit 1 with the paths
  checked if none; the notebook's setup runs it after the install, exports the environment, and puts the record in
  session.json (`libcuda`); each start.json records the link environment it ran with. Minors: an SGLang engine is
  healthy on `/health` (503 until its warm-up is done), not `/v1/models`; each start first waits up to 120 s for its
  GPUs to be under 500 MiB used and records what it saw (`gpu_before`); session.json records $CUDA_HOME, `nvcc
  --version` at ${CUDA_HOME:-/usr/local/cuda} and `ldconfig -p | grep libcuda`; the intro names the tag; the SGLang
  reserved flags include `--speculative-draft-model-revision`; the N3.1 report's ITL note says "below the same model's
  other blocks" for small-fp16-tp1-short and calls a baseline slow only when it is above its peers or has none.
  ibench 0.4.1, notebook pinned to v0.4.1, worst case 3.08 h; the N2.1 land fixtures regenerated for the version.
  Builder calls D-18.
- 2026-12-10: gates for v0.4.1: `ruff check .` (exit 0), `ibench n41 notebook --check` (exit 0, worst case 3.08 GPU
  hours), `node_converge.py N4.1` RESULT: PASS, 0 failing gates (exit 0; its tests gate ran the full suite green;
  proofs SKIP, no green row). A separate full-suite run just before it had 1 failure of 1296:
  tests/test_n21_notebook.py::test_a_budget_kill_sends_sigterm_first, a timing test with a 1 s budget in the N2.1
  notebook's step helper, untouched here. It passed 5 of 5 runs alone and in converge's own full run; recorded as a
  timing flake, not fixed here.
- 2026-12-11: start-check session s2 landed by hand in results/n41-start-check/s2/ (files unchanged from the zip, read
  as data only); 6 of 6 starts count. Compute-log row added. OD-6 resolves to (a) by D-16's own rule (D-19).
- 2026-12-11: the N4.1 sweep, tests first (tests/test_n41_plan.py and tests/test_n41_land.py errored at collection
  before the code; log: the builder's scratch folder, n41plan-red.txt). The N3.1 machinery takes `engine: sglang`:
  `ibench.sweep` (N4.1's owner keys, SGLang's speculative methods with N3.1's block ids, GPTQ and any attention backend
  other than the command's refused, estimates from measured minutes, smallest-first sessions, amendment 3's slots),
  `ibench bench --sweep n41 --block` (the SGLang command with NGRAM or STANDALONE; every guard of N3.1 with the prereg
  hashed through amendment 3, `ibench.prereg.prereg_through`), the session notebooks (N3.1's cells with SGLang, made by
  exact replacements, so the N3.1 notebooks render byte for byte as before; libcuda linked and exported as in the start
  check), `ibench land-sweep --plan n41` (SGLang's command flags, run fields and server_args line in `ibench.land`;
  results/n41-<session>/), and `ibench sweep budget --plan n41` (landed n41 hours against 20.07 h, and the quota line).
  A CPU end-to-end test runs a session notebook against an SGLang stand-in and lands its zip; one-edit refusals check
  the contract. Amendment 3 appended to docs/prereg.md (sha256 through it e31943b3...); N3.1's pin, through amendment
  2, unchanged (2b73b880...). docs/prereg-n41-draft.md removed. ibench 0.5.0; the start-check notebook re-rendered for
  it (it pins the package's own tag); the N2.1 land fixtures regenerated for the version. Builder calls and the
  timing relay: D-19.
- 2026-12-11: gates: full suite `1348 passed` (exit 0), `ruff check .` (exit 0), `ibench sweep notebooks --plan n41
  --check` (exit 0), `ibench sweep notebooks --plan n31 --check` (exit 0: the N3.1 notebooks render as before),
  `ibench n41 notebook --check` (exit 0), `node_converge.py N4.1` RESULT: PASS, 0 failing gates (exit 0; proofs SKIP,
  no green row). No break check yet for the new refusals (tasks 6b).
- 2026-12-11: the pre-run review of cebcda7 (v0.5.0) was NOT READY; fixed, tests first (14 new cases failed before
  the code; log: the builder's scratch folder, review-red.txt). B1: SGLang resets max running requests to 48 for
  speculative decoding (s2's NGRAM and STANDALONE logs; the other starts resolve to 4096; vLLM ran all 64), so at c64
  the sd-ngram and sd-draft blocks run at most 48 requests at once and 16 wait in the engine's queue. Option (a), keep
  what started (D-19.8): amendment 3's speculative slot states the cap and its effect at c64. S1: `ibench land-sweep`
  checks each SGLang block's server_args for the resolved settings amendment 3 states (`server.SGLANG_SPEC_RESOLVED`:
  NGRAM 1 step, top-k 10, 12 draft tokens; STANDALONE 3, 1, 4; max_running_requests 48 on both, None on every other
  block), one-edit refusal each. S2: amendment 3 also states that SGLang captures decode CUDA graphs only for batch
  sizes 1 to 8 on the T4 (vLLM 0.34 captured up to 512), so it decodes without them at c16 and c64; that AWQ runs
  SGLang's dequantize path against vLLM's Marlin kernel (n31-s1 logs); and that STANDALONE drafts 3 tokens per step
  against vLLM's 4. Each is checked against the logs by a test. Minors: `ibench sweep budget` prints the estimate as
  "estimate (safety included)" and "expected" as the estimate without safety, as this file; `--running` adds each
  running session's worst case to the 20.07 h check (procedure above); an n41 test that the saved folder holds only
  the zip. Amendment 3 rewritten (its lead says so), prereg sha256 through it 83a6412c2007...; N3.1's pin unchanged;
  notebooks re-rendered. Break check: harness/mutate_n41.py, 86 breaks of N4.1's refusals and guards (the start check,
  amendment 3 and prereg_through, the SGLang bench path, the plan, the SGLang landing contract, the session notebook,
  the budget's running sessions). A first pass caught 70 of 86: 13 owner keys survived because the test read its key
  list from ibench.sweep (now written out, L-11), the radix key survived a log missing it and the reading rule's
  "started" survived a record with requests but started false (cases added), and one break mangled an f-string (break
  fixed). Counted pass: **86 of 86 caught**, 0 survived, 0 error. harness/mutate_n31.py's breaks updated to the changed
  code and re-run: **247 of 247 caught**.
- 2026-12-11: gates after the review fixes: full suite `1387 passed` (no failures), `ruff check .` (exit 0), `ibench
  sweep notebooks --plan n41 --check` (exit 0), `--plan n31 --check` (exit 0), `ibench n41 notebook --check` (exit 0),
  `node_converge.py N4.1` RESULT: PASS, 0 failing gates (exit 0). Break checks: N4.1 86 of 86, N3.1 247 of 247.
- 2026-12-11: session s1 (pushed 22:20:29Z on 2026-12-10, COMPLETE; session_hours 1.001) landed with `ibench
  land-sweep --plan n41 --session s1` (PASS, results/n41-s1/); compute-log row pasted from the tool. s2 was pushed at
  02:26:32Z on 2026-12-11 after `ibench sweep budget --plan n41 --session s2 --running s1` said OK (the orchestrator).
- 2026-12-11: the N4.1 report and the engine comparison, tests first (tests/test_n41_report.py errored at collection
  before the code: no results/n41-report; log: the builder's scratch folder, n41report-red.txt): `ibench sweep report
  --plan n41` writes results/n41-report/ (every planned cell, landed ones judged, the rest MISSING), with the section
  "SGLang against vLLM (same cell)": each landed SGLang cell against the same N3.1 vLLM cell, ratios, both verdicts,
  both sessions, and the speculative blocks' request cap at c64. The report's default folder is
  results/<sweep>-report; the N3.1 report is unchanged.
- 2026-12-11: gates. The first full suite had 2 failures of 1393: the two budget tests assumed no n41 session had
  landed (now they run on a results tree without n41-s*, and a new test checks the landed s1 counts its 1.001 h and
  cannot run again). The first converge's own suite run had 3 failures (those two and one more; its summary names no
  test, and the separate full run that preceded it had only the two). After the fix: `ruff check .` (exit 0), the
  three notebook checks (exit 0 each), `node_converge.py N4.1` RESULT: PASS, 0 failing gates (exit 0; its tests gate
  ran the full suite green).
- 2026-12-11: session s2 (pushed 02:26:32Z, COMPLETE about 05:53Z; session_hours 3.438) landed with `ibench land-sweep
  --plan n41 --session s2`: PASS (PARTIAL); large-awq-int4-tp1-short partial (deadline in c1 r2), large-awq-int4-tp2-
  short landed. Compute-log row pasted from the tool. s3 pushed about 05:54Z after `ibench sweep budget --session s3
  --running s2` said OK (the orchestrator). Landed n41 hours: 4.439.
- 2026-12-11: the report read the partial block as "not landed" (its folder has raw runs, no tables or spread:
  N3.1 never had a partial block). Fixed, tests first (log: the builder's scratch folder, partial-red.txt): a landed
  block without tables is built from its raw runs in a scratch folder and reported PARTIAL with its valid repeats;
  the reason names the planned repeats ("2 valid repeat(s) of 3 planned"; N3.1's report wording changed with it, its
  cells unchanged). While pasting s2's compute-log row, a script truncated docs/compute-log.md (it opened the file
  for writing before reading it); restored from git and the row appended once, before any commit.
- 2026-12-11: gates for s2. Another session building N5.1 in this checkout committed in between (e6a5d60..3aed7a5);
  its commit 3aed7a5 also took in two of this work's uncommitted test edits (tests/test_n31_report.py, the reason
  wording; tests/test_n41_report.py, the partial-block tests), under its own message; history is left as it is. A first
  full run had 1 failure of 1693 (this work's landed-s1 test, which assumed s1 was the only landed session; fixed) and
  a converge run in parallel with the other session's work had 78 failures in N5.1's tests and a ruff finding in its
  then-uncommitted files; neither is in N4.1's code. Re-run after the fix: `ruff check .` (exit 0), the three notebook
  checks (exit 0 each), `node_converge.py N4.1` RESULT: PASS, 0 failing gates (exit 0; its tests gate ran the full
  suite, N5.1's included, green).
- 2026-12-11: D-19 reopened by the orchestrator after s2 (an engineering call: bench deadlines are step budgets, not
  prereg thresholds), recorded as D-19.9, tests first (log: the builder's scratch folder, resize-red.txt). s2's
  evidence: large-awq-int4-tp1-short's engine start, four warm-up passes and two repeats ran until r2's c1 began
  (108.5 min), and one repeat took 34.5 min, so the whole block projects to about 143 min, 5.0x N3.1's 28.55;
  large-awq-int4-tp2-short took 75.5 min, 4.5x N3.1's 16.72 (a test recomputes both from the landed records). The
  plan now pins its sessions (`kaggle.sessions`) with a tag each and takes a per-block factor
  (`estimate.block_factor`): the two AWQ blocks not yet run at 5.0x; s7 split into s7 and s8 at v0.5.1; s1-s6 as at
  v0.5.0. Landing checks each session against its own tag. ibench 0.5.1; the start-check notebook re-pinned to it.
  large-awq-int4-tp1-short stays PARTIAL, published as is (no re-run, OD-8 a). From now on only explicit paths are
  staged (the N5.1 builder shares this checkout).
- 2026-12-11: gates for the resize: full suite `1724 passed, 1 skipped` (exit 0; the skip is not in N4.1's tests),
  `ruff check .` (exit 0), the three notebook checks (exit 0 each), `node_converge.py N4.1` RESULT: PASS (exit 0).
  Break checks: harness/mutate_n31.py 247 of 247 (two breaks updated to the changed code); harness/mutate_n41.py's
  counted pass 90 of 91 (the v0.5.0 byte check first needed git history in the scratch copy; it now compares
  written-out sha256s). The survivor, SL41-session-tag, had no test with a session tag other than the plan's; a test
  added (a pinned session lands against its own tag), and that break re-run alone is caught.
- 2026-12-11: session s3 (pushed 05:53:55Z from v0.5.0, COMPLETE 06:59Z; session_hours 1.061) landed after the s7
  resize commit (906f94c) with `ibench land-sweep --plan n41 --session s3` against s3's own tag v0.5.0: PASS. Compute-log
  row pasted from the tool. Landed n41 hours: 5.500. No more sessions this week: 4.90 h are left on Kaggle's quota and
  s4 needs 5.17 h (the orchestrator).
- 2026-12-11: N4.1 record fix made in N5.1's sequence on the orchestrator's call: the start check is finished
  (session s2 ran from tag v0.4.1), so `ibench.n41_check` pins its notebook's TAG to "v0.4.1" and IBENCH_VERSION to
  "0.4.1" as constants instead of following `__version__`. The re-rendered notebooks/kaggle/n41/n41_start_check.ipynb
  and its manifest are byte for byte `git show v0.4.1:...` (they had followed each bump to v0.5.1);
  tests/test_n41_start_check.py checks that against the tag. Done before N5.1's bump to 0.6.0, so the bump leaves
  `ibench n41 notebook --check` green.
- 2026-12-11: N4.1 test fix made in N5.1's sequence on the orchestrator's call (with three items from the v0.5.1
  review): tests/test_n41_plan.py hashes the prereg through amendment 3 (D-19.3), not the whole file, so N5.1's
  amendment 4, appended after it, leaves the N4.1 tests green (the pins were never affected); s7's and s8's notebooks
  and manifests are pinned by sha256 to their v0.5.1 copies (02434cb), as s1-s6 are to v0.5.0; D-19.9 gains the
  post-s3 hours (5.500 h landed; worst case 30.68 h; expected about 15.6 h; reproduced with `ibench sweep budget
  --plan n41`). The review's s8 intro wording ("x 2 engine factor" where s8 is sized at 5.0x) is not changed: s8
  runs from v0.5.1, and changing the renderer would make HEAD's s8 differ from its pinned tagged copy and fail
  `ibench sweep notebooks --plan n41 --check`; noted here instead.
- 2026-12-12: session s4 (from v0.5.0, COMPLETE 01:15Z; session_hours 1.155) landed with `ibench land-sweep --plan n41
  --session s4`: PASS (one warning, the prereg appended to since, above). Compute-log row pasted from the tool; report
  regenerated. A test now checks every landed n41 session has exactly one compute-log row with its hours, blocks and
  partial label. `ibench sweep budget --plan n41 --session s5`: 6.66 h landed (s1-s4); s5 worst case 5.73 h; total
  12.39 h of 20.07 h, OK. Not counted as landed: N5.1's quality s1 and voice-rag's N3.1, running on Kaggle.
- 2026-12-12: session s5 (from v0.5.0, COMPLETE 03:00Z; session_hours 0.962) landed with `ibench land-sweep --plan n41
  --session s5`: PASS (the prereg warning as s4). Compute-log row pasted from the tool; report regenerated. `ibench
  sweep budget --plan n41 --session s6`: 7.62 h landed (s1-s5); s6 worst case 5.68 h; total 13.30 h of 20.07 h, OK.
  Not counted as landed: N5.1's quality s2 and voice-rag's N3.1, running on Kaggle.
- 2026-12-12: session s7 (from v0.5.1, pushed 04:21Z, COMPLETE about 05:50Z; session_hours 1.505) landed with `ibench
  land-sweep --plan n41 --session s7`: PASS. Compute-log row pasted from the tool; report regenerated. `ibench sweep
  budget --plan n41 --session s8 --running s6`: 9.12 h landed (s1-s5, s7); running s6 worst case 5.68 h; s8 worst case
  4.22 h; total 19.02 h of 20.07 h, OK. s6 is queued on Kaggle and not counted as landed.
