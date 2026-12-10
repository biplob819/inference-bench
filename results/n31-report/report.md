# N3.1 sweep report (owner decisions)

Spread rule: tokens/s and TTFT within 5.0% (D-4, D-6). Every planned cell is listed.

Cells: 84 planned; PASS 10, FAIL 2, UNJUDGED 0, PARTIAL 0, MISSING 72

## Qwen/Qwen2.5-0.5B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-fp16-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-medium | 1 | False | off | medium | 1 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-medium | 1 | False | off | medium | 4 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-medium | 1 | False | off | medium | 16 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-medium | 1 | False | off | medium | 64 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-long | 1 | False | off | long | 1 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-long | 1 | False | off | long | 4 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-long | 1 | False | off | long | 16 | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-long | 1 | False | off | long | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-0.5B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-awq-int4-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| small-awq-int4-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| small-awq-int4-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| small-awq-int4-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4, gptq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-gptq-int4-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| small-gptq-int4-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| small-gptq-int4-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| small-gptq-int4-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8, gptq-int8

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-gptq-int8-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| small-gptq-int8-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| small-gptq-int8-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| small-gptq-int8-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-1.5B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-awq-int4-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| mid-awq-int4-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| mid-awq-int4-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| mid-awq-int4-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4, gptq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8, gptq-int8

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-1.5B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-fp16-tp1-medium | 1 | False | off | medium | 1 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-medium | 1 | False | off | medium | 4 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-medium | 1 | False | off | medium | 16 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-medium | 1 | False | off | medium | 64 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-long | 1 | False | off | long | 1 | 46.411 | 951.956 | 960.464 | 0.03354 | 0.055746 | 3 | PASS | False |
| mid-fp16-tp1-long | 1 | False | off | long | 4 | 106.241 | 2821.97 | 2840.11 | 0.117241 | 0.176697 | 3 | PASS | False |
| mid-fp16-tp1-long | 1 | False | off | long | 16 | 161.618 | 3775.52 | 13172.4 | 0.099568 | 0.169568 | 3 | PASS | False |
| mid-fp16-tp1-long | 1 | False | off | long | 64 | 181.521 | 31731 | 59783.2 | 0.163634 | 0.196755 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 1 | 49.11 | 387.143 | 394.389 | 0.126794 | 0.334171 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 4 | 127.827 | 1036.1 | 1317.98 | 0.175902 | 0.995827 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 16 | 215.993 | 1901.39 | 4741.09 | 0.023027 | 0.22358 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 64 | 249.935 | 12073.3 | 23012.9 | 0.291741 | 0.357641 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 1 | 55.694 | 71.928 | 73.792 | 0.369309 | 0.785129 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 4 | 190.206 | 160.226 | 192.592 | 0.779634 | 1.01707 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 16 | 467.687 | 489.864 | 584.623 | 0.466667 | 8.96571 | 3 | FAIL | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 64 | 703.925 | 1674.37 | 2236.02 | 0.545605 | 10.9526 | 3 | FAIL | False |
| mid-fp16-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 64 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-7B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-fp16-tp2-short | 2 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| large-fp16-tp2-short | 2 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| large-fp16-tp2-short | 2 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| large-fp16-tp2-short | 2 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4, gptq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-gptq-int4-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| large-gptq-int4-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| large-gptq-int4-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| large-gptq-int4-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8, gptq-int8

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-gptq-int8-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| large-gptq-int8-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| large-gptq-int8-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| large-gptq-int8-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-7B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-awq-int4-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp2-short | 2 | False | off | short | 1 | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp2-short | 2 | False | off | short | 4 | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp2-short | 2 | False | off | short | 16 | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp2-short | 2 | False | off | short | 64 | - | - | - | - | - | 0 | MISSING | - |

## Levers

| Lever | Baseline | Variant | Concurrency | Tokens/s ratio | Ideal | TTFT ratio | Both pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 1 | 1.1341 | - | 0.1858 | True |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 4 | 1.488 | - | 0.1546 | True |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 16 | 2.1653 | - | 0.2576 | False |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 64 | 2.8164 | - | 0.1387 | False |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 1 | - | - | - | False |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 4 | - | - | - | False |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 16 | - | - | - | False |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 64 | - | - | - | False |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 1 | - | - | - | False |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 4 | - | - | - | False |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 16 | - | - | - | False |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 64 | - | - | - | False |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 1 | - | 2 | - | False |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 4 | - | 2 | - | False |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 16 | - | 2 | - | False |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 64 | - | 2 | - | False |

## Failed, unjudged, partial and missing cells (published, never dropped)

- small-fp16-tp1-short c1: MISSING (not landed)
- small-fp16-tp1-short c4: MISSING (not landed)
- small-fp16-tp1-short c16: MISSING (not landed)
- small-fp16-tp1-short c64: MISSING (not landed)
- small-awq-int4-tp1-short c1: MISSING (not landed)
- small-awq-int4-tp1-short c4: MISSING (not landed)
- small-awq-int4-tp1-short c16: MISSING (not landed)
- small-awq-int4-tp1-short c64: MISSING (not landed)
- small-gptq-int4-tp1-short c1: MISSING (not landed)
- small-gptq-int4-tp1-short c4: MISSING (not landed)
- small-gptq-int4-tp1-short c16: MISSING (not landed)
- small-gptq-int4-tp1-short c64: MISSING (not landed)
- small-gptq-int8-tp1-short c1: MISSING (not landed)
- small-gptq-int8-tp1-short c4: MISSING (not landed)
- small-gptq-int8-tp1-short c16: MISSING (not landed)
- small-gptq-int8-tp1-short c64: MISSING (not landed)
- small-fp16-tp1-medium c1: MISSING (not landed)
- small-fp16-tp1-medium c4: MISSING (not landed)
- small-fp16-tp1-medium c16: MISSING (not landed)
- small-fp16-tp1-medium c64: MISSING (not landed)
- small-fp16-tp1-long c1: MISSING (not landed)
- small-fp16-tp1-long c4: MISSING (not landed)
- small-fp16-tp1-long c16: MISSING (not landed)
- small-fp16-tp1-long c64: MISSING (not landed)
- mid-awq-int4-tp1-short c1: MISSING (not landed)
- mid-awq-int4-tp1-short c4: MISSING (not landed)
- mid-awq-int4-tp1-short c16: MISSING (not landed)
- mid-awq-int4-tp1-short c64: MISSING (not landed)
- mid-gptq-int4-tp1-short c1: MISSING (not landed)
- mid-gptq-int4-tp1-short c4: MISSING (not landed)
- mid-gptq-int4-tp1-short c16: MISSING (not landed)
- mid-gptq-int4-tp1-short c64: MISSING (not landed)
- mid-gptq-int8-tp1-short c1: MISSING (not landed)
- mid-gptq-int8-tp1-short c4: MISSING (not landed)
- mid-gptq-int8-tp1-short c16: MISSING (not landed)
- mid-gptq-int8-tp1-short c64: MISSING (not landed)
- mid-fp16-tp1-medium c1: MISSING (not landed)
- mid-fp16-tp1-medium c4: MISSING (not landed)
- mid-fp16-tp1-medium c16: MISSING (not landed)
- mid-fp16-tp1-medium c64: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt-pc c16: FAIL (spread tokens/s 0.466667% (limit 5.0%), TTFT 8.965711% (limit 5.0%))
- mid-fp16-tp1-shared-system-prompt-pc c64: FAIL (spread tokens/s 0.545605% (limit 5.0%), TTFT 10.952625% (limit 5.0%))
- mid-fp16-tp1-short c1: MISSING (not landed)
- mid-fp16-tp1-short c4: MISSING (not landed)
- mid-fp16-tp1-short c16: MISSING (not landed)
- mid-fp16-tp1-short c64: MISSING (not landed)
- mid-fp16-tp1-short-sd-ngram c1: MISSING (not landed)
- mid-fp16-tp1-short-sd-ngram c4: MISSING (not landed)
- mid-fp16-tp1-short-sd-ngram c16: MISSING (not landed)
- mid-fp16-tp1-short-sd-ngram c64: MISSING (not landed)
- mid-fp16-tp1-short-sd-draft c1: MISSING (not landed)
- mid-fp16-tp1-short-sd-draft c4: MISSING (not landed)
- mid-fp16-tp1-short-sd-draft c16: MISSING (not landed)
- mid-fp16-tp1-short-sd-draft c64: MISSING (not landed)
- large-fp16-tp2-short c1: MISSING (not landed)
- large-fp16-tp2-short c4: MISSING (not landed)
- large-fp16-tp2-short c16: MISSING (not landed)
- large-fp16-tp2-short c64: MISSING (not landed)
- large-gptq-int4-tp1-short c1: MISSING (not landed)
- large-gptq-int4-tp1-short c4: MISSING (not landed)
- large-gptq-int4-tp1-short c16: MISSING (not landed)
- large-gptq-int4-tp1-short c64: MISSING (not landed)
- large-gptq-int8-tp1-short c1: MISSING (not landed)
- large-gptq-int8-tp1-short c4: MISSING (not landed)
- large-gptq-int8-tp1-short c16: MISSING (not landed)
- large-gptq-int8-tp1-short c64: MISSING (not landed)
- large-awq-int4-tp1-short c1: MISSING (not landed)
- large-awq-int4-tp1-short c4: MISSING (not landed)
- large-awq-int4-tp1-short c16: MISSING (not landed)
- large-awq-int4-tp1-short c64: MISSING (not landed)
- large-awq-int4-tp2-short c1: MISSING (not landed)
- large-awq-int4-tp2-short c4: MISSING (not landed)
- large-awq-int4-tp2-short c16: MISSING (not landed)
- large-awq-int4-tp2-short c64: MISSING (not landed)
