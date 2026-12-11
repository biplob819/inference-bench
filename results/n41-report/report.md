# N4.1 sweep report (owner decisions)

Spread rule: tokens/s and TTFT within 5.0% (D-4, D-6). Every planned cell is listed.

Cells: 60 planned; PASS 3, FAIL 1, UNJUDGED 0, PARTIAL 0, MISSING 56

## Qwen/Qwen2.5-0.5B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-fp16-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-medium | 1 | False | off | medium | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-medium | 1 | False | off | medium | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-medium | 1 | False | off | medium | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-medium | 1 | False | off | medium | 64 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-long | 1 | False | off | long | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-long | 1 | False | off | long | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-long | 1 | False | off | long | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| small-fp16-tp1-long | 1 | False | off | long | 64 | - | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-0.5B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-awq-int4-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| small-awq-int4-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| small-awq-int4-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| small-awq-int4-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-1.5B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-awq-int4-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-awq-int4-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-awq-int4-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-awq-int4-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-1.5B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-fp16-tp1-medium | 1 | False | off | medium | 1 | 36.471 | 278.948 | 284.538 | 26.432 | 0.80912 | 0.23719 | 3 | PASS | False |
| mid-fp16-tp1-medium | 1 | False | off | medium | 4 | 177.796 | 1055.2 | 1067.12 | 18.473 | 0.364744 | 0.406141 | 3 | PASS | False |
| mid-fp16-tp1-medium | 1 | False | off | medium | 16 | 326.159 | 2640.67 | 4259.15 | 38.368 | 1.26589 | 15.2502 | 3 | FAIL | False |
| mid-fp16-tp1-medium | 1 | False | off | medium | 64 | 518.416 | 8794.61 | 16261.9 | 89.411 | 0.259572 | 1.04796 | 3 | PASS | False |
| mid-fp16-tp1-long | 1 | False | off | long | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-long | 1 | False | off | long | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-long | 1 | False | off | long | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-long | 1 | False | off | long | 64 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 64 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 64 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 64 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 64 | - | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-7B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-fp16-tp2-short | 2 | False | off | short | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| large-fp16-tp2-short | 2 | False | off | short | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| large-fp16-tp2-short | 2 | False | off | short | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| large-fp16-tp2-short | 2 | False | off | short | 64 | - | - | - | - | - | - | 0 | MISSING | - |

## Qwen/Qwen2.5-7B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-awq-int4-tp1-short | 1 | False | off | short | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp1-short | 1 | False | off | short | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp1-short | 1 | False | off | short | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp1-short | 1 | False | off | short | 64 | - | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp2-short | 2 | False | off | short | 1 | - | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp2-short | 2 | False | off | short | 4 | - | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp2-short | 2 | False | off | short | 16 | - | - | - | - | - | - | 0 | MISSING | - |
| large-awq-int4-tp2-short | 2 | False | off | short | 64 | - | - | - | - | - | - | 0 | MISSING | - |

## Levers

Ratios are variant over baseline, of the cells' medians. A ratio across sessions also compares two Kaggle machines.

| Lever | Baseline | Variant | Concurrency | Tokens/s ratio | Ideal | Scaling efficiency | TTFT ratio | Both pass | Same session | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 1 | - | - | - | - | False | True | - |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 4 | - | - | - | - | False | True | - |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 16 | - | - | - | - | False | True | - |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 64 | - | - | - | - | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 1 | - | - | - | - | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 4 | - | - | - | - | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 16 | - | - | - | - | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 64 | - | - | - | - | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 1 | - | - | - | - | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 4 | - | - | - | - | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 16 | - | - | - | - | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 64 | - | - | - | - | False | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 1 | - | 2 | - | - | False | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 4 | - | 2 | - | - | False | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 16 | - | 2 | - | - | False | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 64 | - | 2 | - | - | False | True | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 1 | - | - | - | - | False | True | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 4 | - | - | - | - | False | True | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 16 | - | - | - | - | False | True | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 64 | - | - | - | - | False | True | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 1 | - | - | - | - | False | False | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 4 | - | - | - | - | False | False | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 16 | - | - | - | - | False | False | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 64 | - | - | - | - | False | False | - |
| precision | - | large-awq-int4-tp1-short | 1 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 4 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 16 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 64 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 1 | - | - | - | - | False | False | - |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 4 | - | - | - | - | False | False | - |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 16 | - | - | - | - | False | False | - |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 64 | - | - | - | - | False | False | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 1 | - | - | - | - | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 4 | - | - | - | - | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 16 | - | - | - | - | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 64 | - | - | - | - | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 1 | - | - | - | - | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 4 | - | - | - | - | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 16 | - | - | - | - | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 64 | - | - | - | - | False | True | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 1 | - | - | - | - | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 4 | - | - | - | - | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 16 | - | - | - | - | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 64 | - | - | - | - | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 1 | - | - | - | - | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 4 | - | - | - | - | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 16 | - | - | - | - | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 64 | - | - | - | - | False | False | - |

## Decode ITL across levels

A cell whose decode ITL (per repeat, the median over ok requests of each request's mean inter-token latency) is above its own block's at the next level on every repeat. Peers: the same model's other blocks at the same precision, TP and level, without speculative decoding. Each lever ratio over such a baseline cell carries a note.

| Block | Concurrency | ITL ms (repeats) | Next level | ITL ms (repeats) | Peers' ITL ms | Peers |
| --- | --- | --- | --- | --- | --- | --- |
| mid-fp16-tp1-medium | 1 | 26.238-26.462 | 4 | 18.414-18.517 | - | - |

## Repeat patterns (D-9)

Blocks where the same repeat is farthest from the level's median at every level (a tie names no repeat).

- none

## SGLang against vLLM (same cell)

Each landed SGLang 1.0.0 cell against the same block and level of N3.1's vLLM 0.34.0 sweep (results/n31-*): ratios of the medians, SGLang over vLLM. Every pair ran in different Kaggle sessions, so a ratio may also compare two machines. Amendment 3 states what the engines differ in on this T4: SGLang captures decode CUDA graphs only for batch sizes 1 to 8 (vLLM up to 512), so it decodes without them at c16 and c64; AWQ runs SGLang's dequantize path against vLLM's Marlin kernel; STANDALONE drafts 3 tokens per step against vLLM's 4; and the speculative blocks run at most 48 requests at once on SGLang, so at c64 16 of the 64 queue in the engine.

| Block | Concurrency | SGLang tokens/s | vLLM tokens/s | Tokens/s ratio | SGLang TTFT ms | vLLM TTFT ms | TTFT ratio | SGLang | vLLM | Sessions | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-fp16-tp1-medium | 1 | 36.471 | 56.946 | 0.6404 | 278.948 | 129.723 | 2.1503 | PASS | PASS | n41-s1 / n31-s1 | - |
| mid-fp16-tp1-medium | 4 | 177.796 | 204.875 | 0.8678 | 1055.2 | 453.202 | 2.3283 | PASS | FAIL | n41-s1 / n31-s1 | - |
| mid-fp16-tp1-medium | 16 | 326.159 | 505.932 | 0.6447 | 2640.67 | 1023.66 | 2.5796 | FAIL | FAIL | n41-s1 / n31-s1 | - |
| mid-fp16-tp1-medium | 64 | 518.416 | 786.853 | 0.6588 | 8794.61 | 3953.1 | 2.2247 | PASS | PASS | n41-s1 / n31-s1 | - |

## Failed cells by metric, level, cell and session

1 failed cells in 1 blocks.

| Metric over its limit | Failed cells |
| --- | --- |
| TTFT spread only | 1 |
| Tokens/s spread only | 0 |
| Both | 0 |
| Undefined (zero median) | 0 |

Largest tokens/s spread in a TTFT-only failed cell: 1.26589%; TTFT spread in those cells: 15.2502% to 15.2502%.

| Concurrency | Judged cells | Failed |
| --- | --- | --- |
| 1 | 1 | 0 |
| 4 | 1 | 0 |
| 16 | 1 | 1 |
| 64 | 1 | 0 |

| Cell | Judged cells | Failed |
| --- | --- | --- |
| medium | 4 | 1 |

| Session | Judged cells | Failed |
| --- | --- | --- |
| s1 | 4 | 1 |

## Failed, unjudged, partial and missing cells (published, never dropped)

- small-fp16-tp1-short c1: MISSING (not landed)
- small-fp16-tp1-short c4: MISSING (not landed)
- small-fp16-tp1-short c16: MISSING (not landed)
- small-fp16-tp1-short c64: MISSING (not landed)
- small-awq-int4-tp1-short c1: MISSING (not landed)
- small-awq-int4-tp1-short c4: MISSING (not landed)
- small-awq-int4-tp1-short c16: MISSING (not landed)
- small-awq-int4-tp1-short c64: MISSING (not landed)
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
- mid-fp16-tp1-medium c16: FAIL (spread tokens/s 1.265893% (limit 5.0%), TTFT 15.250221% (limit 5.0%))
- mid-fp16-tp1-long c1: MISSING (not landed)
- mid-fp16-tp1-long c4: MISSING (not landed)
- mid-fp16-tp1-long c16: MISSING (not landed)
- mid-fp16-tp1-long c64: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt c1: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt c4: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt c16: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt c64: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt-pc c1: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt-pc c4: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt-pc c16: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt-pc c64: MISSING (not landed)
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
- large-awq-int4-tp1-short c1: MISSING (not landed)
- large-awq-int4-tp1-short c4: MISSING (not landed)
- large-awq-int4-tp1-short c16: MISSING (not landed)
- large-awq-int4-tp1-short c64: MISSING (not landed)
- large-awq-int4-tp2-short c1: MISSING (not landed)
- large-awq-int4-tp2-short c4: MISSING (not landed)
- large-awq-int4-tp2-short c16: MISSING (not landed)
- large-awq-int4-tp2-short c64: MISSING (not landed)
