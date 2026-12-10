# N3.1 sweep report (owner decisions)

Spread rule: tokens/s and TTFT within 5.0% (D-4, D-6). Every planned cell is listed.

Cells: 84 planned; PASS 40, FAIL 12, UNJUDGED 0, PARTIAL 0, MISSING 32

## Qwen/Qwen2.5-0.5B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-fp16-tp1-short | 1 | False | off | short | 1 | 162.707 | 23.674 | 25.54 | 0.668124 | 1.65328 | 3 | PASS | False |
| small-fp16-tp1-short | 1 | False | off | short | 4 | 637.594 | 42.906 | 47.768 | 0.329193 | 4.48295 | 3 | PASS | False |
| small-fp16-tp1-short | 1 | False | off | short | 16 | 1760.16 | 129.708 | 148.217 | 0.580112 | 0.571989 | 3 | PASS | False |
| small-fp16-tp1-short | 1 | False | off | short | 64 | 3551.93 | 376.959 | 540.9 | 0.528526 | 2.23006 | 3 | PASS | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 1 | 154.382 | 55.088 | 56.895 | 0.345829 | 1.00334 | 3 | PASS | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 4 | 546.778 | 168.316 | 176.76 | 1.09852 | 13.2391 | 3 | FAIL | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 16 | 1256.78 | 405.262 | 674.605 | 0.608035 | 14.1061 | 3 | FAIL | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 64 | 1952.92 | 1493.8 | 2696.69 | 0.383223 | 0.702288 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 1 | 118.02 | 397.314 | 400.273 | 0.132655 | 0.040361 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 4 | 268.983 | 1151.29 | 1529.77 | 0.138834 | 0.209776 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 16 | 387.95 | 1538.77 | 5372.53 | 0.26805 | 0.375995 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 64 | 434.27 | 12989.5 | 24453.1 | 0.169238 | 0.048157 | 3 | PASS | False |

## Qwen/Qwen2.5-0.5B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-awq-int4-tp1-short | 1 | False | off | short | 1 | 245.476 | 28.08 | 30.103 | 0.112552 | 0.8524 | 3 | PASS | False |
| small-awq-int4-tp1-short | 1 | False | off | short | 4 | 931.847 | 52.676 | 59.21 | 0.861934 | 0.649117 | 3 | PASS | False |
| small-awq-int4-tp1-short | 1 | False | off | short | 16 | 2366.84 | 159.209 | 170.474 | 1.15651 | 1.07274 | 3 | PASS | False |
| small-awq-int4-tp1-short | 1 | False | off | short | 64 | 3917.37 | 424.498 | 613.006 | 1.03164 | 2.79791 | 3 | PASS | False |

## Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4, gptq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-gptq-int4-tp1-short | 1 | False | off | short | 1 | 246.503 | 27.284 | 30.013 | 0.39271 | 0.601381 | 3 | PASS | False |
| small-gptq-int4-tp1-short | 1 | False | off | short | 4 | 935.39 | 51.397 | 57.042 | 0.504596 | 1.74853 | 3 | PASS | False |
| small-gptq-int4-tp1-short | 1 | False | off | short | 16 | 2359.96 | 158.011 | 183.259 | 2.83616 | 7.11337 | 3 | FAIL | False |
| small-gptq-int4-tp1-short | 1 | False | off | short | 64 | 3950.1 | 411.746 | 599.427 | 1.13117 | 3.68212 | 3 | PASS | False |

## Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8, gptq-int8

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-gptq-int8-tp1-short | 1 | False | off | short | 1 | 214.94 | 25.531 | 29.117 | 0.118849 | 7.74411 | 3 | FAIL | False |
| small-gptq-int8-tp1-short | 1 | False | off | short | 4 | 811.931 | 51.557 | 56.746 | 1.09439 | 11.0128 | 3 | FAIL | False |
| small-gptq-int8-tp1-short | 1 | False | off | short | 16 | 2168.78 | 159.48 | 183.61 | 2.30772 | 5.61833 | 3 | FAIL | False |
| small-gptq-int8-tp1-short | 1 | False | off | short | 64 | 3741.32 | 433.943 | 640.568 | 0.377548 | 2.66906 | 3 | PASS | False |

## Qwen/Qwen2.5-1.5B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-awq-int4-tp1-short | 1 | False | off | short | 1 | 121.783 | 35.344 | 37.184 | 0.281161 | 0.641392 | 3 | PASS | False |
| mid-awq-int4-tp1-short | 1 | False | off | short | 4 | 452.171 | 103.201 | 108.905 | 0.269902 | 0.332283 | 3 | PASS | False |
| mid-awq-int4-tp1-short | 1 | False | off | short | 16 | 1139.1 | 352.162 | 381.989 | 0.638033 | 3.64603 | 3 | PASS | False |
| mid-awq-int4-tp1-short | 1 | False | off | short | 64 | 1689.93 | 975.694 | 1497.68 | 0.420658 | 1.04914 | 3 | PASS | False |

## Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4, gptq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 1 | 123.593 | 35.175 | 37.135 | 0.309576 | 1.03223 | 3 | PASS | False |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 4 | 457.06 | 103.404 | 112.075 | 1.19154 | 6.94568 | 3 | FAIL | False |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 16 | 1144.39 | 349.84 | 387.869 | 0.739325 | 5.02779 | 3 | FAIL | False |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 64 | 1690.29 | 980.022 | 1511.5 | 0.422858 | 1.88167 | 3 | PASS | False |

## Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8, gptq-int8

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 1 | 97.482 | 37.782 | 39.641 | 0.012462 | 4.77055 | 3 | PASS | False |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 4 | 360.572 | 117.053 | 121.781 | 0.084039 | 0.844744 | 3 | PASS | False |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 16 | 973.853 | 398.476 | 475.503 | 1.11147 | 1.31219 | 3 | PASS | False |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 64 | 1545.93 | 1090.66 | 1676.83 | 0.175411 | 0.281907 | 3 | PASS | False |

## Qwen/Qwen2.5-1.5B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-fp16-tp1-medium | 1 | False | off | medium | 1 | 56.946 | 129.723 | 132.736 | 0.428193 | 0.355964 | 3 | PASS | False |
| mid-fp16-tp1-medium | 1 | False | off | medium | 4 | 204.875 | 453.202 | 465.346 | 0.159261 | 22.109 | 3 | FAIL | False |
| mid-fp16-tp1-medium | 1 | False | off | medium | 16 | 505.932 | 1023.66 | 1797.21 | 0.269877 | 8.3404 | 3 | FAIL | False |
| mid-fp16-tp1-medium | 1 | False | off | medium | 64 | 786.853 | 3953.1 | 7350.43 | 0.310167 | 0.701238 | 3 | PASS | False |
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

- small-gptq-int4-tp1-short c16: FAIL (spread tokens/s 2.836159% (limit 5.0%), TTFT 7.113369% (limit 5.0%))
- small-gptq-int8-tp1-short c1: FAIL (spread tokens/s 0.118849% (limit 5.0%), TTFT 7.744113% (limit 5.0%))
- small-gptq-int8-tp1-short c4: FAIL (spread tokens/s 1.094389% (limit 5.0%), TTFT 11.012834% (limit 5.0%))
- small-gptq-int8-tp1-short c16: FAIL (spread tokens/s 2.307722% (limit 5.0%), TTFT 5.618328% (limit 5.0%))
- small-fp16-tp1-medium c4: FAIL (spread tokens/s 1.098517% (limit 5.0%), TTFT 13.239105% (limit 5.0%))
- small-fp16-tp1-medium c16: FAIL (spread tokens/s 0.608035% (limit 5.0%), TTFT 14.10611% (limit 5.0%))
- mid-gptq-int4-tp1-short c4: FAIL (spread tokens/s 1.191537% (limit 5.0%), TTFT 6.94568% (limit 5.0%))
- mid-gptq-int4-tp1-short c16: FAIL (spread tokens/s 0.739325% (limit 5.0%), TTFT 5.027791% (limit 5.0%))
- mid-fp16-tp1-medium c4: FAIL (spread tokens/s 0.159261% (limit 5.0%), TTFT 22.108996% (limit 5.0%))
- mid-fp16-tp1-medium c16: FAIL (spread tokens/s 0.269877% (limit 5.0%), TTFT 8.340397% (limit 5.0%))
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
