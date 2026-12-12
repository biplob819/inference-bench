# N4.1 sweep report (owner decisions)

Spread rule: tokens/s and TTFT within 5.0% (D-4, D-6). Every planned cell is listed.

Cells: 60 planned; PASS 36, FAIL 8, UNJUDGED 0, PARTIAL 4, MISSING 12

## Qwen/Qwen2.5-0.5B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-fp16-tp1-short | 1 | False | off | short | 1 | 159.12 | 28.968 | 30.399 | 6.092 | 1.71377 | 0.882785 | 3 | PASS | False |
| small-fp16-tp1-short | 1 | False | off | short | 4 | 617.647 | 75.534 | 78.867 | 5.918 | 0.81027 | 0.412586 | 3 | PASS | False |
| small-fp16-tp1-short | 1 | False | off | short | 16 | 542.316 | 267.234 | 283.165 | 27.631 | 2.09155 | 4.68859 | 3 | PASS | False |
| small-fp16-tp1-short | 1 | False | off | short | 64 | 1613.37 | 593.389 | 1084.46 | 35.045 | 7.7022 | 1.65662 | 3 | FAIL | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 1 | 145.895 | 147.87 | 149.635 | 6.291 | 0.111582 | 0.66079 | 3 | PASS | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 4 | 458.242 | 563.066 | 566.501 | 6.548 | 0.147341 | 0.060554 | 3 | PASS | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 16 | 438.501 | 1382.77 | 2198.5 | 31.258 | 2.77511 | 5.371 | 3 | FAIL | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 64 | 973.365 | 4596.99 | 8430.18 | 47.933 | 3.39309 | 0.542319 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 1 | 71.048 | 1816.12 | 1820.85 | 6.998 | 0.167301 | 0.104941 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 4 | 108.547 | 4528.19 | 7229.74 | 19.231 | 0.070572 | 0.609909 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 16 | 113.961 | 15350.8 | 28848.9 | 80.748 | 0.443468 | 0.037555 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 64 | 127.17 | 58691.7 | 110102 | 274.908 | 0.075305 | 0.053911 | 3 | PASS | False |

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
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 1 | 40.408 | 1038.99 | 1042.41 | 16.75 | 0.090786 | 0.058422 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 4 | 78.56 | 3391.65 | 4084.34 | 24.629 | 0.127676 | 0.124905 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 16 | 98.858 | 9128.01 | 16116 | 91.289 | 0.784838 | 1.42493 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 64 | 110.297 | 33270.8 | 61646.3 | 322.641 | 0.037164 | 0.017279 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 1 | 56.749 | 129.568 | 132.826 | 16.725 | 0.109083 | 0.477337 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 4 | 178.837 | 446.583 | 452.477 | 19.018 | 0.193916 | 0.046959 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 16 | 327.426 | 1281.55 | 8399.56 | 38.023 | 21.675 | 31.208 | 3 | FAIL | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 64 | 510.071 | 3991.05 | 6647.92 | 95.279 | 0.485235 | 5.15191 | 3 | FAIL | False |
| mid-fp16-tp1-short | 1 | False | off | short | 1 | 45.665 | 53.764 | 57.118 | 21.662 | 0.65344 | 1.40414 | 3 | PASS | False |
| mid-fp16-tp1-short | 1 | False | off | short | 4 | 234.482 | 152.392 | 156.457 | 15.988 | 0.090014 | 0.965038 | 3 | PASS | False |
| mid-fp16-tp1-short | 1 | False | off | short | 16 | 432.777 | 585.069 | 607.774 | 32.889 | 2.57316 | 2.6926 | 3 | PASS | False |
| mid-fp16-tp1-short | 1 | False | off | short | 64 | 1203.06 | 1220.62 | 2312.14 | 43.523 | 3.38283 | 5.24874 | 3 | FAIL | False |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 1 | 227.012 | 90.913 | 92.044 | 42.643 | 0.937859 | 0.208833 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 4 | 289.649 | 295.211 | 303.638 | 132.842 | 1.51313 | 0.031214 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 16 | 326.279 | 1113.27 | 1140.79 | 463.493 | 0.415969 | 1.01017 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 64 | 323.624 | 2050.66 | 19709.8 | 1407.41 | 0.383389 | 3.09653 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 1 | 75.079 | 106.942 | 110.471 | 46.261 | 0.170738 | 0.30881 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 4 | 154.711 | 211.285 | 248.005 | 88.563 | 0.145597 | 0.755982 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 16 | 202.877 | 606.496 | 845.956 | 268.922 | 0.146926 | 0.081041 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 64 | 216.626 | 1702.32 | 27421.2 | 732.428 | 0.06841 | 21.5905 | 3 | FAIL | False |

## Qwen/Qwen2.5-7B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-fp16-tp2-short | 2 | False | off | short | 1 | 18.284 | 85.564 | 98.527 | 54.113 | 2.57155 | 2.91721 | 3 | PASS | False |
| large-fp16-tp2-short | 2 | False | off | short | 4 | 112.865 | 240.92 | 244.476 | 33.858 | 0.513225 | 0.566749 | 3 | PASS | False |
| large-fp16-tp2-short | 2 | False | off | short | 16 | 313.39 | 995.785 | 1094.65 | 43.587 | 0.727228 | 7.11041 | 3 | FAIL | False |
| large-fp16-tp2-short | 2 | False | off | short | 64 | 688.174 | 2588.3 | 4246.99 | 73.185 | 2.04549 | 3.17749 | 3 | PASS | False |

## Qwen/Qwen2.5-7B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-awq-int4-tp1-short | 1 | False | off | short | 1 | 7.114 | 217.635 | 221.167 | 139.945 | - | - | 2 | PARTIAL | False |
| large-awq-int4-tp1-short | 1 | False | off | short | 4 | 28.034 | 665.87 | 679.384 | 138.537 | - | - | 2 | PARTIAL | False |
| large-awq-int4-tp1-short | 1 | False | off | short | 16 | 98.22 | 2298.51 | 2455.4 | 145.578 | - | - | 2 | PARTIAL | False |
| large-awq-int4-tp1-short | 1 | False | off | short | 64 | 266.093 | 4807.79 | 9329.42 | 204.321 | - | - | 2 | PARTIAL | False |
| large-awq-int4-tp2-short | 2 | False | off | short | 1 | 13.16 | 111.381 | 113.807 | 75.69 | 0.03617 | 0.385504 | 3 | PASS | False |
| large-awq-int4-tp2-short | 2 | False | off | short | 4 | 54.705 | 303.03 | 308.556 | 71.285 | 0.023373 | 1.03311 | 3 | PASS | False |
| large-awq-int4-tp2-short | 2 | False | off | short | 16 | 192.992 | 1053.16 | 1148.03 | 74.986 | 0.109661 | 4.18053 | 3 | PASS | False |
| large-awq-int4-tp2-short | 2 | False | off | short | 64 | 526.135 | 2646.92 | 4373.03 | 101.426 | 0.930233 | 2.35439 | 3 | PASS | False |

## Levers

Ratios are variant over baseline, of the cells' medians. A ratio across sessions also compares two Kaggle machines.

| Lever | Baseline | Variant | Concurrency | Tokens/s ratio | Ideal | Scaling efficiency | TTFT ratio | Both pass | Same session | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 1 | 1.4044 | - | - | 0.1247 | True | True | - |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 4 | 2.2764 | - | - | 0.1317 | True | True | - |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 16 | 3.3121 | - | - | 0.1404 | False | True | - |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 64 | 4.6245 | - | - | 0.12 | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 1 | 4.9712 | - | - | 1.691 | True | True | baseline decode ITL at c1 (21.606-21.786 ms) is above its own at c4 (15.984-16.002 ms) and within the range of the same model's other blocks at c1 (16.719-26.462 ms) |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 4 | 1.2353 | - | - | 1.9372 | True | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 16 | 0.7539 | - | - | 1.9028 | True | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 64 | 0.269 | - | - | 1.68 | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 1 | 1.6441 | - | - | 1.9891 | True | True | baseline decode ITL at c1 (21.606-21.786 ms) is above its own at c4 (15.984-16.002 ms) and within the range of the same model's other blocks at c1 (16.719-26.462 ms) |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 4 | 0.6598 | - | - | 1.3865 | True | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 16 | 0.4688 | - | - | 1.0366 | True | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 64 | 0.1801 | - | - | 1.3946 | False | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 1 | 1.8499 | 2 | 0.925 | 0.5118 | False | True | baseline decode ITL at c1 (139.94-139.949 ms) is above its own at c4 (138.535-138.539 ms), with no other block of the same model, precision and TP to compare; a slow baseline cell raises the tokens/s ratios over it |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 4 | 1.9514 | 2 | 0.9757 | 0.4551 | False | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 16 | 1.9649 | 2 | 0.9825 | 0.4582 | False | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 64 | 1.9773 | 2 | 0.9887 | 0.5505 | False | True | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 1 | - | - | - | - | False | False | baseline decode ITL at c1 (6.008-6.095 ms) is above its own at c4 (5.901-5.957 ms) and below the same model's other blocks at c1 (6.29-7.019 ms) |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 4 | - | - | - | - | False | False | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 16 | - | - | - | - | False | False | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 64 | - | - | - | - | False | False | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 1 | - | - | - | - | False | False | baseline decode ITL at c1 (21.606-21.786 ms) is above its own at c4 (15.984-16.002 ms) and within the range of the same model's other blocks at c1 (16.719-26.462 ms) |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 4 | - | - | - | - | False | False | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 16 | - | - | - | - | False | False | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 64 | - | - | - | - | False | False | - |
| precision | - | large-awq-int4-tp1-short | 1 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 4 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 16 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 64 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 1 | 0.7198 | - | - | 1.3017 | True | False | baseline decode ITL at c1 (53.946-55.467 ms) is above its own at c4 (33.676-33.862 ms), with no other block of the same model, precision and TP to compare; a slow baseline cell raises the tokens/s ratios over it |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 4 | 0.4847 | - | - | 1.2578 | True | False | - |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 16 | 0.6158 | - | - | 1.0576 | False | False | - |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 64 | 0.7645 | - | - | 1.0226 | True | False | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 1 | 0.9169 | - | - | 5.1046 | True | True | baseline decode ITL at c1 (6.008-6.095 ms) is above its own at c4 (5.901-5.957 ms) and below the same model's other blocks at c1 (6.29-7.019 ms) |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 4 | 0.7419 | - | - | 7.4545 | True | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 16 | 0.8086 | - | - | 5.1744 | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 64 | 0.6033 | - | - | 7.747 | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 1 | 0.4465 | - | - | 62.694 | True | True | baseline decode ITL at c1 (6.008-6.095 ms) is above its own at c4 (5.901-5.957 ms) and below the same model's other blocks at c1 (6.29-7.019 ms) |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 4 | 0.1757 | - | - | 59.949 | True | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 16 | 0.2101 | - | - | 57.4431 | True | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 64 | 0.0788 | - | - | 98.9093 | False | True | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 1 | 0.7987 | - | - | 5.1884 | True | False | baseline decode ITL at c1 (21.606-21.786 ms) is above its own at c4 (15.984-16.002 ms) and within the range of the same model's other blocks at c1 (16.719-26.462 ms) |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 4 | 0.7583 | - | - | 6.9243 | True | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 16 | 0.7536 | - | - | 4.5134 | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 64 | 0.4309 | - | - | 7.205 | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 1 | - | - | - | - | False | False | baseline decode ITL at c1 (21.606-21.786 ms) is above its own at c4 (15.984-16.002 ms) and within the range of the same model's other blocks at c1 (16.719-26.462 ms) |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 4 | - | - | - | - | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 16 | - | - | - | - | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 64 | - | - | - | - | False | False | - |

## Decode ITL across levels

A cell whose decode ITL (per repeat, the median over ok requests of each request's mean inter-token latency) is above its own block's at the next level on every repeat. Peers: the same model's other blocks at the same precision, TP and level, without speculative decoding. Each lever ratio over such a baseline cell carries a note.

| Block | Concurrency | ITL ms (repeats) | Next level | ITL ms (repeats) | Peers' ITL ms | Peers |
| --- | --- | --- | --- | --- | --- | --- |
| small-fp16-tp1-short | 1 | 6.008-6.095 | 4 | 5.901-5.957 | 6.29-7.019 | small-fp16-tp1-medium, small-fp16-tp1-long |
| mid-fp16-tp1-medium | 1 | 26.238-26.462 | 4 | 18.414-18.517 | 16.719-21.786 | mid-fp16-tp1-shared-system-prompt, mid-fp16-tp1-shared-system-prompt-pc, mid-fp16-tp1-short |
| mid-fp16-tp1-short | 1 | 21.606-21.786 | 4 | 15.984-16.002 | 16.719-26.462 | mid-fp16-tp1-medium, mid-fp16-tp1-shared-system-prompt, mid-fp16-tp1-shared-system-prompt-pc |
| large-fp16-tp2-short | 1 | 53.946-55.467 | 4 | 33.676-33.862 | - | - |
| large-awq-int4-tp1-short | 1 | 139.94-139.949 | 4 | 138.535-138.539 | - | - |
| large-awq-int4-tp2-short | 1 | 75.677-75.717 | 4 | 71.28-71.287 | - | - |

## Repeat patterns (D-9)

Blocks where the same repeat is farthest from the level's median at every level (a tie names no repeat).

- mid-fp16-tp1-short-sd-ngram: r0 is farthest from the level's tokens/s median at every level (c1, c4, c16, c64)

## SGLang against vLLM (same cell)

Each landed SGLang 1.0.0 cell against the same block and level of N3.1's vLLM 0.34.0 sweep (results/n31-*): ratios of the medians, SGLang over vLLM. Every pair ran in different Kaggle sessions, so a ratio may also compare two machines. Amendment 3 states what the engines differ in on this T4: SGLang captures decode CUDA graphs only for batch sizes 1 to 8 (vLLM up to 512), so it decodes without them at c16 and c64; AWQ runs SGLang's dequantize path against vLLM's Marlin kernel; STANDALONE drafts 3 tokens per step against vLLM's 4; and the speculative blocks run at most 48 requests at once on SGLang, so at c64 16 of the 64 queue in the engine.

| Block | Concurrency | SGLang tokens/s | vLLM tokens/s | Tokens/s ratio | SGLang TTFT ms | vLLM TTFT ms | TTFT ratio | SGLang | vLLM | Sessions | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-fp16-tp1-short | 1 | 159.12 | 162.707 | 0.978 | 28.968 | 23.674 | 1.2236 | PASS | PASS | n41-s7 / n31-s1 | - |
| small-fp16-tp1-short | 4 | 617.647 | 637.594 | 0.9687 | 75.534 | 42.906 | 1.7605 | PASS | PASS | n41-s7 / n31-s1 | - |
| small-fp16-tp1-short | 16 | 542.316 | 1760.16 | 0.3081 | 267.234 | 129.708 | 2.0603 | PASS | PASS | n41-s7 / n31-s1 | - |
| small-fp16-tp1-short | 64 | 1613.37 | 3551.93 | 0.4542 | 593.389 | 376.959 | 1.5741 | FAIL | PASS | n41-s7 / n31-s1 | - |
| small-fp16-tp1-medium | 1 | 145.895 | 154.382 | 0.945 | 147.87 | 55.088 | 2.6843 | PASS | PASS | n41-s7 / n31-s1 | - |
| small-fp16-tp1-medium | 4 | 458.242 | 546.778 | 0.8381 | 563.066 | 168.316 | 3.3453 | PASS | FAIL | n41-s7 / n31-s1 | - |
| small-fp16-tp1-medium | 16 | 438.501 | 1256.78 | 0.3489 | 1382.77 | 405.262 | 3.412 | FAIL | FAIL | n41-s7 / n31-s1 | - |
| small-fp16-tp1-medium | 64 | 973.365 | 1952.92 | 0.4984 | 4596.99 | 1493.8 | 3.0774 | PASS | PASS | n41-s7 / n31-s1 | - |
| small-fp16-tp1-long | 1 | 71.048 | 118.02 | 0.602 | 1816.12 | 397.314 | 4.571 | PASS | PASS | n41-s7 / n31-s1 | - |
| small-fp16-tp1-long | 4 | 108.547 | 268.983 | 0.4035 | 4528.19 | 1151.29 | 3.9332 | PASS | PASS | n41-s7 / n31-s1 | - |
| small-fp16-tp1-long | 16 | 113.961 | 387.95 | 0.2938 | 15350.8 | 1538.77 | 9.976 | PASS | PASS | n41-s7 / n31-s1 | - |
| small-fp16-tp1-long | 64 | 127.17 | 434.27 | 0.2928 | 58691.7 | 12989.5 | 4.5184 | PASS | PASS | n41-s7 / n31-s1 | - |
| mid-fp16-tp1-medium | 1 | 36.471 | 56.946 | 0.6404 | 278.948 | 129.723 | 2.1503 | PASS | PASS | n41-s1 / n31-s1 | - |
| mid-fp16-tp1-medium | 4 | 177.796 | 204.875 | 0.8678 | 1055.2 | 453.202 | 2.3283 | PASS | FAIL | n41-s1 / n31-s1 | - |
| mid-fp16-tp1-medium | 16 | 326.159 | 505.932 | 0.6447 | 2640.67 | 1023.66 | 2.5796 | FAIL | FAIL | n41-s1 / n31-s1 | - |
| mid-fp16-tp1-medium | 64 | 518.416 | 786.853 | 0.6588 | 8794.61 | 3953.1 | 2.2247 | PASS | PASS | n41-s1 / n31-s1 | - |
| mid-fp16-tp1-shared-system-prompt | 1 | 40.408 | 49.11 | 0.8228 | 1038.99 | 387.143 | 2.6837 | PASS | PASS | n41-s4 / n31-s2 | - |
| mid-fp16-tp1-shared-system-prompt | 4 | 78.56 | 127.827 | 0.6146 | 3391.65 | 1036.1 | 3.2735 | PASS | PASS | n41-s4 / n31-s2 | - |
| mid-fp16-tp1-shared-system-prompt | 16 | 98.858 | 215.993 | 0.4577 | 9128.01 | 1901.39 | 4.8007 | PASS | PASS | n41-s4 / n31-s2 | - |
| mid-fp16-tp1-shared-system-prompt | 64 | 110.297 | 249.935 | 0.4413 | 33270.8 | 12073.3 | 2.7557 | PASS | PASS | n41-s4 / n31-s2 | - |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | 56.749 | 55.694 | 1.0189 | 129.568 | 71.928 | 1.8014 | PASS | PASS | n41-s4 / n31-s2 | - |
| mid-fp16-tp1-shared-system-prompt-pc | 4 | 178.837 | 190.206 | 0.9402 | 446.583 | 160.226 | 2.7872 | PASS | PASS | n41-s4 / n31-s2 | - |
| mid-fp16-tp1-shared-system-prompt-pc | 16 | 327.426 | 467.687 | 0.7001 | 1281.55 | 489.864 | 2.6161 | FAIL | FAIL | n41-s4 / n31-s2 | - |
| mid-fp16-tp1-shared-system-prompt-pc | 64 | 510.071 | 703.925 | 0.7246 | 3991.05 | 1674.37 | 2.3836 | FAIL | FAIL | n41-s4 / n31-s2 | - |
| mid-fp16-tp1-short | 1 | 45.665 | 41.258 | 1.1068 | 53.764 | 46.299 | 1.1612 | PASS | PASS | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short | 4 | 234.482 | 231.619 | 1.0124 | 152.392 | 112.321 | 1.3568 | PASS | PASS | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short | 16 | 432.777 | 698.914 | 0.6192 | 585.069 | 397.801 | 1.4708 | PASS | PASS | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short | 64 | 1203.06 | 1373.85 | 0.8757 | 1220.62 | 1015.03 | 1.2025 | FAIL | PASS | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short-sd-ngram | 1 | 227.012 | 190.673 | 1.1906 | 90.913 | 48.707 | 1.8665 | PASS | PASS | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short-sd-ngram | 4 | 289.649 | 496.234 | 0.5837 | 295.211 | 85.038 | 3.4715 | PASS | PASS | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short-sd-ngram | 16 | 326.279 | 1075.95 | 0.3032 | 1113.27 | 199.868 | 5.57 | PASS | PASS | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short-sd-ngram | 64 | 323.624 | 1269.98 | 0.2548 | 2050.66 | 1031.98 | 1.9871 | PASS | PASS | n41-s3 / n31-s3 | SGLang ran at most 48 requests at once (16 of the 64 queued in the engine, amendment 3) |
| mid-fp16-tp1-short-sd-draft | 1 | 75.079 | 97.728 | 0.7682 | 106.942 | 96.45 | 1.1088 | PASS | PASS | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short-sd-draft | 4 | 154.711 | 306.535 | 0.5047 | 211.285 | 161.732 | 1.3064 | PASS | PASS | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short-sd-draft | 16 | 202.877 | 723.566 | 0.2804 | 606.496 | 414.794 | 1.4622 | PASS | FAIL | n41-s3 / n31-s3 | - |
| mid-fp16-tp1-short-sd-draft | 64 | 216.626 | 1067.93 | 0.2028 | 1702.32 | 1623.51 | 1.0485 | FAIL | PASS | n41-s3 / n31-s3 | SGLang ran at most 48 requests at once (16 of the 64 queued in the engine, amendment 3) |
| large-fp16-tp2-short | 1 | 18.284 | 15.523 | 1.1779 | 85.564 | 87.937 | 0.973 | PASS | FAIL | n41-s5 / n31-s3 | - |
| large-fp16-tp2-short | 4 | 112.865 | 105.984 | 1.0649 | 240.92 | 316.44 | 0.7613 | PASS | PASS | n41-s5 / n31-s3 | - |
| large-fp16-tp2-short | 16 | 313.39 | 326.991 | 0.9584 | 995.785 | 900.967 | 1.1052 | FAIL | PASS | n41-s5 / n31-s3 | - |
| large-fp16-tp2-short | 64 | 688.174 | 684.365 | 1.0056 | 2588.3 | 2228.84 | 1.1613 | PASS | FAIL | n41-s5 / n31-s3 | - |
| large-awq-int4-tp1-short | 1 | 7.114 | 41.674 | 0.1707 | 217.635 | 100.329 | 2.1692 | PARTIAL | PASS | n41-s2 / n31-s5 | - |
| large-awq-int4-tp1-short | 4 | 28.034 | 146.138 | 0.1918 | 665.87 | 380.97 | 1.7478 | PARTIAL | PASS | n41-s2 / n31-s5 | - |
| large-awq-int4-tp1-short | 16 | 98.22 | 370.914 | 0.2648 | 2298.51 | 1370.36 | 1.6773 | PARTIAL | PASS | n41-s2 / n31-s5 | - |
| large-awq-int4-tp1-short | 64 | 266.093 | 584.702 | 0.4551 | 4807.79 | 3496.29 | 1.3751 | PARTIAL | PASS | n41-s2 / n31-s5 | - |
| large-awq-int4-tp2-short | 1 | 13.16 | 73.932 | 0.178 | 111.381 | 70.058 | 1.5898 | PASS | PASS | n41-s2 / n31-s5 | - |
| large-awq-int4-tp2-short | 4 | 54.705 | 250.089 | 0.2187 | 303.03 | 245.993 | 1.2319 | PASS | PASS | n41-s2 / n31-s5 | - |
| large-awq-int4-tp2-short | 16 | 192.992 | 609.798 | 0.3165 | 1053.16 | 807.141 | 1.3048 | PASS | FAIL | n41-s2 / n31-s5 | - |
| large-awq-int4-tp2-short | 64 | 526.135 | 896.049 | 0.5872 | 2646.92 | 2236.1 | 1.1837 | PASS | FAIL | n41-s2 / n31-s5 | - |

## Failed cells by metric, level, cell and session

8 failed cells in 7 blocks.

| Metric over its limit | Failed cells |
| --- | --- |
| TTFT spread only | 6 |
| Tokens/s spread only | 1 |
| Both | 1 |
| Undefined (zero median) | 0 |

Largest tokens/s spread in a TTFT-only failed cell: 3.38283%; TTFT spread in those cells: 5.15191% to 21.5905%.

| Concurrency | Judged cells | Failed |
| --- | --- | --- |
| 1 | 11 | 0 |
| 4 | 11 | 0 |
| 16 | 11 | 4 |
| 64 | 11 | 4 |

| Cell | Judged cells | Failed |
| --- | --- | --- |
| long | 4 | 0 |
| medium | 8 | 2 |
| shared-system-prompt | 8 | 2 |
| short | 24 | 4 |

| Session | Judged cells | Failed |
| --- | --- | --- |
| s1 | 4 | 1 |
| s2 | 4 | 0 |
| s3 | 12 | 2 |
| s4 | 8 | 2 |
| s5 | 4 | 1 |
| s7 | 12 | 2 |

## Failed, unjudged, partial and missing cells (published, never dropped)

- small-fp16-tp1-short c64: FAIL (spread tokens/s 7.702196% (limit 5.0%), TTFT 1.65662% (limit 5.0%))
- small-awq-int4-tp1-short c1: MISSING (not landed)
- small-awq-int4-tp1-short c4: MISSING (not landed)
- small-awq-int4-tp1-short c16: MISSING (not landed)
- small-awq-int4-tp1-short c64: MISSING (not landed)
- small-fp16-tp1-medium c16: FAIL (spread tokens/s 2.775115% (limit 5.0%), TTFT 5.370997% (limit 5.0%))
- mid-awq-int4-tp1-short c1: MISSING (not landed)
- mid-awq-int4-tp1-short c4: MISSING (not landed)
- mid-awq-int4-tp1-short c16: MISSING (not landed)
- mid-awq-int4-tp1-short c64: MISSING (not landed)
- mid-fp16-tp1-medium c16: FAIL (spread tokens/s 1.265893% (limit 5.0%), TTFT 15.250221% (limit 5.0%))
- mid-fp16-tp1-long c1: MISSING (not landed)
- mid-fp16-tp1-long c4: MISSING (not landed)
- mid-fp16-tp1-long c16: MISSING (not landed)
- mid-fp16-tp1-long c64: MISSING (not landed)
- mid-fp16-tp1-shared-system-prompt-pc c16: FAIL (spread tokens/s 21.675011% (limit 5.0%), TTFT 31.208001% (limit 5.0%))
- mid-fp16-tp1-shared-system-prompt-pc c64: FAIL (spread tokens/s 0.485235% (limit 5.0%), TTFT 5.151906% (limit 5.0%))
- mid-fp16-tp1-short c64: FAIL (spread tokens/s 3.382831% (limit 5.0%), TTFT 5.248743% (limit 5.0%))
- mid-fp16-tp1-short-sd-draft c64: FAIL (spread tokens/s 0.06841% (limit 5.0%), TTFT 21.590546% (limit 5.0%))
- large-fp16-tp2-short c16: FAIL (spread tokens/s 0.727228% (limit 5.0%), TTFT 7.11041% (limit 5.0%))
- large-awq-int4-tp1-short c1: PARTIAL (2 valid repeat(s) of 3 planned: stopped early: deadline reached)
- large-awq-int4-tp1-short c4: PARTIAL (2 valid repeat(s) of 3 planned)
- large-awq-int4-tp1-short c16: PARTIAL (2 valid repeat(s) of 3 planned)
- large-awq-int4-tp1-short c64: PARTIAL (2 valid repeat(s) of 3 planned)
