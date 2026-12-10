# N3.1 sweep report (owner decisions)

Spread rule: tokens/s and TTFT within 5.0% (D-4, D-6). Every planned cell is listed.

Cells: 84 planned; PASS 67, FAIL 17, UNJUDGED 0, PARTIAL 0, MISSING 0

## Qwen/Qwen2.5-0.5B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-fp16-tp1-short | 1 | False | off | short | 1 | 162.707 | 23.674 | 25.54 | 6 | 0.668124 | 1.65328 | 3 | PASS | False |
| small-fp16-tp1-short | 1 | False | off | short | 4 | 637.594 | 42.906 | 47.768 | 5.972 | 0.329193 | 4.48295 | 3 | PASS | False |
| small-fp16-tp1-short | 1 | False | off | short | 16 | 1760.16 | 129.708 | 148.217 | 8.086 | 0.580112 | 0.571989 | 3 | PASS | False |
| small-fp16-tp1-short | 1 | False | off | short | 64 | 3551.93 | 376.959 | 540.9 | 14.97 | 0.528526 | 2.23006 | 3 | PASS | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 1 | 154.382 | 55.088 | 56.895 | 6.283 | 0.345829 | 1.00334 | 3 | PASS | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 4 | 546.778 | 168.316 | 176.76 | 6.673 | 1.09852 | 13.2391 | 3 | FAIL | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 16 | 1256.78 | 405.262 | 674.605 | 11.037 | 0.608035 | 14.1061 | 3 | FAIL | False |
| small-fp16-tp1-medium | 1 | False | off | medium | 64 | 1952.92 | 1493.8 | 2696.69 | 26.703 | 0.383223 | 0.702288 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 1 | 118.02 | 397.314 | 400.273 | 6.942 | 0.132655 | 0.040361 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 4 | 268.983 | 1151.29 | 1529.77 | 10.403 | 0.138834 | 0.209776 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 16 | 387.95 | 1538.77 | 5372.53 | 35.263 | 0.26805 | 0.375995 | 3 | PASS | False |
| small-fp16-tp1-long | 1 | False | off | long | 64 | 434.27 | 12989.5 | 24453.1 | 94.637 | 0.169238 | 0.048157 | 3 | PASS | False |

## Qwen/Qwen2.5-0.5B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-awq-int4-tp1-short | 1 | False | off | short | 1 | 245.476 | 28.08 | 30.103 | 3.873 | 0.112552 | 0.8524 | 3 | PASS | False |
| small-awq-int4-tp1-short | 1 | False | off | short | 4 | 931.847 | 52.676 | 59.21 | 3.894 | 0.861934 | 0.649117 | 3 | PASS | False |
| small-awq-int4-tp1-short | 1 | False | off | short | 16 | 2366.84 | 159.209 | 170.474 | 5.515 | 1.15651 | 1.07274 | 3 | PASS | False |
| small-awq-int4-tp1-short | 1 | False | off | short | 64 | 3917.37 | 424.498 | 613.006 | 12.932 | 1.03164 | 2.79791 | 3 | PASS | False |

## Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4, gptq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-gptq-int4-tp1-short | 1 | False | off | short | 1 | 246.503 | 27.284 | 30.013 | 3.866 | 0.39271 | 0.601381 | 3 | PASS | False |
| small-gptq-int4-tp1-short | 1 | False | off | short | 4 | 935.39 | 51.397 | 57.042 | 3.886 | 0.504596 | 1.74853 | 3 | PASS | False |
| small-gptq-int4-tp1-short | 1 | False | off | short | 16 | 2359.96 | 158.011 | 183.259 | 5.57 | 2.83616 | 7.11337 | 3 | FAIL | False |
| small-gptq-int4-tp1-short | 1 | False | off | short | 64 | 3950.1 | 411.746 | 599.427 | 12.908 | 1.13117 | 3.68212 | 3 | PASS | False |

## Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8, gptq-int8

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-gptq-int8-tp1-short | 1 | False | off | short | 1 | 214.94 | 25.531 | 29.117 | 4.48 | 0.118849 | 7.74411 | 3 | FAIL | False |
| small-gptq-int8-tp1-short | 1 | False | off | short | 4 | 811.931 | 51.557 | 56.746 | 4.537 | 1.09439 | 11.0128 | 3 | FAIL | False |
| small-gptq-int8-tp1-short | 1 | False | off | short | 16 | 2168.78 | 159.48 | 183.61 | 6.101 | 2.30772 | 5.61833 | 3 | FAIL | False |
| small-gptq-int8-tp1-short | 1 | False | off | short | 64 | 3741.32 | 433.943 | 640.568 | 13.585 | 0.377548 | 2.66906 | 3 | PASS | False |

## Qwen/Qwen2.5-1.5B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-awq-int4-tp1-short | 1 | False | off | short | 1 | 121.783 | 35.344 | 37.184 | 7.991 | 0.281161 | 0.641392 | 3 | PASS | False |
| mid-awq-int4-tp1-short | 1 | False | off | short | 4 | 452.171 | 103.201 | 108.905 | 8.089 | 0.269902 | 0.332283 | 3 | PASS | False |
| mid-awq-int4-tp1-short | 1 | False | off | short | 16 | 1139.1 | 352.162 | 381.989 | 11.373 | 0.638033 | 3.64603 | 3 | PASS | False |
| mid-awq-int4-tp1-short | 1 | False | off | short | 64 | 1689.93 | 975.694 | 1497.68 | 30.267 | 0.420658 | 1.04914 | 3 | PASS | False |

## Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4, gptq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 1 | 123.593 | 35.175 | 37.135 | 7.872 | 0.309576 | 1.03223 | 3 | PASS | False |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 4 | 457.06 | 103.404 | 112.075 | 7.984 | 1.19154 | 6.94568 | 3 | FAIL | False |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 16 | 1144.39 | 349.84 | 387.869 | 11.232 | 0.739325 | 5.02779 | 3 | FAIL | False |
| mid-gptq-int4-tp1-short | 1 | False | off | short | 64 | 1690.29 | 980.022 | 1511.5 | 30.171 | 0.422858 | 1.88167 | 3 | PASS | False |

## Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8, gptq-int8

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 1 | 97.482 | 37.782 | 39.641 | 10.035 | 0.012462 | 4.77055 | 3 | PASS | False |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 4 | 360.572 | 117.053 | 121.781 | 10.245 | 0.084039 | 0.844744 | 3 | PASS | False |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 16 | 973.853 | 398.476 | 475.503 | 13.412 | 1.11147 | 1.31219 | 3 | PASS | False |
| mid-gptq-int8-tp1-short | 1 | False | off | short | 64 | 1545.93 | 1090.66 | 1676.83 | 32.932 | 0.175411 | 0.281907 | 3 | PASS | False |

## Qwen/Qwen2.5-1.5B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mid-fp16-tp1-medium | 1 | False | off | medium | 1 | 56.946 | 129.723 | 132.736 | 17.111 | 0.428193 | 0.355964 | 3 | PASS | False |
| mid-fp16-tp1-medium | 1 | False | off | medium | 4 | 204.875 | 453.202 | 465.346 | 17.815 | 0.159261 | 22.109 | 3 | FAIL | False |
| mid-fp16-tp1-medium | 1 | False | off | medium | 16 | 505.932 | 1023.66 | 1797.21 | 27.525 | 0.269877 | 8.3404 | 3 | FAIL | False |
| mid-fp16-tp1-medium | 1 | False | off | medium | 64 | 786.853 | 3953.1 | 7350.43 | 65.285 | 0.310167 | 0.701238 | 3 | PASS | False |
| mid-fp16-tp1-long | 1 | False | off | long | 1 | 46.411 | 951.956 | 960.464 | 17.891 | 0.03354 | 0.055746 | 3 | PASS | False |
| mid-fp16-tp1-long | 1 | False | off | long | 4 | 106.241 | 2821.97 | 2840.11 | 26.728 | 0.117241 | 0.176697 | 3 | PASS | False |
| mid-fp16-tp1-long | 1 | False | off | long | 16 | 161.618 | 3775.52 | 13172.4 | 84.265 | 0.099568 | 0.169568 | 3 | PASS | False |
| mid-fp16-tp1-long | 1 | False | off | long | 64 | 181.521 | 31731 | 59783.2 | 224.045 | 0.163634 | 0.196755 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 1 | 49.11 | 387.143 | 394.389 | 17.48 | 0.126794 | 0.334171 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 4 | 127.827 | 1036.1 | 1317.98 | 23.184 | 0.175902 | 0.995827 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 16 | 215.993 | 1901.39 | 4741.09 | 57.798 | 0.023027 | 0.22358 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt | 1 | False | off | shared-system-prompt | 64 | 249.935 | 12073.3 | 23012.9 | 158.186 | 0.291741 | 0.357641 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 1 | 55.694 | 71.928 | 73.792 | 17.567 | 0.369309 | 0.785129 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 4 | 190.206 | 160.226 | 192.592 | 19.933 | 0.779634 | 1.01707 | 3 | PASS | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 16 | 467.687 | 489.864 | 584.623 | 30.671 | 0.466667 | 8.96571 | 3 | FAIL | False |
| mid-fp16-tp1-shared-system-prompt-pc | 1 | True | off | shared-system-prompt | 64 | 703.925 | 1674.37 | 2236.02 | 78.256 | 0.545605 | 10.9526 | 3 | FAIL | False |
| mid-fp16-tp1-short | 1 | False | off | short | 1 | 41.258 | 46.299 | 50.522 | 24.096 | 0.453729 | 1.80634 | 3 | PASS | False |
| mid-fp16-tp1-short | 1 | False | off | short | 4 | 231.619 | 112.321 | 119.696 | 16.503 | 0.462828 | 1.20286 | 3 | PASS | False |
| mid-fp16-tp1-short | 1 | False | off | short | 16 | 698.914 | 397.801 | 430.74 | 19.942 | 0.625502 | 1.0613 | 3 | PASS | False |
| mid-fp16-tp1-short | 1 | False | off | short | 64 | 1373.85 | 1015.03 | 1571.19 | 38.626 | 1.16561 | 3.06808 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 1 | 190.673 | 48.707 | 50.324 | 16.355 | 1.07568 | 1.89296 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 4 | 496.234 | 85.038 | 107.194 | 24.012 | 0.379303 | 0.572193 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 16 | 1075.95 | 199.868 | 453.356 | 39.225 | 1.93419 | 3.48021 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-ngram | 1 | False | ngram | short | 64 | 1269.98 | 1031.98 | 1600.65 | 94.221 | 0.756527 | 1.21683 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 1 | 97.728 | 96.45 | 99.325 | 42.105 | 0.889872 | 0.866243 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 4 | 306.535 | 161.732 | 207.433 | 51.429 | 0.397364 | 0.604953 | 3 | PASS | False |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 16 | 723.566 | 414.794 | 610.705 | 78.621 | 0.880436 | 11.6537 | 3 | FAIL | False |
| mid-fp16-tp1-short-sd-draft | 1 | False | draft | short | 64 | 1067.93 | 1623.51 | 2340.95 | 182.87 | 0.061414 | 0.864768 | 3 | PASS | False |

## Qwen/Qwen2.5-7B-Instruct, fp16

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-fp16-tp2-short | 2 | False | off | short | 1 | 15.523 | 87.937 | 105.154 | 61.52 | 5.58347 | 1.95654 | 3 | FAIL | False |
| large-fp16-tp2-short | 2 | False | off | short | 4 | 105.984 | 316.44 | 327.454 | 35.626 | 0.700651 | 1.79541 | 3 | PASS | False |
| large-fp16-tp2-short | 2 | False | off | short | 16 | 326.991 | 900.967 | 978.942 | 42.022 | 1.53111 | 4.74132 | 3 | PASS | False |
| large-fp16-tp2-short | 2 | False | off | short | 64 | 684.365 | 2228.84 | 3557.83 | 75.791 | 1.14084 | 9.73819 | 3 | FAIL | False |

## Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4, gptq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-gptq-int4-tp1-short | 1 | False | off | short | 1 | 38.487 | 109.975 | 113.424 | 25.303 | 0.520317 | 0.502832 | 3 | PASS | False |
| large-gptq-int4-tp1-short | 1 | False | off | short | 4 | 137.627 | 415.896 | 422.456 | 26.015 | 0.466721 | 0.473572 | 3 | PASS | False |
| large-gptq-int4-tp1-short | 1 | False | off | short | 16 | 342.702 | 1513.26 | 1523.25 | 35.094 | 0.438063 | 0.793688 | 3 | PASS | False |
| large-gptq-int4-tp1-short | 1 | False | off | short | 64 | 533.056 | 3848.42 | 6068.03 | 90.135 | 0.262481 | 0.44498 | 3 | PASS | False |

## Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8, gptq-int8

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-gptq-int8-tp1-short | 1 | False | off | short | 1 | 26.073 | 133.019 | 137.496 | 37.634 | 0.792661 | 1.04792 | 3 | PASS | False |
| large-gptq-int8-tp1-short | 1 | False | off | short | 4 | 97.89 | 513.084 | 520.175 | 37.18 | 0.801229 | 1.00387 | 3 | PASS | False |
| large-gptq-int8-tp1-short | 1 | False | off | short | 16 | 266.965 | 1878.15 | 1896.28 | 45.609 | 0.466167 | 1.4254 | 3 | PASS | False |
| large-gptq-int8-tp1-short | 1 | False | off | short | 64 | 462.841 | 4627.92 | 7302.08 | 102.376 | 0.378566 | 0.472344 | 3 | PASS | False |

## Qwen/Qwen2.5-7B-Instruct-AWQ, awq-int4

| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large-awq-int4-tp1-short | 1 | False | off | short | 1 | 41.674 | 100.329 | 101.914 | 23.387 | 0.036721 | 0.577632 | 3 | PASS | False |
| large-awq-int4-tp1-short | 1 | False | off | short | 4 | 146.138 | 380.97 | 393.346 | 24.585 | 0.249207 | 0.71067 | 3 | PASS | False |
| large-awq-int4-tp1-short | 1 | False | off | short | 16 | 370.914 | 1370.36 | 1383.71 | 32.628 | 0.403606 | 0.407177 | 3 | PASS | False |
| large-awq-int4-tp1-short | 1 | False | off | short | 64 | 584.702 | 3496.29 | 5499.37 | 82.219 | 0.047785 | 0.221084 | 3 | PASS | False |
| large-awq-int4-tp2-short | 2 | False | off | short | 1 | 73.932 | 70.058 | 73.105 | 13.068 | 0.881106 | 1.61249 | 3 | PASS | False |
| large-awq-int4-tp2-short | 2 | False | off | short | 4 | 250.089 | 245.993 | 261.183 | 14.158 | 0.847082 | 0.652696 | 3 | PASS | False |
| large-awq-int4-tp2-short | 2 | False | off | short | 16 | 609.798 | 807.141 | 874.638 | 19.931 | 1.05994 | 14.9849 | 3 | FAIL | False |
| large-awq-int4-tp2-short | 2 | False | off | short | 64 | 896.049 | 2236.1 | 3464.54 | 54.081 | 0.628227 | 12.0218 | 3 | FAIL | False |

## Levers

Ratios are variant over baseline, of the cells' medians. A ratio across sessions also compares two Kaggle machines.

| Lever | Baseline | Variant | Concurrency | Tokens/s ratio | Ideal | Scaling efficiency | TTFT ratio | Both pass | Same session | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 1 | 1.1341 | - | - | 0.1858 | True | True | - |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 4 | 1.488 | - | - | 0.1546 | True | True | - |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 16 | 2.1653 | - | - | 0.2576 | False | True | - |
| pc | mid-fp16-tp1-shared-system-prompt | mid-fp16-tp1-shared-system-prompt-pc | 64 | 2.8164 | - | - | 0.1387 | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 1 | 4.6215 | - | - | 1.052 | True | True | baseline decode ITL at c1 (23.918-24.178 ms) is above its own at c4 (16.49-16.56 ms) (the same model's other blocks at c1: 17.103-17.898 ms); a slow baseline cell raises the tokens/s ratios over it |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 4 | 2.1425 | - | - | 0.7571 | True | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 16 | 1.5395 | - | - | 0.5024 | True | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-ngram | 64 | 0.9244 | - | - | 1.0167 | True | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 1 | 2.3687 | - | - | 2.0832 | True | True | baseline decode ITL at c1 (23.918-24.178 ms) is above its own at c4 (16.49-16.56 ms) (the same model's other blocks at c1: 17.103-17.898 ms); a slow baseline cell raises the tokens/s ratios over it |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 4 | 1.3234 | - | - | 1.4399 | True | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 16 | 1.0353 | - | - | 1.0427 | False | True | - |
| sd | mid-fp16-tp1-short | mid-fp16-tp1-short-sd-draft | 64 | 0.7773 | - | - | 1.5995 | True | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 1 | 1.7741 | 2 | 0.8871 | 0.6983 | True | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 4 | 1.7113 | 2 | 0.8557 | 0.6457 | True | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 16 | 1.644 | 2 | 0.822 | 0.589 | False | True | - |
| tp | large-awq-int4-tp1-short | large-awq-int4-tp2-short | 64 | 1.5325 | 2 | 0.7662 | 0.6396 | False | True | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 1 | 1.5087 | - | - | 1.1861 | True | True | baseline decode ITL at c1 (5.998-6.036 ms) is above its own at c4 (5.96-5.975 ms) (the same model's other blocks at c1: 6.262-6.952 ms); a slow baseline cell raises the tokens/s ratios over it |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 4 | 1.4615 | - | - | 1.2277 | True | True | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 16 | 1.3447 | - | - | 1.2274 | True | True | - |
| precision | small-fp16-tp1-short | small-awq-int4-tp1-short | 64 | 1.1029 | - | - | 1.1261 | True | True | - |
| precision | small-fp16-tp1-short | small-gptq-int4-tp1-short | 1 | 1.515 | - | - | 1.1525 | True | True | baseline decode ITL at c1 (5.998-6.036 ms) is above its own at c4 (5.96-5.975 ms) (the same model's other blocks at c1: 6.262-6.952 ms); a slow baseline cell raises the tokens/s ratios over it |
| precision | small-fp16-tp1-short | small-gptq-int4-tp1-short | 4 | 1.4671 | - | - | 1.1979 | True | True | - |
| precision | small-fp16-tp1-short | small-gptq-int4-tp1-short | 16 | 1.3408 | - | - | 1.2182 | False | True | - |
| precision | small-fp16-tp1-short | small-gptq-int4-tp1-short | 64 | 1.1121 | - | - | 1.0923 | True | True | - |
| precision | small-fp16-tp1-short | small-gptq-int8-tp1-short | 1 | 1.321 | - | - | 1.0784 | False | True | baseline decode ITL at c1 (5.998-6.036 ms) is above its own at c4 (5.96-5.975 ms) (the same model's other blocks at c1: 6.262-6.952 ms); a slow baseline cell raises the tokens/s ratios over it |
| precision | small-fp16-tp1-short | small-gptq-int8-tp1-short | 4 | 1.2734 | - | - | 1.2016 | False | True | - |
| precision | small-fp16-tp1-short | small-gptq-int8-tp1-short | 16 | 1.2322 | - | - | 1.2295 | False | True | - |
| precision | small-fp16-tp1-short | small-gptq-int8-tp1-short | 64 | 1.0533 | - | - | 1.1512 | True | True | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 1 | 2.9517 | - | - | 0.7634 | True | False | baseline decode ITL at c1 (23.918-24.178 ms) is above its own at c4 (16.49-16.56 ms) (the same model's other blocks at c1: 17.103-17.898 ms); a slow baseline cell raises the tokens/s ratios over it |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 4 | 1.9522 | - | - | 0.9188 | True | False | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 16 | 1.6298 | - | - | 0.8853 | True | False | - |
| precision | mid-fp16-tp1-short | mid-awq-int4-tp1-short | 64 | 1.2301 | - | - | 0.9612 | True | False | - |
| precision | mid-fp16-tp1-short | mid-gptq-int4-tp1-short | 1 | 2.9956 | - | - | 0.7597 | True | False | baseline decode ITL at c1 (23.918-24.178 ms) is above its own at c4 (16.49-16.56 ms) (the same model's other blocks at c1: 17.103-17.898 ms); a slow baseline cell raises the tokens/s ratios over it |
| precision | mid-fp16-tp1-short | mid-gptq-int4-tp1-short | 4 | 1.9733 | - | - | 0.9206 | False | False | - |
| precision | mid-fp16-tp1-short | mid-gptq-int4-tp1-short | 16 | 1.6374 | - | - | 0.8794 | False | False | - |
| precision | mid-fp16-tp1-short | mid-gptq-int4-tp1-short | 64 | 1.2303 | - | - | 0.9655 | True | False | - |
| precision | mid-fp16-tp1-short | mid-gptq-int8-tp1-short | 1 | 2.3627 | - | - | 0.816 | True | False | baseline decode ITL at c1 (23.918-24.178 ms) is above its own at c4 (16.49-16.56 ms) (the same model's other blocks at c1: 17.103-17.898 ms); a slow baseline cell raises the tokens/s ratios over it |
| precision | mid-fp16-tp1-short | mid-gptq-int8-tp1-short | 4 | 1.5567 | - | - | 1.0421 | True | False | - |
| precision | mid-fp16-tp1-short | mid-gptq-int8-tp1-short | 16 | 1.3934 | - | - | 1.0017 | True | False | - |
| precision | mid-fp16-tp1-short | mid-gptq-int8-tp1-short | 64 | 1.1253 | - | - | 1.0745 | True | False | - |
| precision | - | large-gptq-int4-tp1-short | 1 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-gptq-int4-tp1-short | 4 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-gptq-int4-tp1-short | 16 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-gptq-int4-tp1-short | 64 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-gptq-int8-tp1-short | 1 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-gptq-int8-tp1-short | 4 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-gptq-int8-tp1-short | 16 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-gptq-int8-tp1-short | 64 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 1 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 4 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 16 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | - | large-awq-int4-tp1-short | 64 | - | - | - | - | False | - | no fp16 block of the large model at TP 1 on the short cell |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 1 | 4.7627 | - | - | 0.7967 | False | False | baseline decode ITL at c1 (61.013-61.594 ms) is above its own at c4 (35.538-35.734 ms); a slow baseline cell raises the tokens/s ratios over it |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 4 | 2.3597 | - | - | 0.7774 | True | False | - |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 16 | 1.8649 | - | - | 0.8959 | False | False | - |
| precision | large-fp16-tp2-short | large-awq-int4-tp2-short | 64 | 1.3093 | - | - | 1.0033 | False | False | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 1 | 0.9488 | - | - | 2.3269 | True | True | baseline decode ITL at c1 (5.998-6.036 ms) is above its own at c4 (5.96-5.975 ms) (the same model's other blocks at c1: 6.262-6.952 ms); a slow baseline cell raises the tokens/s ratios over it |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 4 | 0.8576 | - | - | 3.9229 | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 16 | 0.714 | - | - | 3.1244 | False | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-medium | 64 | 0.5498 | - | - | 3.9628 | True | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 1 | 0.7254 | - | - | 16.7827 | True | True | baseline decode ITL at c1 (5.998-6.036 ms) is above its own at c4 (5.96-5.975 ms) (the same model's other blocks at c1: 6.262-6.952 ms); a slow baseline cell raises the tokens/s ratios over it |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 4 | 0.4219 | - | - | 26.8327 | True | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 16 | 0.2204 | - | - | 11.8633 | True | True | - |
| cell | small-fp16-tp1-short | small-fp16-tp1-long | 64 | 0.1223 | - | - | 34.4586 | True | True | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 1 | 1.3802 | - | - | 2.8019 | True | False | baseline decode ITL at c1 (23.918-24.178 ms) is above its own at c4 (16.49-16.56 ms) (the same model's other blocks at c1: 17.103-17.898 ms); a slow baseline cell raises the tokens/s ratios over it |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 4 | 0.8845 | - | - | 4.0349 | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 16 | 0.7239 | - | - | 2.5733 | False | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-medium | 64 | 0.5727 | - | - | 3.8945 | True | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 1 | 1.1249 | - | - | 20.561 | True | False | baseline decode ITL at c1 (23.918-24.178 ms) is above its own at c4 (16.49-16.56 ms) (the same model's other blocks at c1: 17.103-17.898 ms); a slow baseline cell raises the tokens/s ratios over it |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 4 | 0.4587 | - | - | 25.1242 | True | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 16 | 0.2312 | - | - | 9.491 | True | False | - |
| cell | mid-fp16-tp1-short | mid-fp16-tp1-long | 64 | 0.1321 | - | - | 31.261 | True | False | - |

## Decode ITL across levels

A cell whose decode ITL (per repeat, the median over ok requests of each request's mean inter-token latency) is above its own block's at the next level on every repeat. Peers: the same model's other blocks at the same precision, TP and level, without speculative decoding. Each lever ratio over such a baseline cell carries a note.

| Block | Concurrency | ITL ms (repeats) | Next level | ITL ms (repeats) | Peers' ITL ms | Peers |
| --- | --- | --- | --- | --- | --- | --- |
| small-fp16-tp1-short | 1 | 5.998-6.036 | 4 | 5.96-5.975 | 6.262-6.952 | small-fp16-tp1-medium, small-fp16-tp1-long |
| mid-fp16-tp1-short | 1 | 23.918-24.178 | 4 | 16.49-16.56 | 17.103-17.898 | mid-fp16-tp1-medium, mid-fp16-tp1-long, mid-fp16-tp1-shared-system-prompt, mid-fp16-tp1-shared-system-prompt-pc |
| large-fp16-tp2-short | 1 | 61.013-61.594 | 4 | 35.538-35.734 | - | - |

## Repeat patterns (D-9)

Blocks where the same repeat is farthest from the level's median at every level (a tie names no repeat).

- small-fp16-tp1-medium: r2 is farthest from the level's TTFT median at every level (c1, c4, c16, c64)

D-9 names this shape as a reason to reopen ("r0 consistently off at every level"). The owner's answer: not reopened, disclosed here (D-17).

## Failed cells by metric, level, cell and session

17 failed cells in 9 blocks.

| Metric over its limit | Failed cells |
| --- | --- |
| TTFT spread only | 16 |
| Tokens/s spread only | 1 |
| Both | 0 |
| Undefined (zero median) | 0 |

Largest tokens/s spread in a TTFT-only failed cell: 2.83616%; TTFT spread in those cells: 5.02779% to 22.109%.

| Concurrency | Judged cells | Failed |
| --- | --- | --- |
| 1 | 21 | 2 |
| 4 | 21 | 4 |
| 16 | 21 | 8 |
| 64 | 21 | 3 |

| Cell | Judged cells | Failed |
| --- | --- | --- |
| long | 8 | 0 |
| medium | 8 | 4 |
| shared-system-prompt | 8 | 2 |
| short | 60 | 11 |

| Session | Judged cells | Failed |
| --- | --- | --- |
| s1 | 40 | 10 |
| s2 | 12 | 2 |
| s3 | 16 | 3 |
| s4 | 8 | 0 |
| s5 | 8 | 2 |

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
- mid-fp16-tp1-short-sd-draft c16: FAIL (spread tokens/s 0.880436% (limit 5.0%), TTFT 11.653695% (limit 5.0%))
- large-fp16-tp2-short c1: FAIL (spread tokens/s 5.583471% (limit 5.0%), TTFT 1.956539% (limit 5.0%))
- large-fp16-tp2-short c64: FAIL (spread tokens/s 1.140835% (limit 5.0%), TTFT 9.738189% (limit 5.0%))
- large-awq-int4-tp2-short c16: FAIL (spread tokens/s 1.059935% (limit 5.0%), TTFT 14.984905% (limit 5.0%))
- large-awq-int4-tp2-short c64: FAIL (spread tokens/s 0.628227% (limit 5.0%), TTFT 12.021815% (limit 5.0%))
