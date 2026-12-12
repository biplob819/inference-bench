# N5.1 quality next to speed (pubmedqa/pqa_l, EvalKit 0.4.1)

Score: label accuracy x 100 on 1000 questions, EvalKit's bootstrap 95% interval. Rule: a quantised precision is acceptable when its score is at least its model's fp16 score minus 2 points (amendment 4, on the point estimate; the paired 95% interval is published beside it); int8 labelled the same way. Speed: N3.1, vLLM 0.34.0 on a T4, short cell, median tokens/s of 3 repeats (results/n31-report/report.json). A configuration with any failed request, in any pass (the second fp16 pass included), or that stopped early in any pass, is unjudged, and so are its model's quantised rows when it is the fp16 (amendment 4); failed requests are counted over every pass. PubMedQA is public and may be in the models' training data; a precision difference is within one model.

Counts: reference 3, acceptable 6, not acceptable 3, not labelled 0, unjudged 0, not landed 0

| Configuration | Precision | TP | State | Score | 95% CI | Diff to fp16 | Diff CI | Changed answers | Schema errors | Failed requests | Verdict | Tokens/s c1 | Tokens/s c64 | x fp16 c64 | TTFT p50 c1 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small-fp16-tp1 | fp16 | 1 | landed | 10.8 | 8.9 to 12.7 |  |  |  | 10 | 0 | reference | 162.7 | 3551.9 | 1.000 | 23.7 |
| small-awq-int4-tp1 | awq-int4 | 1 | landed | 53.8 | 50.7 to 56.9 | 43.0 | 38.8 to 47.1 | 976 | 8 | 0 | acceptable | 245.5 | 3917.4 | 1.103 | 28.1 |
| small-gptq-int4-tp1 | gptq-int4 | 1 | landed | 10.2 | 8.4 to 12.1 | -0.6 | -1.2 to 0.0 | 58 | 48 | 0 | acceptable | 246.5 | 3950.1 | 1.112 | 27.3 |
| small-gptq-int8-tp1 | gptq-int8 | 1 | landed | 10.9 | 9.0 to 12.8 | 0.1 | 0.0 to 0.3 | 4 | 8 | 0 | acceptable | 214.9 * | 3741.3 | 1.053 | 25.5 * |
| mid-fp16-tp1 | fp16 | 1 | landed | 68.4 | 65.5 to 71.3 |  |  |  | 3 | 0 | reference | 41.3 | 1373.9 | 1.000 | 46.3 |
| mid-awq-int4-tp1 | awq-int4 | 1 | landed | 42.7 | 39.6 to 45.8 | -25.7 | -29.3 to -22.1 | 440 | 3 | 0 | not acceptable | 121.8 | 1689.9 | 1.230 | 35.3 |
| mid-gptq-int4-tp1 | gptq-int4 | 1 | landed | 36.5 | 33.6 to 39.5 | -31.9 | -35.6 to -28.1 | 559 | 1 | 0 | not acceptable | 123.6 | 1690.3 | 1.230 | 35.2 |
| mid-gptq-int8-tp1 | gptq-int8 | 1 | landed | 68.3 | 65.4 to 71.2 | -0.1 | -0.7 to 0.5 | 10 | 3 | 0 | acceptable | 97.5 | 1545.9 | 1.125 | 37.8 |
| large-fp16-tp2 | fp16 | 2 | landed | 45.3 | 42.2 to 48.4 |  |  |  | 0 | 0 | reference | 15.5 * | 684.4 * | 1.000 * | 87.9 * |
| large-awq-int4-tp1 | awq-int4 | 1 | landed | 54.0 | 50.9 to 57.0 | 8.7 | 6.5 to 11.0 | 178 | 2 | 0 | acceptable | 41.7 | 584.7 | 0.854 * | 100.3 |
| large-gptq-int4-tp1 | gptq-int4 | 1 | landed | 35.9 | 32.9 to 38.9 | -9.4 | -11.8 to -7.1 | 180 | 0 | 0 | not acceptable | 38.5 | 533.1 | 0.779 * | 110.0 |
| large-gptq-int8-tp1 | gptq-int8 | 1 | landed | 45.4 | 42.3 to 48.4 | 0.1 | -0.5 to 0.7 | 13 | 2 | 0 | acceptable | 26.1 | 462.8 | 0.676 * | 133.0 |

A * marks a speed number whose N3.1 cell (for x fp16, either of its two cells) did not pass N3.1's spread rule (its repeats spread more than 5%); the median is shown as measured, and the quality verdicts above do not depend on speed.

Note: small-fp16-tp1, the fp16 reference for Qwen/Qwen2.5-0.5B-Instruct, answers "maybe" to 990 of 1000 questions. The differences of that model's quantised rows mostly show which label each checkpoint answers by default, so they say little about quantisation itself.

## Noise floor (two greedy passes of each fp16)

| Configuration | Pass 2 minus pass 1 | CI | Changed answers |
| --- | --- | --- | --- |
| small-fp16-tp1 | 0.0 | 0.0 to 0.0 | 0 |
| mid-fp16-tp1 | -0.1 | -0.3 to 0.0 | 1 |
| large-fp16-tp2 | 0.0 | -0.3 to 0.3 | 2 |
