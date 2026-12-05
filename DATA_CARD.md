# Data card

Licences checked against each source page on 2026-12-05, before any download. Weights are never committed.

## Datasets
| Name | Source URL | Licence | Date pulled | Filtering |
| --- | --- | --- | --- | --- |
| ibench workload grid v1 (synthetic prompts, seeded) | https://github.com/biplob819/inference-bench/blob/main/src/ibench/workloads/v1.yaml | Apache-2.0 (this repo) | generated, not pulled | none |

## Models
| Model | Source | Licence | Weights redistributed? |
| --- | --- | --- | --- |
| Qwen/Qwen2.5-0.5B-Instruct (+ -AWQ, -GPTQ-Int4, -GPTQ-Int8) | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct | Apache-2.0 | No |
| Qwen/Qwen3-4B (+ -AWQ) | https://huggingface.co/Qwen/Qwen3-4B | Apache-2.0 | No |
| Qwen/Qwen2.5-7B-Instruct (+ -AWQ, -GPTQ-Int4, -GPTQ-Int8) | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Apache-2.0 | No. FP16 needs TP=2 on 2x T4 (about 15 GB of weights) |

## Excluded
- Qwen2.5-3B(-Instruct): Qwen Research Licence, non-commercial, which fails the PRD's Apache-2.0/MIT rule.
