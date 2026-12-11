# Data card

Licences checked against each source page on 2026-12-05, before any download. Weights are never committed.

## Datasets
| Name | Source URL | Licence | Date pulled | Filtering |
| --- | --- | --- | --- | --- |
| ibench workload grid v1 (synthetic prompts, seeded) | https://github.com/biplob819/inference-bench/blob/main/src/ibench/workloads/v1.yaml | Apache-2.0 (this repo) | generated, not pulled | none |
| PubMedQA PQA-L (1,000 expert-labelled yes/no/maybe questions with abstracts; N5.1 quality eval) | https://huggingface.co/datasets/qiaojin/PubMedQA (config pqa_labeled; source https://github.com/pubmedqa/pubmedqa) | MIT (dataset card `license:mit`, dataset sha 9001f2853fb8, and the GitHub repo's LICENSE, both read 2026-12-11, before any download for a run) | downloaded in each Kaggle session and on the landing machine by EvalKit 0.4.1's loader, never committed | EvalKit's reduction to pubid, question, context sentences and final_decision (the conclusion, `long_answer`, is dropped); refused unless its canonical JSON is sha256 2f5f7fa1355bf5e577e29eb150dd9802687c193a24e48cbc21387e7d0a244911; all 1,000 or EvalKit's label-stratified sample (N5.1 OD-2) |

## Models
| Model | Source | Licence | Weights redistributed? |
| --- | --- | --- | --- |
| Qwen/Qwen2.5-0.5B-Instruct (+ -AWQ, -GPTQ-Int4, -GPTQ-Int8) | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct | Apache-2.0 | No |
| Qwen/Qwen2.5-1.5B-Instruct (+ -AWQ, -GPTQ-Int4, -GPTQ-Int8) | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | Apache-2.0 | No. N3.1 mid model (OD-1, D-10); licence read from the Hugging Face API on 2026-12-09 |
| microsoft/Phi-3.5-mini-instruct | https://huggingface.co/microsoft/Phi-3.5-mini-instruct | MIT | No. N3.1 candidate (OD-1), not chosen (D-10); no official quantised checkpoints; licence read on 2026-12-09 |
| Qwen/Qwen3-4B (+ -AWQ) | https://huggingface.co/Qwen/Qwen3-4B | Apache-2.0 | No. N3.1 candidate (OD-1), not chosen (D-10) |
| Qwen/Qwen2.5-7B-Instruct (+ -AWQ, -GPTQ-Int4, -GPTQ-Int8) | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Apache-2.0 | No. N3.1 large model (OD-1, D-10). FP16 needs TP=2 on 2x T4 (about 15 GB of weights) |

## Tools
| Tool | Source | Licence | Pinned |
| --- | --- | --- | --- |
| EvalKit (`evalkit-harness`), the N5.1 quality scorer | https://github.com/biplob819/evalkit | MIT | `evalkit-harness[openai]==0.4.1` (PyPI, git tag v0.4.1, commit b4be5a5), ibench's optional extra `quality` |

## Excluded
- Qwen2.5-3B(-Instruct) and its AWQ and GPTQ checkpoints: Qwen Research Licence, non-commercial, which fails the PRD's Apache-2.0/MIT rule (rechecked for N3.1 on 2026-12-09).
- Third-party Phi-3.5-mini quantisations (thesven/...-awq, ...-GPTQ-4bit): no licence tag on the model page (2026-12-09).
