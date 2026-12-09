# Build graph

Source of truth for build-node dependencies. A node may start only when every node in its `Depends on` cell is green (all its rows in `catalog.tsv` are green). No cycles.

| Node | Title | Depends on | Verified by | Deliverable |
| --- | --- | --- | --- | --- |
| **W0.1** | Repository, harness and prereg | — | node_converge + verifier | Repo, CI, harness self-tests, LICENSE, PRD, Tech Spec, docs/prereg.md with thresholds filled by the owner |
| **N1.1** | Harness on CPU | W0.1 | node_converge + verifier | Workload grid, async load generator, mock OpenAI-compatible server, results schema and builder (`ibench` v0.1 tag for the other repos) |
| **N2.1** | First GPU run | N1.1 | node_converge + verifier | vLLM, one model, FP16, Kaggle T4, 3 repeats judged against the prereg spread; closes on the second run (one untimed warm-up pass per level, D-8), published pass or fail |
| **N3.1** | Full vLLM sweep | N2.1 | node_converge + verifier | 3 models x precisions x concurrency; tensor parallel on 2x T4; prefix caching; speculative decoding |
| **N4.1** | SGLang comparison | N2.1 | node_converge + verifier | Same grid on SGLang (T4, or a rented L4 if unsupported, logged) |
| **N5.1** | Quality next to speed | N3.1 | node_converge + verifier | EvalKit score per precision |
| **N5.2** | Cost model and rate card | N3.1, N4.1 | node_converge + verifier | Cost per million tokens at 30/60/90% utilisation, break-even, rate card, held-out cost check |
| **N6.1** | Dashboard and docs | N5.1, N5.2 | node_converge + verifier | Pages dashboard, rate-card memo, serving-recipe guide, README, walkthrough GIF, diagrams, portfolio.yml |
| **N7.1** | Optional third engine | N3.1 | node_converge + verifier | TensorRT-LLM or NIM run on a rented GPU within the paid cap |

