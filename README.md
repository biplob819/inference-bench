# Inference Bench

Benchmark open-weights LLM serving (vLLM vs SGLang) on small GPUs, with quality checks next to every speed number and a cost model that turns measurements into cost per million tokens and a rate card.

**Status:** in build. Built node by node with [Build Harness](https://github.com/biplob819/build-harness); progress is in [docs/graph/graph.md](docs/graph/graph.md). Results, the dashboard and the walkthrough appear here as each node ships. No numbers are published until they come from committed results.

- [PRD](Inference%20Bench%20PRD.md)
- [Tech Spec](Inference%20Bench%20Tech%20Spec.md)
- [Pre-registered thresholds](docs/prereg.md)
- Dashboard (once live): https://biplob819.github.io/inference-bench/

Small-scale and hands-on by design: single node, one or two small GPUs, synthetic load. Anything simulated is labelled simulated.

Licence: Apache-2.0.
