# Inference Bench PRD

Status: in build. Each capability is built node by node with Build Harness (see docs/graph/graph.md).

## Problem
Someone choosing how to serve an open-weights model has to make five calls without good public data at small scale:
- which engine to use
- what precision to run
- whether to split the model across GPUs
- which optimisations actually pay off
- what a million tokens costs at realistic utilisation.

Vendor benchmarks usually report peak throughput on top-end GPUs, without a cost model or a quality check next to the speed numbers.

## Users
- **Platform engineer / solutions architect:** wants a defensible serving recipe for a latency target and a budget.
- **Inference PM / operator:** wants a rate card that wins customers and keeps margin above a floor.

## Goals
1. **Benchmark two engines.** Serve 3 open-weights models (about 0.5B, 3B and 7B; Apache-2.0 or MIT licensed) on vLLM and SGLang with the same harness. Day 1: confirm both run on T4 (Turing). If SGLang does not, compare it on one rented L4 or A10 instead and say so.
2. **Sweep the levers.**
   - Load: concurrency 1 to 64.
   - Prompt and output lengths: a fixed, versioned grid (short chat, long-context RAG, long generation).
   - Precision: FP16 vs 8-bit vs 4-bit (AWQ / GPTQ). FP8 only on a rented GPU that supports it.
   - Prefix caching on vs off, on a shared-system-prompt workload.
   - Speculative decoding on vs off (a small draft model, or n-gram), on 1 model.
   - Tensor parallel: 1 GPU vs 2 GPUs (Kaggle 2x T4) for the 7B model.
3. **Check quality next to speed.** For each precision, score a fixed eval set with EvalKit, so a speed gain is never shown without its accuracy cost.
4. **Turn measurements into cost.** Cost per million input and output tokens at 30%, 60% and 90% utilisation, from the GPU hourly price actually paid or the public list price, with the source and date in the repo.
5. **Build a rate card and margin model.** Serverless (metered) and dedicated (per GPU-hour) offers, the blended margin at each utilisation level, the break-even utilisation for each, and a one-page rate-card memo.
6. **Compare with the market.** Put the rate card beside 2-3 public inference price lists, every price dated. No provider's internal cost is guessed.
7. **Optional, within the paid cap:** one TensorRT-LLM (or NIM) run of the 7B model on a rented GPU, for a third engine on the dashboard.

## Success thresholds (written in docs/prereg.md before the first run)
- Repeatability: the spread across 3 repeated runs of any configuration stays within 5% (prereg).
- The cost model predicts a held-out configuration's measured cost per million tokens within 15% (prereg).
- Every published speed number has a quality number next to it; 4-bit is labelled acceptable only if its EvalKit score is within 2 points of FP16 (prereg).
- If a threshold fails, the page says so.

## Scope
**Build**
- A benchmark harness: an async load generator, a versioned workload grid, per-request logging (time to first token, inter-token latency, tokens, GPU memory, GPU utilisation).
- Results as Parquet plus CSV, committed.
- A cost and margin calculator (a Python module plus a notebook).
- The dashboard (below).
- A rate-card memo and a "serving recipe" guide: which engine, precision and settings for which latency target.

**Cut (say so on the page)**
- Multi-node serving.
- Prefill-decode disaggregation as a running system: explained with a worked example from the measured prefill and decode times instead.
- Custom kernels.
- A production SLA.
- Real customer traffic: synthetic load only, labelled synthetic.

**Later**
- Feed the request traces into project 4's scheduler as its inference workload.
- A data-residency slice: one region-pinned endpoint with a hash-chained audit log, reusing Trusted Assay Pipeline's design.

## How it works
1. The load generator sends requests from the workload grid to an OpenAI-compatible endpoint (vLLM or SGLang).
2. A collector logs each request's metrics and samples GPU memory and utilisation (nvidia-smi / NVML) every second.
3. A results builder joins the runs into tidy tables.
4. The cost model joins those tables with GPU prices to produce cost curves, the rate card and break-even points.
5. The dashboard builder renders static pages from the tables.

Stack: Python, vLLM, SGLang, asyncio/httpx load generator, pandas, Parquet, EvalKit, Plotly for the static dashboard, GitHub Actions to rebuild the pages.

## Dashboard
A static site on GitHub Pages:
- **Engine comparison:** throughput vs time to first token (p50, p95) as load rises, per model and engine.
- **Lever impact:** the before-and-after effect of each lever (precision, prefix caching, speculative decoding, 1 vs 2 GPUs), with the quality score beside it.
- **Cost explorer:** a utilisation slider; cost per million tokens and margin at the proposed rate card.
- **Market view:** the rate card against dated public prices, plotted on price vs latency.
- **Raw data:** every chart links to its results file and the exact command that produced it.

## Evals
- Every published number traces to a results file in the repo.
- A seeded rerun reproduces the tables within the 5% prereg spread.
- Sanity checks: throughput rises with load until latency breaks the target; cost per token falls with utilisation; the 2-GPU run's speed-up is reported against the ideal 2x.
- Quality: the EvalKit score per precision.

## Metrics on the page
Time to first token (p50, p95), inter-token latency, output tokens per second, requests per second at a latency target, GPU memory, cost per million tokens at 30/60/90% utilisation, break-even utilisation, margin at the rate card, and the speed-up from each lever.

## Open source
Repo: biplob819/inference-bench (Apache-2.0). Includes `make bench MODEL=... ENGINE=...` to reproduce a run on Kaggle or any single-GPU box, the workload grid as a versioned file, the model-licence table and docs/compute-log.md.

## Compute
Kaggle 2x T4 for almost everything. Up to $15 of rented time (an L4 or H100 for 1-2 hours) for FP8, an SGLang fallback if T4 is unsupported, and the optional TensorRT-LLM run.
