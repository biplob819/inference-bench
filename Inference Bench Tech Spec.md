# Inference Bench Tech Spec

Companion to the Inference Bench & Economics PRD. Repo: biplob819/inference-bench. Package: `ibench` (also the shared library the other three repos pin).

## 1. Architecture

```
workload grid (YAML) ──► loadgen (async) ──► OpenAI-compatible endpoint (vLLM | SGLang | TRT-LLM/NIM)
                              │                         │
                              ▼                         ▼
                      requests.jsonl            gpu sampler (NVML, 1 Hz) ──► gpu.jsonl
                              └──────────────┬──────────┘
                                             ▼
                              results builder ──► results/tidy/*.parquet + manifest.json
                                             │
                     ┌───────────────────────┼─────────────────────────┐
                     ▼                       ▼                         ▼
              EvalKit quality run     cost model + rate card     site builder ──► site/ (Pages)
```

Everything after the endpoint is CPU-only, so analysis and the dashboard rebuild on a laptop or in CI from committed results.

## 2. Repo layout
```
src/ibench/
  workload.py      # load + validate the workload grid; deterministic prompt synthesis (seeded)
  loadgen.py       # asyncio + httpx client, streaming, open-loop (Poisson) and closed-loop (fixed concurrency)
  gpu.py           # NVML sampler thread; nvidia-smi fallback
  server.py        # start/stop vLLM or SGLang with a config; health check; records engine version
  results.py       # raw → tidy tables, manifest, schema checks (pandera)
  cost.py          # cost per million tokens, utilisation curves, break-even, rate card
  quality.py       # thin wrapper calling EvalKit on a fixed eval set per precision
  site.py          # build the static dashboard (Plotly + small vanilla JS filters)
  cli.py           # `ibench run|build|cost|site|eval`
configs/
  workloads/v1.yaml        # prompt/output length grid, concurrency levels, request counts
  models.yaml              # model IDs, sizes, licences, quantised variants
  engines/{vllm,sglang}.yaml
  prices/2026-12.yaml      # GPU hourly prices and market price lists, each with source URL + date
notebooks/kaggle/          # thin notebooks: pip install the repo, run `make bench`, save results as Kaggle output
results/{raw,tidy}/, results/manifest.json
site/                      # generated; not edited by hand
tests/
```

## 3. Data schemas (shared by all four repos; versioned as `schema_version`)
- **runs**: run_id, project, started_at, git_sha, provider, gpu_name, gpu_count, driver, cuda, engine, engine_version, model, precision, tp_size, features (prefix_cache, spec_decode), workload_id, concurrency, seed, config_hash.
- **requests**: run_id, req_id, prompt_tokens, output_tokens, ttft_ms, itl_ms_mean, itl_ms_p95, e2e_ms, ok, error.
- **gpu_samples**: run_id, t_s, gpu_idx, util_pct, mem_used_mb, power_w.
- **quality**: run_id or (model, precision), eval_set, metric, score, ci_low, ci_high, evalkit_version.
- **cost**: model, engine, precision, hardware, utilisation, cost_per_m_input, cost_per_m_output, price_source, price_date.

## 4. CLI and Make targets
- `make bench MODEL=qwen2.5-3b ENGINE=vllm PRECISION=fp16 TP=1 WORKLOAD=v1`: starts the server, warms up, runs the grid 3 times, writes raw results.
- `make build`: raw → tidy, schema check, manifest update.
- `make eval`: EvalKit quality per (model, precision).
- `make cost`: cost curves and rate card (`results/tidy/cost.parquet`, `docs/rate-card.md`).
- `make site`: dashboard to `site/`.
- `make all-local`: build + cost + site from committed results (no GPU).

## 5. Measurement method
- Warm-up: 20 requests discarded per configuration.
- Closed-loop sweeps at concurrency 1, 2, 4, 8, 16, 32, 64; an open-loop Poisson run at 3 arrival rates for the latency-at-load curve.
- 3 repeats per configuration; report the median and the spread. A configuration whose spread exceeds the prereg threshold is flagged on the dashboard.
- Token counts from the server's usage fields, cross-checked with the tokenizer.
- Prefix caching: a workload where every request shares a long system prompt.
- Speculative decoding: n-gram, and a small draft model if memory allows, on one model only.

## 6. Cost model
cost_per_token = gpu_hourly_price × gpu_count / (tokens_per_second_at_target_latency × 3600 × utilisation). gpu_count is `runs.gpu_count`: the GPUs the run used (from CUDA_VISIBLE_DEVICES and the tensor-parallel size), never the GPUs on the host, which are `runs.host_gpu_count` (D-7.4). A TP=1 run on a 2x T4 Kaggle host is priced as one T4. Input and output priced separately using measured prefill vs decode time. The rate card adds the target margin; break-even utilisation is where price equals cost. All prices live in configs/prices with a source and a date.

## 7. Dashboard
Static pages: Overview, Engines, Levers, Quality vs speed, Cost explorer (utilisation slider in JS), Market, Raw data. Data is embedded as JSON per page (no fetch from other hosts). Every chart has a "data" link to its tidy file and the run IDs behind it.

## 8. Tests and CI
- Unit: workload synthesis is deterministic; cost maths against hand-worked examples; schema checks reject bad rows.
- Integration (CPU): loadgen against a mock OpenAI-compatible server with known delays reproduces the injected TTFT within 5 ms.
- Site: builds from fixture results; every chart links to an existing file.
- portfolio.yml shape test.
- CI: ruff, pytest, `make all-local`, deploy site/ to Pages on main.

## 9. Milestones (each ends with tests green and a changelog line)
- **M0 Scaffold:** repo, licence, CI, docs skeleton, prereg.md with thresholds filled by Biplob. *Accept:* CI green, prereg committed before any measured run.
- **M1 Harness on CPU:** loadgen + mock server + results builder + schema. *Accept:* integration test passes.
- **M2 First GPU run:** vLLM, 1 model, FP16, Kaggle T4. *Accept:* 3 repeats judged against the prereg spread threshold, results committed and published pass or fail; after the first run's FAIL, the owner chose a rerun with one untimed warm-up pass per level (D-8), and M2 closes on the second run, published pass or fail.
- **M3 Full vLLM sweep:** 3 models × precisions × concurrency; TP=2 on 2x T4; prefix caching; spec decoding. *Accept:* all configs in tidy tables.
- **M4 SGLang:** same grid (T4, or a rented L4 if unsupported; logged in compute-log). *Accept:* engine comparison complete.
- **M5 Quality + cost:** EvalKit per precision; cost model; held-out cost prediction check. *Accept:* prereg cost threshold evaluated, pass or fail published.
- **M6 Dashboard + docs:** site live on Pages; rate-card memo; serving-recipe guide; README; walkthrough GIF; diagrams. *Accept:* every published number links to a results file.
- **M7 Optional:** TensorRT-LLM/NIM run on rented GPU within the $15 cap.

## 10. Risks
- SGLang or a quantisation kernel unsupported on T4 → fallback to a rented L4, logged.
- Kaggle session limits (9–12 h, 30 h/week) → each sweep chunked into resumable runs keyed by config hash.
- Noisy shared GPUs → repeats and spread flags; never report a single run.
