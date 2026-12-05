# N1.1: Harness on CPU

## Problem
Every later number (GPU runs, cost model, the scheduler's replay traces in gpu-cluster-scheduler) depends on a load generator whose timings are right and a results format that the other three repos can share. If the harness is first tested on a rented GPU, timing bugs cost money and look like engine behaviour.

## Scope
Delivers the `ibench` library, CPU only:
- `workload.py`: load and validate a versioned workload grid (YAML); seeded, deterministic prompt synthesis.
- `loadgen.py`: asyncio + httpx streaming client for an OpenAI-compatible endpoint; closed loop (fixed concurrency) and open loop (Poisson arrivals); per-request TTFT, inter-token latency, end-to-end time, tokens, ok/error.
- `mock_server.py`: OpenAI-compatible mock (`/v1/completions`, `/v1/chat/completions`, streaming, usage) with injected TTFT and inter-token delay; binds 127.0.0.1 by default.
- `schema.py`: the shared schemas (runs, requests, gpu_samples, quality, cost) with `schema_version`.
- `results.py`: raw run files → tidy parquet tables + `manifest.json`, schema-checked.
- `cli.py`: `ibench mock`, `ibench run`, `ibench build`.
- The v1 grid, shipped in the package (`ibench/workloads/v1.yaml`, `load_workload("v1")`; D-3).
- Tag `ibench` v0.1.0 for train-to-serve N5.1 and gpu-cluster-scheduler N2.1 (local tag; pushing needs the owner's go).

Does not deliver: GPU sampling against real hardware (`gpu.py` lands with N2.1), engine start/stop, cost, quality or the dashboard. No measured run: everything here runs against the mock, and every mock run says `simulated: true`.

## Design
- Tech Spec §1-3 fixes the shape: asyncio + httpx client, pandera schema checks, parquet tidy tables plus a manifest.
- Mock server on aiohttp. Timing tests run it in its own process (`ProcessMockServer`, D-3); simple behaviour tests run it in-process.
- TTFT is the time from sending the request to the first streamed chunk that carries text; inter-token latency is the gap between later text chunks. Token counts come from the server's `usage` (requested with `stream_options.include_usage`), falling back to the chunk count when the server sends none.
- A failed or timed-out request is recorded with `ok=false` and its error, never dropped, so error rates show up in results.
- Prompts are synthesised from a fixed word list with a seed derived from (grid seed, cell, index): the same grid always gives the same prompts on every machine.
- Timing and schema details: D-2, amended by D-3.
- Rejected alternative: real-engine smoke tests on CPU (vLLM CPU build). Slow, fragile in CI and adds nothing the mock does not test for timing.
