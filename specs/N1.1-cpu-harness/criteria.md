# N1.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- IB-01: Against the mock server with injected delays, the load generator reproduces the injected TTFT within 5 ms (median, Tech Spec §8) and the injected inter-token latency within 5 ms; closed loop never exceeds the requested concurrency; open loop sends Poisson arrivals at the requested rate (seeded); the same grid and seed give identical prompts; the schema rejects bad rows (missing column, wrong type, negative latency, unknown schema_version); raw → tidy build writes parquet tables and a manifest whose row counts and hashes match; mock-server runs are marked `simulated: true`; failed and timed-out requests are recorded with ok=false, not dropped; the mock binds 127.0.0.1 unless told otherwise.
