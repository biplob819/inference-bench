# N5.2 run state

**Now:** not started (2026-12-12). `python3 harness/node_start.py N5.2` says DO NOT START: its dependency N4.1 is
building. Spec, criteria and tasks are written so the owner can answer OD-1 to OD-13 (spec.md) in parallel with
N4.1's sweep; no code is written until node_start says GO. IB-06 is not-started. No GPU is needed for this node.

## History
- 2026-12-12: spec, criteria, tasks and this file written from the PRD (goals 4 to 6), the Tech Spec (sections 3, 4,
  6, 8, 9) and the base prereg's cost line. `node_start.py N5.2` (without --mark-building): DO NOT START, N4.1 is
  building, so IB-06 stays not-started. The latency-target options (OD-4) are grounded in N3.1's committed p95 time
  to first token for the 13 short-cell blocks without prefix caching or speculative decoding: at 1 s the highest
  qualifying concurrency is 4 for 3 blocks, 16 for 6, 64 for 4; at 2 s, 16 for 5 and 64 for 8; at 5 s, 16 for 3 and
  64 for 10.
