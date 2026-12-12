# N5.2 run state

**Now:** not started (2026-12-12). `python3 harness/node_start.py N5.2` says DO NOT START: its dependency N4.1 is
building. Spec, criteria and tasks are written so the owner can answer OD-1 to OD-13 (spec.md) in parallel with
N4.1's sweep; no code is written until node_start says GO. IB-06 is not-started. No GPU is needed for this node.
The owner answered OD-1 to OD-13 (D-22, every option a); prereg amendment 5 fixes the held-out check before s8 is
seen. s8's output must not be opened, unzipped or landed until amendment 5 is reviewed and pushed.

## History
- 2026-12-12: spec, criteria, tasks and this file written from the PRD (goals 4 to 6), the Tech Spec (sections 3, 4,
  6, 8, 9) and the base prereg's cost line. `node_start.py N5.2` (without --mark-building): DO NOT START, N4.1 is
  building, so IB-06 stays not-started. The latency-target options (OD-4) are grounded in N3.1's committed p95 time
  to first token for the 13 short-cell blocks without prefix caching or speculative decoding: at 1 s the highest
  qualifying concurrency is 4 for 3 blocks, 16 for 6, 64 for 4; at 2 s, 16 for 5 and 64 for 8; at 5 s, 16 for 3 and
  64 for 10.
- 2026-12-12: the owner's answer "Accept all 13 (Recommended)" recorded as D-22; prereg amendment 5 appended
  (held-out block mid-awq-int4-tp1-short of s8, read from src/ibench/sweeps/n41.yaml `kaggle.sessions`; neighbour,
  ratio pairs, operating point, measured cost, price source and region us-central1). Nothing from s8 was read: no
  results/n41-s8 exists here and no s8 output was opened. The prediction uses results/n31-s1, results/n31-s5 and
  results/n41-s2 through the committed reports.
