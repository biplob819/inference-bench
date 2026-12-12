# N5.2 tasks

1. [done 2026-12-12] Spec, criteria, tasks, RUN-STATE; OD-1 to OD-13 open with options and a recommendation each. `node_start.py N5.2` says DO NOT START (N4.1 building), so IB-06 stays not-started.
2. [done 2026-12-12] [owner] Answer OD-1 to OD-13: "Accept all 13 (Recommended)", every option a (D-22).
3. [builder, after node_start says GO and 2] Tests first, then `ibench.cost`: the formula, the input/output split, break-even and margin, the operating point, the prediction and the held-out check, each against hand-worked examples; the price file and its refusal test; the `cost` table.
4. [builder, after 2] Prices: read and date the chosen price lists (OD-1, OD-2, OD-11); configs/prices/2026-12.yaml.
5. [done 2026-12-12, committed locally; review and push before s8 is opened] Prereg amendment 5 from the owner's answers, before the held-out measurement lands (OD-6 a) or the check is computed.
6. [builder] `ibench cost`: cost.parquet, the rate card, docs/rate-card.md, the held-out check published pass or fail; break check; gates; converge.
7. [review] Fresh verifier.
