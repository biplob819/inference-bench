# Decisions

<!-- One entry per decision, newest last. Read the last entry for the next number; never reuse one. -->

## D-1: Use Build Harness for this repository

**Date:** 2026-12-05 · **Decided by:** owner

**Context:** Agents repeat mistakes and drift without gates and memory.
**Decision:** Build node by node behind `node_start.py` and `node_converge.py`; record decisions here and lessons in `docs/lessons.md`.
**Strongest argument against:** The ceremony slows the first week.
**Why it loses:** Each gate is written once and then runs for free on every node.
**Reopen if:** The gates cost more time than the defects they catch.

## Owner-written decisions

The owner writes these entries himself, in his own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why these models, engines and GPUs
- [ ] what makes time to first token vs throughput trade off as load rises
- [ ] what prefix caching and speculative decoding buy, and when they don't help
- [ ] what quantisation trades away, with the measured quality cost
- [ ] why splitting a model across 2 GPUs falls short of a 2x speed-up
- [ ] what prefill-decode disaggregation would change, using the measured numbers
- [ ] how utilisation drives cost, and where the rate card loses money
- [ ] what he would change at 100x scale.
