# N5.2: Cost model and rate card

## Problem
The PRD's goals 4 and 5 turn the measurements into money: cost per million input and output tokens at 30%, 60% and
90% utilisation, from a dated GPU hourly price; a rate card with a serverless (metered) and a dedicated (per GPU-hour)
offer, the margin at each utilisation level and the break-even utilisation of each; and the market comparison of goal 6.
The base prereg already holds the owner's threshold for it: "The cost model predicts a held-out configuration's
measured cost per million tokens within 15%." Everything else this node needs is an open owner decision below.

## Status
Not started. `python3 harness/node_start.py N5.2` says DO NOT START while N4.1 (a dependency) is building, so IB-06
stays not-started and no code is written until it says GO. This spec, its criteria and tasks are written now (node_start
checks for them) so the owner can answer the decisions below in parallel with N4.1's sweep. No measured run is involved:
this node reads committed results only, and needs no GPU. The owner answered OD-1 to OD-13 on 2026-12-12 (D-22:
"Accept all 13 (Recommended)", every option a), and the held-out check is pre-registered as amendment 5 of
docs/prereg.md, written before any result of N4.1's session s8 was opened.

## What is decided already (not open)
- **The formula** (Tech Spec section 6): cost per token = GPU hourly price x gpu_count / (tokens per second at the
  target latency x 3600 x utilisation). gpu_count is the GPUs the run used (`runs.gpu_count`), never the host's: a
  TP 1 run on Kaggle's 2x T4 host is priced as one T4, a TP 2 run as two. Input and output tokens are priced
  separately, from measured prefill and decode time; the method is OD-5.
- **Utilisation levels**: 30%, 60% and 90% (PRD goal 4).
- **Offers**: serverless (metered, per million tokens) and dedicated (per GPU-hour) (PRD goal 5).
- **The held-out threshold**: predicted cost within 15% of measured cost for a held-out configuration (base prereg).
  What is held out, how it is predicted and what "measured cost" is are OD-6, OD-7 and OD-8.
- **Prices**: every price in configs/prices/<yyyy-mm>.yaml with its source URL and the date it was read (Tech Spec);
  no provider's internal cost is guessed (PRD goal 6).
- **Output table**: the shared `cost` schema (ibench.schema.COST: model, engine, precision, hardware, utilisation,
  cost_per_m_input, cost_per_m_output, price_source, price_date).

## Definitions (fixed by the formula; no choice in them)
- **Serverless break-even utilisation**: the utilisation at which the metered price per million tokens equals the cost
  per million tokens: cost(u) = k / u, so break-even u* = k / price, where k is the cost at 100% utilisation.
- **Serverless margin at utilisation u**: (price - cost(u)) / price.
- **Dedicated offer**: a GPU-hour sold at a set price; its margin to the provider does not depend on utilisation. Its
  break-even, from the customer's side, is the utilisation above which a dedicated GPU-hour costs less per million
  tokens than the serverless price.

## What comes from N3.1 alone, and what needs N4.1
- **From N3.1 alone** (green, results/n31-*): vLLM 0.34 cost per million tokens for every block at every utilisation
  level; break-even and margin for vLLM; a rate card built on vLLM; the market comparison; a held-out check under
  OD-6 (b) or (c).
- **Needs N4.1** (building; s1-s5 and s7 landed, s6 running, s8 queued): SGLang's cost for the same blocks, the engine
  comparison in cost, a rate card that can pick either engine (OD-13), and the held-out check under OD-6 (a), which
  holds out a block of N4.1's last session.
- **Needs N5.1** (green): the quality verdict that keeps a precision out of the rate card (OD-13).

## Owner decisions (answered 2026-12-12: every option a)
The owner's answer, recorded in docs/decisions.md as D-22: "Accept all 13 (Recommended)". Each OD below takes its
option (a): OD-1 Google Cloud's on-demand T4 price, one named region, dated; OD-2 the GPU plus the smallest machine
that hosts it; OD-3 the highest concurrency whose p95 time to first token stays within the target; OD-4 a 2 second
target; OD-5 input and output priced by measured prefill and decode time; OD-6 a held-out SGLang block of N4.1's
session s8, named before s8 runs (amendment 5 was committed while s8 was still queued); OD-7 measured cost from that block's own measured tokens per second; OD-8 the
nearest measured neighbour times a ratio measured on other pairs; OD-9 the serverless price at the market median, the
margin shown; OD-10 the dedicated price at the hourly price plus the same target margin; OD-11 three serverless
providers' lists for similar-size open models, dated; OD-12 the T4 only; OD-13 per model, the cheapest configuration
whose quality verdict is reference or acceptable, from either engine. The values OD-6 to OD-8 leave to name (the
held-out block, the neighbour, the ratio and its pairs, the region) are named in prereg amendment 5; D-22 lists them
as builder calls. The questions as they were put to the owner follow, unchanged.

- **OD-1 GPU price source.** Which public price list sets the T4's hourly price? Kaggle's price is zero, so it cannot.
  (a) **Recommended**: Google Cloud's published on-demand price for an NVIDIA T4, in one named region, read and dated,
  because Google prices the GPU separately from the machine it is attached to, so one and two T4s scale exactly.
  Trade-off: the machine price is a second choice (OD-2), and list prices change. (b) AWS's on-demand price for the
  g4dn.xlarge instance (one T4 with its machine), read and dated. Trade-off: one price covers GPU and machine, but AWS
  has no two-T4 instance, so a TP 2 price must be derived. (c) A GPU marketplace's dated median T4 price. Trade-off:
  closest to the cheapest real price, but it moves daily and is not a list price.
- **OD-2 What the hourly price covers.** (a) **Recommended**: the GPU plus the smallest machine that can host it (the
  cost of actually running it), because a serverless provider pays for both. Trade-off: the machine size is a choice,
  stated beside the price. (b) The GPU alone. Trade-off: lower and simpler, but leaves out a real cost. (c) GPU,
  machine, disk and network egress. Trade-off: most complete, but disk and egress depend on traffic we do not model.
- **OD-3 Operating point.** At which load is "tokens per second" read for the cost? (a) **Recommended**: for each
  configuration, the highest measured concurrency (1, 4, 16 or 64) whose p95 time to first token stays within a
  latency target (OD-4), because that is the Tech Spec's "tokens per second at the target latency". Trade-off: it
  needs a target, and a strict one pushes slow configurations down to low concurrency. (b) One fixed concurrency for
  every configuration, for example 16. Trade-off: simple and comparable, but ignores latency. (c) The highest
  throughput measured (concurrency 64). Trade-off: the lowest cost, but its waits run to seconds (N4.1 s4: a 33 s
  median time to first token), which no service would sell.
- **OD-4 Latency target** (if OD-3 is a). What p95 time to first token must the operating point keep? (a)
  **Recommended**: 2 seconds, because in N3.1 every short-cell block then reaches concurrency 16 or 64 (13 of 13),
  so the target bites without starving any configuration. (b) 1 second. Trade-off: tighter; three 7B blocks drop to
  concurrency 4. (c) 5 seconds. Trade-off: looser; ten of 13 blocks reach 64, close to OD-3 (c).
- **OD-5 Input and output split.** How is a GPU-hour divided between input and output tokens? (a) **Recommended**: by
  measured time: each request's time to first token (prefill) prices its input tokens and the rest of the request
  (decode) its output tokens, summed over the run, because the Tech Spec asks for measured prefill and decode time.
  Trade-off: in batched serving prefill and decode overlap, so the split is an approximation, stated as such. (b) One
  blended price per token, input and output alike. Trade-off: simplest, but market lists price them apart. (c) Output
  priced from decode time, input at a fixed fraction of it (for example a quarter). Trade-off: easy to set beside
  market prices, but the fraction is assumed, not measured.
- **OD-6 Held-out configuration.** Which configuration does the cost model predict without seeing its measurement? (a)
  **Recommended**: one SGLang block of N4.1's last session (s8, not yet run, for example the 1.5B AWQ block), named in
  the prereg before s8 runs, because it is the only measurement still unseen, so the 15% check is a blind test.
  Trade-off: the owner must answer before s8 runs; SGLang's AWQ has been irregular (5x vLLM's time on the 7B), so the
  check may fail. (b) A vLLM block of N3.1 named by a fixed rule (for example the 1.5B AWQ block), predicted from the
  other N3.1 blocks. Trade-off: no time pressure, but its result is already public, so the test is not blind. (c)
  Every block in turn (leave one out), judged on the median error. Trade-off: uses all the data, but the prereg line
  speaks of one held-out configuration, so this widens it.
- **OD-7 What "measured cost" means.** (a) **Recommended**: the cost computed from the held-out block's own measured
  tokens per second at the same operating point, price and utilisation, because then measured and predicted differ
  only by the throughput prediction. Trade-off: it leaves out engine start-up and warm-ups. (b) The block's real
  spend: its session GPU time (fetch, start, warm-ups, runs) x price / the tokens it produced. Trade-off: the money
  actually spent, but dominated by start-up and warm-ups that a running service does not pay per token.
- **OD-8 How the prediction is made.** (a) **Recommended**: from the nearest measured neighbour: the held-out
  block's tokens per second = a measured neighbour's (same model and engine, or same block on the other engine) x a
  ratio measured on other pairs, because it uses only landed numbers and is easy to check by hand. Trade-off: the
  answer depends on which neighbour and ratio, so both are named in the prereg. (b) A fitted curve of tokens per second
  against model size and bytes per weight, per engine. Trade-off: smoother, but three model sizes are few points and
  easy to overfit.
- **OD-9 Serverless rate card.** How is the metered price set? (a) **Recommended**: at the median of the market price
  lists (OD-11) for a comparable model, with the margin that leaves shown at each utilisation, because it shows
  whether a T4 can compete at all without assuming a margin. Trade-off: the margin can be negative. (b) Cost at 60%
  utilisation plus a target gross margin the owner sets (for example 30%, 50% or 70%). Trade-off: guarantees a margin,
  but may price far above the market. (c) Cost at 30% utilisation plus a target margin. Trade-off: safe at low load,
  the highest price.
- **OD-10 Dedicated rate card.** How is the per-GPU-hour price set? (a) **Recommended**: the hourly price (OD-1, OD-2)
  plus the same target margin as the serverless offer, because the two offers then differ only in who carries the
  utilisation risk. Trade-off: needs a target margin even if OD-9 is a. (b) At a dated public dedicated price for the
  same GPU. Trade-off: market-anchored, but few providers still list T4s.
- **OD-11 Market price lists.** Which public inference price lists go beside the rate card? (a) **Recommended**: three
  serverless providers that list per-million-token prices for open models of the same sizes (a 7-8B model, and
  1-2B-class models where listed), each read and dated, because the comparison is then like for like. Trade-off: few
  providers list models as small as 0.5B or 1.5B. (b) The same providers' cheapest listed models, whatever the size.
  Trade-off: always available, but not comparable models.
- **OD-12 GPUs beyond the T4.** (a) **Recommended**: the T4 only, because every number is then measured. Trade-off:
  the T4 is old, so the market comparison may look poor. (b) The T4 plus an L4 row labelled "extrapolation, not
  measured", from the L4's dated price and a stated speed ratio. Trade-off: shows what a newer GPU might change, but it
  is not measured and could mislead.
- **OD-13 Which configurations enter the rate card.** (a) **Recommended**: for each model, the cheapest
  configuration at the operating point whose quality verdict (N5.1) is reference or acceptable, from either engine,
  because a precision that failed the quality rule is never sold. Trade-off: needs N4.1 for the engine choice. (b)
  Every configuration, each with its quality verdict beside it. Trade-off: the full picture, but a table rather than an
  offer.

## Design (after the owner's answers)
- `ibench.cost`: pure functions for the formula, the input/output split (OD-5), break-even and margin, the operating
  point (OD-3, OD-4), the prediction (OD-8) and the held-out check (OD-6, OD-7); every one tested against hand-worked
  examples (Tech Spec section 8).
- configs/prices/<yyyy-mm>.yaml: each price with source URL, region, what it covers (OD-2) and the date read; a test
  refuses a price without a source or date.
- `ibench cost` writes results/tidy/cost.parquet (the shared `cost` schema), the rate card and docs/rate-card.md;
  every number traces to a results file and a price entry.
- Prereg: amendment 5 (the held-out check: block, operating point, prediction, measured cost, price source, 15%)
  written from the owner's answers on 2026-12-12, before any s8 result was opened; the 15% threshold is the base
  prereg's. The cost code must reproduce the predicted tokens per second amendment 5 records.

## Does not deliver
A measured run (none is needed), an internal cost of any provider, a GPU other than the T4 unless OD-12 (b), the
dashboard (N6.1).
