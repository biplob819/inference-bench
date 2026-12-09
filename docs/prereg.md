# Pre-registration

Written and committed before the first measured run. Values are filled by the owner; the build does not start measured runs until every threshold below is a number.

- Repeatability: the spread across 3 repeated runs of any configuration stays within 5%.
- The cost model predicts a held-out configuration's measured cost per million tokens within 15%.
- Every published speed number has a quality number next to it; 4-bit is labelled acceptable only if its EvalKit score is within 2 points (0-100 EvalKit score) of FP16.
- If a threshold fails, the page says so.

Committed on: 2026-12-05 · git SHA of this commit is the prereg reference.

## Amendment 1: the N2.1 rerun's shape

Written and committed on 2026-12-09, before the N2.1 rerun and after the first run (tag v0.2.1) failed the repeatability threshold. It is the owner's decision, recorded in docs/decisions.md as D-8. No threshold above changes: the spread across 3 repeated runs of any configuration stays within 5%, with the spread defined as in D-4 and D-6.

- Before each concurrency level's 3 timed repeats, one untimed warm-up pass runs at that level, with the same request count (64, after the same 20 warm-up requests) and the same prompt set as a timed repeat.
- A warm-up pass is recorded as warm-up: under `results/.../warmup/`, with `warmup_pass` true and repeat -1 in its run.json. It is never scored and never part of the spread; it is published and counted.
- Everything else is the first run's shape: vLLM, Qwen2.5-0.5B-Instruct at the pinned revision, FP16, one Kaggle T4, TP=1, the short cell, closed loop at concurrency 1, 4 and 16, 3 timed repeats.
- Both runs are published, pass or fail. The first run's FAIL stays published. N2.1 closes on the second run, published pass or fail.

The Kaggle notebook pins this file's sha256 and refuses to run under any other prereg.
