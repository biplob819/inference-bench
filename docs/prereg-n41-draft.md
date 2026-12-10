# DRAFT, not the prereg: amendment 3 for N4.1, every slot OWNER TO SET

The owner answered OD-1 to OD-12 on 2026-12-10 ("Accept all (Recommended)", D-16). As OD-2 says, the slots below are
written from those answers and the start check's result after the check lands (notebooks/kaggle/n41/); until then
this stays a draft and every measured SGLang run is refused.

This draft lives outside docs/prereg.md, so the prereg that N2.1 and N3.1 ran under, and its sha256 pinned by tag
v0.3.0, stay as they are. Once the owner answers OD-1 to OD-12 (specs/N4.1-sglang-comparison/spec.md), the builder
writes the section below into docs/prereg.md from the N4.1 plan, slot by slot, commits it before any N4.1 measured
run and removes this draft. Until then `ibench bench --engine sglang` refuses every measured run. The prereg's
thresholds stay unchanged: the spread across 3 repeated runs of any configuration stays within 5%, with the spread
defined as in D-4 and D-6. Results are published pass or fail.

## Amendment 3: the N4.1 SGLang comparison

- **Hardware**: OWNER TO SET
- **Engine version**: OWNER TO SET
- **Models**: OWNER TO SET
- **Precisions**: OWNER TO SET
- **Attention backend**: OWNER TO SET
- **Speculative decoding**: OWNER TO SET
- **Spread rule**: OWNER TO SET
- **Re-run rule**: OWNER TO SET
- **Concurrency levels**: OWNER TO SET
- **Repeats**: OWNER TO SET
- **Workload cells**: OWNER TO SET
- **Tensor parallel comparison**: OWNER TO SET
- **Prefix caching comparison**: OWNER TO SET
- **Kaggle hours**: OWNER TO SET

Run shape for every block, as in amendments 1 and 2: one untimed warm-up pass per concurrency level before its timed
repeats, with the same 64 requests after the same 20 warm-up requests, neutral sampling sent in every request, and
the engine's own sampling defaults turned off (`--sampling-defaults openai`). Each SGLang cell is compared with the
same vLLM cell from results/n31-*; a comparison across sessions says so. A block that fails, is skipped or stops early
is published as missing or partial, never invented.
