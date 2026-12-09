# Pre-registration, draft amendment 2: the N3.1 sweep

This is a draft. It is not part of docs/prereg.md yet, so it binds nothing. The owner fills every slot below (the spec's owner decisions OD-1 to OD-9, specs/N3.1-full-vllm-sweep/spec.md). The builder then copies this section, unchanged, to the end of docs/prereg.md and commits it before any N3.1 measured run. The session notebooks pin the sha256 of that prereg. `ibench bench --sweep` refuses a measured run while the section is missing from docs/prereg.md or while any slot is unfilled.

The thresholds above stay unchanged unless a slot says otherwise. The spread across 3 repeated runs of any configuration stays within 5%, with the spread defined as in D-4 and D-6. Results are published pass or fail.

## Amendment 2: the N3.1 sweep

- **Models**: OWNER TO SET
- **Precisions**: OWNER TO SET
- **Concurrency levels**: OWNER TO SET
- **Repeats**: OWNER TO SET
- **Spread rule**: OWNER TO SET
- **Speculative decoding**: OWNER TO SET
- **Re-run rule**: OWNER TO SET
- **Workload cells**: OWNER TO SET
- **Tensor parallel comparison**: OWNER TO SET
- **Prefix caching comparison**: OWNER TO SET

Run shape for every block, as in amendment 1: one untimed warm-up pass per concurrency level before its timed repeats, with the same 64 requests after the same 20 warm-up requests. Warm-up passes are published and never scored. Neutral sampling is sent in every request.
