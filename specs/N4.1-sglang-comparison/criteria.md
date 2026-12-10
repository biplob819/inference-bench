# N4.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- IB-04:
  - The spec states, from SGLang's own source and release notes read at a pinned tag, what SGLang supports on Kaggle's T4 (sm75) for the N3.1 grid: fp16, each quantised precision, tensor parallel 2, prefix (radix) caching and each speculative method, each claim with its file and tag; what only the GPU will show is listed.
  - Every owner decision N4.1 needs (hardware, engine version, grid, attention backend, speculative decoding, spread and re-run rule, cells, concurrency and repeats, the TP and prefix-cache comparisons, Kaggle hours, and the paid L4 fallback) is an OD with options and a recommendation in spec.md, and a slot in a draft prereg amendment 3 (`docs/prereg-n41-draft.md`, every slot `OWNER TO SET`); docs/prereg.md is unchanged until the owner answers.
  - `ibench bench --engine sglang` builds SGLang's launch command with every setting ibench records made explicit (dtype float16, `--sampling-defaults openai`, the attention backend, `--disable-radix-cache` when prefix caching is off, the pinned `--revision`, TP size, quantisation, context length, memory fraction); engine flags ibench sets itself are refused through `--engine-arg`, one test per flag.
  - A measured SGLang run is refused while N4.1's prereg amendment 3 is missing or any of its slots is unfilled (one refusal test per slot and per placeholder kind), and, until N4.1's sweep plan is built and filled, refused anyway.
  - The GPU-hour estimate for each grid option comes from N3.1's measured per-block minutes (results/n31-s*/session.json), with every scaling assumption named; a test recomputes it independently.
  - SGLang sessions are planned, run, landed and reported with N3.1's sweep, land-sweep and report code (one session's zip per landing, the L-15 rule, every planned cell in the report, pass or fail); the engine comparison sets each SGLang cell next to the same vLLM cell from results/n31-*, and says when the two ran on different machines.
  - The SGLang sessions are committed under results/n41-<session>/ with their spread reports and logged in docs/compute-log.md, pass or fail; any paid L4 session has the owner's go recorded first.
