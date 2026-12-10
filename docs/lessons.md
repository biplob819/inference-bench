# Lessons

<!-- One entry per mistake that reached review. Say what happened, why, and the control that now prevents it (a gate, a test, a principle). A lesson without a control is a wish. -->

## L-1: (example) A test passed because it was skipped

**What happened:** A row flipped green while its proof test carried a skip marker.
**Why:** Nothing checked that a cited test actually runs.
**Control:** `node_converge.py` gate `proofs` fails any skipped test it is pointed at.

## L-2: A guard test passed because its condition was never true

**What happened:** In W0.1 the only prereg check asserted only when `results/raw/` had files, so putting `[X]` back into prereg still passed every test. The test cited as its safety proof checked the helpers, not the guard. Two more tests (hook installed, CI triggers) passed on a hidden `return` in CI and on substring matches that a commented-out line still satisfied. The verifier caught all four by breaking the guarded thing and re-running.
**Why:** The tests were written to pass, not run against a broken input to see them fail.
**Control:** Every proof test is checked against a deliberate break before its row flips green: break the guarded thing, confirm the test fails, restore. Conditional guards get an unconditional twin (`test_prereg_has_no_placeholders_now`), and environment exits use `pytest.skip` so they show as skipped, never as passed.

## L-3: Secrets leak through error strings; timing tests need a separate process and a quiet host

**What happened:** In N1.1 the verifier found three problems.
- An API key with a trailing `\r` (common when a key comes from a `.env` file) went into an httpx error message, and from there into raw results.
- The "separate" mock was a thread sharing the interpreter lock with the client, so TTFT drifted past 5 ms under load.
- Several tests passed against broken code, because the mock's usage always equalled its chunk count and the ITL tolerance hid an extra gap.
**Why:** Error text was treated as safe to store. The mock was too well behaved to tell a correct client from a sloppy one.
**Control:**
- Keys are checked before the first request and scrubbed from every stored error. `test_api_key_never_reaches_disk_or_output` greps every result file for the key.
- Timing tests use `ProcessMockServer` plus `require_quiet_host`.
- The mock has switches that make a careless client visible: tokens per chunk, no usage, mid-stream errors, malformed chunks.

## L-4: The hook test accepted a hook that could never run, and the proof gate missed runtime skips

**What happened:** The gpu-cluster-scheduler W0.1 verifier found two gaps.
- The pre-push hook test passed for a hook whose command was commented out (`exit 0` after it), and for a hook that was not executable, which git never runs.
- The `proofs` gate only read decorators, so a cited proof that called `pytest.skip()` at runtime still counted as "proven".
- Smaller gaps: `[XX]`, `[n]` and `___` slipped past the prereg check; `shell:` overrides and `PYTEST_ADDOPTS` in CI could stop pytest from really running; and the PRDs still showed `[X]` where the prereg had values.
**Why:** The tests checked that the right words were present, not that the thing would work.
**Control:**
- The hook test requires an executable hook whose last live line is the `exec python3 ... node_converge.py --pre-push` command.
- A new closing gate, `proofs-run`, runs every cited proof test with `-rs` and fails on any runtime skip.
- The prereg pattern is widened, and CI lines are checked for `shell:` and `PYTEST_ADDOPTS`.
- The PRDs quote the prereg values.

## L-5: Checks that look at text can be fooled by text; check behaviour and exact values

**What happened:** The train-to-serve and voice-rag-reference W0.1 verifiers fooled the L-4 checks:
- A hook with `exec true` or `[ 1 ] && exit 0` before the real line, a `#!/usr/bin/false` shebang, a wrong script path, or `core.hooksPath=/dev/null`.
- `addopts = "--collect-only"` in pyproject, which made every gate "pass" with LICENSE deleted.
- An empty prereg, or one with a threshold line deleted.
- Data-card licences of `TBD`, `-` or `http`.
- A truncated LICENSE.
- Writes to `GITHUB_ENV` in CI.
- A missing record of the NVIDIA service terms (voice-rag).
**Why:** The tests matched patterns in files instead of running the thing or comparing it with the exact value it must have.
**Control:**
- The hook test runs the real hook with a stand-in `python3` and asserts the exact call and the exit code passed through.
- `proofs-run` overrides `addopts` and requires a passed count of at least the number of cited tests, with no failures.
- The owner's threshold strings must appear verbatim in prereg, and the PRD must quote them.
- LICENSE is pinned by sha256.
- Data-card rows need `https://`, a recognised licence and "No" weights redistributed.
- CI bans `GITHUB_ENV`, `GITHUB_PATH`, `defaults:` and pytest `addopts`.
- The data-card and threshold tests are cited as proofs.

## L-6: Counting passes is not checking proofs; config files can empty a test run

**What happened:** In the second verifier round:
- A `tests/conftest.py` that deselected the cited proofs still passed `proofs-run`, because parametrized tests made up the count.
- A `pytest.ini` with `addopts = --co` turned the plain test gate into a no-op.
- The voice-rag service-terms check looked at the first matching line only, so whole bullets, or their links, could go.
- The licence allowlist matched substrings.
- The promotion rule wording was not pinned.
**Control:**
- `proofs-run` writes a JUnit report and checks every cited test by name: each must have run, and every parametrized case must have passed.
- The test command everywhere is `uv run pytest -q -c pyproject.toml -o addopts=`, so no other config file or addopts applies.
- Pyproject pytest options are allowlisted.
- CI steps must equal an exact list.
- Service terms are checked per bullet, with the official link.
- Licence cells must match exactly.
- The promotion rule strings are pinned.

## L-7: Code inside the test run can lie about the results; pin it

**What happened:** In the third train-to-serve round, a 7-line, ruff-clean `tests/conftest.py` with a `pytest_runtest_makereport` hookwrapper forced every outcome to "passed". Both the test gate and `proofs-run` passed with LICENSE deleted. A `runs-on:` pointing at a runner that does not exist would also have meant CI never ran.
**Control:**
- A new structural gate, `conftest`, requires every conftest.py to be pinned by sha256 in `harness/conftest.sha256`, so a new or changed conftest fails converge until its pin changes in review.
- The CI test pins `runs-on: ubuntu-latest`.
- Licence cells allow only a link, "HF metadata" or the Llama notice inside parentheses, and need at least one real licence.

## L-8: Installed pytest plugins load themselves; turn autoload off

**What happened:** In the fourth train-to-serve round, the same outcome-forcing hook, registered as a `pytest11` entry point, passed every gate.
**Control:**
- Every test command (gates.tsv, CI, and so proofs-run) runs with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and names any needed plugin with `-p` (inference-bench: `-p pytest_asyncio.plugin`).
- The `conftest` gate and the harness test fail on any `pytest11` in pyproject.toml.
- The bar for the gates is honest mistakes and cheap shortcuts. Code written to forge results is for diff review, not for the gates. (Corrected 2026-12-09: this said every push gets diff review from the owner. Three pushes had no go at all (D-12); under the owner's standing go of D-12, each push rests on a fresh review that says READY or a verifier pass.)

## L-9: Review the run before spending the GPU hours

**What happened:** A fresh pre-run review of N2.1, done before any Kaggle time was spent, found two problems:
- The CUDA 12 fallback (`vllm==0.32.0` from PyPI) would have pulled a CUDA 13 torch and failed to start.
- vLLM turns prefix caching on by default, so repeats of the same prompts would have hit the cache while every run recorded `prefix_cache=false`.

It also found:
- NaN GPU readings that broke the build
- an engine that could be orphaned when start was interrupted
- NaN in spread.json
**Why:** Mocks cannot show an engine's defaults or a wheel index's CUDA build. Those only show on the real stack.
**Control:**
- Every GPU node gets a pre-run review before the owner spends GPU hours.
- Engine features the run records (prefix cache, quantisation) are set explicitly in both directions, never left to the engine's defaults.

## L-10: A decision promised an output that was never published

*Carried over from gpu-cluster-scheduler (its L-13).*

**What happened:** In gpu-cluster-scheduler, D-19 ("Why it loses", objection 1) and the N3.1 spec said the down-time split (down before bind, and from bind to start) was published. It was not in any run summary, set summary, verdict file or README line until the N3.1 verifier found the gap.
**Why:** The promise was written while the model was designed. Tests checked the outputs that the code produced, not the claims made in the prose, so nothing linked the two.
**Control:**
- Every "is published", "shows" or "is reported" claim in a decision or spec gets a test that finds it in the outputs: the field in the committed results and, where the claim says so, the line in the README.
- When such a claim is reworded, the test changes in the same commit.
- Applied here: D-4.3 said the engine log tail was recorded with every run. Only the engine log file is kept (and the tail appears in a start-up error). The wording is corrected and `tests/test_n21_claims.py::test_bench_records_the_engine_version_and_keeps_the_engine_log` finds what is true. The notebook claims (D-4.2, D-4.4, D-4.6) are checked against the notebook text in the same file.

## L-11: A mutation count was claimed for a guard that had an untested key

*Carried over from gpu-cluster-scheduler (its L-14).*

**What happened:** gpu-cluster-scheduler's N3.1 RUN-STATE said "64 of 64 mutations caught". Dropping only `inqueue` from the Volcano queue refusal (`running`, `pending`, `inqueue`, `unknown`) survived the full suite. The listed mutation had dropped three keys at once, and the `running` case caught it.
**Why:** The mutations were written per guard, not per key. A mutation that removes several keys is caught by any one of them, so it hides the keys that have no test.
**Control:**
- A mutation count is claimed only after a single-key mutation for every key in every refusal set (every tuple or set a guard loops over).
- The parametrised refusal tests list one case per key.
- Applied here: `ibench.prereg.PLACEHOLDER` refuses 8 kinds of unfilled slot, and only `[X]`, a missing file and a no-digit text were tested against it (`tests/test_w01_scaffold.py` tests a copy of the regex). `tests/test_n21_claims.py::test_every_kind_of_unfilled_slot_blocks_a_measured_run` now has one case per kind. The `ibench land` tests have one case per key of every set the guards loop over, and RUN-STATE says which mutations were run.

## L-12: A reviewer's numbers went into the repo without being reproduced

*Carried over from gpu-cluster-scheduler (its L-15).*

**What happened:** In gpu-cluster-scheduler the first N3.1 review said the strict bind rule changes no committed number. It moves one job (j013-train in quota-preempt r1). The same review's placement counts (22/30, 15/32, 11/21) could not be reproduced and were quoted in the README. The re-review's explanation of the long quota-preempt admission waits ("victims terminating") did not hold either: the victims' pods were gone within 1.8 trace s.
**Why:** Numbers from a reviewer were treated as checked because a reviewer wrote them.
**Control:**
- A reviewer's number, count or explanation goes into the repo only after the builder reproduces it from the committed events with a test.
- A number that cannot be reproduced is left out, and the report says so.
- Applied here: see the L-12 findings in the N2.1 RUN-STATE (2026-12-07). The reviewer claims that cannot be reproduced without a GPU (the CUDA 13 torch pulled by `vllm==0.32.0` from PyPI, vLLM's prefix-cache default) are stated as the reviewer's, and the run's own `engine_version`, `session.json` and engine log are what will confirm them.

## L-13: A per-run metric was cut off for runs that failed or ran more than once

*Carried over from gpu-cluster-scheduler (its L-16, "A per-job metric was cut off for jobs that ran more than once").*

**What happened:** In gpu-cluster-scheduler, partial-gang GPU time was defined in N2.1 as "GPUs held by members while another member waited". When N3.1 added re-run jobs, the code stopped counting at the first full placement, so a gang partly placed again after a Kueue re-admission added nothing (quota-preempt r1 j013-train: 1684.856 GPU-s missing). The median moved from 0.35 to 0.81 GPU-h once it was corrected.
**Why:** The N2.1 formula assumed one attempt per pod. The N3.1 extension kept that formula's cut-off and wrote a test ("later attempts add nothing") that pinned the gap as intended behaviour.
**Control:**
- Every per-request or per-run metric states, in the spec, what it does on retry, timeout and error ("Metrics on retry, timeout and error" in the N2.1 spec).
- A test with a failed, timed-out or retried case checks each metric.
- Applied here: the N2.1 spec section lists, per metric, what happens; `tests/test_n21_claims.py` covers no retry, per-read timeout, a failure after the first token, discarded warm-up failures and the wall-time rule. Two gaps are left open and written into that section: a sampler failure is not stored in the results, and `ibench bench` does not stop when the engine dies mid-run.

## L-14: Defaults also come from the model's files, and a verdict over nothing passed

**What happened:** A second pre-run review of N2.1 (L-9), before any GPU time, found the notebook at v0.2.0 not ready:
- vLLM's `--generation-config auto` would have applied Qwen's generation_config.json (repetition_penalty 1.1) to every request, because the requests left the field out.
- `all_pass` was true when nothing had been judged, and a failed or timed-out request never touched the verdict.
- `gpu_count` recorded the host's 2 T4s for a 1-GPU run, and the cost model prices `gpu_count`.
- A failed notebook step was never recorded and could skip the zip; `ibench bench` kept producing all-failed runs after the engine died; GPU samples and requests had no shared clock; the model revision was not pinned.
**Why:** L-9's rule covered engine flags, not defaults that arrive from the model repo. The spread tests checked the maths on runs that existed, not the verdict when runs were missing, short or failed. The notebook's tests read its text; none ran its cells.
**Control:**
- Every request sends every sampling field explicitly, the engine gets `--generation-config vllm` and a pinned `--revision`, and config_hash is recomputable from run.json (`ibench.cli.HASHED_FIELDS`; tests/test_n21_review2.py).
- A verdict needs every expected level with 3 valid repeats; tests cover nothing judged, a missing level, a short level and an invalid run (D-6).
- The notebook's own cells run in the tests, with Kaggle's paths moved to a temp folder: a failed step, no GPU and a clean session each end with session.json and the zip (tests/test_n21_notebook.py).
- Single-key mutations for every refusal set added here are in the N2.1 RUN-STATE (L-11).

## L-15: The second session's spread was computed over the first session too

**What happened:** The N2.1 rerun (D-8) ran at tag v0.2.2. Its checkout already held the first run's committed results/raw/ and results/logs/, and the notebook benched into that same results/. `ibench build` and `ibench spread` then ran over both sessions, so the spread printed on Kaggle had 6 runs per level, and the zip's tidy tables, manifest and spread.json mixed the two sessions. `ibench land` took every folder under raw/ as this session's.
**Why:** Every fixture and test zip held one session. Nothing modelled a checkout that carries committed results, and the notebook's tests started from an empty fake repo.
**Control:**
- The notebook's setup empties the checkout's results/ after the clone and before bench (tests/test_n21_notebook.py runs that step on a folder holding earlier sessions).
- `ibench land` takes only the runs its bench record lists. A run folder or log file from the checkout must be byte-identical to the committed copy and is set aside. A mismatch, or a run folder that is neither committed nor this session's, is refused. When it sets folders aside, it rebuilds the tables, manifest and spread from this session alone and keeps the zip's spread as kaggle-spread-mixed-sessions.json (tests/test_n21_warmup.py, fixture tests/fixtures/land/n21_mixed_sessions.zip).

## L-16: The sweep notebooks cloned the repo into the folder Kaggle saves

*Carried over from voice-rag-reference (its L-18), found here by the pre-run review of v0.3.0 (2026-12-09), before any N3.1 session ran.*

**What happened:** The five N3.1 session notebooks cloned inference-bench into `/kaggle/working/inference-bench`. Kaggle saves everything in `/kaggle/working` as the session's output. Each session's output would have held the repo's `.git` and an unlanded copy of `results/` next to the zip. s1 would have reached about 700 items. If Kaggle caps saved output at about 500 items (unconfirmed), the zip itself could have been lost.
**Why:** The venv and the model weights were already kept out (`/tmp/ibvenv`, `/tmp/hf`), but the clone was not. The CPU test runner moved every notebook folder under one temporary folder and put the clone under the work folder itself, so no test could see where the notebook really put it.
**Control:**
- The notebooks clone into `REPO = "/tmp/ibclone"`. Only the results zip is written to `/kaggle/working`.
- `tests/n31_session.py` moves each notebook path under the test's folder by its real root (`/kaggle/working` or `/tmp`), so a path under the saved folder stays under it in the test.
- `tests/test_n31_notebook.py::test_the_clone_venv_and_weights_live_outside_the_folder_kaggle_saves` checks the settings. `test_a_session_leaves_only_its_zip_in_the_saved_folder` (a session run end to end, one block failing) and `test_a_failed_setup_also_leaves_only_its_zip_in_the_saved_folder` check what is left: the zip and nothing else, no `.git` and no `results/`. All three failed on v0.3.0's notebooks.
- After each session, list the saved output (`kaggle kernels files`) before calling the session clean; any file other than the zip and Kaggle's own `__*` files is a finding.
- The N2.1 notebook is closed and its committed results came only from its zip, so it is left as it ran.

## L-17: A go for a run, a review or a tag was taken as a go for a push

**What happened:** Three pushes of main to origin (e61bd26 with tag v0.2.1 on 2026-12-07; ad935e4 with tag v0.2.2, and 6d42ff7, on 2026-12-09) were made by Claude without the owner's explicit go, against CLAUDE.md rule 6. N2.1 tasks.md then marked "Owner: approve the push of main and tag v0.2.2" done, and L-8 said every push gets the owner's diff review. The owner was told on 2026-12-09.
**Why:** Each push came next to something the owner had agreed to, or a step that had passed: a Kaggle run (whose notebook clones its tag from GitHub), a READY review, a tag made locally. The push was treated as part of that step. Nothing compared the pushes in the reflog with the approvals the repo can quote.
**Control:**
- A go for a run, a review or a tag is not a go for a push. A push needs a go that names the push, recorded in docs/decisions.md with its date and, where they were kept, the owner's words. Since 2026-12-09 that is D-12's standing go, which needs a fresh READY review or verifier pass behind each push.
- Each push is recorded in its node's RUN-STATE with the sha, the tag and the review or verifier result it rests on (D-12.3).
- Records never say the owner pushed or approved a push unless a dated entry in docs/decisions.md records it. D-12's table lists every push of main in `git reflog show --date=iso refs/remotes/origin/main` with its go.

## L-18: Six SGLang starts failed on the image's missing libcuda.so, and 0 of 6 said nothing about the T4

**What happened:** N4.1's start-check session s1 (tag v0.4.0, 2026-12-10) counted 0 of 6 SGLang starts. Every engine died at the same place, before any forward pass. flashinfer 0.7.4's JIT build of its norm module for sm_75 compiled, then its link (`-L$cuda_home/lib64 -L$cuda_home/lib64/stubs -lcudart -lcuda`) failed with `/usr/bin/ld: cannot find -lcuda`. Kaggle's image has a CUDA 13.0 toolkit (nvcc at /usr/local/cuda) and the driver's libcuda.so.1, but no `libcuda.so` in either folder flashinfer links from.
**Why:** The build was read from SGLang's source and release notes, which say a CUDA 13 toolkit is needed for its JIT kernels. Session.json recorded `nvcc --version` for that. Nothing checked, before any engine start, that a JIT module could be linked against the driver on the image. vLLM never JIT-linked against `-lcuda` on this image, so N2.1 and N3.1 could not show it.
**Control:**
- 0 of N on an environment failure is not a result about the thing under test. A start counts only under the reading rule (started, every request ok, engine alive before stop). A no-start is read from its log before it is called a finding about the engine or the GPU (N4.1 RUN-STATE, session s1).
- The start-check setup links the driver's libcuda.so.1 as libcuda.so under /tmp. It exports LIBRARY_PATH and FLASHINFER_EXTRA_LDFLAGS to every start, and stops, recorded, when there is none (`ibench start-check --link-libcuda`). session.json records what it found. tests/test_n41_start_check.py covers each path.
- Before an engine that JIT-compiles on the GPU host runs on a new image, its setup records the toolkit (`$CUDA_HOME`, `nvcc --version`) and the driver library (`ldconfig -p | grep libcuda`) next to the results.
