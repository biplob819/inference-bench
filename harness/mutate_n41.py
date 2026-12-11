#!/usr/bin/env python3
"""Single-key break check (L-2, L-11) of N4.1's new refusals and guards: the SGLang sweep (prereg amendment 3 and the
prereg pinned through each sweep's own amendment, the SGLang bench path of a planned block, the plan, the SGLang
landing contract, the session notebooks, the budget's running sessions) and the start check (its reading rule and the
libcuda link). The runner is harness/mutate_n31.py's: each break changes one thing in a scratch copy, runs the tests
that should notice, and restores the file.

    python3 harness/mutate_n41.py --work <scratch dir>
    python3 harness/mutate_n41.py --work <dir> --only K-counts-started
    python3 harness/mutate_n41.py --check
    python3 harness/mutate_n41.py --list

Breaks of the notebook templates re-render the copy's N4.1 notebooks (the sweep's and the start check's), and the
byte-for-byte tests are deselected: the notebook's behaviour must be what fails. Landing breaks re-run the N4.1
session notebook against its stand-ins (tests/n41_session.py) for each break; nothing is cached.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mutate_n31 as m  # noqa: E402  - the runner

ROOT = m.ROOT
PLAN, LAND, SGL, SC, EST = ("tests/test_n41_plan.py", "tests/test_n41_land.py", "tests/test_n41_sglang.py",
                            "tests/test_n41_start_check.py", "tests/test_n41_estimate.py")
N31_BENCH, N31_SWEEP, N31_NB = m.BENCH, m.SWEEP, m.NB
SRC = m.SRC
PREREG, CLI, SRV, LND, SWP, SNB, SLD = m.PREREG, m.CLI, m.SRV, m.LND, m.SWP, m.SNB, m.SLD
CHK = SRC + "n41_check.py"
_b = m._b


def breaks() -> list[m.Break]:
    out: list[m.Break] = []
    add = out.append
    # ---- prereg: amendment 3 and the prereg through each sweep's own amendment (ibench.prereg)
    add(_b("P41-amendment-absent", PREREG,
           "        return [(f\"docs/prereg.md has no '{N41_AMENDMENT[3:]}' (write it from the N4.1 plan: ibench sweep prereg \"\n"
           "                \"--plan n41)\")]", "        return []", SGL))
    add(_b("P41-slot-missing", PREREG, "            out.append(f\"amendment 3 has no '{label}' slot ({od})\")",
           "            pass", SGL))
    add(_b("P41-slot-empty", PREREG, "            out.append(f\"amendment 3 slot '{label}' ({od}) is empty\")",
           "            pass", SGL))
    slots = m._span(PREREG, "N41_SLOTS = {", "}")
    for label in ("Hardware", "Engine version", "Attention backend", "Speculative decoding", "Kaggle hours"):
        add(_b(f"P41-slot-{label.lower().replace(' ', '-')}", PREREG, slots, m._drop_entry(slots, label), SGL))
    add(_b("P41-through-cut", PREREG, "    return text if nxt < 0 else text[:nxt]", "    return text", PLAN, N31_BENCH))
    add(_b("P41-through-heading", PREREG,
           "    if start < 0 or (start > 0 and text[start - 1] != \"\\n\"):\n        raise ValueError",
           "    if False:\n        raise ValueError", PLAN))
    # ---- the SGLang command (ibench.server)
    add(_b("V41-spec-method", SRV, "    if method not in SGLANG_SPEC_METHODS:", "    if False:", PLAN, SGL))
    add(_b("V41-standalone-draft", SRV, '    if method == "STANDALONE":\n        args += ["--speculative-draft-model-path"',
           '    if False:\n        args += ["--speculative-draft-model-path"', PLAN))
    add(_b("V41-health-path", SRV, 'self.health_path = "/health" if spec.engine == "sglang" else "/v1/models"',
           'self.health_path = "/v1/models"', SC))
    add(_b("V41-reserved-draft-revision", SRV, '"--speculative-draft-model-revision", "--speculative-num-steps",',
           '"--speculative-num-steps",', SC, SGL))
    for method, key, value in (("NGRAM", "speculative_num_steps", 1), ("NGRAM", "speculative_eagle_topk", 10),
                               ("NGRAM", "speculative_num_draft_tokens", 12), ("NGRAM", "max_running_requests", 48),
                               ("STANDALONE", "speculative_num_steps", 3), ("STANDALONE", "speculative_eagle_topk", 1),
                               ("STANDALONE", "speculative_num_draft_tokens", 4)):
        text = m._span(SRV, f'    "{method}": {{', "}")
        add(_b(f"V41-resolved-{method.lower()}-{key}", SRV, text,
               text.replace(f'"{key}": {value},', f'"{key}": {value + 1},', 1).replace(
                   f'"{key}": {value}}}', f'"{key}": {value + 1}}}', 1), PLAN, LAND))
    # ---- ibench bench and budget (ibench.cli)
    add(_b("C41-sglang-without-sweep", CLI, '    if args.engine == "sglang" and not args.sweep:', "    if False:", PLAN, SGL))
    add(_b("C41-engine-mismatch", CLI, "    if plan.engine != args.engine:", "    if False:", PLAN))
    add(_b("C41-prereg-through", CLI, "sha = hashlib.sha256(prereg_through(prereg, heading).encode(\"utf-8\")).hexdigest()",
           "sha = hashlib.sha256(prereg.encode(\"utf-8\")).hexdigest()", PLAN))
    add(_b("C41-spec-engine", CLI, "    if engine in ENGINE_SPEC_METHODS and method not in allowed:", "    if False:",
           PLAN, SGL))
    add(_b("C41-standalone-pin", CLI, '    if method == "STANDALONE":\n        if not isinstance(cfg.get("model"), str)',
           '    if False:\n        if not isinstance(cfg.get("model"), str)', PLAN))
    add(_b("C41-budget-running", CLI, "        others += w", "        others += 0", PLAN))
    add(_b("C41-link-exit", CLI, "                  f\"(L-18) -> {out}\")\n            return 1",
           "                  f\"(L-18) -> {out}\")\n            return 0", SC))
    # ---- the plan (ibench.sweep)
    add(_b("W41-attention", SWP, '        if dec.get("attention_backend") != SGLANG_ATTENTION_BACKEND:', "        if False:",
           PLAN))
    add(_b("W41-gptq", SWP, "        if gptq:", "        if False:", PLAN))
    add(_b("W41-measured-missing", SWP, "        if block.id not in base.measured_min:", "        if False:", PLAN))
    add(_b("W41-pinned-used", SWP, '    if plan.raw["kaggle"].get("sessions"):\n        return _pinned(plan, base, blocks)',
           '    if False:\n        return _pinned(plan, base, blocks)', PLAN))
    add(_b("W41-pinned-twice", SWP, "    if twice:", "    if False:", PLAN))
    add(_b("W41-pinned-missing", SWP, "    if missing:\n        raise PlanError(f\"pinned sessions miss",
           "    if False:\n        raise PlanError(f\"pinned sessions miss", PLAN))
    add(_b("W41-session-tag", SWP, '            return str(s.get("tag", plan.tag))', "            return plan.tag", PLAN))
    add(_b("W41-block-factor", SWP, 'factor = float((est.get("block_factor") or {}).get(block.id, est["engine_factor"]))',
           'factor = float(est["engine_factor"])', PLAN))
    add(_b("SL41-session-tag", SLD, 'base = land._resolve(repo, Contract(tag=sweep.session_tag(plan, session_id)), tag',
           "base = land._resolve(repo, Contract(tag=plan.tag), tag", PLAN, LAND))
    add(_b("W41-slots-dispatch", SWP, "    return _n41_slots(plan, dec, out) if plan.amendment == 3 else out",
           "    return out", PLAN))
    add(_b("W41-cap-stated", SWP, 'f"resets its max running requests to {cap} ', 'f"resets its max running requests ',
           PLAN))
    keys = m._span(SWP, "N41_OWNER_KEYS = {", "}")
    for key in ("hardware", "engine_version", "models", "precisions", "attention_backend", "spec_decode",
                "spread_rule", "rerun_failed", "concurrency", "repeats", "cells", "tp_comparison", "prefix_cache",
                "kaggle_hours"):
        add(_b(f"W41-owner-{key.replace('_', '-')}", SWP, keys, m._drop_entry(keys, key), PLAN))
    # ---- the SGLang landing contract (ibench.land)
    add(_b("L41-command-pairs", LND, '        if self.engine == "sglang":     # N4.1', "        if False:     # N4.1",
           LAND))
    add(_b("L41-radix-off-cmd", LND, '        if c.prefix_cache and "--disable-radix-cache" in cmd:', "        if False:",
           LAND))
    add(_b("L41-quant-cmd", LND, '        if c.quantization is None and "--quantization" in cmd:\n            out.append('
           '"sets --quantization for an FP16 run")\n        if c.speculative_config is None and "--speculative-algorithm"',
           '        if False:\n            out.append("sets --quantization for an FP16 run")\n        if c.speculative_config '
           'is None and "--speculative-algorithm"', LAND))
    add(_b("L41-spec-cmd", LND, '        if c.speculative_config is None and "--speculative-algorithm" in cmd:',
           "        if False:", LAND))
    add(_b("L41-server-args", LND, '    if "server_args={" not in text:', "    if False:", LAND))
    add(_b("L41-radix-shown", LND, "    if f\"'disable_radix_cache': {c.prefix_cache}\" in text:", "    if False:", LAND))
    want = m._span(LND, '    want = {"revision": repr(c.revision)', '"None"}')
    for key in ("revision", "dtype", "tp_size", "disable_radix_cache", "attention_backend", "sampling_defaults",
                "context_length", "quantization", "speculative_algorithm"):
        add(_b(f"L41-want-{key.replace('_', '-')}", LND, want, m._drop_entry(want, key), LAND))
    mem = '"mem_fraction_static": f"{c.gpu_memory_utilization!r}", '       # an f-string: _drop_entry cannot cut it
    add(_b("L41-want-mem-fraction-static", LND, want, want.replace(mem, "", 1), LAND))
    add(_b("L41-want-draft", LND, "        want.update(speculative_draft_model_path=repr(spec[\"model\"]),",
           "        want.update(x_unused=repr(spec[\"model\"]),", LAND))
    add(_b("L41-want-resolved", LND, "    want.update({k: repr(v) for k, v in resolved.items()})", "    pass", LAND))
    add(_b("L41-want-no-cap", LND, 'else {"max_running_requests": None}', "else {}", LAND))
    add(_b("L41-generation-config", LND, 'return "sglang:sampling-defaults=openai" if self.engine == "sglang" else "vllm"',
           'return "vllm"', LAND))
    add(_b("L41-prefix-flag", LND, '            return SGLANG_RADIX_ON if self.prefix_cache else "--disable-radix-cache"',
           '            return "--enable-prefix-caching" if self.prefix_cache else "--no-enable-prefix-caching"', LAND))
    # ---- land-sweep (ibench.sweep_land)
    add(_b("SL41-session-keys", SLD, "    return SESSION_STR_KEYS_SGLANG if plan.engine == \"sglang\" else SESSION_STR_KEYS",
           "    return SESSION_STR_KEYS", LAND))
    add(_b("SL41-dest", SLD, '    return f"results/{plan.sweep_id}-{session_id}"', '    return f"results/n31-{session_id}"',
           LAND))
    add(_b("SL41-engine", SLD, "return Contract(tag=tag, git_sha=sha, engine=plan.engine,",
           'return Contract(tag=tag, git_sha=sha, engine="vllm",', LAND))
    # ---- the N4.1 session notebook (ibench.sweep_notebook, re-rendered)
    nb = (PLAN, LAND)
    add(_b("N41-link-step", SNB, 'measured("setup", f"{VENV}/bin/ibench start-check --link-libcuda {LIBCUDA_DIR} '
           '--record {LIBCUDA_DIR}/libcuda.json")', "pass", *nb, rerender=True))
    add(_b("N41-env-export", SNB, '    os.environ.update(LIBCUDA["env"])   # LIBRARY_PATH and FLASHINFER_EXTRA_LDFLAGS, '
           'inherited by every bench', "    pass", *nb, rerender=True))
    add(_b("N41-version-assert", SNB, "\"assert ibench.__version__ == '{IBENCH_VERSION}', 'ibench ' + ibench.__version__ "
           "+ ' is not \"\n         \"{IBENCH_VERSION} (tag {TAG})'; ", "\"", *nb, rerender=True))
    add(_b("N41-session-libcuda", SNB, '"sglang_spec": ENGINE_SPEC, "libcuda": LIBCUDA,', '"sglang_spec": ENGINE_SPEC,',
           *nb, rerender=True))
    add(_b("N41-zip-name", SNB, 'ZIP = f"{WORK}/n41_{SESSION}_results.zip"', 'ZIP = f"{WORK}/n31_{SESSION}_results.zip"',
           *nb, rerender=True))
    # ---- the start check (ibench.n41_check)
    for key, old, new in (("started", 'return (rec.get("started") is True and sent == REQUESTS',
                           "return (sent == REQUESTS"),
                          ("all-sent", "and sent == REQUESTS and", "and"),
                          ("all-ok", 'and rec.get("requests_ok") == sent', ""),
                          ("named-sent", "and (named is None or named == sent)", ""),
                          ("alive", 'and rec.get("engine_alive_before_stop") is True)', ")")):
        add(_b(f"K-counts-{key}", CHK, old, new, SC))
    add(_b("K-requests-sent", CHK, '    rec["requests_sent"] = len(rec["requests"])', "    pass", SC))
    add(_b("K-x86-first", CHK, '    entries.sort(key=lambda ln: "x86-64" not in ln)', "    pass", SC))
    add(_b("K-link-only-found", CHK, "    if found:\n        dest = Path(dest)", "    if True:\n        dest = Path(dest)",
           SC))
    add(_b("K-checked-once", CHK, "    if folder.exists():", "    if False:", SC))
    return out


def _rerender(tree: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(tree / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    py = str(ROOT / ".venv" / "bin" / "python")
    for args in (["sweep", "notebooks", "--plan", "n41", "--repo-root", str(tree)], ["n41", "notebook", "--repo-root",
                                                                                      str(tree)]):
        subprocess.run([py, "-m", "ibench.cli", *args], cwd=tree, env=env, check=True, capture_output=True)


if __name__ == "__main__":
    m._rerender = _rerender
    m.DRIFT_TESTS = ("not exactly_what_the_plan_renders and not exactly_what_the_check_renders "
                     "and not check_command_passes")
    sys.exit(m.main(make_breaks=breaks, doc=__doc__))
