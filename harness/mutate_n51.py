#!/usr/bin/env python3
"""Single-key break check (L-2, L-11) of N5.1's new refusals and guards: the N5.1 prereg amendment, the plan's owner
slots and decisions, the guard on a measured quality run, the EvalKit wrapper (pin, sampling, scoring, verdicts), the
run command, the session notebooks, the landing contract, the budget and the report. The runner is
harness/mutate_n31.py's: each break changes one thing in a scratch copy, runs the tests that should notice, and
restores the file.

    python3 harness/mutate_n51.py --work <scratch dir>
    python3 harness/mutate_n51.py --work <dir> --only Q-sampling-seed
    python3 harness/mutate_n51.py --check
    python3 harness/mutate_n51.py --list

Breaks of the notebook template re-render the copy's N5.1 draft notebooks and deselect the byte-for-byte test: the
notebook's behaviour (its CPU run, tests/n51_session.py) must be what fails. Landing and report breaks re-run the
session notebook against its stand-ins for each break; nothing is cached.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mutate_n31 as m  # noqa: E402  - the runner

ROOT = m.ROOT
SRC = m.SRC
PREREG = m.PREREG
N51, QUA, QCLI = SRC + "n51.py", SRC + "quality.py", SRC + "quality_cli.py"
NBK, LND, REP = SRC + "n51_notebook.py", SRC + "n51_land.py", SRC + "n51_report.py"
T_Q, T_PL, T_RUN, T_BUD = ("tests/test_n51_quality.py", "tests/test_n51_plan.py", "tests/test_n51_run.py",
                           "tests/test_n51_budget.py")
T_NB, T_LD, T_RP = "tests/test_n51_notebook.py", "tests/test_n51_land.py", "tests/test_n51_report.py"
_b = m._b


def _text(file: str) -> str:
    return (ROOT / file).read_text(encoding="utf-8")


def _if_false(id_: str, file: str, line: str, *tests: str, **kw) -> m.Break:
    """Break the guard `line` (an `if ...:` line, indentation included) into `if False:`."""
    indent = line[:len(line) - len(line.lstrip())]
    head = "elif" if line.lstrip().startswith("elif ") else "if"
    return _b(id_, file, line, f"{indent}{head} False:", *tests, **kw)


def _drop_tuple_item(file: str, start: str, end: str, item: str) -> tuple[str, str]:
    text = m._span(file, start, end)
    out, n = re.subn(rf'"{re.escape(item)}",\s*', "", text, count=1)
    if not n:
        out, n = re.subn(rf',\s*"{re.escape(item)}"', "", text, count=1)
    if not n:
        raise SystemExit(f"cannot drop {item!r} from {start}")
    return text, out


def breaks() -> list[m.Break]:
    out: list[m.Break] = []
    add = out.append
    # ---- prereg: the N5.1 amendment (ibench.prereg)
    add(_b("P51-amendment-absent", PREREG,
           "        return [f\"docs/prereg.md has no '{N51_AMENDMENT[3:]}' (write it from the owner's answers: ibench "
           "quality prereg)\"]", "        return []", T_PL))
    add(_b("P51-slot-missing", PREREG, "            out.append(f\"the N5.1 amendment has no '{label}' slot ({od})\")",
           "            pass", T_PL))
    add(_b("P51-slot-empty", PREREG, "            out.append(f\"the N5.1 amendment slot '{label}' ({od}) is empty\")",
           "            pass", T_PL))
    add(_b("P51-base-guard", PREREG,
           "    base = prereg_unfilled(repo_root)\n    if base:\n        return base\n    slots = amendment_slots((repo_root "
           "/ \"docs\" / \"prereg.md\").read_text(encoding=\"utf-8\"), N51_AMENDMENT)",
           "    base = prereg_unfilled(repo_root)\n    if False:\n        return base\n    slots = amendment_slots((repo_root "
           "/ \"docs\" / \"prereg.md\").read_text(encoding=\"utf-8\"), N51_AMENDMENT)", T_PL))
    slots = m._span(PREREG, "N51_SLOTS = {", "}")
    for label in ("Task and eval set", "Questions", "Score", "Configurations", "Engine", "Decoding", "Two-point rule",
                  "8-bit", "Unjudged", "Passes", "Re-run rule", "Kaggle hours"):
        add(_b(f"P51-slot-{label.lower().replace(' ', '-')}", PREREG, slots, m._drop_entry(slots, label), T_PL))
    # ---- the plan: owner slots, decisions, the guard (ibench.n51)
    od = m._span(N51, "OD = {", "}")
    for key in ("task", "questions", "score", "configs", "decoding", "rule", "int8", "unjudged", "passes", "rerun",
                "kaggle"):
        add(_b(f"N-od-{key}", N51, od, m._drop_entry(od, key), T_PL))
    add(_b("N-placeholder", N51, "        if value is None or any(prereg.PLACEHOLDER.search(s) for s in _strings(value)):",
           "        if value is None:", T_PL))
    add(_b("N-strings-dict", N51, "        return [s for k, v in value.items() for s in _strings(k) + _strings(v)]",
           "        return []", T_PL))
    add(_b("N-owner-refused", N51, "        if missing:\n            raise PlanError(f\"the N5.1 plan has unfilled",
           "        if False:\n            raise PlanError(f\"the N5.1 plan has unfilled", T_PL, T_BUD))
    for id_, line in (("N-task", '    if d["task"] != quality.TASK:'),
                      ("N-score", '    if d["score"] != {"metric": quality.METRIC, "judges": "none"}:'),
                      ("N-roles", '    if not c.get("roles") or any(r not in ROLES for r in c["roles"]) or '
                                  'len(set(c["roles"])) != len(c["roles"]):'),
                      ("N-precisions", '    if not c.get("precisions") or any(p not in PRECISIONS for p in '
                                       'c["precisions"]) or "fp16" not in c["precisions"]:'),
                      ("N-extra-tp2", '        if role not in c["roles"] or prec not in c["precisions"] or extra in '
                                      'plan.raw["models"]["tp2"]:'),
                      ("N-rule", '    if d["rule"] not in quality.RULES:'),
                      ("N-int8", '    if d["int8"] not in ("labelled", "unlabelled"):'),
                      ("N-failed-requests", '    if u.get("failed_requests") is not True:'),
                      ("N-schema-pct", '    if pct is not None and (isinstance(pct, bool) or not isinstance(pct, '
                                       '(int, float)) or not 0 <= pct <= 100):'),
                      ("N-rerun", '    if d["rerun"] not in ("none", "one"):'),
                      ("N-order", '    if sorted(order) != sorted(sessions) or not sessions or any(not _SID.match(s) '
                                  'for s in sessions):'),
                      ("N-placed", '    if sorted(placed) != sorted(c["roles"]):'),
                      ("N-max-h", '    if isinstance(mh, bool) or not isinstance(mh, (int, float)) or mh <= 0:'),
                      ("N-session-known", '    if sid not in sessions:'),
                      ("N-int-range", '    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not '
                                      'None and v > hi):')):
        add(_if_false(id_, N51, line, T_PL))
    add(_b("N-n-max", N51, '    _int(d["questions"].get("n"), 1, quality.DATASET_ROWS, "questions.n")',
           '    _int(d["questions"].get("n"), 1, None, "questions.n")', T_PL))
    add(_b("N-decoding-checked", N51, "        raise PlanError(f\"decoding: {exc}\") from None", "        pass", T_PL))
    add(_b("N-not-in-session", N51, "    if config_id not in ids:", "    if False:", T_PL))
    add(_b("N-pin-none", N51, "    if pin is None:\n        return [\"the plan has no prereg_sha256",
           "    if False:\n        return [\"the plan has no prereg_sha256", T_PL))
    add(_b("N-pin-sha", N51, "    if sha != pin:", "    if False:", T_PL))
    add(_b("N-pin-through", N51, "    sha = hashlib.sha256(prereg.prereg_through(text, prereg.N51_AMENDMENT)"
                                 ".encode(\"utf-8\")).hexdigest()",
           "    sha = hashlib.sha256(text.encode(\"utf-8\")).hexdigest()", T_PL))
    add(_b("N-slots-compared", N51,
           "    return [f\"amendment slot '{label}' is not the plan's\" for label, t in want.items() if slots.get(label) "
           "!= t]", "    return []", T_PL))
    add(_b("N-tp2-fit", N51, "            for tp in ([2] if f\"{role}/{prec}\" in tp2 else",
           "            for tp in ([1] if f\"{role}/{prec}\" in tp2 else", T_PL))
    add(_b("N-passes-fp16", N51, '            passes = d["passes"]["fp16" if prec == "fp16" else "other"]',
           '            passes = d["passes"]["other"]', T_PL))
    add(_b("N-estimate-structured", N51, '    return n * passes * per_q / tps / 60 * float(est["structured_factor"])',
           "    return n * passes * per_q / tps / 60", T_PL))
    add(_b("N-estimate-safety", N51,
           '        deadline_s = math.ceil((float(k["start_budget_min"]) + worst_eval * safety) * 60)',
           '        deadline_s = math.ceil((float(k["start_budget_min"]) + worst_eval) * 60)', T_PL))
    add(_b("N-estimate-cap", N51, '            "worst_case_h": round(min(worst_min / 60, float(k["session_max_h"])), 2),',
           '            "worst_case_h": round(worst_min / 60, 2),', T_PL))
    add(_b("N-no-guess", N51, "        if not tps:", "        if False:", T_PL))
    # ---- the EvalKit wrapper (ibench.quality)
    add(_b("Q-version", QUA, "    if got != EVALKIT_VERSION:", "    if False:", T_Q))
    add(_b("Q-dataset-pin", QUA, "    if pubmedqa.EXPECTED_SHA256 != DATASET_SHA256:", "    if False:", T_Q))
    add(_b("Q-verify", QUA, "        return pubmedqa.load_pqa_l(path=path, verify=True)",
           "        return pubmedqa.load_pqa_l(path=path, verify=False)", T_Q))
    add(_b("Q-select-range", QUA, "    if not 0 < n <= len(cases):", "    if False:", T_Q))
    add(_b("Q-select-all", QUA, "    if n == len(cases):\n        return list(cases)",
           "    if False:\n        return list(cases)", T_Q))
    fields = m._span(QUA, "SAMPLING_FIELDS = (", ")")
    for f in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty", "frequency_penalty",
              "seed"):
        add(_b(f"Q-sampling-{f}", QUA, fields, m._without(fields, f, []), T_Q))
    add(_b("Q-sampling-missing", QUA, "        if missing or unknown:", "        if unknown:", T_Q))
    add(_b("Q-sampling-number", QUA, "            if isinstance(v, bool) or not isinstance(v, (int, float)):",
           "            if False:", T_Q, T_PL))
    add(_b("Q-max-tokens", QUA, "        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or "
                                "self.max_tokens < 1:", "        if False:", T_PL))
    add(_b("Q-concurrency", QUA, "        if isinstance(self.concurrency, bool) or not isinstance(self.concurrency, int) "
                                 "or self.concurrency < 1:", "        if False:", T_PL))
    add(_b("Q-one-attempt", QUA, "            super().__init__(base_url, client=client, attempts=1)",
           "            super().__init__(base_url, client=client)", T_Q))
    add(_b("Q-extra-body", QUA, '            params["extra_body"] = {k: s[k] for k in SAMPLING_FIELDS if k not in '
                                'OPENAI_FIELDS}', "            pass", T_Q))
    add(_b("Q-structured", QUA, "json_schema=answer_schema(LABELS) if settings.structured_output else None)",
           "json_schema=None)", T_Q))
    add(_b("Q-cap", QUA, "                             max_output_tokens=settings.max_tokens,",
           "                             max_output_tokens=1024,", T_Q))
    add(_b("Q-concurrency-sem", QUA, "    sem = asyncio.Semaphore(settings.concurrency)", "    sem = asyncio.Semaphore(64)",
           T_Q))
    add(_b("Q-stop-asked", QUA, "            if should_stop is not None and should_stop():", "            if False:",
           T_RUN))
    add(_b("Q-record-kept", QUA, '                out[i] = {"case_id": case.id, "pass": pass_no, "raw_text": "", "label": '
                                 'None, "citations": None,', '                return\n                out[i] = {"case_id": '
                                 'case.id, "pass": pass_no, "raw_text": "", "label": None, "citations": None,', T_Q))
    add(_b("Q-reparse", QUA, "        if stored != parsed:", "        if False:", T_Q, T_LD))
    add(_b("Q-citations", QUA, "        if answer is not None and list(answer.citations) != "
                               "list(rec.get(\"citations\") or []):", "        if False:", T_Q))
    add(_b("Q-twice", QUA, "        if cid in by_id:", "        if False:", T_Q))
    add(_b("Q-extra", QUA, "    if extra:", "    if False:", T_Q))
    add(_b("Q-missing", QUA, "    if missing:\n        raise QualityError(f\"{len(missing)} selected questions missing",
           "    if False:\n        raise QualityError(f\"{len(missing)} selected questions missing", T_Q))
    add(_b("Q-ci-seed", QUA, "    ci = interval(correct, Resamples(n, RESAMPLES, seed=BOOTSTRAP_SEED))",
           "    ci = interval(correct, Resamples(n, RESAMPLES, seed=0))", T_Q))
    add(_b("Q-transport-wrong", QUA, '    if rec.get("error") == "transport":\n        answer, error = None, "transport"',
           '    if False:\n        answer, error = None, "transport"', T_Q, T_LD))
    add(_b("Q-fp16-reference", QUA, '    if precision == "fp16":\n        return {"verdict": "reference"',
           '    if False:\n        return {"verdict": "reference"', T_Q))
    add(_b("Q-rule-known", QUA, "    if rule not in RULES:", "    if False:", T_Q))
    add(_b("Q-stopped", QUA, '    if state.get("stopped"):', "    if False:", T_Q))
    add(_b("Q-failed", QUA, '    if state.get("failed_requests"):', "    if False:", T_Q))
    add(_b("Q-no-state", QUA, '    if state is None:\n        return f"{who} has no score"',
           '    if False:\n        return f"{who} has no score"', T_Q))
    add(_b("Q-no-diff", QUA, "    if why is None and diff is None:", "    if False:", T_Q))
    add(_b("Q-reference-state", QUA, "    if why is None and reference is not None:", "    if False:", T_Q))
    add(_b("Q-int8", QUA, "    if PRECISION_BITS[precision] == 8 and not label_int8:", "    if False:", T_Q))
    add(_b("Q-point-or-interval", QUA, '    value = diff["delta"] if rule == "point" else diff["ci_low"]',
           '    value = diff["delta"]', T_Q))
    add(_b("Q-at-limit", QUA, "    ok = value >= -float(threshold_points)", "    ok = value > -float(threshold_points)", T_Q))
    # ---- the run command (ibench.quality_cli)
    add(_b("C-refused", QCLI, "    if problems:\n        raise SystemExit(\"refusing a measured quality run",
           "    if False:\n        raise SystemExit(\"refusing a measured quality run", T_RUN))
    add(_b("C-no-overwrite", QCLI, "    if out.exists() and any(out.iterdir()):", "    if False:", T_RUN))
    add(_b("C-gpus", QCLI, "    if info is None or info.count < cfg.tp:", "    if False:", T_RUN))
    add(_b("C-deadline", QCLI, '            if stop["reason"] is None and time.monotonic() > deadline:', "            if False:",
           T_RUN))
    add(_b("C-engine-alive", QCLI, '            if stop["reason"] is None and not server.alive():', "            if False:",
           T_RUN))
    add(_b("C-exit-code", QCLI, '    return 0 if rec["stop_reason"] == "completed" else 3', "    return 0", T_RUN, T_NB))
    add(_b("C-engine-stopped", QCLI, '        engine_rec["engine_stopped"] = True', "        pass", T_RUN, T_LD))
    add(_b("C-budget-limit", QCLI, "    if round(used + running + worst[args.session], 3) > limit:", "    if False:", T_BUD))
    add(_b("C-budget-landed", QCLI, "    if args.session in landed:", "    if False:", T_BUD))
    add(_b("C-budget-hours", QCLI, "        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or hours < 0:",
           "        if False:", T_BUD))
    add(_b("C-budget-running", QCLI, "    running = sum(worst[s] for s in args.running or [])", "    running = 0.0", T_BUD))
    add(_b("C-prereg-once", QCLI, "    if prereg.N51_AMENDMENT in text:", "    if False:", T_BUD))
    add(_b("C-prereg-append-only", QCLI, "    if args.append:\n        path.write_text(text, encoding=\"utf-8\")",
           "    if True:\n        path.write_text(text, encoding=\"utf-8\")", T_BUD))
    # ---- the notebook template (ibench.n51_notebook): re-rendered, the drift test deselected
    nb = (T_NB,)
    add(_b("B-clone-saved", NBK, 'REPO = "/tmp/ibclone"      # the clone, its .git and its results/ stay outside the saved '
                                 'output', 'REPO = "/kaggle/working/inference-bench"', *nb, rerender=True))
    add(_b("B-data-saved", NBK, 'EVALKIT_CACHE = "/tmp/evalkit"', 'EVALKIT_CACHE = "/kaggle/working/evalkit"', *nb,
           rerender=True))
    add(_b("B-wipe", NBK, 'measured("setup", "rm -rf results && mkdir results")', "pass", *nb, rerender=True))
    add(_b("B-clock", NBK, "    if FAILED is None and budget_s > left:", "    if False:", *nb, rerender=True))
    add(_b("B-config-isolated", NBK, '    if info["failed_step"] or info["skipped"]:\n        return False\n    try:\n'
                                     '        run(step, cmd)', '    if False:\n        return False\n    try:\n'
                                     '        run(step, cmd)', *nb, rerender=True))
    # (no break of the loop's fetch short-circuit: config_step already refuses any step of a configuration whose earlier
    # step failed, so the run never follows a failed fetch either way; B-config-isolated covers that refusal)
    add(_b("B-setup-skips", NBK, '    if FAILED is not None:\n        info["skipped"] = info["skipped"] or',
           '    if False:\n        info["skipped"] = info["skipped"] or', *nb, rerender=True))
    add(_b("B-libcuda", NBK, '    os.environ.update(LIBCUDA.get("env") or {})', "    pass", *nb, rerender=True))
    add(_b("B-libcuda-recorded", NBK, '"score_error": SCORE_ERROR, "libcuda": LIBCUDA,', '"score_error": SCORE_ERROR,',
           *nb, rerender=True))
    add(_b("B-diagnostics", NBK, '    "diagnostics": {"nvidia_smi": _out("nvidia-smi"), "nvcc": _out("nvcc --version"),',
           '    "diagnostics": {"nvidia_smi": _out("nvidia-smi"),', *nb, rerender=True))
    add(_b("B-zip-only", NBK, 'ZIP = f"{WORK}/{ZIP_NAME}"', 'ZIP = f"{WORK}/{ZIP_NAME}"\nopen(f"{WORK}/notes.txt", '
                                                            '"w").write("x")', *nb, rerender=True))
    add(_b("B-score-step", NBK, '        run("score", f"{VENV}/bin/ibench quality score', '        print("score", f"{VENV}'
                                '/bin/ibench quality score', *nb, rerender=True))
    add(_b("B-prereg-check", NBK, 'measured("setup", f"python3 -c \\"import hashlib, sys; t = open(\'docs/prereg.md\', ', 'pass and measured("setup", f"python3 -c \\"import hashlib, sys; t = open(\'docs/prereg.md\', ', *nb, rerender=True))
    add(_b("B-prereg-through", NBK, "j = t.find('\\\\n## Amendment ', i + len(h)) if i >= 0 else -1;", 'j = -1;', *nb, rerender=True))
    add(_b("B-owner-tag", NBK, '    if man["source"] == "owner" and man["tag"] != f"v{__version__}":', "    if False:",
           *nb, rerender=True))
    # ---- landing (ibench.n51_land)
    ld = (T_LD,)
    sk = ("provider", "eval_id", "session_id", "source", "tag", "commit", "vllm_spec", "evalkit_spec", "prereg_sha256",
          "gpus", "cuda_device_order", "kernel_python", "steps_min", "step_exit", "failed_step", "error", "error_tail",
          "score_error", "libcuda", "configs", "started_at", "session_hours", "diagnostics", "finished_at")
    for key in sk:
        old, new = _drop_tuple_item(LND, "SESSION_KEYS = (", ")", key)
        add(_b(f"L-session-key-{key}", LND, old, new, *ld))
    for key in ("case_id", "pass", "raw_text", "label", "citations", "error", "error_detail", "tokens_in", "tokens_out",
                "latency_ms", "finish_reason"):
        old, new = _drop_tuple_item(LND, "RECORD_KEYS = (", ")", key)
        add(_b(f"L-record-key-{key}", LND, old, new, *ld))
    want = m._span(LND, '    want = {"provider": "kaggle"', "}")
    for key in ("provider", "eval_id", "session_id", "source", "tag", "commit", "vllm_spec", "evalkit_spec",
                "prereg_sha256", "cuda_device_order"):
        add(_b(f"L-session-want-{key}", LND, want, m._drop_entry(want, key), *ld))
    add(_b("L-session-hours", LND, "    if not L._is_num(hours) or hours < 0:", "    if False:", *ld))
    run_want = m._span(LND, '    want = {"eval_id": plan.eval_id', '"simulated": False}')
    for key in ("eval_id", "session_id", "config_id", "role", "model", "model_revision", "precision", "tp", "passes",
                "engine", "generation_config", "prefix_cache_flag", "max_model_len", "gpu_memory_utilization",
                "gpu_name", "gpu_count", "task", "eval_set", "dataset_sha256", "evalkit_version", "template_sha256",
                "questions", "seed", "case_ids_sha256", "sampling", "max_tokens", "structured_output", "concurrency",
                "prereg_sha256", "git_sha", "ibench_version", "simulated"):
        new, n = re.subn(rf'"{re.escape(key)}": [^,]+(?:\([^)]*\))?(?:\[[^\]]*\])?[^,]*,\s*', "", run_want, count=1)
        if not n:
            new, n = re.subn(rf',\s*"{re.escape(key)}": [^}}]+(?=}})', "", run_want, count=1)
        if not n:
            raise SystemExit(f"cannot drop {key} from the run-record want")
        add(_b(f"L-run-want-{key}", LND, run_want, new, *ld))
    add(_b("L-engine-version", LND, '    if engine_version != session.get("vllm") or engine_version.split("-")[0] != '
                                    'eng["spec"].split("==")[1]:', "    if False:", *ld))
    add(_b("L-run-keys", LND, "    if keys:\n        probs.append", "    if False:\n        probs.append", *ld))
    flags = m._span(LND, '    for flag, want in (("--model", c.model)', '("--dtype", "float16")):')
    for flag in ("--model", "--revision", "--tensor-parallel-size", "--generation-config", "--max-model-len",
                 "--gpu-memory-utilization", "--quantization", "--dtype"):
        new, n = re.subn(rf'\("{re.escape(flag)}", [^()]*(?:\([^()]*\)[^()]*)*\),\s*', "", flags, count=1)
        if not n:
            new, n = re.subn(rf',\s*\("{re.escape(flag)}", [^()]*(?:\([^()]*\)[^()]*)*\)(?=\):)', "", flags, count=1)
        if not n:
            raise SystemExit(f"cannot drop {flag} from the command check")
        add(_b(f"L-flag{flag}", LND, flags, new, *ld))
    add(_b("L-prefix-off", LND, '    if "--no-enable-prefix-caching" not in cmd or "--enable-prefix-caching" in cmd:',
           "    if False:", *ld))
    for id_, line in (("L-log-prefix", '    if "enable_prefix_caching=False" not in text:'),
                      ("L-log-revision", '    if f"revision={c.revision}" not in text:'),
                      ("L-log-tp", '    if not re.search(rf"\\btensor_parallel_size={c.tp}(?![\\w.])", text):'),
                      ("L-log-quant", "    if not re.search(rf\"\\bquantization=({'|'.join(map(re.escape, names))})"
                                      "(?![\\w.])\", text):")):
        add(_if_false(id_, LND, line, *ld))
    add(_b("L-engine-stopped", LND, '    if isinstance(erec, dict) and erec.get("engine_stopped") is not True:',
           "    if False:", *ld))
    add(_b("L-pass-count", LND, "    if completed and len(pass_recs) != c.passes:", "    if False:", *ld))
    add(_b("L-pass-file", LND, "            if completed:\n                probs.append(f\"{c.id}: no {path.name}\")",
           "            if False:\n                probs.append(f\"{c.id}: no {path.name}\")", *ld))
    add(_b("L-record-fields", LND, "        if bad:\n            probs.append", "        if False:\n            probs.append",
           *ld))
    add(_b("L-record-pass", LND, '               or r.get("pass") != k]', "               ]", *ld))
    add(_b("L-rescored", LND, "            (probs if completed else res.warnings).append(f\"{c.id}/{path.name}: {exc}\")",
           "            pass", *ld))
    add(_b("L-partial", LND, "    if not completed:\n        res.warnings.append", "    if False:\n        res.warnings.append",
           *ld))
    add(_b("L-sha", LND, '    if not sha or not re.fullmatch(r"[0-9a-f]{40}", sha):', "    if not sha:", *ld))
    add(_b("L-never-over", LND, "    if dest.exists():", "    if False:", *ld))
    add(_b("L-unexplained-missing", LND, "                if not why:", "                if False:", *ld))
    add(_b("L-scores-match", LND, '            if [p.get("score") for p in theirs] != [p["score"] for p in mine["passes"]]:',
           "            if False:", *ld))
    add(_b("L-layout", LND, '                       rf"(?:{cid})/(?:run\\.json|records-p[0-9]\\.jsonl|engine\\.log|logs/'
                            'engine\\.json))$")', '                       rf"(?:{cid})/(?:run\\.json|records-p[0-9]\\.jsonl'
                            '|engine\\.log|logs/engine\\.json))")', *ld))
    add(_b("L-check-only", LND, "        if res.problems or not apply:", "        if res.problems:", *ld))
    # ---- the report (ibench.n51_report)
    rp = (T_RP,)
    add(_b("R-schema-pct", REP, "                if share > float(pct):", "                if False:", *rp))
    add(_b("R-not-landed", REP, '        if row["state"] == "not landed":\n            row["verdict"]',
           '        if False:\n            row["verdict"]', *rp))
    # (no break of state()'s "missing" case: a missing row has no score, so its difference is None and quality.verdict
    # already leaves it, and every quantised row of its model, unjudged; Q-no-diff covers that)
    add(_b("R-stopped-unscored", REP, '            if row["stopped"] is None:\n                row["score"]',
           '            if True:\n                row["score"]', *rp))
    add(_b("R-rule", REP, '        v = quality.verdict(c.precision, state(row), diff, rule=d["rule"],',
           '        v = quality.verdict(c.precision, state(row), diff, rule="point",', *rp))
    add(_b("R-int8", REP, '                            label_int8=d["int8"] == "labelled",',
           "                            label_int8=True,", *rp))
    add(_b("R-reference-state", REP, "reference=state(ref) if ref is not row else None)", "reference=None)", *rp))
    add(_b("R-twice", REP, "            if cid in out:", "            if False:", *rp))
    add(_b("R-failed-all-passes", REP,
           '            row["failed_requests"] = sum(r.get("error") == "transport" for rows_k in passes for r in rows_k)',
           '            row["failed_requests"] = sum(r.get("error") == "transport" for r in passes[0])', *rp))
    add(_b("R-fp16-failed", REP, '            elif row["score"] and not row.get("failed_requests"):',
           '            elif row["score"]:', *rp))
    add(_b("R-schema", REP, "    return validate(\"quality\", df)", "    return df", *rp))
    return out


def _rerender(tree: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(tree / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([str(ROOT / ".venv" / "bin" / "python"), "-m", "ibench.cli", "quality", "notebooks",
                    "--repo-root", str(tree)], cwd=tree, env=env, check=True, capture_output=True)


if __name__ == "__main__":
    m._rerender = _rerender
    m.DRIFT_TESTS = "not exactly_what_the_plan_renders"
    sys.exit(m.main(make_breaks=breaks, doc=__doc__))
