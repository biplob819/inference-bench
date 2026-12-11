#!/usr/bin/env python3
"""Single-key break check (L-2, L-11) of N3.1's new refusals and guards.

Each break changes one thing (one key of a set a guard loops over, or one guard) in a scratch copy of this checkout,
runs the tests that should notice, and restores the file. A break is CAUGHT when a test fails, SURVIVED when they
all pass, ERROR when pytest cannot even collect (an import or syntax error is not a catch), TIMEOUT when the run
outlives --timeout (its whole process group is killed).

    python3 harness/mutate_n31.py --work <scratch dir>            # green baseline, then every break
    python3 harness/mutate_n31.py --work <dir> --only L-tp-run    # some breaks
    python3 harness/mutate_n31.py --check                         # every break applies exactly once; nothing runs
    python3 harness/mutate_n31.py --list

The copy runs on this checkout's .venv with PYTHONPATH pointing at the copy's src/, so the copy's code is what is
imported (subprocesses inherit it). Breaks of the notebook templates re-render the copy's committed notebooks, and
the byte-for-byte test is then deselected: the notebook's behaviour must be what fails. Breaks of landing and report
code reuse one session zip made by the unbroken code (IBENCH_N31_SESSION_CACHE, made by the baseline). Nothing in
the copy writes bytecode: a break that keeps a file's size, written in the same second as the last restore, would
otherwise load the stale .pyc. A lock keeps two runs from sharing a work folder. Results: <work>/mutations.tsv.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH, SWEEP, NB, LAND, REP = ("tests/test_n31_bench.py", "tests/test_n31_sweep.py", "tests/test_n31_notebook.py",
                               "tests/test_n31_land.py", "tests/test_n31_report.py")
N21_LAND, N21_CLAIMS = "tests/test_n21_land.py", "tests/test_n21_claims.py"
DRIFT_TESTS = "not exactly_what_the_plan_renders and not embeds_its_own_session_manifest"

SRC = "src/ibench/"
PREREG, CLI, SRV, LND, SWP = (SRC + "prereg.py", SRC + "cli.py", SRC + "server.py", SRC + "land.py",
                              SRC + "sweep.py")
SNB, SLD, SRP = SRC + "sweep_notebook.py", SRC + "sweep_land.py", SRC + "sweep_report.py"


@dataclass(frozen=True)
class Break:
    id: str
    file: str
    old: str
    new: str
    tests: tuple[str, ...]
    cache: bool = False            # landing/report code: reuse the baseline's session zip
    rerender: bool = False         # notebook template: re-render the committed notebooks, deselect the drift test


def _b(id_, file, old, new, *tests, cache=False, rerender=False):
    return Break(id_, file, old, new, tuple(tests), cache, rerender)


SLOT_LABELS = ["Models", "Precisions", "Concurrency levels", "Repeats", "Spread rule", "Speculative decoding",
               "Re-run rule", "Workload cells", "Tensor parallel comparison", "Prefix caching comparison"]
WANT_KEYS = ["engine", "model", "revision", "precision", "tp", "prefix_cache", "spec_decode", "speculative_config",
             "cell", "concurrency", "requests", "warmup", "repeats", "warmup_pass", "max_model_len",
             "gpu_memory_utilization", "api", "engine_arg"]
SESSION_STR = ["provider", "sweep_id", "session_id", "tag", "commit", "vllm_spec", "kernel_python", "vllm", "torch",
               "torch_cuda", "venv_python", "prereg_sha256", "cuda_device_order", "started_at", "finished_at"]
SESSION_STR_TEXT = ('SESSION_STR_KEYS = ("provider", "sweep_id", "session_id", "tag", "commit", "vllm_spec", '
                    '"kernel_python", "vllm",\n                    "torch", "torch_cuda", "venv_python", '
                    '"prereg_sha256", "cuda_device_order", "started_at",\n                    "finished_at")')
BLOCK_KEYS = ["failed_step", "error", "error_tail", "skipped", "engine_command", "bench_stop_reason", "minutes", "exit"]
BLOCK_KEYS_TEXT = ('BLOCK_KEYS = ("failed_step", "error", "error_tail", "skipped", "engine_command", '
                   '"bench_stop_reason", "minutes",\n              "exit")')
SESSION_EQ = ['("provider", "kaggle"), ', '("sweep_id", plan.sweep_id), ', '("session_id", manifest["session_id"]),',
              '("tag", sweep.session_tag(plan, manifest["session_id"])),', '("commit", sha), ', '("cuda_device_order", "PCI_BUS_ID"),',
              '("prereg_sha256", plan.raw["prereg_sha256"])']


def _without(text: str, item: str, items: list[str]) -> str:
    """`text` (a tuple or dict literal) with one quoted key dropped."""
    out, n = re.subn(rf'"{re.escape(item)}",\s*', "", text, count=1)
    if not n:
        out, n = re.subn(rf',\s*"{re.escape(item)}"', "", text, count=1)
    if not n:
        raise SystemExit(f"cannot drop {item!r} from {text!r}")
    return out


def _drop_entry(text: str, key: str) -> str:
    """`text` (a dict literal) with the entry `"key": value` dropped."""
    out, n = re.subn(rf'"{re.escape(key)}": [^,}}]+,\s*', "", text, count=1)
    if not n:
        out, n = re.subn(rf',\s*"{re.escape(key)}": [^,}}]+', "", text, count=1)
    if not n:
        raise SystemExit(f"cannot drop {key!r} from {text!r}")
    return out


def _span(file: str, start: str, end: str) -> str:
    """The text of `file` from `start` through `end` (both included), as it stands in this checkout."""
    text = (ROOT / file).read_text(encoding="utf-8")
    i = text.index(start)
    return text[i:text.index(end, i) + len(end)]


def breaks() -> list[Break]:
    out: list[Break] = []
    add = out.append
    # ---- the N3.1 prereg guard (ibench.prereg)
    add(_b("P-owner-to-set-kind", PREREG, r'r"|\bOWNER TO SET\b")', r'r"|\bNEVER-MATCHES\b")', BENCH, N21_CLAIMS, SWEEP))
    add(_b("P-amendment-absent", PREREG,
           "        return [f\"docs/prereg.md has no '{N31_AMENDMENT[3:]}' (write it from the owner's decisions: "
           "ibench sweep prereg)\"]", "        return []", BENCH))
    add(_b("P-slot-missing", PREREG, "            out.append(f\"amendment 2 has no '{label}' slot ({od})\")",
           "            pass", BENCH))
    add(_b("P-slot-empty", PREREG, "            out.append(f\"amendment 2 slot '{label}' ({od}) is empty\")",
           "            pass", BENCH))
    add(_b("P-base-guard-first", PREREG, "    if base:\n        return base\n    text = (repo_root",
           "    if False:\n        return base\n    text = (repo_root", BENCH))
    add(_b("P-amendment-scope", PREREG, "    body = body if end < 0 else body[:end]", "    body = body", BENCH))
    slots = _span(PREREG, "N31_SLOTS = {", "}")
    for label in SLOT_LABELS:
        add(_b(f"P-slot-{label.lower().replace(' ', '-')}", PREREG, slots, _drop_entry(slots, label), BENCH))
    # ---- ibench bench refusals (ibench.cli)
    for key, old in (("tp", '"tp": lambda a: a.tp != 1'), ("prefix-cache", '"prefix_cache": lambda a: a.prefix_cache'),
                     ("spec-decode", '"spec_decode": lambda a: a.spec_decode != "off"'),
                     ("precision", '"precision": lambda a: a.precision != "fp16"')):
        add(_b(f"C-feature-{key}", CLI, old, old.split(":")[0] + ": lambda a: False", BENCH))
    add(_b("C-features-without-sweep", CLI, "    if features and not args.sweep:", "    if False:", BENCH))
    add(_b("C-plan-decisions", CLI, "        plan = load_plan(args.sweep)\n        plan.decisions(proposal=False)",
           "        plan = load_plan(args.sweep)", BENCH))
    add(_b("C-n31-prereg", CLI, "    if unfilled:\n        raise SystemExit(f\"refusing a measured sweep run: the {plan.label}",
           "    if False:\n        raise SystemExit(f\"refusing a measured sweep run: the {plan.label}", BENCH))
    add(_b("C-prereg-sha", CLI, '    if sha != plan.raw["prereg_sha256"]:', "    if False:", BENCH))
    add(_b("C-drift", CLI, "    drift = check_bench_against_block(args, plan, args.block)\n    if drift:",
           "    drift = check_bench_against_block(args, plan, args.block)\n    if False:", BENCH))
    add(_b("C-prereg-drift", CLI, "    if differs:\n        raise SystemExit(f\"refusing a measured sweep run: the plan's",
           "    if False:\n        raise SystemExit(f\"refusing a measured sweep run: the plan's", BENCH))
    drift = "            for label, text in want.items() if slots.get(label) != text]"
    for label in SLOT_LABELS:
        add(_b(f"W-prereg-slot-{label.lower().replace(' ', '-')}", SWP, drift,
               drift.replace("if slots.get", f'if label != "{label}" and slots.get'), BENCH))
    add(_b("W-prereg-high-ttft", SWP,
           '    if rule.get("ttft_pct_high") is not None and rule.get("high_from_concurrency") is not None:',
           "    if False:", BENCH))
    add(_b("W-prereg-no-precisions", SWP, ' or "none on the grid (only the comparison blocks run)",', ",", LAND))
    add(_b("C-measured-only", CLI, "    if not simulated:\n        _refuse_unplanned_measured(args)",
           "    if False:\n        _refuse_unplanned_measured(args)", BENCH))
    add(_b("C-sweep-block-pair", CLI, "    if bool(args.sweep) != bool(args.block):", "    if False:", BENCH))
    add(_b("C-tp-positive", CLI, "    if args.tp < 1:", "    if False:", BENCH))
    add(_b("C-speculative-called", CLI,
           "    problem = speculative_problem(args.spec_decode, args.speculative_config, args.tp, args.engine)\n"
           "    if problem:",
           "    problem = speculative_problem(args.spec_decode, args.speculative_config, args.tp, args.engine)\n"
           "    if False:",
           BENCH))
    add(_b("S-off-with-config", CLI,
           'return "--speculative-config needs --spec-decode ngram or draft" if config is not None else None',
           "return None", BENCH))
    add(_b("S-config-missing", CLI, "    if config is None:\n        return f\"--spec-decode {spec_decode} needs",
           "    if False:\n        return f\"--spec-decode {spec_decode} needs", BENCH))
    add(_b("S-not-json", CLI, "    except ValueError:\n        return f\"--speculative-config is not JSON: {config!r}\"",
           "    except ValueError:\n        cfg = {}", BENCH))
    add(_b("S-not-object", CLI, "    if not isinstance(cfg, dict):\n        return \"--speculative-config must be",
           "    if False:\n        return \"--speculative-config must be", BENCH))
    add(_b("S-method-match", CLI, "    if SPEC_METHODS.get(method) != spec_decode:",
           "    if SPEC_METHODS.get(method) is None:", BENCH))
    add(_b("S-extra-keys", CLI, "    extra = sorted(set(cfg) - SPEC_KEYS[method])\n    if extra:",
           "    extra = sorted(set(cfg) - SPEC_KEYS[method])\n    if False:", BENCH))
    add(_b("S-tokens-bool", CLI, "if not isinstance(n, int) or isinstance(n, bool) or n < 1:",
           "if not isinstance(n, int) or n < 1:", BENCH))
    add(_b("S-tokens-positive", CLI, "if not isinstance(n, int) or isinstance(n, bool) or n < 1:",
           "if not isinstance(n, int) or isinstance(n, bool) or n < 0:", BENCH))
    add(_b("S-draft-model", CLI, '        if not isinstance(cfg.get("model"), str) or not cfg["model"]:',
           "        if False:", BENCH))
    add(_b("S-draft-revision", CLI, '        if not re.fullmatch(r"[0-9a-f]{40}", str(cfg.get("revision", ""))):',
           "        if False:", BENCH))
    add(_b("S-draft-tp", CLI, '        if cfg.get("draft_tensor_parallel_size") not in (1, tp):',
           '        if cfg.get("draft_tensor_parallel_size") not in (1, tp, 3):', BENCH))
    add(_b("H-hash-when-set-off", CLI,
           "    out.update({k: run[k] for k in HASHED_WHEN_SET if run.get(k) is not None})", "    out.update({})",
           BENCH))
    add(_b("H-hash-when-set-always", CLI,
           "    out.update({k: run[k] for k in HASHED_WHEN_SET if run.get(k) is not None})",
           "    out.update({k: run.get(k) for k in HASHED_WHEN_SET})", BENCH))
    # ---- engine command (ibench.server)
    add(_b("V-reserved-speculative", SRV, '"--gpu-memory-utilization",\n                        "--speculative-config")',
           '"--gpu-memory-utilization")', BENCH))
    add(_b("V-speculative-flag", SRV, '            cmd += ["--speculative-config", spec.speculative_json()]',
           "            pass", BENCH))
    for prec in ("awq-int4", "gptq-int4", "gptq-int8"):
        q = "awq" if prec.startswith("awq") else "gptq"
        lead = "only the GPU will show.\n    " if prec == "awq-int4" else ""      # SGLang's map has the same awq line
        add(_b(f"V-quant-{prec}", SRV, f'{lead}"{prec}": ["--quantization", "{q}", "--dtype", "float16"],',
               f'{lead}"{prec}": ["--dtype", "float16"],', BENCH))
    for q, names in (("awq", ("awq", "awq_marlin", "auto_awq")), ("gptq", ("gptq", "gptq_marlin", "auto_gptq"))):
        text = f'"{q}": {names!r}'.replace("'", '"')
        for name in names:
            add(_b(f"V-log-name-{name}", SRV, text, text.replace(f'"{name}", ', "").replace(f', "{name}"', ""),
                   LAND, cache=True))
    # ---- ibench land, the per-block contract (ibench.land)
    add(_b("L-tp-run", LND, 'bad_values("tp_size", lambda v: v == c.tp_size)', 'bad_values("tp_size", lambda v: True)',
           LAND, N21_LAND, cache=True))
    add(_b("L-prefix-run", LND, "lambda v: v is c.prefix_cache)", "lambda v: True)", LAND, N21_LAND, cache=True))
    add(_b("L-spec-decode-run", LND, 'bad_values("spec_decode", lambda v: v == c.spec_decode)',
           'bad_values("spec_decode", lambda v: True)', LAND, N21_LAND, cache=True))
    add(_b("L-prefix-flag-run", LND, 'check("prefix_cache_flag", lambda v: v == c.prefix_cache_flag',
           'check("prefix_cache_flag", lambda v: True', LAND, N21_LAND, cache=True))
    add(_b("L-speculative-run", LND, 'check("speculative_config", lambda v: v == c.speculative_config',
           'check("speculative_config", lambda v: True', LAND, cache=True))
    add(_b("L-speculative-n21", LND, 'bad_values("speculative_config", lambda v: v is None)',
           'bad_values("speculative_config", lambda v: True)', N21_LAND, BENCH, cache=True))
    add(_b("L-v03-keys", LND, "    required = RUN_LANDED_D7 | (RUN_FIELDS_V03 if c.require_v03 else frozenset())",
           "    required = RUN_LANDED_D7", LAND, cache=True))
    add(_b("L-pair-quantization", LND,
           "        if self.quantization is not None:\n            pairs.append((\"--quantization\"",
           "        if False:\n            pairs.append((\"--quantization\"", LAND, cache=True))
    add(_b("L-pair-speculative", LND,
           "        if self.speculative_config is not None:\n            pairs.append((\"--speculative-config\"",
           "        if False:\n            pairs.append((\"--speculative-config\"", LAND, cache=True))
    add(_b("L-pair-tp", LND, '("--tensor-parallel-size", str(self.tp_size))', '("--tensor-parallel-size",)', LAND,
           cache=True))
    add(_b("L-cmd-opposite-prefix", LND, "    if other in cmd:", "    if False:", LAND, N21_LAND, cache=True))
    add(_b("L-cmd-fp16-quant", LND, '    if c.quantization is None and "--quantization" in cmd:\n        out.append('
           '"sets --quantization for an FP16 run")\n    if c.speculative_config is None and "--speculative-config"',
           '    if False:\n        out.append("sets --quantization for an FP16 run")\n    if c.speculative_config is None '
           'and "--speculative-config"', LAND, cache=True))
    add(_b("L-cmd-off-speculative", LND, '    if c.speculative_config is None and "--speculative-config" in cmd:',
           "    if False:", LAND, cache=True))
    add(_b("L-log-opposite-prefix", LND, '    if f"enable_prefix_caching={not c.prefix_cache}" in text:',
           "    if False:", LAND, N21_LAND, cache=True))
    add(_b("L-log-prefix-absent", LND, '    elif f"enable_prefix_caching={c.prefix_cache}" not in text:',
           "    elif False:", LAND, N21_LAND, cache=True))
    add(_b("L-log-v03-skipped", LND, "    if not c.require_v03:\n        return\n    # N3.1",
           "    if True:\n        return\n    # N3.1", LAND, cache=True))
    add(_b("L-log-tp", LND, '    if not re.search(rf"\\btensor_parallel_size={c.tp_size}(?![\\w.])", text):',
           "    if False:", LAND, cache=True))
    add(_b("L-log-quantization", LND,
           "    if not re.search(rf\"\\bquantization=({'|'.join(map(re.escape, names))})(?![\\w.])\", text):",
           "    if False:", LAND, cache=True))
    add(_b("L-log-speculative", LND, '    if (c.speculative_config is None) != ("speculative_config=None" in text):',
           "    if False:", LAND, cache=True))
    add(_b("L-run-id-deeper", LND, ', f"*/*/*/{rid}")', ")", LAND, cache=True))
    # ---- the plan (ibench.sweep)
    owner = _span(SWP, "OWNER_KEYS = {", "}")
    for key in ("models", "precisions", "concurrency", "repeats", "spread_rule", "spec_decode", "rerun_failed",
                "cells", "tp_comparison", "prefix_cache", "kaggle_hours"):
        add(_b(f"W-owner-key-{key}", SWP, owner, _drop_entry(owner, key), SWEEP, BENCH))
    want = _span(SWP, "    want = {", '"engine_arg": []}')
    for key in WANT_KEYS:
        add(_b(f"W-drift-{key}", SWP, want, _drop_entry(want, key), BENCH, SWEEP))
    add(_b("W-block-unknown", SWP, "    if block_id not in blocks:\n        return [f\"--block",
           "    if False:\n        return [f\"--block", BENCH))
    add(_b("W-fit", SWP, "    elif tp < need:", "    elif False:", SWEEP))
    add(_b("W-host-gpus", SWP, '    if tp > int(plan.raw["kaggle"]["host_gpus"]):', "    if False:", SWEEP))
    add(_b("W-draft-vocab", SWP, "            if draft.vocab != model.vocab:", "            if False:", SWEEP))
    add(_b("W-spec-keys", SWP, "        extra = set(config) - SPEC_KEYS[method]\n        if extra:",
           "        extra = set(config) - SPEC_KEYS[method]\n        if False:", SWEEP))
    add(_b("W-spec-method", SWP, "        if method not in ENGINE_SPEC_METHODS[plan.engine]:", "        if False:", SWEEP))
    add(_b("W-block-id", SWP, "    if not _ID_RE.fullmatch(bid):", "    if False:", SWEEP))
    add(_b("W-role", SWP, '        if dec["models"].get(role) not in plan.models:', "        if False:", SWEEP))
    add(_b("W-precision", SWP, "        if p not in PRECISION_ARGS:\n            raise PlanError(f\"OD-2",
           "        if False:\n            raise PlanError(f\"OD-2", SWEEP))
    add(_b("W-rerun-rule", SWP, '    if dec.get("rerun_failed") not in RERUN_RULES:', "    if False:", SWEEP))
    add(_b("W-missing-variant", SWP, '            if p != "fp16" and p not in model.variants:\n                continue',
           '            if False:\n                continue', SWEEP))
    unfilled = "        return not value.strip() or bool(PLACEHOLDER.search(value))"
    add(_b("W-unfilled-empty", SWP, unfilled, "        return bool(PLACEHOLDER.search(value))", SWEEP))
    add(_b("W-unfilled-placeholder", SWP, unfilled, "        return not value.strip()", SWEEP))
    add(_b("W-unfilled-none", SWP, "    if value is None:\n        return True", "    if value is None:\n        return False",
           SWEEP))
    add(_b("W-owner-key-missing", SWP, "if key not in owner or _unfilled(owner[key])",
           "if key in owner and _unfilled(owner[key])", SWEEP))
    add(_b("W-prereg-sha", SWP, 'if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):',
           "if not isinstance(sha, str):", SWEEP, BENCH))
    add(_b("W-decisions", SWP, "        if missing:\n            raise PlanError(f\"the {self.label} plan has unfilled",
           "        if False:\n            raise PlanError(f\"the {self.label} plan has unfilled", SWEEP, BENCH))
    add(_b("W-licence", SWP, '        if m.get("licence") not in LICENCES:', "        if False:", SWEEP))
    add(_b("W-licence-set", SWP, 'LICENCES = ("apache-2.0", "mit")', 'LICENCES = ("apache-2.0", "mit", "other")',
           SWEEP))
    add(_b("W-variant-revision", SWP, '            if not _SHA_RE.fullmatch(str(v.get("revision", ""))):',
           "            if False:", SWEEP))
    add(_b("W-model-revision", SWP,
           '        if not _SHA_RE.fullmatch(str(m.get("revision", ""))):\n            raise PlanError(f"model {key}: '
           'revision', '        if False:\n            raise PlanError(f"model {key}: revision', SWEEP))
    add(_b("W-variant-precision", SWP, "            if prec not in PRECISION_ARGS:", "            if False:", SWEEP))
    add(_b("W-group-unit", SWP, "        if units and b.group is not None and units[-1][-1].group == b.group:",
           "        if False:", SWEEP))
    add(_b("W-session-cap", SWP, "        if cur is None or used + sum(x.total_s for x in e.values()) > cap_s:",
           "        if cur is None:", SWEEP))
    add(_b("W-download-once", SWP, "out_[b.id] = estimate(plan, base, b, download=b.model not in seen)",
           "out_[b.id] = estimate(plan, base, b, download=True)", SWEEP))
    add(_b("W-over-cap", SWP, "    return [s.id for s in ss if s.estimate_h > cap]", "    return []", SWEEP))
    add(_b("W-estimate-floor", SWP, "factor = max(1.0, factor) * cell_factor", "factor = factor * cell_factor",
           SWEEP))
    add(_b("W-requests-scale", SWP, "    runs *= factor * block.requests / base.requests", "    runs *= factor",
           SWEEP))
    add(_b("W-baseline-requests", SWP, "    if len(requests) != 1:", "    if False:", SWEEP))
    add(_b("W-baseline-timed-only", SWP, '        if folder == "raw":          # timed runs only',
           "        if True:                     # timed runs only", SWEEP))
    # ---- ibench land-sweep (ibench.sweep_land)
    for key in SESSION_STR:
        add(_b(f"SL-session-key-{key}", SLD, SESSION_STR_TEXT, _without(SESSION_STR_TEXT, key, SESSION_STR), LAND,
               cache=True))
    for key in ("driver_cuda", "session_hours"):
        text = 'SESSION_NUM_KEYS = ("driver_cuda", "session_hours")'
        add(_b(f"SL-session-key-{key}", SLD, text, _without(text, key, []), LAND, cache=True))
    for key in ("failed_step", "error", "error_tail"):
        text = 'SESSION_NULLABLE_KEYS = ("failed_step", "error", "error_tail")'
        add(_b(f"SL-session-key-{key}", SLD, text, _without(text, key, []), LAND, cache=True))
    for key in BLOCK_KEYS:
        add(_b(f"SL-block-key-{key}", SLD, BLOCK_KEYS_TEXT, _without(BLOCK_KEYS_TEXT, key, BLOCK_KEYS), LAND,
               cache=True))
    for item in SESSION_EQ:
        add(_b(f"SL-session-equal-{item.split(chr(34))[1]}", SLD, item, "", LAND, cache=True))
    add(_b("SL-session-dates", SLD,
           "            except ValueError:\n                p.append(f\"session.json: {key} {s[key]!r} is not YYYY",
           "            except ValueError:\n                (f\"session.json: {key} {s[key]!r} is not YYYY", LAND,
           cache=True))
    add(_b("SL-session-num-range", SLD, "        elif not _is_num(s[key]) or s[key] < 0:",
           "        elif not _is_num(s[key]):", LAND, cache=True))
    add(_b("SL-two-t4s", SLD, '    elif sum("T4" in g for g in gpus) < 2:', '    elif sum("T4" in g for g in gpus) < 1:',
           LAND, cache=True))
    add(_b("SL-gpus-list", SLD, "    if not isinstance(gpus, list) or not all(isinstance(g, str) for g in gpus):",
           "    if not isinstance(gpus, (list, str)):", LAND, cache=True))
    add(_b("SL-blocks-exact", SLD, "    if not isinstance(blocks, dict) or sorted(blocks) != sorted(ids):",
           "    if not isinstance(blocks, dict) or not set(ids) <= set(blocks):", LAND, cache=True))
    add(_b("SL-block-keys", SLD, "        if not isinstance(info, dict) or any(k not in info for k in BLOCK_KEYS):",
           "        if not isinstance(info, dict):", LAND, cache=True))
    add(_b("SL-set-aside-same", SLD, "def _same(a: Path, b: Path) -> bool:\n",
           "def _same(a: Path, b: Path) -> bool:\n    return False\n", LAND, cache=True))
    add(_b("SL-set-aside-any", SLD, "        if _same(e, theirs):", "        if True:", LAND, cache=True))
    add(_b("SL-listed-runs", SLD, "            if d.name not in listed:", "            if False:", LAND, cache=True))
    add(_b("SL-missing-needs-reason", SLD, "        if why_not:\n            res.warnings.append(f\"{bid}: not run",
           "        if True:\n            res.warnings.append(f\"{bid}: not run", LAND, cache=True))
    add(_b("SL-stopped-partial", SLD, '    stopped = isinstance(stop, str) and stop != "completed"',
           "    stopped = False", LAND, cache=True))
    add(_b("SL-record-block", SLD,
           '    if isinstance(rec, dict) and (rec.get("sweep") is None or rec.get("block") != bid):', "    if False:",
           LAND, cache=True))
    add(_b("SL-engine-log", SLD, '    if not (broot / "logs").is_dir() or not any((broot / "logs").glob("*.log")):',
           "    if False:", LAND, cache=True))
    add(_b("SL-manifest-differs", SLD, "    elif got is not None and got != manifest:", "    elif False:", LAND,
           cache=True))
    add(_b("SL-manifest-missing", SLD, '    if got is None and not session.get("failed_step"):', "    if False:",
           LAND, cache=True))
    add(_b("SL-prereg-plan", SLD, '    if prereg and prereg != plan.raw["prereg_sha256"]:', "    if False:", LAND,
           cache=True))
    add(_b("SL-nothing-to-land", SLD, '    if not any(state != "missing" for state in res.blocks.values()):',
           "    if False:", LAND, cache=True))
    add(_b("SL-unknown-session", SLD, "    if manifest is None:\n        res.problems.append(f\"session",
           "    if False:\n        res.problems.append(f\"session", LAND, cache=True))
    add(_b("SL-partial-marker", SLD, "        if res.partial:\n            marker = {",
           "        if False:\n            marker = {", LAND, cache=True))
    for field_, old, new in (("tp", 'tp_size=block["tp"]', "tp_size=1"),
                             ("gpus", 'gpus_used=block["tp"]', "gpus_used=1"),
                             ("visible", 'cuda_visible_devices=block["cuda_visible_devices"]',
                              'cuda_visible_devices="0"'),
                             ("prefix", 'prefix_cache=block["prefix_cache"]', "prefix_cache=False"),
                             ("spec-decode", 'spec_decode=block["spec_decode"]', 'spec_decode="off"'),
                             ("speculative", 'speculative_config=block["speculative_config"]',
                              "speculative_config=None"),
                             ("quantization", "quantization=quant,", "quantization=None,"),
                             ("require-v03", "require_v03=True)", "require_v03=False)"),
                             ("revision", 'revision=block["revision"]', 'revision="main"'),
                             ("warmup-passes", 'warmup_passes=1 if block["warmup_pass"] else 0', "warmup_passes=0")):
        add(_b(f"SL-contract-{field_}", SLD, old, new, LAND, cache=True))
    # ---- the session notebook (ibench.sweep_notebook)
    nb = (NB,)
    add(_b("N-wipe-results", SNB, 'measured("setup", "rm -rf results && mkdir results")',
           'measured("setup", "mkdir -p results")', *nb, rerender=True))
    add(_b("N-pci-order", SNB, 'os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"',
           'os.environ["CUDA_DEVICE_ORDER"] = "FASTEST_FIRST"', *nb, rerender=True))
    add(_b("N-two-gpus", SNB, 'os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"', 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"',
           *nb, rerender=True))
    add(_b("N-narrow-gpus", SNB, "bench = f\"CUDA_VISIBLE_DEVICES={b['cuda_visible_devices']} {VENV}",
           "bench = f\"CUDA_VISIBLE_DEVICES=0,1 {VENV}", *nb, rerender=True))
    add(_b("N-session-clock", SNB, "    if FAILED is None and budget_s > left:", "    if False:", *nb, rerender=True))
    add(_b("N-weights-kept", SNB,
           "            shutil.rmtree(f\"{HF_HOME}/hub/models--{repo_id.replace('/', '--')}\", ignore_errors=True)",
           "            pass", *nb, rerender=True))
    add(_b("N-weights-early", SNB, "        if last == i:", "        if True:", *nb, rerender=True))
    add(_b("N-failed-block-stops", SNB, '    if info["failed_step"] or info["skipped"]:\n        return False',
           '    if False:\n        return False', *nb, rerender=True))
    add(_b("N-prereg-pin", SNB, "sys.exit(None if h == '{PREREG_SHA256}' else", "sys.exit(None if True else", *nb,
           rerender=True))
    add(_b("N-probe-two-gpus", SNB, '\\"import torch, vllm, ibench; assert torch.cuda.device_count() >= 2',
           '\\"import torch, vllm, ibench; assert torch.cuda.device_count() >= 1', *nb, rerender=True))
    add(_b("N-manifest-written", SNB, "        json.dump(MANIFEST, f, indent=2, sort_keys=True)",
           "        json.dump({}, f)", *nb, rerender=True))
    add(_b("N-bench-budget", SNB, 'f"bench:{{_b[\'id\']}}": _b["step_budget_min"],', 'f"bench:{{_b[\'id\']}}": 1,', *nb,
           rerender=True))
    add(_b("N-spread-repeats", SNB, "--min-repeats {b['repeats']}", "--min-repeats 1", *nb, rerender=True))
    add(_b("N-zip", SNB, '    run("package", f"cd {REPO} && zip -qr {ZIP} results", cwd=WORK)', "    pass", *nb,
           rerender=True))
    for key, old in (("commit", '    "commit": _out(f"git -C {REPO} rev-parse HEAD") or None, '),
                     ("cuda-order", '"cuda_device_order": os.environ["CUDA_DEVICE_ORDER"], '),
                     ("prereg", '"prereg_sha256": _sha256(f"{REPO}/docs/prereg.md"),'),
                     ("blocks", '"blocks": blocks, ')):
        add(_b(f"N-session-{key}", SNB, old, "", *nb, rerender=True))
    # ---- pre-run review of v0.3.0: the saved output (L-16), the fetch step, diagnostics, the OD-10 budget
    add(_b("N-clone-saved", SNB, 'REPO = "/tmp/ibclone"      # the clone, its .git and its results/ stay outside the saved output',
           'REPO = f"{{WORK}}/inference-bench"', *nb, rerender=True))
    # (no break of the fetch short-circuit: block_step already refuses any step of a failed block, so the bench never
    # runs after a failed fetch either way; N-failed-block-stops covers that refusal)
    add(_b("N-fetch-once", SNB, "    need = [w for w in want if w not in fetched]", "    need = want", *nb, rerender=True))
    add(_b("N-fetch-clock", SNB, '                + (BUDGET_MIN[f"fetch:{bid}"] if need else 0)) * 60', ") * 60", *nb,
           rerender=True))
    add(_b("N-diagnostics", SNB, '    "diagnostics": {"nvidia_smi_topo": _out("nvidia-smi topo -m"), "dev_shm": _out("df -h /dev/shm")},'
           "   # not checked\n", "", *nb, rerender=True))
    add(_b("N-fetch-budget-size", SNB, 'float(k["fetch_slowdown"]) / 60)', "1 / 60)", *nb, rerender=True))
    add(_b("B-worst-cap", SNB, '    return min(minutes / 60, float(k["session_max_h"]))', "    return minutes / 60",
           "tests/test_n31_budget.py"))
    budget = ("tests/test_n31_budget.py",)
    add(_b("B-over-limit", CLI, "    if used + others + worst > limit:", "    if False:", *budget))
    add(_b("B-landed-again", CLI, "    if args.session in landed:", "    if False:", *budget))
    add(_b("B-hours-type", CLI,
           "        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or hours < 0:",
           "        if hours is None:", *budget))
    add(_b("B-hours-summed", CLI, "        used += float(hours)", "        used += 0.0", *budget))
    # ---- the report (ibench.sweep_report)
    add(_b("R-high-threshold", SRP, "    if high is not None and start is not None and concurrency >= int(start):",
           "    if False:", REP))
    add(_b("R-high-from", SRP, "concurrency >= int(start):", "concurrency > int(start):", REP))
    add(_b("R-tokens-judged", SRP, 'ok = tps_pct <= float(rule["base_pct"]) and ttft_pct <= ttft_limit(rule, concurrency)',
           "ok = ttft_pct <= ttft_limit(rule, concurrency)", REP))
    add(_b("R-ttft-judged", SRP, 'ok = tps_pct <= float(rule["base_pct"]) and ttft_pct <= ttft_limit(rule, concurrency)',
           'ok = tps_pct <= float(rule["base_pct"])', REP))
    add(_b("R-undefined-fails", SRP, '        return "FAIL"                      # a zero median',
           '        return "PASS"                      # a zero median', REP))
    add(_b("R-valid-only", SRP, 'valid = [i for i, v in enumerate(c["valid"]) if v]',
           'valid = list(range(len(c["valid"])))', REP))
    add(_b("R-landed-twice", SRP, "                if b.name in out:", "                if False:", REP))
    add(_b("R-partial", SRP, '"partial" if states.get(b.name) == "partial" else "landed"', '"landed"', REP))
    add(_b("R-p95-ok-only", SRP, 'reqs["run_id"].isin(run_ids) & reqs["ok"]', 'reqs["run_id"].isin(run_ids)', REP))
    add(_b("R-all-pass", SRP, '"all_pass": counts["PASS"] == len(rows) and bool(rows)', '"all_pass": True', REP))
    return out


# ---------------------------------------------------------------- running

def _copy_tree(work: Path) -> Path:
    tree = work / "tree"
    if tree.exists():
        shutil.rmtree(tree)
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"], check=True, capture_output=True).stdout
    for rel in filter(None, files.decode().split("\0")):
        src = ROOT / rel
        if src.is_file():
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, tree / rel)
    return tree


def _pytest(tree: Path, work: Path, tests: tuple[str, ...], cache: bool, deselect: str | None,
            timeout: int) -> tuple[str, float, str]:
    env = {**os.environ, "PYTHONPATH": str(tree / "src"), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}       # a same-size break written in the same second would load stale .pyc
    env.pop("IBENCH_N31_SESSION_CACHE", None)
    if cache:
        env["IBENCH_N31_SESSION_CACHE"] = str(work / "cache")
    cmd = [str(ROOT / ".venv" / "bin" / "python"), "-m", "pytest", "-q", "-x", "-c", "pyproject.toml", "-o",
           "addopts=", "-p", "pytest_asyncio.plugin", "-p", "no:cacheprovider", *tests]
    if deselect:
        cmd += ["-k", deselect]
    start = time.monotonic()
    p = subprocess.Popen(cmd, cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return "TIMEOUT", time.monotonic() - start, out.decode(errors="replace")
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)       # anything the tests left in the group
        except ProcessLookupError:
            pass
    text = out.decode(errors="replace")
    outcome = {0: "SURVIVED", 1: "CAUGHT"}.get(p.returncode, "ERROR")
    return outcome, time.monotonic() - start, text


def _rerender(tree: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(tree / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([str(ROOT / ".venv" / "bin" / "python"), "-m", "ibench.cli", "sweep", "notebooks", "--repo-root",
                    str(tree)], cwd=tree, env=env, check=True, capture_output=True)


def check(items: list[Break]) -> list[str]:
    problems = []
    seen = set()
    for b in items:
        if b.id in seen:
            problems.append(f"{b.id}: duplicate id")
        seen.add(b.id)
        n = (ROOT / b.file).read_text(encoding="utf-8").count(b.old)
        if n != 1:
            problems.append(f"{b.id}: {b.file} holds the text {n} times, want 1: {b.old!r}")
        if b.old == b.new:
            problems.append(f"{b.id}: the break changes nothing")
    return problems


def main(argv: list[str] | None = None, make_breaks=None, doc: str | None = None) -> int:
    ap = argparse.ArgumentParser(description=(doc or __doc__).split("\n\n")[0])
    ap.add_argument("--work", type=Path, help="scratch folder (outside the repo)")
    ap.add_argument("--only", nargs="*", help="break ids to run")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true", help="each break applies exactly once; run nothing")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per pytest run")
    ap.add_argument("--no-baseline", action="store_true", help="skip the green baseline (not for a counted pass)")
    args = ap.parse_args(argv)
    items = (make_breaks or breaks)()
    if args.list:
        for b in items:
            print(f"{b.id}\t{b.file}\t{' '.join(b.tests)}")
        return 0
    problems = check(items)
    if args.check or problems:
        print("\n".join(problems) or f"{len(items)} breaks, each applies exactly once")
        return 1 if problems else 0
    if args.work is None:
        ap.error("--work is required to run")
    work = args.work.resolve()
    if work == ROOT or ROOT in work.parents:
        ap.error("--work must be outside the repo")
    work.mkdir(parents=True, exist_ok=True)
    lock = (work / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"another run holds {work / '.lock'}", file=sys.stderr)
        return 2
    if args.only:
        unknown = set(args.only) - {b.id for b in items}
        if unknown:
            ap.error(f"unknown break ids: {sorted(unknown)}")
        items = [b for b in items if b.id in args.only]
    tree = _copy_tree(work)
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    if not args.no_baseline:
        tests = tuple(sorted({t for b in items for t in b.tests}))
        outcome, secs, text = _pytest(tree, work, tests, cache=True, deselect=None, timeout=args.timeout * 3)
        (logs / "baseline.log").write_text(text)
        print(f"baseline ({len(tests)} files): {'green' if outcome == 'SURVIVED' else outcome} in {secs:.0f} s",
              flush=True)
        if outcome != "SURVIVED":
            print(text[-3000:])
            return 1
    rows = []
    for b in items:
        path = tree / b.file
        original = path.read_text(encoding="utf-8")
        try:
            path.write_text(original.replace(b.old, b.new, 1), encoding="utf-8")
            if b.rerender:
                _rerender(tree)
            outcome, secs, text = _pytest(tree, work, b.tests, b.cache, DRIFT_TESTS if b.rerender else None,
                                          args.timeout)
        finally:
            path.write_text(original, encoding="utf-8")
            if b.rerender:
                _rerender(tree)
        (logs / f"{b.id}.log").write_text(text)
        failed = next((ln for ln in text.splitlines() if ln.startswith(("FAILED", "ERROR"))), "")
        rows.append((b.id, outcome, f"{secs:.0f}", failed[:200]))
        print(f"{outcome:8} {secs:5.0f} s  {b.id}  {failed[:120]}", flush=True)
    with (work / "mutations.tsv").open("w") as f:
        f.write("id\toutcome\tseconds\tfirst_failure\n")
        f.writelines("\t".join(r) + "\n" for r in rows)
    counts = {k: sum(r[1] == k for r in rows) for k in ("CAUGHT", "SURVIVED", "ERROR", "TIMEOUT")}
    print(f"{len(rows)} breaks: " + ", ".join(f"{k.lower()} {v}" for k, v in counts.items()))
    return 0 if counts["CAUGHT"] == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
