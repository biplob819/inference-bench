"""N3.1: the sweep plan, its owner slots, grid expansion into blocks, GPU-time estimates from N2.1's measured rerun,
Kaggle session packing and per-session manifests. CPU only; nothing here starts an engine."""
from __future__ import annotations

import importlib.util
import json
import math
import re
import shutil
from datetime import datetime
from pathlib import Path

import pytest

from ibench import cli, sweep
from ibench.sweep import OWNER_KEYS, OWNER_TO_SET, PlanError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sup = _load("n31_support", HERE / "n31_support.py")


def _proposal_blocks():
    plan = sweep.load_plan("n31")
    return plan, sweep.expand(plan, plan.decisions(proposal=True))


# ---------------------------------------------------------------- owner slots stay OWNER TO SET (OD-1..OD-10)

# The owner's answers of 2026-12-09 (D-10), written out (L-11): the plan must hold exactly these.
D10 = {
    "models": {"small": "qwen2.5-0.5b", "mid": "qwen2.5-1.5b", "large": "qwen2.5-7b"},
    "precisions": ["fp16", "awq-int4", "gptq-int4", "gptq-int8"],
    "concurrency": [1, 4, 16, 64],
    "repeats": 3,
    "spread_rule": {"base_pct": 5.0, "ttft_pct_high": None, "high_from_concurrency": None},
    "spec_decode": {"target": "mid", "precision": "fp16", "cell": "short", "methods": [
        {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2},
        {"method": "draft_model", "draft": "small", "num_speculative_tokens": 4}]},
    "rerun_failed": "none",
    "cells": {"grid": ["short"], "extra": ["medium", "long"], "extra_precision": "fp16", "extra_roles": ["small", "mid"]},
    "tp_comparison": {"model": "large", "precision": "awq-int4"},
    "prefix_cache": {"model": "mid", "precision": "fp16", "cell": "shared-system-prompt"},
    "kaggle_hours": {"max_h": 20, "from": "2026-12-12"},
}


def test_the_plan_holds_the_owners_answers_and_pins_the_committed_prereg():
    plan = sweep.load_plan("n31")
    assert set(D10) == set(OWNER_KEYS)
    assert plan.raw["owner"] == D10
    assert plan.unfilled() == []
    assert plan.decisions(proposal=False) == D10
    assert plan.raw["prereg_sha256"] == sup.n31_prereg_sha(ROOT)        # through amendment 2 (amendment 3 is N4.1's)


def test_the_owner_chose_the_proposal_and_it_fits_the_owners_kaggle_hours():
    plan = sweep.load_plan("n31")
    assert plan.raw["proposal"] == D10
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, False)
    assert len(ss) == 5 and sum(s.estimate_h for s in ss) <= D10["kaggle_hours"]["max_h"]
    assert "OD-10 allows up to 20 h from 2026-12-12: fits" in sweep.summary(plan, ROOT, False)


def test_an_owner_slot_left_open_still_refuses(tmp_path):
    raw = sup.filled_raw()
    raw["owner"]["repeats"] = OWNER_TO_SET
    with pytest.raises(PlanError, match="unfilled owner decisions: OD-4a repeats"):
        sup.load(raw, tmp_path).decisions(proposal=False)


def test_the_proposal_answers_every_owner_decision():
    plan = sweep.load_plan("n31")
    assert set(plan.raw["proposal"]) == set(OWNER_KEYS)


def test_a_filled_plan_gives_the_owners_decisions(tmp_path):
    plan = sup.load(sup.filled_raw(), tmp_path)
    assert plan.unfilled() == []
    assert plan.decisions(proposal=False)["precisions"] == ["fp16", "awq-int4", "gptq-int4", "gptq-int8"]


# Written out, not read from ibench.sweep, so dropping a key there fails its cases here (L-11).
OWNER = {"models": "OD-1", "precisions": "OD-2", "concurrency": "OD-3", "repeats": "OD-4a", "spread_rule": "OD-4b",
         "spec_decode": "OD-5", "rerun_failed": "OD-6", "cells": "OD-7", "tp_comparison": "OD-8",
         "prefix_cache": "OD-9", "kaggle_hours": "OD-10"}


def test_the_written_out_owner_keys_are_the_plans():
    assert OWNER == OWNER_KEYS


@pytest.mark.parametrize("key", list(OWNER))
def test_each_owner_slot_left_unset_refuses_the_decisions(key, tmp_path):
    raw = sup.filled_raw()
    raw["owner"][key] = OWNER_TO_SET
    plan = sup.load(raw, tmp_path)
    assert plan.unfilled() == [f"{OWNER[key]} {key}"]
    with pytest.raises(PlanError, match=f"{OWNER[key]} {key}"):
        plan.decisions(proposal=False)


@pytest.mark.parametrize("key", list(OWNER))
def test_each_owner_slot_missing_refuses_the_decisions(key, tmp_path):
    raw = sup.filled_raw()
    del raw["owner"][key]
    assert sup.load(raw, tmp_path).unfilled() == [f"{OWNER[key]} {key}"]


@pytest.mark.parametrize("value", ["[X]", "TBD", "TODO", "<value>", "____", "OWNER TO SET (pending)", "", "  ", None])
def test_every_kind_of_placeholder_counts_as_unset(value, tmp_path):
    raw = sup.filled_raw()
    raw["owner"]["rerun_failed"] = value
    assert sup.load(raw, tmp_path).unfilled() == ["OD-6 rerun_failed"]


@pytest.mark.parametrize("sha", ["OWNER TO SET", "abc", "0" * 63, "G" * 64, None])
def test_the_plans_prereg_sha256_must_be_a_sha256(sha, tmp_path):
    raw = sup.filled_raw()
    raw["prereg_sha256"] = sha
    assert sup.load(raw, tmp_path).unfilled() == ["prereg_sha256 (sha256 of docs/prereg.md through amendment 2)"]


# ---------------------------------------------------------------- the plan's facts

@pytest.mark.parametrize("licence", ["other", "qwen-research", "", None])
def test_a_model_without_an_apache_or_mit_licence_is_refused_when_the_plan_loads(tmp_path, licence):
    raw = sup.filled_raw()
    raw["models"]["qwen2.5-1.5b"]["licence"] = licence
    with pytest.raises(PlanError, match="licence .* is not one the PRD allows"):
        sup.load(raw, tmp_path)


def test_every_planned_model_is_pinned_and_apache_or_mit_licensed():
    plan = sweep.load_plan("n31")
    for m in plan.models.values():
        assert len(m.revision) == 40 and m.licence in ("apache-2.0", "mit"), m.key
        assert all(len(rev) == 40 for _, rev in m.variants.values())
    assert plan.models["qwen2.5-0.5b"].revision == "7ae557604adf67be50417f59c2c2f167def9a775"   # N2.1's pin
    assert "qwen2.5-3b" not in plan.models       # Qwen2.5-3B-Instruct is qwen-research licensed (spec, sources)


def test_the_plan_pins_a_tag_that_is_not_created_yet():
    plan = sweep.load_plan("n31")
    assert plan.tag == "v0.3.0"


@pytest.mark.parametrize("field, bad, needle", [
    ("revision", "main", "40-character"),
    ("variant_revision", "abc", "40-character"),
    ("variant_precision", "int3", "unknown precision"),
])
def test_a_plan_with_an_unpinned_or_unknown_model_entry_is_refused(field, bad, needle, tmp_path):
    raw = sup.filled_raw()
    m = raw["models"]["qwen2.5-0.5b"]
    if field == "revision":
        m["revision"] = bad
    elif field == "variant_revision":
        m["variants"]["awq-int4"]["revision"] = bad
    else:
        m["variants"][bad] = m["variants"].pop("awq-int4")
    with pytest.raises(PlanError, match=needle):
        sup.load(raw, tmp_path)


# ---------------------------------------------------------------- expansion

def test_the_proposal_expands_into_these_blocks():
    _, blocks = _proposal_blocks()
    assert [b.id for b in blocks] == [
        "small-fp16-tp1-short", "small-awq-int4-tp1-short", "small-gptq-int4-tp1-short", "small-gptq-int8-tp1-short",
        "small-fp16-tp1-medium", "small-fp16-tp1-long",
        "mid-awq-int4-tp1-short", "mid-gptq-int4-tp1-short", "mid-gptq-int8-tp1-short",
        "mid-fp16-tp1-medium", "mid-fp16-tp1-long",
        "mid-fp16-tp1-shared-system-prompt", "mid-fp16-tp1-shared-system-prompt-pc",
        "mid-fp16-tp1-short", "mid-fp16-tp1-short-sd-ngram", "mid-fp16-tp1-short-sd-draft",
        "large-fp16-tp2-short", "large-gptq-int4-tp1-short", "large-gptq-int8-tp1-short",
        "large-awq-int4-tp1-short", "large-awq-int4-tp2-short"]


def test_every_block_has_the_n21_rerun_shape_and_the_proposed_levels():
    _, blocks = _proposal_blocks()
    for b in blocks:
        assert (b.requests, b.warmup, b.warmup_pass, b.repeats) == (64, 20, True, 3), b.id
        assert b.concurrency == (1, 4, 16, 64) and b.api == "completions"
        assert (b.max_model_len, b.gpu_memory_utilization) == (4096, 0.85)
        assert b.runs == 12 and b.warmup_runs == 4


def test_a_7b_fp16_model_needs_both_t4s_and_everything_else_fits_one():
    _, blocks = _proposal_blocks()
    tp = {b.id: b.tp for b in blocks}
    assert tp["large-fp16-tp2-short"] == 2 and tp["large-awq-int4-tp2-short"] == 2
    assert all(v == 1 for k, v in tp.items() if "-tp1-" in k)
    big = next(b for b in blocks if b.id == "large-fp16-tp2-short")
    assert big.weights_gb == pytest.approx(7.616 * 2.0) and big.cuda_visible_devices == "0,1"


def test_each_block_takes_its_checkpoint_and_revision_from_the_plan():
    _plan, blocks = _proposal_blocks()
    by = {b.id: b for b in blocks}
    assert (by["large-gptq-int8-tp1-short"].model, by["large-gptq-int8-tp1-short"].revision) == (
        "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8", "6711f2b6fc95545efe6018c469eca6832e28cefd")
    assert by["mid-fp16-tp1-short"].model == "Qwen/Qwen2.5-1.5B-Instruct"


def test_prefix_caching_is_compared_on_the_shared_prefix_cell_and_speculative_decoding_against_its_baseline():
    _, blocks = _proposal_blocks()
    by = {b.id: b for b in blocks}
    off, on = by["mid-fp16-tp1-shared-system-prompt"], by["mid-fp16-tp1-shared-system-prompt-pc"]
    assert (off.prefix_cache, on.prefix_cache) == (False, True) and off.cell == on.cell == "shared-system-prompt"
    assert by["mid-fp16-tp1-short-sd-ngram"].speculative_config == {
        "method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}
    assert by["mid-fp16-tp1-short-sd-draft"].speculative_config == {
        "method": "draft_model", "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775", "num_speculative_tokens": 4,
        "draft_tensor_parallel_size": 1}
    assert by["mid-fp16-tp1-short"].spec_decode == "off"
    groups = {b.group for b in blocks if b.group}
    assert groups == {"mid-pc", "mid-sd", "large-tp"}
    assert {b.id for b in blocks if b.group == "mid-sd"} == {
        "mid-fp16-tp1-short", "mid-fp16-tp1-short-sd-ngram", "mid-fp16-tp1-short-sd-draft"}
    assert {b.id for b in blocks if b.group == "large-tp"} == {"large-awq-int4-tp1-short", "large-awq-int4-tp2-short"}


def test_a_draft_model_with_another_vocabulary_is_refused(tmp_path):
    """vLLM 0.34 needs the same vocabulary size: Qwen2.5-0.5B (151936) cannot draft for Qwen2.5-7B (152064)."""
    raw = sup.filled_raw()
    raw["owner"]["spec_decode"]["target"] = "large"
    raw["owner"]["spec_decode"]["precision"] = "awq-int4"
    with pytest.raises(PlanError, match="same vocabulary size"):
        sweep.expand(sup.load(raw, tmp_path), raw["owner"])


@pytest.mark.parametrize("key, bad, needle", [
    ("cells", {"grid": ["tiny"], "extra": [], "extra_precision": "fp16"}, "no cell named"),
    ("precisions", ["fp16", "int3"], "unknown precision"),
    ("models", {"small": "qwen2.5-0.5b", "mid": "nope", "large": "qwen2.5-7b"}, "not a model in the plan"),
    ("rerun_failed", "twice", "rerun_failed must be one of"),
    ("spec_decode", {"target": "mid", "precision": "fp16", "cell": "short", "methods": [{"method": "medusa"}]},
     "is not a speculative method of vllm"),
    ("spec_decode", {"target": "mid", "precision": "fp16", "cell": "short",
                     "methods": [{"method": "ngram", "num_speculative_tokens": 4, "seed": 1}]}, "not allowed"),
])
def test_a_decision_outside_the_plan_is_refused(key, bad, needle, tmp_path):
    raw = sup.filled_raw()
    raw["owner"][key] = bad
    with pytest.raises((PlanError, ValueError), match=needle):
        sweep.expand(sup.load(raw, tmp_path), raw["owner"])


def test_a_model_without_a_quantised_checkpoint_is_listed_never_invented(tmp_path):
    raw = sup.filled_raw()
    raw["owner"]["models"]["mid"] = "phi-3.5-mini"
    raw["owner"]["spec_decode"]["methods"] = raw["owner"]["spec_decode"]["methods"][:1]
    plan = sup.load(raw, tmp_path)
    blocks = sweep.expand(plan, raw["owner"])
    assert not [b for b in blocks if b.role == "mid" and b.precision != "fp16"]
    assert sweep.missing_variants(plan, raw["owner"]) == [
        "mid phi-3.5-mini awq-int4", "mid phi-3.5-mini gptq-int4", "mid phi-3.5-mini gptq-int8"]


def test_a_model_that_needs_more_gpus_than_the_host_has_is_refused(tmp_path):
    raw = sup.filled_raw()
    raw["kaggle"]["host_gpus"] = 1
    plan = sup.load(raw, tmp_path)
    with pytest.raises(PlanError, match="needs 2 GPUs; the host has 1"):
        sweep.expand(plan, raw["owner"])


@pytest.mark.parametrize(("where", "want"), [
    (lambda m: m.update(revision="main"), "model qwen2.5-1.5b: revision must be a 40-character commit sha"),
    (lambda m: m["variants"]["awq-int4"].update(revision="main"),
     "model qwen2.5-1.5b awq-int4: revision must be a 40-character commit sha"),
    (lambda m: m["variants"].update({"fp8": {"id": "x", "revision": "0" * 40}}),
     "model qwen2.5-1.5b: unknown precision 'fp8'"),
])
def test_every_checkpoint_in_the_plan_is_pinned_to_a_commit_and_a_known_precision(tmp_path, where, want):
    raw = sup.filled_raw()
    where(raw["models"]["qwen2.5-1.5b"])
    with pytest.raises(PlanError, match=re.escape(want)):
        sup.load(raw, tmp_path)


def test_a_baseline_whose_runs_differ_in_request_count_is_refused(tmp_path):
    base = tmp_path / "base"
    shutil.copytree(ROOT / "results" / "n21-run2", base)
    run = next(base.glob("raw/*/run.json"))
    data = json.loads(run.read_text())
    data["requests"] = 32
    run.write_text(json.dumps(data))
    raw = sup.filled_raw()
    raw["estimate"]["baseline"] = str(base)
    plan = sup.load(raw, tmp_path)
    with pytest.raises(PlanError, match="runs differ in requests per run"):
        sweep.baseline(ROOT, plan)


def test_a_tp1_comparison_of_a_model_that_needs_two_gpus_is_refused(tmp_path):
    raw = sup.filled_raw()
    raw["owner"]["tp_comparison"] = {"model": "large", "precision": "fp16"}
    with pytest.raises(PlanError, match="does not fit 1 GPU"):
        sweep.expand(sup.load(raw, tmp_path), raw["owner"])


# ---------------------------------------------------------------- estimates from N2.1's measured rerun (L-12)

def _ts(s):
    return datetime.fromisoformat(s).timestamp()


def test_the_baseline_is_reproduced_from_the_committed_rerun():
    """Recomputed here from results/n21-run2 independently of ibench.sweep.baseline."""
    base_dir = ROOT / "results" / "n21-run2"
    rec = json.loads(next((base_dir / "logs").glob("*.json")).read_text())
    runs = sorted((_ts(json.loads(f.read_text())["started_at"]), json.loads(f.read_text())["concurrency"], f.parts[-3])
                  for f in list(base_dir.glob("raw/*/run.json")) + list(base_dir.glob("warmup/*/run.json")))
    assert len(runs) == 12
    ends = [t for t, _, _ in runs[1:]] + [_ts(rec["finished_at"])]
    want: dict[int, list[float]] = {}
    for (t, c, folder), e in zip(runs, ends, strict=True):
        if folder == "raw":                        # a warm-up pass (20 requests) is not a timed run's length
            want.setdefault(c, []).append(e - t)
    base = sweep.baseline(ROOT, sweep.load_plan("n31"))
    assert base.run_s == {c: round(sum(v) / len(v), 3) for c, v in want.items()}
    assert base.run_s == {1: 65.667, 4: 17.0, 16: 6.667}
    assert base.requests == 64
    assert base.engine_start_s == runs[0][0] - _ts(rec["started_at"]) == 123.0
    session = json.loads((base_dir / "session.json").read_text())
    assert base.setup_s == pytest.approx(session["steps_min"]["setup"] * 60)


def test_run_time_scales_with_requests_per_run_against_the_baselines_64(tmp_path):
    raw = sup.filled_raw(small=False)
    raw["run_shape"]["requests"] = 32
    plan = sup.load(raw, tmp_path)
    base = sweep.baseline(ROOT, plan)
    half = {b.id: b for b in sweep.expand(plan, raw["owner"])}["small-fp16-tp1-short"]
    full_plan, blocks = _proposal_blocks()
    full = {b.id: b for b in blocks}["small-fp16-tp1-short"]
    a, b = sweep.estimate(plan, base, half), sweep.estimate(full_plan, base, full)
    levels = 65.667 + 17.0 + 6.667 + 6.667
    assert a.runs_s == pytest.approx(levels * 3 / 2 + levels * 20 / 64, abs=0.1)     # warm-up pass unchanged
    assert a.runs_s < b.runs_s


def test_unmeasured_levels_are_interpolated_and_flat_above_the_highest_measured_one():
    base = sweep.baseline(ROOT, sweep.load_plan("n31"))
    assert sweep.run_seconds(base, 1) == 65.667
    assert sweep.run_seconds(base, 2) == pytest.approx(math.sqrt(65.667 * 17.0))
    assert sweep.run_seconds(base, 8) == pytest.approx(math.sqrt(17.0 * 6.667))
    assert sweep.run_seconds(base, 64) == sweep.run_seconds(base, 32) == 6.667


def test_a_block_estimate_is_the_measured_baseline_scaled_by_the_named_assumptions():
    plan, blocks = _proposal_blocks()
    base = sweep.baseline(ROOT, plan)
    by = {b.id: b for b in blocks}
    levels = 65.667 + 17.0 + 6.667 + 6.667
    runs = levels * 3 + levels * 20 / 64          # 3 timed repeats of 64 requests + 1 warm-up pass of 20 per level
    e = sweep.estimate(plan, base, by["small-fp16-tp1-short"])
    assert e.factor == 1.0 and e.runs_s == pytest.approx(runs, abs=0.1)
    assert e.start_s == pytest.approx(123.0, abs=0.1)
    assert e.total_s == pytest.approx((123.0 + runs + 30) * 1.5, abs=0.2)
    big = sweep.estimate(plan, base, by["large-fp16-tp2-short"])
    assert big.factor == pytest.approx(7.616 / 0.494 / (2 * 0.6), rel=1e-3)
    gb = 7.616 * 2.0
    assert big.start_s == pytest.approx(123.0 + (gb - 0.988) * 5 + (gb - 0.988) / 0.151 + 60, abs=0.2)
    again = sweep.estimate(plan, base, by["large-fp16-tp2-short"], download=False)
    assert again.start_s == pytest.approx(big.start_s - (gb - 0.988) / 0.151, abs=0.2)
    small_awq = sweep.estimate(plan, base, by["small-awq-int4-tp1-short"])
    assert small_awq.factor == 1.0                       # never estimated faster than the measured baseline
    long = sweep.estimate(plan, base, by["small-fp16-tp1-long"])
    assert long.factor == pytest.approx((256 + 2048 * 0.1) / (128 + 128 * 0.1), rel=1e-3)


# ---------------------------------------------------------------- sessions

def test_sessions_fit_the_cap_keep_comparisons_together_and_cover_every_block_once():
    plan, blocks = _proposal_blocks()
    base = sweep.baseline(ROOT, plan)
    ss = sweep.sessions(plan, base, blocks)
    cap = plan.raw["kaggle"]["session_cap_h"]
    assert sweep.over_cap(plan, ss) == [] and all(s.estimate_h <= cap for s in ss)
    order = [b.id for s in ss for b in s.blocks]
    assert order == [b.id for b in blocks]                       # every block once, in plan order
    where = {b.id: s.id for s in ss for b in s.blocks}
    for g in {b.group for b in blocks if b.group}:
        assert len({where[b.id] for b in blocks if b.group == g}) == 1, g
    total = sum(s.estimate_h for s in ss)
    assert total <= plan.raw["kaggle"]["week_quota_h"]
    assert [s.id for s in ss] == [f"s{i}" for i in range(1, len(ss) + 1)]


def test_a_model_is_downloaded_once_per_session():
    plan, blocks = _proposal_blocks()
    base = sweep.baseline(ROOT, plan)
    for s in sweep.sessions(plan, base, blocks):
        seen = set()
        for b in s.blocks:
            assert s.estimates[b.id] == sweep.estimate(plan, base, b, download=b.model not in seen)
            seen.add(b.model)


def test_a_block_over_the_cap_gets_its_own_session_and_is_reported(tmp_path):
    raw = sup.filled_raw(small=False)
    raw["kaggle"]["session_cap_h"] = 0.5
    plan = sup.load(raw, tmp_path)
    blocks = sweep.expand(plan, raw["owner"])
    ss = sweep.sessions(plan, sweep.baseline(ROOT, plan), blocks)
    over = sweep.over_cap(plan, ss)
    assert over and all(len(next(s for s in ss if s.id == sid).blocks) == 1 or
                        next(s for s in ss if s.id == sid).blocks[0].group for sid in over)


# ---------------------------------------------------------------- manifests

def test_each_session_manifest_lists_its_blocks_with_the_exact_bench_command(tmp_path):
    plan, blocks = _proposal_blocks()
    base = sweep.baseline(ROOT, plan)
    for s in sweep.sessions(plan, base, blocks):
        m = sweep.session_manifest(plan, s, proposal=True)
        assert m["session_id"] == s.id and m["tag"] == "v0.3.0" and "proposal" in m["source"]
        assert [b["id"] for b in m["blocks"]] == [b.id for b in s.blocks]
        json.dumps(m, allow_nan=False)
        for mb, b in zip(m["blocks"], s.blocks, strict=True):
            args = cli._parser().parse_args(["bench", *mb["bench_argv"]])
            assert (args.engine, args.model, args.revision, args.precision, args.tp) == (
                "vllm", b.model, b.revision, b.precision, b.tp)
            assert args.prefix_cache is b.prefix_cache and args.spec_decode == b.spec_decode
            assert args.speculative_config == b.speculative_json
            assert args.concurrency == list(b.concurrency) and args.warmup_pass is True
            assert (args.sweep, args.block, str(args.results)) == ("n31", b.id, f"results/{b.id}")
            assert args.engine_arg == [] and args.provider == "kaggle"
            assert mb["deadline_s"] == math.ceil(s.estimates[b.id].total_s * 1.5) == args.deadline_s
            assert mb["step_budget_min"] * 60 > mb["deadline_s"]           # bench stops itself before the budget
            assert mb["cuda_visible_devices"] == ("0,1" if b.tp == 2 else "0")


def test_every_session_fits_kaggles_session_limit_even_at_its_budgets():
    plan, blocks = _proposal_blocks()
    base = sweep.baseline(ROOT, plan)
    for s in sweep.sessions(plan, base, blocks):
        m = sweep.session_manifest(plan, s, proposal=True)
        k = plan.raw["kaggle"]
        assert (k["setup_budget_min"], k["package_budget_min"], k["build_budget_min"], k["spread_budget_min"]) == (
            30, 5, 3, 2)
        budget_min = 30 + 5 + sum(b["step_budget_min"] + 3 + 2 for b in m["blocks"])
        assert budget_min <= plan.raw["kaggle"]["session_max_h"] * 60, s.id


def test_the_bench_args_of_a_filled_plans_block_match_it_exactly(tmp_path):
    raw = sup.filled_raw()
    plan = sup.load(raw, tmp_path)
    for b in sweep.expand(plan, raw["owner"]):
        args = cli._parser().parse_args(["bench", *b.bench_argv(sweep="x", deadline_s=60, results="r")])
        assert sweep.check_bench_against_block(args, plan, b.id) == []


def test_the_drift_check_names_the_engine_when_it_is_not_vllm(tmp_path):
    # ibench bench only reaches this check for --engine vllm; the check itself still holds the engine to the plan
    raw = sup.filled_raw()
    plan = sup.load(raw, tmp_path)
    b = sweep.expand(plan, raw["owner"])[0]
    args = cli._parser().parse_args(["bench", *b.bench_argv(sweep="x", deadline_s=60, results="r")])
    args.engine = "mock"
    assert any(d.startswith("--engine is 'mock'") for d in sweep.check_bench_against_block(args, plan, b.id))


def test_a_workload_cell_name_that_is_not_a_safe_folder_name_is_refused(tmp_path):
    # block ids become folder names under results/; a cell name from the workload file is the one free part
    text = (ROOT / "src" / "ibench" / "workloads" / "v1.yaml").read_text().replace(
        "  - {name: short,", "  - {name: Short_X, prompt_tokens: 128, output_tokens: 128}\n  - {name: short,")
    (tmp_path / "w.yaml").write_text(text)
    raw = sup.filled_raw(cells={"grid": ["Short_X"]})
    raw["run_shape"]["workload"] = str(tmp_path / "w.yaml")
    plan = sup.load(raw, tmp_path)
    with pytest.raises(sweep.PlanError, match="block id .*Short_X.* is not a safe folder name"):
        sweep.expand(plan, raw["owner"])
