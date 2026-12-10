"""N3.1: tensor parallel, prefix caching, quantised precisions and speculative decoding plumbed through `ibench bench`
into the engine command and run.json (a fixture per field), and the measured-run guard for sweep blocks: refused while
any owner decision or N3.1 prereg slot is unfilled, or when the bench differs from its planned block."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from ibench import cli, gpu, sweep
from ibench.prereg import (
    N31_AMENDMENT,
    N31_SLOTS,
    amendment_slots,
    n31_prereg_unfilled,
    prereg_unfilled,
)
from ibench.results import config_hash
from ibench.server import RESERVED_ENGINE_ARGS, EngineSpec, check_extra_args, engine_command

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sup = _load("n31_support_b", HERE / "n31_support.py")
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
DRAFT = {"method": "draft_model", "model": "Qwen/Qwen2.5-0.5B-Instruct", "revision": REV, "num_speculative_tokens": 4,
         "draft_tensor_parallel_size": 1}


# ---------------------------------------------------------------- the engine command

def test_tensor_parallel_prefix_caching_quantisation_and_speculation_reach_the_vllm_command():
    cmd = engine_command(EngineSpec("vllm", "Qwen/Qwen2.5-7B-Instruct-AWQ", precision="awq-int4", tp_size=2,
                                    prefix_cache=True, revision="b" * 40, speculative_config={"method": "ngram",
                                    "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}))
    pairs = [cmd[i:i + 2] for i in range(len(cmd) - 1)]
    assert ["--tensor-parallel-size", "2"] in pairs and ["--quantization", "awq"] in pairs
    assert ["--dtype", "float16"] in pairs
    assert "--enable-prefix-caching" in cmd and "--no-enable-prefix-caching" not in cmd
    assert ["--speculative-config", ('{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,'
            '"prompt_lookup_min":2}')] in pairs


@pytest.mark.parametrize("precision, quant", [("fp16", None), ("awq-int4", "awq"), ("gptq-int4", "gptq"),
                                              ("gptq-int8", "gptq")])
def test_each_precision_names_its_kernel_and_float16(precision, quant):
    cmd = engine_command(EngineSpec("vllm", "m", precision=precision))
    assert cmd[cmd.index("--dtype") + 1] == "float16"            # T4 (sm75) has no bf16: vLLM refuses it
    if quant is None:
        assert "--quantization" not in cmd
    else:
        assert cmd[cmd.index("--quantization") + 1] == quant


def test_no_speculative_flag_without_a_speculative_config():
    assert "--speculative-config" not in engine_command(EngineSpec("vllm", "m"))


@pytest.mark.parametrize("arg", ["--speculative-config={}", "--speculative_config={}"])
def test_the_speculative_flag_is_reserved_so_engine_arg_cannot_set_it(arg):
    assert "--speculative-config" in RESERVED_ENGINE_ARGS
    with pytest.raises(ValueError, match="sets itself"):
        check_extra_args([arg])


# ---------------------------------------------------------------- run.json: one fixture per field a block sets

@pytest.fixture
def standin(monkeypatch):
    monkeypatch.setattr(cli, "EngineServer", sup.VllmStandIn)


def _two_gpus(monkeypatch):
    monkeypatch.setattr(gpu, "detect_gpu", lambda use=None: gpu.GpuInfo(
        "Tesla T4", use or 1, "580.178.04", "13.0", indices=tuple(range(use or 1)), host_count=2))
    monkeypatch.setattr(gpu, "default_reader", lambda indices=None: sup.two_t4s if indices == [0, 1] else
                        (lambda t: sup.two_t4s(t)[:1]))


def _sweep_bench(tmp_path, raw, block_id, *, results=None, change=None):
    """Run one filled-plan block on the vLLM path (stand-in engine), from its own bench_argv."""
    repo = sup.prereg_repo(tmp_path, raw=raw)
    raw = dict(raw)
    raw["prereg_sha256"] = hashlib.sha256((repo / "docs" / "prereg.md").read_bytes()).hexdigest()
    path = sup.write_plan(tmp_path, raw)
    plan = sweep.load_plan(path)
    block = {b.id: b for b in sweep.expand(plan, raw["owner"])}[block_id]
    res = results or tmp_path / "results"
    argv = block.bench_argv(sweep=str(path), deadline_s=600, results=str(res))
    if change:
        argv = change(argv)
    cli.main(["bench", *argv, "--repo-root", str(repo), "--mock-ttft-ms", "1", "--mock-itl-ms", "0.1"])
    return res, block


def _runs(res, folder="raw"):
    return [json.loads(p.read_text()) for p in sorted((res / folder).glob("*/run.json"))]


def _record(res):
    return json.loads(next((res / "logs").glob("*.json")).read_text())


def test_a_tp2_block_records_two_gpus_used_samples_both_and_passes_tp2(tmp_path, monkeypatch, standin):
    _two_gpus(monkeypatch)
    res, block = _sweep_bench(tmp_path, sup.filled_raw(), "large-fp16-tp2-short")
    run = _runs(res)[0]
    assert (run["tp_size"], run["gpu_count"], run["gpu_index"], run["host_gpu_count"]) == (2, 2, "0,1", 2)
    assert run["model"] == "Qwen/Qwen2.5-7B-Instruct" and run["model_revision"] == block.revision
    rows = [json.loads(ln) for p in res.glob("raw/*/gpu.jsonl") for ln in p.read_text().splitlines()]
    assert {r["gpu_idx"] for r in rows} == {0, 1}
    cmd = _record(res)["engine_command"]
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"


def test_a_tp1_block_on_the_two_t4_host_records_one_gpu_used(tmp_path, monkeypatch, standin):
    _two_gpus(monkeypatch)
    res, _ = _sweep_bench(tmp_path, sup.filled_raw(), "large-awq-int4-tp1-short")
    run = _runs(res)[0]
    assert (run["tp_size"], run["gpu_count"], run["gpu_index"], run["host_gpu_count"]) == (1, 1, "0", 2)


def test_a_prefix_cache_block_records_the_flag_it_passed(tmp_path, monkeypatch, standin):
    _two_gpus(monkeypatch)
    res, _ = _sweep_bench(tmp_path, sup.filled_raw(), "mid-fp16-tp1-shared-system-prompt-pc")
    run = _runs(res)[0]
    assert (run["prefix_cache"], run["prefix_cache_flag"], run["cell"]) == (
        True, "--enable-prefix-caching", "shared-system-prompt")
    off, _ = _sweep_bench(tmp_path / "off", sup.filled_raw(), "mid-fp16-tp1-shared-system-prompt")
    assert (_runs(off)[0]["prefix_cache"], _runs(off)[0]["prefix_cache_flag"]) == (False, "--no-enable-prefix-caching")


def test_a_quantised_block_records_its_precision_and_passes_its_kernel(tmp_path, monkeypatch, standin):
    _two_gpus(monkeypatch)
    res, _ = _sweep_bench(tmp_path, sup.filled_raw(), "large-gptq-int8-tp1-short")
    run = _runs(res)[0]
    assert (run["precision"], run["model"]) == ("gptq-int8", "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8")
    cmd = _record(res)["engine_command"]
    assert cmd[cmd.index("--quantization") + 1] == "gptq"


@pytest.mark.parametrize("block_id, spec, cfg", [
    ("mid-fp16-tp1-short-sd-ngram", "ngram", {"method": "ngram", "num_speculative_tokens": 4,
                                               "prompt_lookup_max": 4, "prompt_lookup_min": 2}),
    ("mid-fp16-tp1-short-sd-draft", "draft", DRAFT),
])
def test_a_speculative_block_records_its_config_in_run_json_and_the_hash(block_id, spec, cfg, tmp_path, monkeypatch,
                                                                          standin):
    _two_gpus(monkeypatch)
    res, _ = _sweep_bench(tmp_path, sup.filled_raw(), block_id)
    run = _runs(res)[0]
    assert run["spec_decode"] == spec
    assert run["speculative_config"] == json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    assert config_hash(cli.hashed_config(run)) == run["config_hash"]
    assert config_hash({k: run[k] for k in cli.HASHED_FIELDS}) != run["config_hash"]   # the config is in the hash
    cmd = _record(res)["engine_command"]
    assert cmd[cmd.index("--speculative-config") + 1] == run["speculative_config"]


def test_a_run_without_speculation_keeps_the_hash_its_n21_fields_give(tmp_path, monkeypatch, standin):
    """config_hash stays reproducible from any run.json: speculative_config is hashed only when set."""
    _two_gpus(monkeypatch)
    res, _ = _sweep_bench(tmp_path, sup.filled_raw(), "mid-fp16-tp1-short")
    run = _runs(res)[0]
    assert run["speculative_config"] is None and run["spec_decode"] == "off"
    assert config_hash({k: run[k] for k in cli.HASHED_FIELDS}) == run["config_hash"]


def test_every_run_and_warmup_pass_of_a_block_shares_the_blocks_configuration(tmp_path, monkeypatch, standin):
    _two_gpus(monkeypatch)
    res, block = _sweep_bench(tmp_path, sup.filled_raw(), "mid-fp16-tp1-short-sd-draft")
    runs, warm = _runs(res), _runs(res, "warmup")
    assert len(runs) == block.runs and len(warm) == block.warmup_runs
    assert {r["config_hash"] for r in runs + warm} == {runs[0]["config_hash"]}
    rec = _record(res)
    assert (rec["sweep"], rec["block"]) == (str(tmp_path / "plan.yaml"), block.id)


@pytest.mark.parametrize("flag, a, b", [
    ("--tp", "1", "2"), ("--precision", "fp16", "awq-int4"), ("--spec-decode", "off", "ngram"),
])
def test_each_new_setting_changes_the_config_hash(flag, a, b, tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "detect_gpu", lambda *x, **k: None)
    monkeypatch.setattr(gpu, "default_reader", lambda *x, **k: None)
    hashes = []
    for v in (a, b):
        res = tmp_path / v
        extra = [flag, v]
        if flag == "--spec-decode" and v == "ngram":
            extra += ["--speculative-config", '{"method":"ngram","num_speculative_tokens":2}']
        cli.main(["bench", "--engine", "mock", "--model", "m", "--cell", "short", "--concurrency", "1", "--requests",
                  "2", "--warmup", "0", "--repeats", "1", "--results", str(res), "--repo-root", str(tmp_path),
                  "--mock-ttft-ms", "1", "--mock-itl-ms", "0.1", *extra])
        hashes.append(_runs(res)[0]["config_hash"])
    assert hashes[0] != hashes[1]


# ---------------------------------------------------------------- speculative flags must agree (one case per rule)

@pytest.mark.parametrize("spec, cfg, needle", [
    ("off", '{"method":"ngram","num_speculative_tokens":2}', "needs --spec-decode ngram or draft"),
    ("ngram", None, "needs --speculative-config"),
    ("ngram", "{nope", "not JSON"),
    ("ngram", "[1]", "must be a JSON object"),
    ("draft", '{"method":"ngram","num_speculative_tokens":2}', "does not match --spec-decode draft"),
    ("ngram", '{"method":"ngram","num_speculative_tokens":2,"seed":1}', "not allowed for ngram"),
    ("ngram", '{"method":"ngram","num_speculative_tokens":0}', "positive integer"),
    ("ngram", '{"method":"ngram","num_speculative_tokens":true}', "positive integer"),
    ("draft", '{"method":"draft_model","num_speculative_tokens":2,"revision":"' + REV + '"}', "names the draft"),
    ("draft", ('{"method":"draft_model","num_speculative_tokens":2,"model":"m","revision":"main",'
              '"draft_tensor_parallel_size":1}'), "pins the draft model"),
    ("draft", '{"method":"draft_model","num_speculative_tokens":2,"model":"m","revision":"' + REV + '",'
              '"draft_tensor_parallel_size":3}', "must be 1 or the target"),
])
def test_speculative_flags_that_disagree_are_refused_before_anything_starts(spec, cfg, needle, tmp_path):
    argv = ["bench", "--engine", "mock", "--model", "m", "--cell", "short", "--results", str(tmp_path / "r"),
            "--repo-root", str(tmp_path), "--spec-decode", spec]
    if cfg is not None:
        argv += ["--speculative-config", cfg]
    with pytest.raises(SystemExit, match=needle):
        cli.main(argv)
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("argv, needle", [(["--sweep", "n31"], "go together"), (["--block", "x"], "go together"),
                                          (["--tp", "0"], "at least 1")])
def test_bench_flag_pairs_and_ranges_are_refused(argv, needle, tmp_path):
    with pytest.raises(SystemExit, match=needle):
        cli.main(["bench", "--engine", "mock", "--model", "m", "--cell", "short", "--results", str(tmp_path / "r"),
                  "--repo-root", str(tmp_path), *argv])


# ---------------------------------------------------------------- the measured-run guard for N3.1 (one case per key)

def _measured(tmp_path, *extra, repo=None):
    argv = ["bench", "--engine", "vllm", "--model", "m", "--revision", REV, "--cell", "short",
            "--results", str(tmp_path / "r"), "--repo-root", str(repo or ROOT), *extra]
    return cli.main(argv)


@pytest.mark.parametrize("feature, extra", [
    ("tp", ["--tp", "2"]), ("prefix_cache", ["--prefix-cache"]),
    ("spec_decode", ["--spec-decode", "ngram", "--speculative-config", '{"method":"ngram","num_speculative_tokens":2}']),
    ("precision", ["--precision", "awq-int4"]),
])
def test_an_n31_configuration_runs_only_as_a_planned_sweep_block(feature, extra, tmp_path):
    assert set(cli.N31_FEATURES) == {"tp", "prefix_cache", "spec_decode", "precision"}
    with pytest.raises(SystemExit, match=rf"refusing a measured run: {feature} make"):
        _measured(tmp_path, *extra)
    assert not (tmp_path / "r").exists()


def _guard(argv: list[str], repo: Path) -> None:
    """The measured-run refusals of `ibench bench` for these bench args, without starting anything."""
    args = cli._parser().parse_args(["bench", *argv, "--repo-root", str(repo)])
    cli._refuse_bad_bench_args(args)
    cli._refuse_unplanned_measured(args)


def test_every_block_of_the_builtin_plan_passes_the_guard_under_the_committed_prereg():
    """The owner answered OD-1 to OD-10 (D-10) and amendment 2 is committed: each planned block may run as planned."""
    plan = sweep.load_plan("n31")
    blocks = sweep.expand(plan, plan.decisions(proposal=False))
    assert len(blocks) == 21
    for b in blocks:
        _guard(b.bench_argv(sweep="n31", deadline_s=600, results="results/x"), ROOT)


def test_the_builtin_plan_still_refuses_a_bench_that_differs_from_its_block(tmp_path):
    plan = sweep.load_plan("n31")
    b = next(b for b in sweep.expand(plan, plan.decisions(proposal=False)) if b.id == "small-fp16-tp1-short")
    argv = _swap(b.bench_argv(sweep="n31", deadline_s=600, results="results/x"), "--concurrency", "1,4,16")
    with pytest.raises(SystemExit, match="--concurrency is .*block small-fp16-tp1-short plans"):
        _guard(argv, ROOT)


@pytest.mark.parametrize("key", ["models", "spread_rule", "kaggle_hours"])
def test_a_plan_with_an_open_owner_decision_is_refused_even_under_a_good_prereg(key, tmp_path):
    raw = sup.filled_raw()
    repo = sup.prereg_repo(tmp_path, raw=raw)
    raw["prereg_sha256"] = hashlib.sha256((repo / "docs" / "prereg.md").read_bytes()).hexdigest()
    raw["owner"][key] = "OWNER TO SET"
    path = sup.write_plan(tmp_path, raw)
    with pytest.raises(SystemExit, match=f"refusing a measured sweep run: the N3.1 plan has unfilled owner decisions: "
                                         f"OD-[0-9ab]+ {key}"):
        _measured(tmp_path, "--sweep", str(path), "--block", "small-fp16-tp1-short", repo=repo)


def test_a_filled_plan_is_refused_while_the_n31_prereg_is_unfilled(tmp_path):
    repo = sup.prereg_repo(tmp_path, sup.base_prereg())   # no amendment 2
    path = sup.write_plan(tmp_path, sup.filled_raw(repo))
    with pytest.raises(SystemExit, match="the N3.1 prereg is not filled"):
        _measured(tmp_path, "--sweep", str(path), "--block", "small-fp16-tp1-short", repo=repo)


def test_a_filled_plan_is_refused_when_the_prereg_is_not_the_one_it_pins(tmp_path):
    repo = sup.prereg_repo(tmp_path)
    raw = sup.filled_raw(repo)
    raw["prereg_sha256"] = "1" * 64
    path = sup.write_plan(tmp_path, raw)
    with pytest.raises(SystemExit, match="not the plan's prereg_sha256"):
        _measured(tmp_path, "--sweep", str(path), "--block", "small-fp16-tp1-short", repo=repo)


def test_a_block_id_the_plan_does_not_have_is_refused(tmp_path):
    repo = sup.prereg_repo(tmp_path)
    path = sup.write_plan(tmp_path, sup.filled_raw(repo))
    with pytest.raises(SystemExit, match="is not a block of plan"):
        _measured(tmp_path, "--sweep", str(path), "--block", "huge-fp16-tp8-short", repo=repo)


def _swap(argv, flag, value):
    out = list(argv)
    if value is None:                        # a store_true flag: drop it, or add it
        if flag in out:
            out.remove(flag)
        else:
            out.insert(0, flag)
        return out
    out[out.index(flag) + 1] = value
    return out


DRIFT = [
    ("model", lambda a: _swap(a, "--model", "Qwen/Qwen2.5-0.5B-Instruct-AWQ")),
    ("revision", lambda a: _swap(a, "--revision", "c" * 40)),
    ("precision", lambda a: _swap(a, "--precision", "gptq-int4")),
    ("tp", lambda a: _swap(a, "--tp", "2")),
    ("prefix_cache", lambda a: _swap(a, "--prefix-cache", None)),
    ("spec_decode", lambda a: _swap(_swap(a, "--spec-decode", "ngram"), "--speculative-config",
                                    '{"method":"ngram","num_speculative_tokens":4}')),
    ("speculative_config", lambda a: _swap(a, "--speculative-config", json.dumps({**DRAFT,
                                                                                  "num_speculative_tokens": 2}))),
    ("cell", lambda a: _swap(a, "--cell", "medium")),
    ("concurrency", lambda a: _swap(a, "--concurrency", "1,4")),
    ("requests", lambda a: _swap(a, "--requests", "3")),
    ("warmup", lambda a: _swap(a, "--warmup", "2")),
    ("repeats", lambda a: _swap(a, "--repeats", "2")),
    ("warmup_pass", lambda a: _swap(a, "--warmup-pass", None)),
    ("max_model_len", lambda a: _swap(a, "--max-model-len", "2048")),
    ("gpu_memory_utilization", lambda a: _swap(a, "--gpu-memory-utilization", "0.8")),
    ("api", lambda a: _swap(a, "--api", "chat")),
    ("engine_arg", lambda a: [*a, "--engine-arg=--seed=1"]),
]


@pytest.mark.parametrize("key, change", DRIFT, ids=[k for k, _ in DRIFT])
def test_a_bench_that_differs_from_its_block_in_any_setting_is_refused(key, change, tmp_path, monkeypatch, standin):
    _two_gpus(monkeypatch)
    with pytest.raises(SystemExit, match=rf"--{key.replace('_', '-')} is .*block mid-fp16-tp1-short-sd-draft plans"):
        _sweep_bench(tmp_path, sup.filled_raw(), "mid-fp16-tp1-short-sd-draft", change=change)
    assert not (tmp_path / "results").exists()


def test_the_drift_cases_cover_every_setting_a_block_fixes():
    assert {k for k, _ in DRIFT} == {"model", "revision", "precision", "tp", "prefix_cache", "spec_decode",
                                     "speculative_config", "cell", "concurrency", "requests", "warmup", "repeats",
                                     "warmup_pass", "max_model_len", "gpu_memory_utilization", "api", "engine_arg"}


# ---------------------------------------------------------------- the N3.1 prereg amendment

# Written out, not read from ibench.prereg, so dropping a slot there fails its cases here (L-11).
SLOTS = {"Models": "OD-1", "Precisions": "OD-2", "Concurrency levels": "OD-3", "Repeats": "OD-4a",
         "Spread rule": "OD-4b", "Speculative decoding": "OD-5", "Re-run rule": "OD-6", "Workload cells": "OD-7",
         "Tensor parallel comparison": "OD-8", "Prefix caching comparison": "OD-9"}


def test_the_written_out_slots_are_the_guards():
    assert SLOTS == N31_SLOTS


def test_this_repos_prereg_is_filled_for_every_node_and_for_the_n31_sweep():
    assert prereg_unfilled(ROOT) == []
    assert n31_prereg_unfilled(ROOT) == []


def test_the_committed_amendment_2_is_exactly_the_builtin_plans_decisions_and_the_plan_pins_it():
    plan = sweep.load_plan("n31")
    text = (ROOT / "docs" / "prereg.md").read_text()
    assert plan.raw["prereg_sha256"] == sup.n31_prereg_sha(ROOT)       # through amendment 2 (amendment 3 is N4.1's)
    assert amendment_slots(text) == sweep.prereg_slots(plan, plan.decisions(proposal=False))
    assert sweep.prereg_drift(plan, amendment_slots(text)) == []
    assert text.count(N31_AMENDMENT + "\n") == 1


def test_the_prereg_slots_are_the_guards_labels():
    plan = sweep.load_plan("n31")
    assert list(sweep.prereg_slots(plan, plan.decisions(proposal=False))) == list(SLOTS)


@pytest.mark.parametrize("label", list(SLOTS))
def test_a_prereg_slot_that_says_other_than_the_plan_refuses_the_run(label, tmp_path):
    raw = sup.filled_raw()
    repo = sup.prereg_repo(tmp_path, sup.prereg_text(raw, {label: "something else, 5%"}))
    raw["prereg_sha256"] = hashlib.sha256((repo / "docs" / "prereg.md").read_bytes()).hexdigest()
    path = sup.write_plan(tmp_path, raw)
    with pytest.raises(SystemExit, match=rf"the plan's decisions are not the prereg's: amendment 2 slot '{label}' says"):
        _measured(tmp_path, "--sweep", str(path), "--block", "small-fp16-tp1-short", repo=repo)


@pytest.mark.parametrize("owner", [{"concurrency": [1, 4]}, {"repeats": 2},
                                   {"spread_rule": {"base_pct": 5.0, "ttft_pct_high": 20.0, "high_from_concurrency": 16}},
                                   {"rerun_failed": "once"}, {"precisions": ["fp16", "awq-int4"]}])
def test_a_plan_whose_decisions_differ_from_the_committed_prereg_is_refused(owner, tmp_path):
    raw = sup.filled_raw(small=False, **owner)
    raw["prereg_sha256"] = sup.n31_prereg_sha(ROOT)          # the committed prereg through amendment 2
    path = sup.write_plan(tmp_path, raw)
    with pytest.raises(SystemExit, match="the plan's decisions are not the prereg's"):
        _measured(tmp_path, "--sweep", str(path), "--block", "small-fp16-tp1-short")


def test_the_spread_rule_slot_names_a_higher_ttft_threshold_when_one_is_set(tmp_path):
    raw = sup.filled_raw(spread_rule={"base_pct": 5.0, "ttft_pct_high": 20.0, "high_from_concurrency": 16})
    assert sup.slots_of(raw)["Spread rule"] == (
        "5% for tokens/s at every concurrency level; TTFT 5% below concurrency 16 and 20% from concurrency 16 on, "
        "the spread as in D-4 and D-6")
    assert sup.slots_of(sup.filled_raw(rerun_failed="once"))["Re-run rule"].startswith("once: ")


def test_a_filled_amendment_passes(tmp_path):
    assert n31_prereg_unfilled(sup.prereg_repo(tmp_path)) == []


@pytest.mark.parametrize("label", list(SLOTS))
def test_each_missing_slot_refuses_n31_runs(label, tmp_path):
    text = sup.prereg_text()
    text = "\n".join(ln for ln in text.splitlines() if not ln.startswith(f"- **{label}**:")) + "\n"
    assert n31_prereg_unfilled(sup.prereg_repo(tmp_path, text)) == [
        f"amendment 2 has no '{label}' slot ({SLOTS[label]})"]


@pytest.mark.parametrize("label", list(SLOTS))
def test_each_slot_left_owner_to_set_refuses_n31_runs(label, tmp_path):
    body = sup.amendment({label: "OWNER TO SET"})
    repo = sup.prereg_repo(tmp_path, sup.base_prereg() + "\n" + body)
    assert n31_prereg_unfilled(repo) == ["OWNER TO SET"]     # the base guard sees the new placeholder kind first


@pytest.mark.parametrize("label", list(SLOTS))
def test_each_empty_slot_refuses_n31_runs(label, tmp_path):
    body = sup.amendment({label: ""})
    repo = sup.prereg_repo(tmp_path, sup.base_prereg() + "\n" + body)
    assert n31_prereg_unfilled(repo) == [f"amendment 2 slot '{label}' ({SLOTS[label]}) is empty"]


@pytest.mark.parametrize("value", ["[X]", "TBD", "TODO", "<N>", "{value}", "XX%", "____", "(date)", "OWNER TO SET", ""])
def test_every_placeholder_kind_in_a_slot_refuses_n31_runs(value, tmp_path):
    body = sup.amendment({"Spread rule": value})
    repo = sup.prereg_repo(tmp_path, sup.base_prereg() + "\n" + body)
    assert n31_prereg_unfilled(repo)


def test_a_slot_is_read_only_inside_amendment_2(tmp_path):
    """A slot line elsewhere in the prereg does not fill amendment 2."""
    labels = list(N31_SLOTS)
    outside = "\n".join(f"- **{lb}**: filled outside" for lb in labels)
    body = sup.amendment()
    body = "\n".join(ln for ln in body.splitlines() if not ln.startswith(f"- **{labels[0]}**:")) + "\n"
    text = sup.base_prereg() + "\n" + outside + "\n\n" + body + "\n## Later section\n" \
        + f"- **{labels[0]}**: filled after\n"
    assert n31_prereg_unfilled(sup.prereg_repo(tmp_path, text)) == [
        f"amendment 2 has no '{labels[0]}' slot ({N31_SLOTS[labels[0]]})"]
