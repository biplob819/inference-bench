"""N5.1: `ibench quality run` and `score` against a vLLM stand-in (tests/n51_support.py) on the CPU.

The stand-in answers with the answer JSON; every number it gives is a stand-in. The guard runs for real: the plan is
the built-in one with the owner's slots set to the proposal (30 questions) and the prereg written from it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ibench import gpu, quality, quality_cli

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import n51_support as sup


def _n30(raw):
    raw["owner"]["questions"]["n"] = 30


@pytest.fixture
def env(tmp_path, monkeypatch):
    from evalkit.datasets.pubmedqa import parse_pqa_l

    plan_path, repo = sup.filled_plan(tmp_path, before=_n30)
    cases = parse_pqa_l(sup.synthetic_rows(30))
    monkeypatch.setattr(quality, "load_cases", lambda path=None: cases)
    monkeypatch.setattr(gpu, "detect_gpu", sup.t4s)
    monkeypatch.setattr(quality_cli, "EngineServer", sup.standin_class())
    return plan_path, repo, cases


def _run(plan_path, repo, config="small-fp16-tp1", session="s1", deadline="600"):
    return quality_cli.main(["run", "--plan", str(plan_path), "--session", session, "--config", config,
                             "--results", "results/n51-s1", "--deadline-s", deadline, "--repo-root", str(repo)])


def test_a_run_writes_every_record_its_run_record_and_the_engine_log(env):
    plan_path, repo, cases = env
    assert _run(plan_path, repo) == 0
    out = repo / "results/n51-s1/small-fp16-tp1"
    rec = json.loads((out / "run.json").read_text())
    assert set(rec) == set(quality_cli.RUN_KEYS)
    assert rec["stop_reason"] == "completed" and rec["passes"] == 2 and len(rec["pass_records"]) == 2
    for p in (0, 1):
        rows = quality_cli.read_records(out / f"records-p{p}.jsonl")
        assert sorted(r["case_id"] for r in rows) == sorted(c.id for c in cases)
        assert all(r["pass"] == p for r in rows)
    assert rec["model"] == "Qwen/Qwen2.5-0.5B-Instruct" and rec["model_revision"].startswith("7ae5576")
    assert rec["dataset_sha256"] == quality.DATASET_SHA256 and rec["evalkit_version"] == "0.4.1"
    assert rec["template_sha256"] == quality.TEMPLATE_SHA256 and rec["questions"] == 30
    assert rec["case_ids_sha256"] == quality.case_ids_sha256(cases)
    assert rec["sampling"]["temperature"] == 0.0 and rec["max_tokens"] == 512 and rec["concurrency"] == 16
    assert rec["engine_version"] == "0.34.0-standin" and rec["simulated"] is False
    cmd = rec["engine_command"]
    for flag in ("--generation-config", "--no-enable-prefix-caching", "--revision", "--max-model-len",
                 "--gpu-memory-utilization", "--dtype"):
        assert flag in cmd
    assert cmd[cmd.index("--generation-config") + 1] == "vllm"
    assert rec["prefix_cache_flag"] == "--no-enable-prefix-caching"
    assert rec["gpu_name"] == "Tesla T4" and rec["gpu_count"] == 1 and rec["host_gpu_count"] == 2
    assert "Initializing a V1 LLM engine" in (out / "engine.log").read_text()
    eng = json.loads((out / "logs" / "engine.json").read_text())
    assert eng["engine_stopped"] is True and isinstance(eng["engine_pgid"], int)


def test_a_quantised_run_passes_its_kernel_and_runs_one_pass(env):
    plan_path, repo, _ = env
    assert _run(plan_path, repo, config="small-awq-int4-tp1") == 0
    rec = json.loads((repo / "results/n51-s1/small-awq-int4-tp1/run.json").read_text())
    assert rec["passes"] == 1 and rec["model"] == "Qwen/Qwen2.5-0.5B-Instruct-AWQ"
    assert rec["engine_command"][rec["engine_command"].index("--quantization") + 1] == "awq"


def test_a_run_never_writes_over_a_run(env):
    plan_path, repo, _ = env
    (repo / "results/n51-s1/small-fp16-tp1").mkdir(parents=True)
    (repo / "results/n51-s1/small-fp16-tp1/run.json").write_text("{}")
    with pytest.raises(SystemExit, match="already holds a run"):
        _run(plan_path, repo)


def test_a_refused_run_starts_nothing_and_writes_nothing(env):
    plan_path, repo, _ = env
    with pytest.raises(SystemExit, match="refusing"):
        _run(plan_path, repo, config="large-fp16-tp2")             # s2's, not s1's
    assert not (repo / "results").exists()


def test_a_run_without_its_gpus_is_refused(env, monkeypatch):
    plan_path, repo, _ = env
    monkeypatch.setattr(gpu, "detect_gpu", lambda use=None: None)
    with pytest.raises(SystemExit, match="needs 1 GPU"):
        _run(plan_path, repo)


def test_failed_requests_are_kept_and_a_deadline_stops_the_run(env, monkeypatch):
    plan_path, repo, _ = env
    monkeypatch.setattr(quality_cli, "EngineServer", sup.standin_class(fail_every=7))
    assert _run(plan_path, repo) == 0
    rows = quality_cli.read_records(repo / "results/n51-s1/small-fp16-tp1/records-p0.jsonl")
    assert sum(r["error"] == "transport" for r in rows) >= 4
    assert _run(plan_path, repo, config="small-gptq-int4-tp1", deadline="0") == 3
    rec = json.loads((repo / "results/n51-s1/small-gptq-int4-tp1/run.json").read_text())
    assert rec["stop_reason"].startswith("deadline") and rec["pass_records"][0]["records"] == 0


def test_an_engine_that_dies_before_health_is_recorded(env, monkeypatch):
    plan_path, repo, _ = env
    monkeypatch.setattr(quality_cli, "EngineServer", sup.standin_class(die=True))
    assert _run(plan_path, repo) == 3
    rec = json.loads((repo / "results/n51-s1/small-fp16-tp1/run.json").read_text())
    assert rec["stop_reason"].startswith("engine did not start")


def test_score_scores_every_pass_with_evalkit(env):
    plan_path, repo, cases = env
    assert _run(plan_path, repo) == 0
    assert quality_cli.main(["score", "--plan", str(plan_path), "--session", "s1", "--results", "results/n51-s1",
                             "--repo-root", str(repo)]) == 0
    scores = json.loads((repo / "results/n51-s1/scores.json").read_text())
    c = scores["configs"]["small-fp16-tp1"]
    rows = quality_cli.read_records(repo / "results/n51-s1/small-fp16-tp1/records-p0.jsonl")
    assert c["passes"][0]["score"] == quality.score(rows, cases)
    assert len(c["passes"]) == 2
    assert scores["configs"]["mid-fp16-tp1"]["missing"] is True


def test_an_engine_that_dies_mid_run_stops_it_and_keeps_what_it_had(env, monkeypatch):
    plan_path, repo, _ = env
    monkeypatch.setattr(quality_cli, "EngineServer", sup.standin_class(die_after=10))
    assert _run(plan_path, repo) == 3
    rec = json.loads((repo / "results/n51-s1/small-fp16-tp1/run.json").read_text())
    assert rec["stop_reason"].startswith("engine exited") and len(rec["pass_records"]) == 1
    rows = quality_cli.read_records(repo / "results/n51-s1/small-fp16-tp1/records-p0.jsonl")
    # 16 in flight when request 11 kills it: every request sent has its record, failed ones as transport errors;
    # none is sent after the engine is gone
    assert 10 < len(rows) < 30 and all(r["error"] in (None, "transport") for r in rows)
    assert any(r["error"] == "transport" for r in rows)
