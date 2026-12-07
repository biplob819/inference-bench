"""N2.1 pre-run review 2 (before tag v0.2.1): neutral sampling, invalid runs, the all-pass rule, GPUs used, liveness
and deadline, provenance, one clock for GPU samples and requests, and the replayed fields' documentation (D-6, D-7).
Every test here was run against the v0.2.0 code first and failed there, except two cases of the config-hash test
(--api, --requests), keys v0.2.0 already hashed, kept as regression cases (RUN-STATE, 2026-12-07)."""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

import httpx
import pandas as pd
import pytest

from ibench import cli, gpu, loadgen, server
from ibench.loadgen import RequestRecord
from ibench.mock_server import MockConfig, MockServer
from ibench.results import build, config_hash, write_raw
from ibench.server import EngineServer, EngineSpec, engine_command
from ibench.spread import spread_report

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "specs" / "N2.1-first-gpu-run" / "spec.md"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
NEUTRAL = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
           "presence_penalty": 0.0, "frequency_penalty": 0.0, "ignore_eos": True}


def _prompts(n):
    return [f"word {i} " * 3 for i in range(n)]


def _bench(tmp_path, *extra, results=None, repo=None):
    res = results or tmp_path / "results"
    argv = ["bench", "--engine", "mock", "--model", "m", "--cell", "short", "--concurrency", "1", "--requests", "2",
            "--warmup", "0", "--repeats", "1", "--results", str(res), "--repo-root", str(repo or tmp_path),
            "--mock-ttft-ms", "1", "--mock-itl-ms", "0.2", *extra]
    cli.main(argv)
    return res


def _run_jsons(res):
    return [json.loads(p.read_text()) for p in sorted((res / "raw").glob("*/run.json"))]


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(gpu, "detect_gpu", lambda *a, **k: None)
    monkeypatch.setattr(gpu, "default_reader", lambda *a, **k: None)


# ---------------------------------------------------------------- finding 1: sampling never comes from the model

@pytest.mark.parametrize("api", ["completions", "chat"])
async def test_every_request_sends_explicit_neutral_sampling(api):
    """vLLM's --generation-config auto applies the model's generation_config.json (Qwen2.5: repetition_penalty 1.1,
    top_k 20, top_p 0.8) to any field a request leaves out, so every field is sent."""
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, text='data: {"choices": [{"text": "a", "delta": {"content": "a"}}]}\n\n'
                                        'data: [DONE]\n\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rec = await loadgen.send_one(client, "http://x", "m", "hello", 8, "r", 0, time.perf_counter(), api=api)
    assert rec.ok
    body = seen[0]
    assert {k: body[k] for k in NEUTRAL} == NEUTRAL
    assert loadgen.SAMPLING == NEUTRAL


def test_vllm_is_told_to_use_its_own_neutral_generation_config_and_the_pinned_revision():
    cmd = engine_command(EngineSpec("vllm", "Qwen/Qwen2.5-0.5B-Instruct", revision=REVISION, max_model_len=4096,
                                    gpu_memory_utilization=0.85))
    s = " ".join(cmd)
    assert "--generation-config vllm" in s
    assert f"--revision {REVISION}" in s
    assert "--max-model-len 4096" in s and "--gpu-memory-utilization 0.85" in s
    assert "--no-enable-prefix-caching" in cmd


def test_run_json_records_the_sampling_and_the_config_hash_follows_it(tmp_path, no_gpu, monkeypatch):
    a = _run_jsons(_bench(tmp_path, results=tmp_path / "a"))[0]
    assert json.loads(a["sampling"]) == NEUTRAL
    monkeypatch.setattr(loadgen, "SAMPLING", {**NEUTRAL, "repetition_penalty": 1.1})
    b = _run_jsons(_bench(tmp_path, results=tmp_path / "b"))[0]
    assert json.loads(b["sampling"])["repetition_penalty"] == 1.1
    assert a["config_hash"] != b["config_hash"]


# ---------------------------------------------------------------- findings 3 and 4: what is judged, and what passes

def _run_row(run_id, conc, rep, **over):
    r = {"run_id": run_id, "project": "p", "started_at": "2026-12-05T00:00:00", "git_sha": "x", "provider": "local",
         "gpu_name": "none", "gpu_count": 0, "driver": "n/a", "cuda": "n/a", "engine": "mock", "engine_version": "0",
         "model": "m", "precision": "fp16", "tp_size": 1, "prefix_cache": False, "spec_decode": "off",
         "workload_id": "v1", "cell": "short", "mode": "closed", "concurrency": conc, "arrival_rate_rps": None,
         "repeat": rep, "seed": 1, "config_hash": f"cfg{conc}", "simulated": True}
    r.update(over)
    return r


def _ok(run_id, i, start=0.0, ttft=50.0, e2e=1000.0):
    return RequestRecord(run_id, i, start, 10, 100, ttft, 5.0, 6.0, 5.0, e2e, True)


def _failed(run_id, i, error="http 500"):
    nan = math.nan
    return RequestRecord(run_id, i, 0.5, 10, 0, nan, nan, nan, nan, nan, False, error)


def _results(tmp_path, plan):
    """plan: (concurrency, repeats, {repeat: [extra records]}, {repeat: run overrides})."""
    for conc, repeats, extra, over in plan:
        for rep in range(repeats):
            rid = f"c{conc}-r{rep}"
            recs = [_ok(rid, 0), _ok(rid, 1, start=0.1)] + [
                r if r.run_id == rid else r.__class__(**{**r.to_dict(), "run_id": rid}) for r in extra.get(rep, [])]
            write_raw(tmp_path, _run_row(rid, conc, rep, **over.get(rep, {})), recs)
    build(tmp_path)
    return tmp_path


def test_all_pass_holds_only_when_every_expected_level_has_three_valid_passing_repeats(tmp_path):
    full = _results(tmp_path / "full", [(c, 3, {}, {}) for c in (1, 4, 16)])
    rep = spread_report(full, threshold_pct=5.0, expect_concurrency=(1, 4, 16))
    assert rep["all_pass"] is True and (rep["judged"], rep["unjudged"]) == (3, 0)
    assert rep["min_repeats"] == 3 and rep["expected_concurrency"] == [1, 4, 16]
    assert (rep["passed"], rep["failed"], rep["missing_concurrency"]) == (3, 0, [])


def test_nothing_judged_is_not_a_pass(tmp_path):
    two = _results(tmp_path / "two", [(c, 2, {}, {}) for c in (1, 4, 16)])
    rep = spread_report(two, threshold_pct=5.0, expect_concurrency=(1, 4, 16))
    assert rep["all_pass"] is False and (rep["judged"], rep["unjudged"]) == (0, 3)
    assert all(c["pass"] is None for c in rep["configs"].values())


def test_a_missing_expected_level_is_not_a_pass(tmp_path):
    some = _results(tmp_path / "some", [(c, 3, {}, {}) for c in (1, 4)])
    rep = spread_report(some, threshold_pct=5.0, expect_concurrency=(1, 4, 16))
    assert rep["all_pass"] is False and rep["missing_concurrency"] == [16] and rep["judged"] == 2


def test_one_level_short_of_three_repeats_is_not_a_pass(tmp_path):
    short = _results(tmp_path / "short", [(1, 3, {}, {}), (4, 3, {}, {}), (16, 2, {}, {})])
    rep = spread_report(short, threshold_pct=5.0, expect_concurrency=(1, 4, 16))
    assert rep["all_pass"] is False and (rep["judged"], rep["unjudged"]) == (2, 1)


def test_an_empty_list_of_expected_levels_is_refused(tmp_path):
    res = _results(tmp_path, [(1, 3, {}, {})])
    with pytest.raises(ValueError, match="expect_concurrency is empty"):
        spread_report(res, threshold_pct=5.0, expect_concurrency=())


def test_a_run_with_no_request_rows_is_invalid_even_without_a_planned_count(tmp_path):
    for rep in range(3):
        rid = f"c1-r{rep}"
        write_raw(tmp_path, _run_row(rid, 1, rep), [] if rep == 2 else [_ok(rid, 0), _ok(rid, 1, start=0.1)])
    build(tmp_path)
    c1 = spread_report(tmp_path, threshold_pct=5.0, expect_concurrency=(1,))["configs"]["cfg1"]
    assert c1["valid"] == [True, True, False] and c1["invalid_reasons"][2] == "no measured requests"


def test_an_invalid_run_never_enters_the_spread(tmp_path):
    """Four repeats: three valid and tight, one invalid and slow. The spread is the three valid ones'."""
    slow = [_ok("c1-r3", 0, e2e=3000.0), _ok("c1-r3", 1, start=0.1, e2e=3000.0), _failed("c1-r3", 2)]
    res = _results(tmp_path, [(1, 3, {}, {})])
    write_raw(res, _run_row("c1-r3", 1, 3), slow)
    build(res)
    c1 = spread_report(res, threshold_pct=5.0, expect_concurrency=(1,))["configs"]["cfg1"]
    assert c1["valid"] == [True, True, True, False] and c1["tokens_per_s"][3] < c1["tokens_per_s"][0]
    assert c1["spread_tokens_per_s_pct"] == 0.0 and c1["pass"] is True


def test_the_spread_command_needs_the_expected_levels():
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["spread", "--threshold-pct", "5"])
    args = cli._parser().parse_args(["spread", "--threshold-pct", "5", "--expect-concurrency", "1,4,16"])
    assert args.expect_concurrency == [1, 4, 16] and args.min_repeats == 3


@pytest.mark.parametrize("bad, field", [
    (_failed("x", 9), "failed_requests"),
    (_failed("x", 9, "ReadTimeout: timed out"), "timed_out_requests"),
])
def test_a_failed_or_timed_out_measured_request_makes_its_run_invalid_and_the_level_unjudged(tmp_path, bad, field):
    res = _results(tmp_path, [(1, 3, {1: [bad]}, {}), (4, 3, {}, {}), (16, 3, {}, {})])
    rep = spread_report(res, threshold_pct=5.0, expect_concurrency=(1, 4, 16))
    c1 = rep["configs"]["cfg1"]
    assert c1["valid"] == [True, False, True] and c1["valid_repeats"] == 2
    assert c1[field] == [0, 1, 0] and c1["failed_requests"] == [0, 1, 0]
    assert c1["pass"] is None and "invalid" in c1["note"]
    assert rep["all_pass"] is False and (rep["judged"], rep["unjudged"]) == (2, 1)
    assert (rep["passed"], rep["failed"]) == (2, 0)


def test_a_judged_level_over_the_threshold_is_counted_as_failed(tmp_path):
    slow = {2: [_ok("c1-r2", 2, start=0.2, e2e=5000.0)]}              # repeat 2 runs far longer: spread > 5%
    rep = spread_report(_results(tmp_path, [(1, 3, slow, {})]), threshold_pct=5.0, expect_concurrency=(1,))
    assert (rep["judged"], rep["passed"], rep["failed"], rep["all_pass"]) == (1, 0, 1, False)


@pytest.mark.parametrize("over, why", [
    ({"stop_reason": "deadline reached"}, "stopped"),
    ({"requests": 5}, "rows"),
])
def test_a_run_stopped_early_or_short_of_its_requests_is_invalid(tmp_path, over, why):
    res = _results(tmp_path, [(1, 3, {}, {2: over})])
    c1 = spread_report(res, threshold_pct=5.0, expect_concurrency=(1,))["configs"]["cfg1"]
    assert c1["valid"] == [True, True, False] and why in c1["invalid_reasons"][2]


def test_spread_json_publishes_wall_time_per_run(tmp_path):
    res = _results(tmp_path, [(1, 3, {}, {})])
    c1 = spread_report(res, threshold_pct=5.0, expect_concurrency=(1,))["configs"]["cfg1"]
    assert c1["wall_s"] == [pytest.approx(1.1)] * 3            # first send 0.0 to last finish 0.1 + 1.0 s


@pytest.mark.parametrize("error", ["ReadTimeout: x", "WriteTimeout: x", "ConnectTimeout: x", "PoolTimeout: x"])
def test_each_timeout_kind_is_counted_as_a_timeout(error):
    assert loadgen.is_timeout(error)


@pytest.mark.parametrize("error", ["http 500", "stream error: x", "ConnectError: x", "RemoteProtocolError: x", None])
def test_other_errors_are_not_timeouts(error):
    assert not loadgen.is_timeout(error)


def test_the_invalid_run_rule_is_an_engineering_manager_decision_and_the_spec_states_timeouts():
    text = (ROOT / "docs" / "decisions.md").read_text()
    d6 = text.split("## D-6:", 1)[1].split("\n## ", 1)[0]
    assert "engineering-manager" in d6 and "invalid" in d6 and "unjudged" in d6
    spec = SPEC.read_text()
    assert "no retries" in spec.lower() and "300 s" in spec
    assert cli._parser().parse_args(["bench", "--engine", "mock", "--model", "m", "--cell", "short"]).timeout_s == 300


# ---------------------------------------------------------------- finding 5: GPUs used, not GPUs on the host

HOST2 = "0, GPU-aaaa1111, Tesla T4, 535.104.05\n1, GPU-bbbb2222, Tesla T4, 535.104.05\n"
HEADER = "| NVIDIA-SMI 535.104.05   Driver Version: 535.104.05   CUDA Version: 12.2     |"


@pytest.mark.parametrize("cvd, order, want", [
    ("0", "PCI_BUS_ID", (0,)),
    ("1", "PCI_BUS_ID", (1,)),
    ("GPU-bbbb", None, (1,)),
    (None, None, (0, 1)),
])
def test_gpus_used_follow_cuda_visible_devices(cvd, order, want):
    info = gpu.parse_smi_info(HOST2, HEADER, cuda_visible_devices=cvd, device_order=order)
    assert info.indices == want and info.count == len(want) and info.host_count == 2
    assert info.name == "Tesla T4" and info.driver == "535.104.05" and info.cuda == "12.2"


def test_gpus_used_are_the_first_tp_size_visible():
    info = gpu.parse_smi_info(HOST2, HEADER, cuda_visible_devices="1,0", device_order="PCI_BUS_ID", use=1)
    assert info.indices == (1,) and info.count == 1


def test_no_visible_gpu_is_no_gpu():
    assert gpu.parse_smi_info(HOST2, HEADER, cuda_visible_devices="") is None


@pytest.mark.parametrize("cvd, order, needle", [
    ("7", "PCI_BUS_ID", "no GPU with index 7"),
    ("GPU-zzzz", None, "no GPU with UUID"),
    ("GPU-", None, "more than one"),
    ("MIG-1234", None, "not supported"),
    ("0,0", "PCI_BUS_ID", "twice"),
    ("0", None, "CUDA_DEVICE_ORDER=PCI_BUS_ID"),
])
def test_each_unusable_cuda_visible_devices_is_refused(cvd, order, needle):
    with pytest.raises(ValueError, match=needle):
        gpu.parse_smi_info(HOST2, HEADER, cuda_visible_devices=cvd, device_order=order)


def test_a_single_gpu_host_needs_no_device_order():
    single = "0, GPU-aaaa1111, Tesla T4, 535.104.05\n"
    assert gpu.parse_smi_info(single, HEADER, cuda_visible_devices="0").indices == (0,)


def test_the_smi_sampler_reads_only_the_gpus_used(monkeypatch):
    monkeypatch.setattr(gpu, "_nvml_reader", lambda indices=None: None)
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gpu, "_smi", lambda args: "0, 87, 10240, 65.30\n1, 0, 3, 20.0\n")
    rows = gpu.default_reader([1])(0.5)
    assert [r["gpu_idx"] for r in rows] == [1]


def test_the_nvml_sampler_opens_only_the_gpus_used(monkeypatch):
    import sys
    import types

    opened = []
    fake = types.SimpleNamespace(
        NVMLError=Exception, nvmlInit=lambda: None, nvmlDeviceGetCount=lambda: 2,
        nvmlDeviceGetHandleByIndex=lambda i: opened.append(i) or i,
        nvmlDeviceGetPowerUsage=lambda h: 60000, nvmlDeviceGetUtilizationRates=lambda h: types.SimpleNamespace(gpu=50),
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(used=2**30))
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    rows = gpu.default_reader([1])(0.0)
    assert opened == [1] and [r["gpu_idx"] for r in rows] == [1]


def _two_t4_host(monkeypatch):
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gpu, "_nvml_reader", lambda indices=None: None)

    def smi(args):
        if not args:
            return HEADER
        if any("index,uuid" in a for a in args):
            return HOST2
        return "0, 87, 10240, 65.30\n1, 0, 3, 20.0\n"

    monkeypatch.setattr(gpu, "_smi", smi)


def test_bench_records_the_gpus_used_apart_from_the_host_and_samples_only_those(tmp_path, monkeypatch):
    _two_t4_host(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    res = _bench(tmp_path, "--gpu-interval-s", "0.02", "--warmup", "2")
    run = _run_jsons(res)[0]
    assert (run["gpu_count"], run["gpu_index"], run["host_gpu_count"], run["gpu_name"]) == (1, "0", 2, "Tesla T4")
    rows = [json.loads(ln) for p in (res / "raw").glob("*/gpu.jsonl") for ln in p.read_text().splitlines()]
    assert rows and {r["gpu_idx"] for r in rows} == {0}


def test_bench_uses_the_first_tp_size_visible_gpus(tmp_path, monkeypatch):
    _two_t4_host(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    res = _bench(tmp_path, "--gpu-interval-s", "0.02", "--mock-ttft-ms", "20")
    run = _run_jsons(res)[0]
    assert (run["gpu_count"], run["gpu_index"], run["host_gpu_count"]) == (1, "0", 2)


def test_an_unusable_cuda_visible_devices_stops_bench_before_the_engine_starts(tmp_path, monkeypatch):
    _two_t4_host(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    with pytest.raises(SystemExit, match="no GPU with index 5"):
        _bench(tmp_path)
    assert not (tmp_path / "results").exists()


def test_the_cost_model_prices_the_gpus_used():
    """Tech Spec section 6 multiplies the hourly price by gpu_count: that is the GPUs the run used."""
    six = (ROOT / "Inference Bench Tech Spec.md").read_text().split("## 6.", 1)[1].split("\n## ", 1)[0]
    assert "gpu_count" in six and "GPUs the run used" in six and "host_gpu_count" in six


# ---------------------------------------------------------------- finding 6: liveness, consecutive failures, deadline

def test_the_stop_rule_stops_after_three_consecutive_failures_and_a_success_resets_it():
    assert loadgen.MAX_CONSECUTIVE_FAILURES == 3
    rule = loadgen.StopRule(max_consecutive_failures=3)
    for ok in (False, False, True, False, False):
        rule.record(ok)
        assert rule.check() is None
    rule.record(False)
    assert "3 consecutive failed requests" in rule.check()


def test_the_stop_rule_stops_at_the_deadline():
    rule = loadgen.StopRule(deadline=time.monotonic() - 1)
    assert "deadline" in rule.check()


def test_the_stop_rule_stops_when_the_engine_is_gone():
    rule = loadgen.StopRule(alive=lambda: False)
    assert "engine process exited" in rule.check()
    assert loadgen.StopRule(alive=lambda: True).check() is None


async def test_a_stopped_loop_sends_nothing_more_and_says_why():
    async with MockServer(MockConfig(ttft_ms=1, itl_ms=1, fail_every=1)) as srv:
        out = await loadgen.closed_loop(srv.base_url, "m", _prompts(10), concurrency=1, max_tokens=4, run_id="t",
                                        stop=loadgen.StopRule(max_consecutive_failures=3))
        assert srv.stats.requests == 3
    assert len(out.records) == 3 and "consecutive" in out.stop_reason


async def test_a_deadline_that_passes_after_the_last_send_does_not_cut_the_run_short():
    """Only a request still to be sent can be stopped: a complete run is never marked stopped."""
    async with MockServer(MockConfig(ttft_ms=150, itl_ms=1)) as srv:
        out = await loadgen.closed_loop(srv.base_url, "m", _prompts(2), concurrency=2, max_tokens=2, run_id="t",
                                        stop=loadgen.StopRule(deadline=time.monotonic() + 0.05))
    assert len(out.records) == 2 and all(r.ok for r in out.records) and out.stop_reason is None


async def test_warmup_failures_are_counted_and_the_stop_rule_covers_the_warmup():
    async with MockServer(MockConfig(ttft_ms=1, itl_ms=1, fail_every=2)) as srv:
        out = await loadgen.closed_loop(srv.base_url, "m", _prompts(3), concurrency=1, max_tokens=4, run_id="t",
                                        warmup=_prompts(4), stop=loadgen.StopRule(max_consecutive_failures=3))
    assert (out.warmup_sent, out.warmup_failed) == (4, 2) and out.stop_reason is None
    async with MockServer(MockConfig(ttft_ms=1, itl_ms=1, fail_every=1)) as srv:
        out = await loadgen.closed_loop(srv.base_url, "m", _prompts(3), concurrency=1, max_tokens=4, run_id="t",
                                        warmup=_prompts(5), stop=loadgen.StopRule(max_consecutive_failures=3))
        assert srv.stats.requests == 3
    assert out.records == [] and out.warmup_failed == 3 and "consecutive" in out.stop_reason


def test_bench_records_warmup_failures(tmp_path, no_gpu):
    run = _run_jsons(_bench(tmp_path, "--warmup", "4", "--requests", "1", "--mock-fail-every", "2"))[0]
    assert run["warmup_failed"] == 2


def _bench_record(res):
    files = sorted((res / "logs").glob("*.json"))
    assert len(files) == 1, files
    return json.loads(files[0].read_text())


def test_bench_stops_when_the_engine_dies_and_records_why(tmp_path, no_gpu):
    """The engine dies at request 13, early in repeat 1 (10 requests per run), so that run still has requests to
    send when the stop rule sees the failures or the dead process: it is cut short, with the reason."""
    with pytest.raises(SystemExit, match="stopped early"):
        _bench(tmp_path, "--repeats", "3", "--requests", "10", "--mock-die-after", "12")
    res = tmp_path / "results"
    runs = _run_jsons(res)
    assert len(runs) == 2                                     # repeat 2 never started
    assert runs[0]["stop_reason"] == "completed"
    reason = runs[1]["stop_reason"]
    assert "consecutive" in reason or "engine process exited" in reason
    record = _bench_record(res)
    assert record["stop_reason"] == reason and record["planned_runs"] == 3 and len(record["run_ids"]) == 2


def test_bench_stops_after_three_failed_requests_in_a_row_on_a_live_engine(tmp_path, no_gpu):
    with pytest.raises(SystemExit, match="3 consecutive failed requests"):
        _bench(tmp_path, "--repeats", "3", "--requests", "5", "--mock-fail-every", "1")
    runs = _run_jsons(tmp_path / "results")
    assert len(runs) == 1 and runs[0]["stop_reason"] == "3 consecutive failed requests"
    reqs = (next((tmp_path / "results" / "raw").iterdir()) / "requests.jsonl").read_text().splitlines()
    assert len(reqs) == 3                                     # requests 4 and 5 were never sent


def test_bench_checks_the_engine_is_alive_before_each_run(tmp_path, no_gpu, monkeypatch):
    """The engine dies between runs: the check before the next run sees it, and no run starts on a dead engine."""
    import os
    import signal

    real = cli._bench_run

    def then_kill(args, server_, *rest):
        rid = real(args, server_, *rest)
        os.killpg(server_.pid, signal.SIGKILL)
        server_._proc.wait(timeout=10)
        return rid

    monkeypatch.setattr(cli, "_bench_run", then_kill)
    with pytest.raises(SystemExit, match="before the next run"):
        _bench(tmp_path, "--repeats", "3")
    assert len(_run_jsons(tmp_path / "results")) == 1
    assert "before the next run" in _bench_record(tmp_path / "results")["stop_reason"]


def test_bench_stops_at_its_deadline_and_records_why(tmp_path, no_gpu):
    with pytest.raises(SystemExit, match="deadline"):
        _bench(tmp_path, "--repeats", "50", "--requests", "20", "--mock-ttft-ms", "20", "--deadline-s", "1")
    record = _bench_record(tmp_path / "results")
    assert "deadline" in record["stop_reason"] and record["deadline_s"] == 1.0
    assert len(record["run_ids"]) < 50


def test_a_completed_bench_writes_its_record_with_the_engine_command(tmp_path, no_gpu):
    res = _bench(tmp_path, "--repeats", "2")
    record = _bench_record(res)
    assert record["stop_reason"] == "completed" and record["planned_runs"] == 2 and len(record["run_ids"]) == 2
    assert isinstance(record["engine_command"], list) and "ibench.mock_server" in " ".join(record["engine_command"])
    assert record["max_consecutive_failures"] == 3
    assert all(r["stop_reason"] == "completed" for r in _run_jsons(res))


# ---------------------------------------------------------------- finding 7 and 11: provenance

class _VllmStandIn(EngineServer):
    """The real vLLM command and flags, served by the mock: the vLLM path of `ibench bench` without a GPU."""

    def __init__(self, spec, log_path, health_timeout_s=900.0, command=None, mock_config=None, on_spawn=None):
        super().__init__(spec, log_path, health_timeout_s, command, mock_config, on_spawn)
        self.vllm_command = engine_command(spec)
        self.command = server.engine_command(EngineSpec("mock", spec.model, port=spec.port), mock_config)

    def start(self):
        url = super().start()
        self.version = "0.34.0-standin"
        self.command = self.vllm_command
        return url


def _vllm_bench(tmp_path, monkeypatch, *extra):
    monkeypatch.setattr(gpu, "detect_gpu", lambda *a, **k: None)
    monkeypatch.setattr(gpu, "default_reader", lambda *a, **k: None)
    monkeypatch.setattr(cli, "EngineServer", _VllmStandIn)
    res = tmp_path / "results"
    cli.main(["bench", "--engine", "vllm", "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--revision", REVISION,
              "--cell", "short", "--concurrency", "1", "--requests", "2", "--warmup", "1", "--repeats", "1",
              "--max-model-len", "4096", "--gpu-memory-utilization", "0.85", "--results", str(res),
              "--repo-root", str(ROOT), *extra])
    return res


def test_run_json_records_every_setting_that_shapes_the_result(tmp_path, monkeypatch):
    res = _vllm_bench(tmp_path, monkeypatch)
    run = _run_jsons(res)[0]
    want = {"model_revision": REVISION, "max_model_len": 4096, "gpu_memory_utilization": 0.85,
            "generation_config": "vllm", "prefix_cache_flag": "--no-enable-prefix-caching", "api": "completions",
            "warmup_requests": 1, "requests": 2, "engine_extra_args": "[]"}
    assert {k: run[k] for k in want} == want
    record = _bench_record(res)
    cmd = record["engine_command"]
    assert "--generation-config" in cmd and cmd[cmd.index("--generation-config") + 1] == "vllm"
    assert cmd[cmd.index("--revision") + 1] == REVISION


@pytest.mark.parametrize("flag, a, b", [
    ("--revision", "a" * 40, "b" * 40),
    ("--max-model-len", "1024", "2048"),
    ("--gpu-memory-utilization", "0.5", "0.6"),
    ("--api", "completions", "chat"),
    ("--warmup", "0", "1"),
    ("--requests", "1", "2"),
    ("--engine-arg", "--seed=1", "--seed=2"),
])
def test_each_recorded_setting_is_in_the_config_hash(flag, a, b, tmp_path, no_gpu):
    one = _run_jsons(_bench(tmp_path, f"{flag}={a}", results=tmp_path / "a"))[0]
    two = _run_jsons(_bench(tmp_path, f"{flag}={b}", results=tmp_path / "b"))[0]
    assert one["config_hash"] != two["config_hash"]


def test_the_config_hash_is_reproducible_from_run_json_and_covers_every_setting(tmp_path, monkeypatch):
    run = _run_jsons(_vllm_bench(tmp_path, monkeypatch))[0]
    must = {"engine", "engine_version", "model", "model_revision", "precision", "tp_size", "prefix_cache",
            "prefix_cache_flag", "spec_decode", "generation_config", "max_model_len", "gpu_memory_utilization",
            "engine_extra_args", "workload_id", "workload_version", "cell", "mode", "concurrency", "arrival_rate_rps",
            "requests", "warmup_requests", "seed", "gpu_name", "gpu_count", "api", "sampling"}
    assert set(cli.HASHED_FIELDS) == must and len(cli.HASHED_FIELDS) == len(must)
    assert config_hash({k: run[k] for k in cli.HASHED_FIELDS}) == run["config_hash"]


@pytest.mark.parametrize("arg", ["--model=x", "--served-model-name=x", "--host=0.0.0.0", "--port=1",
                                 "--tensor-parallel-size=2", "-tp=2", "--dtype=bfloat16", "--quantization=awq",
                                 "-q=awq", "--enable-prefix-caching", "--no-enable-prefix-caching",
                                 "--generation-config=auto", "--revision=main", "--max-model-len=1",
                                 "--gpu-memory-utilization=0.9", "--max_model_len=1"])
def test_each_engine_argument_that_ibench_sets_itself_is_refused(arg, tmp_path, no_gpu):
    with pytest.raises(SystemExit, match="sets itself"):
        _bench(tmp_path, f"--engine-arg={arg}")
    assert not (tmp_path / "results" / "raw").exists()


def test_the_engine_command_itself_refuses_a_reserved_extra_argument():
    """Defence in depth: a caller that skips bench's own check still cannot slip a recorded flag past run.json."""
    with pytest.raises(ValueError, match="sets itself"):
        engine_command(EngineSpec("vllm", "m", extra_args=["--generation-config=auto"]))


@pytest.mark.parametrize("rev", [None, "main", "7ae5576", "Z" * 40])
def test_a_vllm_bench_needs_a_pinned_40_character_revision(rev, tmp_path):
    argv = ["bench", "--engine", "vllm", "--model", "m", "--cell", "short", "--results", str(tmp_path / "r"),
            "--repo-root", str(ROOT)] + ([] if rev is None else ["--revision", rev])
    with pytest.raises(SystemExit, match="revision"):
        cli.main(argv)
    assert not (tmp_path / "r").exists()


def test_the_engine_version_is_the_installed_distributions(monkeypatch):
    import importlib.metadata as md

    monkeypatch.setattr(md, "version", lambda name: {"vllm": "0.34.0"}[name])
    assert server.engine_version("vllm") == "0.34.0"

    def missing(name):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", missing)
    assert server.engine_version("vllm") == "unknown"


# ---------------------------------------------------------------- finding 8: GPU samples and requests on one clock

def test_gpu_samples_and_the_measured_window_share_a_clock(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "detect_gpu", lambda *a, **k: gpu.GpuInfo("Tesla T4", 1, "d", "c", (0,), 1))
    monkeypatch.setattr(gpu, "default_reader", lambda *a, **k: (
        lambda t: [{"t_s": t, "gpu_idx": 0, "util_pct": 1.0, "mem_used_mb": 1.0, "power_w": 1.0}]))
    res = _bench(tmp_path, "--warmup", "5", "--mock-ttft-ms", "30", "--gpu-interval-s", "0.01")
    run = _run_jsons(res)[0]
    offset = run["measured_offset_s"]
    assert offset >= 0.1                                      # five 30 ms warm-up requests ran first, on the sampler clock
    assert run["measured_t0_unix"] - run["sampler_t0_unix"] == pytest.approx(offset, abs=0.05)
    assert abs(run["measured_t0_unix"] - time.time()) < 120
    gpu_t = [json.loads(ln)["t_s"] for ln in next((res / "raw").glob("*/gpu.jsonl")).read_text().splitlines()]
    reqs = [json.loads(ln) for ln in next((res / "raw").glob("*/requests.jsonl")).read_text().splitlines()]
    last_finish = max(r["start_s"] + r["e2e_ms"] / 1000 for r in reqs)
    assert min(gpu_t) < offset and max(gpu_t) >= offset + last_finish - 0.05   # samples cover the measured window


async def test_the_loop_reports_its_measured_start_on_both_clocks():
    async with MockServer(MockConfig(ttft_ms=1, itl_ms=1)) as srv:
        before = time.time()
        out = await loadgen.closed_loop(srv.base_url, "m", _prompts(2), concurrency=1, max_tokens=4, run_id="t")
    assert before <= out.t0_unix <= time.time() and out.t0_perf > 0


# ---------------------------------------------------------------- the landing builder's gaps: sampler failures

def test_a_gpu_sampler_failure_is_stored_in_the_run(tmp_path, monkeypatch):
    def broken(t):
        raise OSError("nvidia-smi went away")

    monkeypatch.setattr(gpu, "detect_gpu", lambda *a, **k: gpu.GpuInfo("Tesla T4", 1, "d", "c", (0,), 1))
    monkeypatch.setattr(gpu, "default_reader", lambda *a, **k: broken)
    run = _run_jsons(_bench(tmp_path, "--gpu-interval-s", "0.01", "--mock-ttft-ms", "20"))[0]
    assert "nvidia-smi went away" in run["gpu_sampler_error"] and run["gpu_sampler_failures"] >= 1


def test_a_healthy_sampler_stores_no_error(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "detect_gpu", lambda *a, **k: gpu.GpuInfo("Tesla T4", 1, "d", "c", (0,), 1))
    monkeypatch.setattr(gpu, "default_reader", lambda *a, **k: (
        lambda t: [{"t_s": t, "gpu_idx": 0, "util_pct": 1.0, "mem_used_mb": 1.0, "power_w": 1.0}]))
    run = _run_jsons(_bench(tmp_path, "--gpu-interval-s", "0.01"))[0]
    assert run["gpu_sampler_error"] is None and run["gpu_sampler_failures"] == 0


# ---------------------------------------------------------------- finding 11: D-4's items are numbered in order

def test_decision_d4_items_are_numbered_in_order():
    d4 = (ROOT / "docs" / "decisions.md").read_text().split("## D-4:", 1)[1].split("\n## ", 1)[0]
    numbers = [int(m) for m in re.findall(r"^(\d+)\. \*\*", d4, re.MULTILINE)]
    assert numbers == list(range(1, len(numbers) + 1)) and len(numbers) >= 6


# ---------------------------------------------------------------- finding 12: the replayed fields are documented

def _documented_fields():
    section = SPEC.read_text().split("## Results fields replayed downstream", 1)[1].split("\n## ", 1)[0]
    rows = [ln for ln in section.splitlines() if ln.startswith("| `")]
    return [(re.match(r"\| `([a-z_0-9]+)`", ln).group(1), [c.strip() for c in ln.strip("|").split("|")]) for ln in rows]


def test_every_replayed_field_is_documented_with_table_unit_origin_and_failure_rule():
    fields = dict(_documented_fields())
    want = {"start_s", "e2e_ms", "tpot_ms", "ttft_ms", "cell", "mode", "arrival_rate_rps", "simulated",
            "concurrency", "output_tokens", "ok"}
    assert want <= set(fields), want - set(fields)
    for name, cells in fields.items():
        assert len(cells) == 5 and all(cells), (name, cells)      # field, table, unit, origin, on failure
    assert "null when the request failed" in fields["e2e_ms"][4]
    assert "successful requests only" in fields["tpot_ms"][4]


def test_every_documented_field_exists_in_the_tables_bench_writes(tmp_path, no_gpu):
    res = _bench(tmp_path)
    build(res)
    tables = {t: set(pd.read_parquet(res / "tidy" / f"{t}.parquet").columns)
              for t in ("runs", "requests", "gpu_samples")}
    for name, cells in _documented_fields():
        table = cells[1].strip("`")
        assert name in tables[table], (name, table)


# ---------------------------------------------------------------- re-review: the deadline in flight, SIGTERM, the pgid

def test_a_deadline_passing_while_the_last_runs_requests_are_in_flight_leaves_it_complete(tmp_path, no_gpu,
                                                                                         monkeypatch):
    """All of the last run's requests are sent at once (concurrency = requests); the deadline passes while they
    are in flight. Nothing was left to send, so the run is complete and valid, and so is the session."""
    real = cli.closed_loop
    calls = []

    async def spy(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:                                    # the last run
            kwargs["stop"].deadline = time.monotonic() + 0.3
        return await real(*args, **kwargs)

    monkeypatch.setattr(cli, "closed_loop", spy)
    res = _bench(tmp_path, "--repeats", "2", "--concurrency", "2", "--requests", "2", "--mock-ttft-ms", "1200")
    runs = _run_jsons(res)
    assert [r["stop_reason"] for r in runs] == ["completed", "completed"]
    assert _bench_record(res)["stop_reason"] == "completed"
    build(res)
    rep = spread_report(res, threshold_pct=1000.0, expect_concurrency=(2,), min_repeats=2)
    assert all(next(iter(rep["configs"].values()))["valid"])


def _wait_for(predicate, timeout=120.0):
    end = time.time() + timeout
    while time.time() < end:
        got = predicate()
        if got:
            return got
        time.sleep(0.1)
    raise AssertionError("timed out waiting")


def _group_gone(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


def test_sigterm_makes_bench_stop_its_engine_and_record_why(tmp_path):
    """The notebook's budget kill sends SIGTERM first: bench stops the engine (its own process group) before it
    exits, so nothing is left on the GPU."""
    import signal
    import subprocess
    import sys

    res = tmp_path / "results"
    cmd = [sys.executable, "-m", "ibench.cli", "bench", "--engine", "mock", "--model", "m", "--cell", "short",
           "--concurrency", "1", "--requests", "20", "--warmup", "0", "--repeats", "500", "--mock-ttft-ms", "20",
           "--results", str(res), "--repo-root", str(tmp_path)]
    bench = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        def started():
            files = list((res / "logs").glob("*.json")) if (res / "logs").is_dir() else []
            rec = json.loads(files[0].read_text()) if files else {}
            return rec if rec.get("engine_pgid") and (res / "raw").is_dir() else None

        rec = _wait_for(started)
        pgid = rec["engine_pgid"]
        assert not _group_gone(pgid) and rec["engine_stopped"] is False
        bench.send_signal(signal.SIGTERM)
        assert bench.wait(timeout=120) != 0
        rec = _bench_record(res)
        assert "SIGTERM" in rec["stop_reason"] and rec["engine_stopped"] is True
        assert _wait_for(lambda: _group_gone(pgid), timeout=30)
    finally:
        try:
            os.killpg(bench.pid, 9)
        except ProcessLookupError:
            pass
        bench.wait(timeout=30)


def test_the_bench_record_names_the_engine_process_group_as_soon_as_it_is_spawned(tmp_path, no_gpu, monkeypatch):
    """Written before the health wait, so a budget kill during a slow model load still finds the engine."""
    seen = []
    real = server.httpx.get

    def first_health_poll(*args, **kwargs):
        if not seen:
            seen.append(json.loads(next((tmp_path / "results" / "logs").glob("*.json")).read_text()))
        return real(*args, **kwargs)

    monkeypatch.setattr(server.httpx, "get", first_health_poll)
    res = _bench(tmp_path)
    assert seen and isinstance(seen[0]["engine_pgid"], int) and seen[0]["engine_stopped"] is False
    final = _bench_record(res)
    assert final["engine_pgid"] == seen[0]["engine_pgid"] and final["engine_stopped"] is True
