"""Claims that decisions and specs make about what is recorded, shown or done, found in the outputs (L-10), and what
each metric does on retry, timeout and error (L-13). Carried over from gpu-cluster-scheduler's lessons; nothing here
changes the notebook or the code at tag v0.2.0: the notebook is only read."""
from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ibench import cli, gpu
from ibench.land import N21, SESSION_NUM_KEYS, SESSION_STR_KEYS
from ibench.loadgen import run_closed_loop
from ibench.mock_server import MockConfig, MockServer
from ibench.prereg import prereg_unfilled
from ibench.server import EngineSpec, engine_command
from ibench.spread import run_metrics
from ibench.workload import load_workload

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle" / "n21_first_gpu_run.ipynb"


def _cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _prompts(n):
    return [f"word {i} " * 3 for i in range(n)]


# ---------------------------------------------------------------- the prereg guard: one case per refusal key (L-11)

@pytest.mark.parametrize("slot", ["[X]", "[ ]", "<N>", "{value}", "XX%", "X.X%", "____", "(date)", "TBD", "TODO"])
def test_every_kind_of_unfilled_slot_blocks_a_measured_run(slot, tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text(f"Spread stays within 5%. Cost within {slot} of measured.")
    assert prereg_unfilled(tmp_path), slot


def test_a_prereg_without_numbers_or_without_a_file_blocks_a_measured_run(tmp_path):
    assert prereg_unfilled(tmp_path) == ["docs/prereg.md missing"]
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text("Thresholds to be agreed.")
    assert prereg_unfilled(tmp_path) == ["docs/prereg.md states no thresholds"]


@pytest.mark.parametrize("text", ["Spread within 5%. See [the PRD](PRD.md).", "Spread within 5%; cost within 15%."])
def test_a_filled_prereg_with_links_is_not_blocked(text, tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text(text)
    assert prereg_unfilled(tmp_path) == []


@pytest.mark.parametrize("precision", ["int8", "fp8", "bf16", ""])
def test_an_unsupported_precision_is_refused_for_every_value_outside_the_table(precision):
    with pytest.raises(ValueError, match="not supported"):
        engine_command(EngineSpec("vllm", "m", precision=precision))


# ---------------------------------------------------------------- D-4.3 / D-4.4: what is recorded with every run

def test_bench_records_the_engine_version_and_keeps_the_engine_log(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "detect_gpu", lambda: gpu.GpuInfo("Tesla T4", 1, "535.104.05", "12.2"))
    monkeypatch.setattr(gpu, "default_reader", lambda: None)
    res = tmp_path / "results"
    cli.main(["bench", "--engine", "mock", "--model", "m", "--cell", "short", "--concurrency", "1", "--requests", "2",
              "--warmup", "0", "--repeats", "2", "--results", str(res), "--repo-root", str(tmp_path)])
    cli.main(["build", "--results", str(res)])
    runs = pd.read_parquet(res / "tidy" / "runs.parquet")
    assert len(runs) == 2 and (runs["engine_version"].str.strip() != "").all()
    assert (runs["driver"] == "535.104.05").all() and (runs["cuda"] == "12.2").all()
    logs = list((res / "logs").glob("*.log"))
    assert len(logs) == 1 and logs[0].name.endswith("-mock.log")      # one engine log per bench session


# ---------------------------------------------------------------- D-4.2 / D-4.4 / D-4.6: what the notebook does

def test_the_notebook_runs_the_shape_that_d4_records():
    cmds = [ln.split("/bin/ibench ", 1)[1] for cell in _cells() for ln in cell.splitlines() if "/bin/ibench " in ln]
    bench = next(cli._parser().parse_args([a.replace("{MODEL}", "m") for a in shlex.split(c)])
                 for c in cmds if c.startswith("bench"))
    assert (bench.requests, bench.warmup, bench.repeats, bench.concurrency) == (64, 20, 3, [1, 4, 16])
    assert (bench.cell, bench.tp, bench.provider, bench.precision) == ("short", 1, "kaggle", "fp16")
    assert bench.prefix_cache is False                       # D-4.6: off, explicitly
    source = "\n".join(_cells())
    assert re.search(r'^MODEL = "Qwen/Qwen2\.5-0\.5B-Instruct"', source, re.MULTILINE)
    assert load_workload("v1").cell("short").output_tokens == 128      # "exactly 128 tokens" with ignore_eos


def test_the_notebook_clones_the_tag_that_landing_expects_and_zips_the_folder_landing_reads():
    source = "\n".join(_cells())
    assert re.search(rf'^TAG = "{re.escape(N21.tag)}"', source, re.MULTILINE)
    assert re.search(r"zip -qr /kaggle/working/n21_results\.zip results$", source, re.MULTILINE)


def test_the_notebook_writes_the_session_record_that_landing_requires():
    """D-4.6: session.json (versions, GPUs, hours) and pip-freeze.txt travel in the zip."""
    source = "\n".join(_cells())
    assert "results/session.json" in source and "results/pip-freeze.txt" in source
    for key in (*SESSION_STR_KEYS, *SESSION_NUM_KEYS, "gpus"):
        assert re.search(rf'["\']{key}["\']\s*:', source), f"the notebook does not write session key {key}"


@pytest.mark.parametrize("smi_cuda, want_spec, want_extra", [
    ("12.2", "vllm==0.32.0", ["--extra-index-url https://wheels.vllm.ai/0.32.0/cu129", "--torch-backend=cu129"]),
    ("12.9", "vllm==0.32.0", ["--torch-backend=cu129"]),
    ("13.0", "vllm", []),
])
def test_the_vllm_version_follows_the_drivers_cuda_version(smi_cuda, want_spec, want_extra, monkeypatch, capsys):
    """D-4.4, by running the notebook's own selection cells with a stand-in nvidia-smi."""
    cells = _cells()
    cuda_cell = next(c for c in cells if "CUDA Version" in c)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=f"| CUDA Version: {smi_cuda} |"))
    ns: dict = {}
    exec(cells[0], ns)       # noqa: S102 - our own notebook, read from this repo
    exec(cuda_cell, ns)      # noqa: S102
    assert ns["VLLM_SPEC"] == want_spec
    assert all(part in ns["EXTRA"] for part in want_extra) and (ns["EXTRA"] == "") == (not want_extra)
    capsys.readouterr()


# ---------------------------------------------------------------- L-13: retry, timeout and error, per metric

async def test_a_failed_request_is_one_attempt_and_one_record_never_retried():
    async with MockServer(MockConfig(ttft_ms=2, itl_ms=1, fail_every=2)) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(6), concurrency=2, max_tokens=4, run_id="t")
        assert len(recs) == 6 and sum(not r.ok for r in recs) == 3
        assert server.stats.requests == 6              # the server saw exactly one attempt per record


async def test_timeout_is_per_read_not_end_to_end():
    """timeout_s limits the wait for the next bytes (httpx read timeout). A stream that keeps producing tokens can
    run longer than timeout_s in total and still be ok; only silence longer than timeout_s fails it."""
    async with MockServer(MockConfig(ttft_ms=5, itl_ms=100)) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(2), concurrency=2, max_tokens=8, run_id="t",
                                     timeout_s=0.4)
    assert all(r.ok for r in recs) and all(r.e2e_ms > 400 for r in recs)


async def test_a_request_that_fails_after_its_first_token_keeps_ttft_and_nothing_else():
    async with MockServer(MockConfig(ttft_ms=2, itl_ms=1, stream_error_every=1)) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(3), concurrency=1, max_tokens=8, run_id="t")
    for r in recs:
        assert not r.ok and r.error.startswith("stream error:")
        assert math.isfinite(r.ttft_ms) and r.output_tokens == 0
        assert all(math.isnan(v) for v in (r.e2e_ms, r.itl_ms_mean, r.itl_ms_p95, r.tpot_ms))


async def test_warmup_failures_are_discarded_and_never_stop_the_run():
    async with MockServer(MockConfig(ttft_ms=1, itl_ms=1, fail_every=1)) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(3), concurrency=1, max_tokens=4, run_id="t",
                                     warmup=_prompts(2))
        assert len(recs) == 3 and all(r.run_id == "t" for r in recs)      # only the measured requests come back
        assert server.stats.requests == 5                                  # warm-up was sent, once each


def _frame(rows):
    return pd.DataFrame(rows, columns=["start_s", "e2e_ms", "ok", "output_tokens", "ttft_ms"])


def test_run_wall_time_runs_from_the_first_send_to_the_last_ok_finish():
    """D-4.1: tokens/s counts ok requests' tokens; a failed request adds no tokens and no end time, but its send
    time still starts the clock, and its failure is counted."""
    nan = math.nan
    ok_only = _frame([(0.0, 1000.0, True, 100, 10.0)])
    with_early_failure = _frame([(0.0, nan, False, 0, nan), (2.0, 1000.0, True, 100, 10.0)])
    with_late_failure = _frame([(0.0, 1000.0, True, 100, 10.0), (5.0, nan, False, 0, nan)])
    assert run_metrics(ok_only) == (100.0, 10.0, 0)
    assert run_metrics(with_early_failure) == (pytest.approx(100 / 3.0), 10.0, 1)
    assert run_metrics(with_late_failure) == (100.0, 10.0, 1)
    # A request that failed after its first token keeps a finite ttft; it must not enter the median TTFT.
    after_first_token = _frame([(0.0, 1000.0, True, 100, 10.0), (0.0, nan, False, 0, 900.0)])
    assert run_metrics(after_first_token) == (100.0, 10.0, 1)


def test_gpu_sampling_covers_each_runs_warmup_as_well_as_its_measured_requests(tmp_path, monkeypatch):
    """D-4.6: the sampler starts before the warm-up and stops after the measured requests, for every run."""
    events: list[str] = []

    class Recorder:
        def __init__(self, reader, interval_s):
            pass

        def start(self):
            events.append("start")

        def stop(self):
            events.append("stop")
            return []

        last_error = ""

    real = cli.run_closed_loop

    async def spy(*args, **kwargs):
        events.append(f"run(warmup={len(kwargs['warmup'])})")
        return await real(*args, **kwargs)

    monkeypatch.setattr(gpu, "detect_gpu", lambda: gpu.GpuInfo("Tesla T4", 1, "d", "c"))
    monkeypatch.setattr(gpu, "default_reader", lambda: (lambda t: []))
    monkeypatch.setattr(gpu, "GpuSampler", Recorder)
    monkeypatch.setattr(cli, "run_closed_loop", spy)
    cli.main(["bench", "--engine", "mock", "--model", "m", "--cell", "short", "--concurrency", "1", "--requests", "2",
              "--warmup", "3", "--repeats", "2", "--results", str(tmp_path / "r"), "--repo-root", str(tmp_path)])
    assert events == ["start", "run(warmup=3)", "stop"] * 2
