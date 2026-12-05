"""N2.1: spread across repeats, (max - min) / median of output tokens/s and of median TTFT (D-4)."""
import math

import pytest

from ibench.loadgen import RequestRecord
from ibench.results import build, write_raw
from ibench.spread import spread_report


def _run(run_id, repeat, h="cfgA", conc=2, engine="mock"):
    return {"run_id": run_id, "project": "p", "started_at": "2026-12-05T00:00:00", "git_sha": "x", "provider": "local",
            "gpu_name": "none", "gpu_count": 0, "driver": "n/a", "cuda": "n/a", "engine": engine,
            "engine_version": "0", "model": "m", "precision": "fp16", "tp_size": 1, "prefix_cache": False,
            "spec_decode": "off", "workload_id": "v1", "cell": "short", "mode": "closed", "concurrency": conc,
            "arrival_rate_rps": None, "repeat": repeat, "seed": 1, "config_hash": h, "simulated": True}


def _reqs(run_id, tokens, wall_s, ttfts, fail=0):
    """Requests spread over wall_s seconds: the last one ends exactly at wall_s."""
    out = []
    n = len(ttfts)
    for i, ttft in enumerate(ttfts):
        start = 0.0 if i == 0 else 0.1 * i
        e2e = (wall_s - start) * 1000 if i == n - 1 else 100.0
        out.append(RequestRecord(run_id, i, start, 10, tokens, ttft, 5.0, 6.0, 5.0, max(e2e, ttft), True))
    for j in range(fail):
        out.append(RequestRecord(run_id, n + j, 0.05, 10, 0, math.nan, math.nan, math.nan, math.nan, math.nan, False,
                                 "http 500"))
    return out


def _results(tmp_path, specs):
    for run_id, rep, h, tokens, wall, ttfts in specs:
        write_raw(tmp_path, _run(run_id, rep, h), _reqs(run_id, tokens, wall, ttfts))
    build(tmp_path)
    return tmp_path


def test_spread_is_max_minus_min_over_median_per_config(tmp_path):
    # tokens/s per repeat: 3*100/10 = 30, 3*100/10.5 = 28.571, 3*100/9.5 = 31.579 -> spread (31.579-28.571)/30
    res = _results(tmp_path, [
        ("a0", 0, "cfgA", 100, 10.0, [50, 52, 51]),
        ("a1", 1, "cfgA", 100, 10.5, [50, 51, 52]),
        ("a2", 2, "cfgA", 100, 9.5, [51, 50, 52]),
    ])
    rep = spread_report(res, threshold_pct=5.0)
    cfg = rep["configs"]["cfgA"]
    assert cfg["repeats"] == 3 and cfg["run_ids"] == ["a0", "a1", "a2"]
    assert cfg["tokens_per_s"] == pytest.approx([30.0, 300 / 10.5, 300 / 9.5])
    assert cfg["spread_tokens_per_s_pct"] == pytest.approx((300 / 9.5 - 300 / 10.5) / 30.0 * 100)
    assert cfg["median_ttft_ms"] == [51.0, 51.0, 51.0] and cfg["spread_ttft_pct"] == 0.0
    assert cfg["pass"] is False  # 10.0% > 5%
    assert rep["threshold_pct"] == 5.0 and rep["all_pass"] is False
    assert (res / "spread.json").is_file()


def test_tight_repeats_pass_and_single_runs_are_not_judged(tmp_path):
    res = _results(tmp_path, [
        ("a0", 0, "cfgA", 100, 10.0, [50, 50, 50]),
        ("a1", 1, "cfgA", 100, 10.1, [51, 51, 51]),
        ("b0", 0, "cfgB", 100, 10.0, [50, 50, 50]),
    ])
    rep = spread_report(res, threshold_pct=5.0)
    assert rep["configs"]["cfgA"]["pass"] is True
    assert rep["configs"]["cfgB"]["pass"] is None and "repeats" in rep["configs"]["cfgB"]["note"]
    assert rep["all_pass"] is True  # nothing judged has failed


def test_failed_requests_count_against_nothing_but_are_reported(tmp_path):
    write_raw(tmp_path, _run("a0", 0), _reqs("a0", 100, 10.0, [50, 50], fail=2))
    write_raw(tmp_path, _run("a1", 1), _reqs("a1", 100, 10.0, [50, 50]))
    build(tmp_path)
    cfg = spread_report(tmp_path, threshold_pct=5.0)["configs"]["cfgA"]
    assert cfg["tokens_per_s"] == pytest.approx([20.0, 20.0])
    assert cfg["failed_requests"] == [2, 0]
