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
    # Uneven TTFTs, so a mean (64, 63.3, 67.7) would differ from the median (52, 51, 53).
    res = _results(tmp_path, [
        ("a0", 0, "cfgA", 100, 10.0, [50, 52, 90]),
        ("a1", 1, "cfgA", 100, 10.5, [50, 51, 89]),
        ("a2", 2, "cfgA", 100, 9.5, [53, 50, 100]),
    ])
    rep = spread_report(res, threshold_pct=5.0, expect_concurrency=(2,))
    cfg = rep["configs"]["cfgA"]
    assert cfg["repeats"] == 3 and cfg["run_ids"] == ["a0", "a1", "a2"]
    assert cfg["tokens_per_s"] == pytest.approx([30.0, 300 / 10.5, 300 / 9.5])
    assert cfg["spread_tokens_per_s_pct"] == pytest.approx((300 / 9.5 - 300 / 10.5) / 30.0 * 100)
    assert cfg["median_ttft_ms"] == [52.0, 51.0, 53.0]
    assert cfg["spread_ttft_pct"] == pytest.approx((53 - 51) / 52 * 100)
    assert cfg["pass"] is False  # 10.0% > 5%
    assert rep["threshold_pct"] == 5.0 and rep["all_pass"] is False
    assert (res / "spread.json").is_file()


def test_tight_repeats_pass_and_a_config_short_of_three_repeats_is_not_judged(tmp_path):
    res = _results(tmp_path, [
        ("a0", 0, "cfgA", 100, 10.0, [50, 50, 50]),
        ("a1", 1, "cfgA", 100, 10.1, [51, 51, 51]),
        ("a2", 2, "cfgA", 100, 10.0, [50, 50, 50]),
        ("b0", 0, "cfgB", 100, 10.0, [50, 50, 50]),
        ("b1", 1, "cfgB", 100, 10.0, [50, 50, 50]),
    ])
    rep = spread_report(res, threshold_pct=5.0, expect_concurrency=(2,))
    assert rep["configs"]["cfgA"]["pass"] is True
    assert rep["configs"]["cfgB"]["pass"] is None and "repeats" in rep["configs"]["cfgB"]["note"]
    assert rep["all_pass"] is False and (rep["judged"], rep["unjudged"]) == (1, 1)   # unjudged is never a pass (D-6)


def test_failed_requests_are_reported_per_run_and_make_their_run_invalid(tmp_path):
    write_raw(tmp_path, _run("a0", 0), _reqs("a0", 100, 10.0, [50, 50], fail=2))
    write_raw(tmp_path, _run("a1", 1), _reqs("a1", 100, 10.0, [50, 50]))
    build(tmp_path)
    cfg = spread_report(tmp_path, threshold_pct=5.0, expect_concurrency=(2,), min_repeats=2)["configs"]["cfgA"]
    assert cfg["tokens_per_s"] == pytest.approx([20.0, 20.0])        # still published for the invalid run
    assert cfg["failed_requests"] == [2, 0] and cfg["valid"] == [False, True] and cfg["pass"] is None


def test_ttft_spread_alone_fails_a_config(tmp_path):
    res = _results(tmp_path, [
        ("a0", 0, "cfgA", 100, 10.0, [50, 50, 50]),
        ("a1", 1, "cfgA", 100, 10.0, [60, 60, 60]),
    ])
    cfg = spread_report(res, threshold_pct=5.0, expect_concurrency=(2,), min_repeats=2)["configs"]["cfgA"]
    assert cfg["spread_tokens_per_s_pct"] == 0.0 and cfg["spread_ttft_pct"] > 5.0
    assert cfg["pass"] is False


def test_a_repeat_with_no_successful_request_is_invalid_unjudged_and_stays_valid_json(tmp_path):
    import json

    write_raw(tmp_path, _run("a0", 0), _reqs("a0", 100, 10.0, [50, 50]))
    write_raw(tmp_path, _run("a1", 1), _reqs("a1", 100, 10.0, [], fail=3))
    build(tmp_path)
    rep = spread_report(tmp_path, threshold_pct=5.0, expect_concurrency=(2,), min_repeats=2)
    cfg = rep["configs"]["cfgA"]
    assert cfg["pass"] is None and cfg["spread_ttft_pct"] is None and cfg["median_ttft_ms"][1] is None
    assert rep["all_pass"] is False
    committed = json.loads((tmp_path / "spread.json").read_text())  # strict JSON: no NaN
    assert committed == spread_report(tmp_path, threshold_pct=5.0, expect_concurrency=(2,), min_repeats=2,
                                      write=False)
