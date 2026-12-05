"""N1.1: raw runs build into tidy parquet tables and a manifest that matches them."""
import hashlib
import json
import math

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from ibench.loadgen import RequestRecord
from ibench.results import ResultsError, build, load_manifest, write_raw
from ibench.schema import SCHEMA_VERSION


def run(run_id, **over):
    r = {"run_id": run_id, "project": "p", "started_at": "2026-12-05T00:00:00", "git_sha": "abc",
         "provider": "local", "gpu_name": "none", "gpu_count": 0, "driver": "n/a", "cuda": "n/a",
         "engine": "mock", "engine_version": "0.1.0", "model": "m", "precision": "fp16", "tp_size": 1,
         "prefix_cache": False, "spec_decode": "off", "workload_id": "v1", "cell": "short", "mode": "closed",
         "concurrency": 2, "arrival_rate_rps": None, "repeat": 0, "seed": 1, "config_hash": "h",
         "simulated": True}
    r.update(over)
    return r


def recs(run_id, n, fail=()):
    out = []
    for i in range(n):
        if i in fail:
            out.append(RequestRecord(run_id, i, 0.01 * i, 10, 0, math.nan, math.nan, math.nan, math.nan, math.nan,
                                     False, "http 500"))
        else:
            out.append(RequestRecord(run_id, i, 0.01 * i, 10, 5, 50.0, 10.0, 11.0, 10.0, 90.0, True))
    return out


def test_build_writes_tables_and_a_matching_manifest(tmp_path):
    write_raw(tmp_path, run("a"), recs("a", 4, fail={2}))
    write_raw(tmp_path, run("b", concurrency=4, repeat=1), recs("b", 3),
              gpu_samples=[{"run_id": "b", "t_s": 0.0, "gpu_idx": 0, "util_pct": 10.0, "mem_used_mb": 5.0,
                            "power_w": 20.0}])
    manifest = build(tmp_path)
    assert manifest == load_manifest(tmp_path)
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["runs"] == ["a", "b"] and manifest["simulated_runs"] == ["a", "b"]
    for name, rows in [("runs", 2), ("requests", 7), ("gpu_samples", 1)]:
        t = manifest["tables"][name]
        path = tmp_path / t["path"]
        assert t["rows"] == rows == len(pd.read_parquet(path))
        assert t["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    reqs = pd.read_parquet(tmp_path / "tidy" / "requests.parquet")
    failed = reqs[~reqs["ok"]]
    assert len(failed) == 1 and failed.iloc[0]["error"] == "http 500" and pd.isna(failed.iloc[0]["ttft_ms"])


def test_raw_runs_are_never_overwritten(tmp_path):
    write_raw(tmp_path, run("a"), recs("a", 1))
    with pytest.raises(ResultsError, match="already exists"):
        write_raw(tmp_path, run("a"), recs("a", 1))


def test_bad_raw_data_fails_the_build_and_writes_nothing(tmp_path):
    write_raw(tmp_path, run("a", simulated=False), recs("a", 2))  # a mock run claiming to be real
    with pytest.raises(SchemaErrors):
        build(tmp_path)
    assert not (tmp_path / "manifest.json").exists() and not (tmp_path / "tidy").exists()


def test_requests_filed_under_the_wrong_run_are_rejected(tmp_path):
    write_raw(tmp_path, run("a"), recs("other", 2))
    with pytest.raises(ResultsError, match="row for run"):
        build(tmp_path)


def _rewrite_first_request(tmp_path, **over):
    path = tmp_path / "raw" / "a" / "requests.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0].update(over)
    for k, v in over.items():
        if v is _DROP:
            rows[0].pop(k)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


_DROP = object()
BAD_RAW = [
    ({"ok": "false"}, "bool as string"),
    ({"ok": _DROP}, "missing ok"),
    ({"req_id": 1.7}, "fractional id"),
    ({"output_tokens": 5.9}, "fractional token count"),
    ({"itl_ms_mean": "abc"}, "text latency"),
    ({"ttft_ms": math.inf}, "infinite latency"),
    ({"e2e_ms": 10.0}, "ends before first token"),
    ({"error": "boom"}, "ok row with an error"),
    ({"surprise": 1}, "unknown field"),
]


@pytest.mark.parametrize("over, why", BAD_RAW, ids=[b[1] for b in BAD_RAW])
def test_build_rejects_bad_raw_rows(tmp_path, over, why):
    write_raw(tmp_path, run("a"), recs("a", 3))
    _rewrite_first_request(tmp_path, **{k: (v if v is not _DROP else _DROP) for k, v in over.items()})
    with pytest.raises((ResultsError, SchemaErrors)):
        build(tmp_path)
    assert not (tmp_path / "manifest.json").exists() and not (tmp_path / "tidy").exists()


def test_runs_with_no_requests_or_gpu_rows_still_build(tmp_path):
    write_raw(tmp_path, run("a"), [])
    manifest = build(tmp_path)
    assert manifest["tables"]["requests"]["rows"] == 0 and manifest["tables"]["gpu_samples"]["rows"] == 0


def test_unknown_run_fields_and_schema_versions_are_rejected(tmp_path):
    write_raw(tmp_path, run("a", surprise=1), recs("a", 1))
    with pytest.raises(ResultsError, match="unknown fields"):
        build(tmp_path)
    (tmp_path / "raw" / "a" / "run.json").write_text(json.dumps({**run("a"), "schema_version": "9"}))
    with pytest.raises(SchemaErrors):
        build(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": "9"}))
    with pytest.raises(ResultsError, match="schema_version"):
        load_manifest(tmp_path)


def test_build_with_no_runs_is_an_error(tmp_path):
    with pytest.raises(ResultsError, match="no raw runs"):
        build(tmp_path)
