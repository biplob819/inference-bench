"""N1.1: the shared schemas accept good rows and reject bad ones."""
import math

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from ibench.schema import SCHEMA_VERSION, validate


def run_row(**over):
    row = {"schema_version": SCHEMA_VERSION, "run_id": "r1", "project": "p", "started_at": "2026-12-05T00:00:00",
           "git_sha": "abc", "provider": "local", "gpu_name": "none", "gpu_count": 0, "driver": "n/a",
           "cuda": "n/a", "engine": "mock", "engine_version": "0.1.0", "model": "m", "precision": "fp16",
           "tp_size": 1, "prefix_cache": False, "spec_decode": "off", "workload_id": "v1", "cell": "short",
           "mode": "closed", "concurrency": 4, "arrival_rate_rps": math.nan, "repeat": 0, "seed": 1,
           "config_hash": "h", "simulated": True}
    row.update(over)
    return row


def req_row(**over):
    row = {"run_id": "r1", "req_id": 0, "start_s": 0.0, "prompt_tokens": 10, "output_tokens": 5,
           "ttft_ms": 50.0, "itl_ms_mean": 10.0, "itl_ms_p95": 11.0, "tpot_ms": 10.0, "e2e_ms": 90.0, "ok": True,
           "error": None}
    row.update(over)
    return row


def frame(row):
    df = pd.DataFrame([row])
    return df.astype({"arrival_rate_rps": "float64"}) if "arrival_rate_rps" in df else df


def test_good_rows_pass():
    validate("runs", frame(run_row()))
    validate("requests", frame(req_row()))
    validate("requests", frame(req_row(ok=False, error="http 500", ttft_ms=math.nan, itl_ms_mean=math.nan,
                                       itl_ms_p95=math.nan, tpot_ms=math.nan, e2e_ms=math.nan, output_tokens=0)))
    validate("runs", frame(run_row(mode="open", concurrency=0, arrival_rate_rps=2.0)))
    validate("gpu_samples", frame({"run_id": "r1", "t_s": 0.0, "gpu_idx": 0, "util_pct": 55.0,
                                   "mem_used_mb": 1000.0, "power_w": 70.0}))
    validate("quality", frame({"run_id": None, "model": "m", "precision": "int4", "eval_set": "e", "metric": "acc",
                               "score": 70.0, "ci_low": 68.0, "ci_high": 72.0, "evalkit_version": "1"}))
    validate("cost", frame({"model": "m", "engine": "vllm", "precision": "fp16", "hardware": "T4",
                            "utilisation": 0.6, "cost_per_m_input": 0.1, "cost_per_m_output": 0.4,
                            "price_source": "https://example.org", "price_date": "2026-12-01"}))


def _drop(table, col):
    row = run_row() if table == "runs" else req_row()
    row.pop(col)
    return frame(row)


BAD = [
    ("runs", lambda: _drop("runs", "model"), "missing column"),
    ("runs", lambda: frame(run_row(gpu_count="two")), "wrong type"),
    ("runs", lambda: frame(run_row(schema_version="0")), "unknown schema_version"),
    ("runs", lambda: frame(run_row(simulated=False)), "mock run not marked simulated"),
    ("runs", lambda: frame(run_row(tp_size=0)), "tp_size below 1"),
    ("runs", lambda: frame({**run_row(), "extra": 1}), "unknown column"),
    ("requests", lambda: frame(req_row(ttft_ms=-1.0)), "negative latency"),
    ("requests", lambda: frame(req_row(ttft_ms=math.nan)), "ok row without ttft"),
    ("requests", lambda: frame(req_row(ok=False, error=None)), "failed row without error"),
    ("requests", lambda: pd.DataFrame([req_row(), req_row()]), "duplicate request id"),
    ("requests", lambda: _drop("requests", "e2e_ms"), "missing column e2e"),
    ("requests", lambda: frame(req_row(ttft_ms=math.inf)), "infinite latency"),
    ("requests", lambda: frame(req_row(e2e_ms=math.inf)), "infinite e2e (only the finite check catches it)"),
    ("requests", lambda: frame(req_row(e2e_ms=-5.0)), "negative e2e"),
    ("requests", lambda: frame(req_row(itl_ms_mean=-1.0)), "negative itl"),
    ("requests", lambda: frame(req_row(tpot_ms=-1.0)), "negative tpot"),
    ("requests", lambda: frame(req_row(e2e_ms=10.0)), "ends before first token"),
    ("requests", lambda: frame(req_row(error="boom")), "ok row with an error"),
    ("runs", lambda: frame(run_row(mode="open", concurrency=0)), "open run without a rate"),
    ("runs", lambda: frame(run_row(arrival_rate_rps=2.0)), "closed run with a rate"),
    ("runs", lambda: frame(run_row(mode="open", concurrency=4, arrival_rate_rps=2.0)), "open run with concurrency"),
]


@pytest.mark.parametrize("table, make, why", BAD, ids=[b[2] for b in BAD])
def test_schema_rejects_bad_rows(table, make, why):
    with pytest.raises(SchemaErrors):
        validate(table, make())
