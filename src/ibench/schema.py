"""Shared result schemas (Tech Spec §3), used by all four repos. Bump SCHEMA_VERSION on any breaking change."""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera import Check, Column

SCHEMA_VERSION = "1"
SUPPORTED_SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION})

_nonneg = Check.ge(0)
_str = {"dtype": str, "nullable": False}


def _mock_is_simulated(df: pd.DataFrame) -> pd.Series:
    return ~(df["engine"] == "mock") | df["simulated"]


def _ok_rows_have_timings(df: pd.DataFrame) -> pd.Series:
    return ~df["ok"] | (df["ttft_ms"].notna() & df["e2e_ms"].notna())


def _ok_rows_end_after_first_token(df: pd.DataFrame) -> pd.Series:
    return ~df["ok"] | (df["e2e_ms"] >= df["ttft_ms"])


def _ok_rows_have_no_error(df: pd.DataFrame) -> pd.Series:
    return ~df["ok"] | df["error"].isna()


def _failed_rows_say_why(df: pd.DataFrame) -> pd.Series:
    return df["ok"] | (df["error"].notna() & (df["error"].astype(str).str.len() > 0))


def _mode_matches_fields(df: pd.DataFrame) -> pd.Series:
    closed = (df["mode"] == "closed") & (df["concurrency"] >= 1) & df["arrival_rate_rps"].isna()
    opened = (df["mode"] == "open") & (df["concurrency"] == 0) & df["arrival_rate_rps"].notna()
    return closed | opened


def _opt(dtype, checks=None) -> Column:
    return Column(dtype, checks, nullable=True, required=False)


# Latencies: finite and non-negative when present (NaN = not measured).
_latency = [Check.ge(0), Check(lambda s: ~s.isin([float("inf")]), element_wise=False, error="must be finite")]


RUNS = pa.DataFrameSchema(
    {
        "schema_version": Column(str, Check.isin(sorted(SUPPORTED_SCHEMA_VERSIONS))),
        "run_id": Column(str, unique=True),
        "project": Column(**_str),
        "started_at": Column(**_str),
        "git_sha": Column(**_str),
        "provider": Column(**_str),
        "gpu_name": Column(**_str),
        "gpu_count": Column(int, _nonneg),
        "driver": Column(**_str),
        "cuda": Column(**_str),
        "engine": Column(**_str),
        "engine_version": Column(**_str),
        "model": Column(**_str),
        "precision": Column(**_str),
        "tp_size": Column(int, Check.ge(1)),
        "prefix_cache": Column(bool),
        "spec_decode": Column(str, Check.isin(["off", "ngram", "draft"])),
        "workload_id": Column(**_str),
        "cell": Column(**_str),
        "mode": Column(str, Check.isin(["closed", "open"])),
        "concurrency": Column(int, _nonneg),          # 0 for open loop
        "arrival_rate_rps": Column(float, Check.gt(0), nullable=True),  # null for closed loop
        "repeat": Column(int, _nonneg),
        "seed": Column(int),
        "config_hash": Column(**_str),
        "simulated": Column(bool),
        # Added in 0.2.1 (D-7): nullable, and not required, so tables of older runs still validate.
        "model_revision": _opt(str),
        "max_model_len": _opt("Int64", Check.ge(1)),
        "gpu_memory_utilization": _opt(float, [Check.gt(0), Check.le(1)]),
        "generation_config": _opt(str),
        "prefix_cache_flag": _opt(str),
        "engine_extra_args": _opt(str),
        "api": _opt(str, Check.isin(["completions", "chat"])),
        "sampling": _opt(str),
        "warmup_requests": _opt("Int64", _nonneg),
        "requests": _opt("Int64", _nonneg),
        "workload_version": _opt("Int64", _nonneg),
        "gpu_index": _opt(str),
        "host_gpu_count": _opt("Int64", _nonneg),
        "warmup_failed": _opt("Int64", _nonneg),
        "stop_reason": _opt(str),
        "measured_t0_unix": _opt(float, _nonneg),
        "sampler_t0_unix": _opt(float, _nonneg),
        "measured_offset_s": _opt(float),
        "gpu_sampler_error": _opt(str),
        "gpu_sampler_failures": _opt("Int64", _nonneg),
        # Added in 0.3.0 (N3.1): vLLM's speculative config as canonical JSON; null when off.
        "speculative_config": _opt(str),
    },
    checks=[Check(_mock_is_simulated, error="runs against the mock engine must say simulated=true"),
            Check(_mode_matches_fields, error="closed runs need concurrency>=1 and no rate; open runs need "
                                              "concurrency 0 and a rate")],
    strict=True, name="runs",
)

REQUESTS = pa.DataFrameSchema(
    {
        "run_id": Column(**_str),
        "req_id": Column(int, _nonneg),
        "start_s": Column(float, _latency),
        "prompt_tokens": Column(int, _nonneg),
        "output_tokens": Column(int, _nonneg),
        "ttft_ms": Column(float, _latency, nullable=True),
        "itl_ms_mean": Column(float, _latency, nullable=True),
        "itl_ms_p95": Column(float, _latency, nullable=True),
        "tpot_ms": Column(float, _latency, nullable=True),
        "e2e_ms": Column(float, _latency, nullable=True),
        "ok": Column(bool),
        "error": Column(str, nullable=True),
    },
    checks=[Check(_ok_rows_have_timings, error="ok requests need ttft_ms and e2e_ms"),
            Check(_ok_rows_end_after_first_token, error="ok requests cannot end before their first token"),
            Check(_ok_rows_have_no_error, error="ok requests cannot carry an error"),
            Check(_failed_rows_say_why, error="failed requests need an error")],
    unique=["run_id", "req_id"], strict=True, name="requests",
)

GPU_SAMPLES = pa.DataFrameSchema(
    {
        "run_id": Column(**_str),
        "t_s": Column(float, _nonneg),
        "gpu_idx": Column(int, _nonneg),
        # A GPU can report "[N/A]" for a reading (power on some boards): kept as null, never as a guess.
        "util_pct": Column(float, Check.in_range(0, 100), nullable=True),
        "mem_used_mb": Column(float, _nonneg, nullable=True),
        "power_w": Column(float, _nonneg, nullable=True),
    },
    strict=True, name="gpu_samples",
)

QUALITY = pa.DataFrameSchema(
    {
        "run_id": Column(str, nullable=True),
        "model": Column(**_str),
        "precision": Column(**_str),
        "eval_set": Column(**_str),
        "metric": Column(**_str),
        "score": Column(float),
        "ci_low": Column(float, nullable=True),
        "ci_high": Column(float, nullable=True),
        "evalkit_version": Column(**_str),
    },
    checks=[Check(lambda d: d["ci_low"].isna() | (d["ci_low"] <= d["score"]), error="ci_low above score"),
            Check(lambda d: d["ci_high"].isna() | (d["score"] <= d["ci_high"]), error="ci_high below score")],
    strict=True, name="quality",
)

COST = pa.DataFrameSchema(
    {
        "model": Column(**_str),
        "engine": Column(**_str),
        "precision": Column(**_str),
        "hardware": Column(**_str),
        "utilisation": Column(float, [Check.gt(0), Check.le(1)]),
        "cost_per_m_input": Column(float, _nonneg),
        "cost_per_m_output": Column(float, _nonneg),
        "price_source": Column(**_str),
        "price_date": Column(**_str),
    },
    strict=True, name="cost",
)

TABLES: dict[str, pa.DataFrameSchema] = {
    "runs": RUNS, "requests": REQUESTS, "gpu_samples": GPU_SAMPLES, "quality": QUALITY, "cost": COST,
}


def validate(table: str, df: pd.DataFrame) -> pd.DataFrame:
    """Validate a table against its schema; raises pandera.errors.SchemaErrors listing every problem."""
    return TABLES[table].validate(df, lazy=True)
