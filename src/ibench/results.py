"""Raw run files → tidy parquet tables + manifest.json, schema-checked.

Raw layout:  <results>/raw/<run_id>/run.json, requests.jsonl, [gpu.jsonl]
Warm-up:     <results>/warmup/<run_id>/ (same files; run.json has warmup_pass true and repeat -1, D-8)
Tidy layout: <results>/tidy/{runs,requests,gpu_samples}.parquet, <results>/manifest.json

Warm-up passes are checked and counted (manifest.json `warmup_runs`) but never enter the tidy tables, so nothing
downstream (spread, cost, dashboards) can score them.

Raw JSON types are checked field by field before any conversion, so a bad value ("false" for a bool, 1.7 for an
integer id, a missing field) fails the build instead of being cast into something plausible.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from . import __version__
from .loadgen import RequestRecord
from .schema import SCHEMA_VERSION, TABLES, validate

# Raw field types. "?" = may be null (JSON null; NaN is written as null).
RUN_FIELDS: dict[str, str] = {
    "schema_version": "str", "run_id": "str", "project": "str", "started_at": "str", "git_sha": "str",
    "provider": "str", "gpu_name": "str", "gpu_count": "int", "driver": "str", "cuda": "str", "engine": "str",
    "engine_version": "str", "model": "str", "precision": "str", "tp_size": "int", "prefix_cache": "bool",
    "spec_decode": "str", "workload_id": "str", "cell": "str", "mode": "str", "concurrency": "int",
    "arrival_rate_rps": "num?", "repeat": "int", "seed": "int", "config_hash": "str", "simulated": "bool",
    # Added in 0.2.1 (D-7), within schema v1: optional in raw files (absent = null), so older runs still build.
    "model_revision": "str?", "max_model_len": "int?", "gpu_memory_utilization": "num?", "generation_config": "str?",
    "prefix_cache_flag": "str?", "engine_extra_args": "str?", "api": "str?", "sampling": "str?",
    "warmup_requests": "int?", "requests": "int?", "workload_version": "int?", "gpu_index": "str?",
    "host_gpu_count": "int?", "warmup_failed": "int?", "stop_reason": "str?", "measured_t0_unix": "num?",
    "sampler_t0_unix": "num?", "measured_offset_s": "num?", "gpu_sampler_error": "str?", "gpu_sampler_failures": "int?",
    # Added in 0.3.0 (N3.1), within schema v1 and optional like the D-7 fields: vLLM's --speculative-config as
    # canonical JSON, null when speculative decoding is off. An ibench older than 0.3.0 refuses a run that carries it.
    "speculative_config": "str?",
}
RUN_OPTIONAL = frozenset(list(RUN_FIELDS)[list(RUN_FIELDS).index("model_revision"):])
# The optional fields an N2.1 landing requires (D-7.10); N3.1 sweep blocks also require RUN_FIELDS_V03.
RUN_FIELDS_V03 = frozenset({"speculative_config"})
RUN_LANDED_D7 = RUN_OPTIONAL - RUN_FIELDS_V03
# A warm-up pass (D-8) records every run field plus warmup_pass (always true) and repeat -1. It lives under warmup/,
# never raw/, so the shared tidy schema is unchanged and a scored run never carries the field.
WARMUP_DIR = "warmup"
WARMUP_REPEAT = -1
WARMUP_RUN_FIELDS: dict[str, str] = {**RUN_FIELDS, "warmup_pass": "bool"}
REQUEST_FIELDS: dict[str, str] = {
    "run_id": "str", "req_id": "int", "start_s": "num", "prompt_tokens": "int", "output_tokens": "int",
    "ttft_ms": "num?", "itl_ms_mean": "num?", "itl_ms_p95": "num?", "tpot_ms": "num?", "e2e_ms": "num?",
    "ok": "bool", "error": "str?",
}
GPU_FIELDS: dict[str, str] = {
    "run_id": "str", "t_s": "num", "gpu_idx": "int", "util_pct": "num?", "mem_used_mb": "num?", "power_w": "num?",
}
_PANDAS = {"str": "str", "int": "int64", "num": "float64", "bool": "bool"}


class ResultsError(ValueError):
    """Raw results are inconsistent."""


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def _jsonable(v: object) -> object:
    return None if isinstance(v, float) and math.isnan(v) else v


def _type_ok(value: object, kind: str) -> bool:
    nullable = kind.endswith("?")
    kind = kind.rstrip("?")
    if value is None:
        return nullable
    if kind == "str":
        return isinstance(value, str)
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "num":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise AssertionError(kind)


def check_raw_row(row: object, fields: dict[str, str], where: str, optional: frozenset[str] = frozenset()) -> None:
    """Exact fields and raw JSON types. Keys in `optional` may be absent (they are read as null)."""
    if not isinstance(row, dict):
        raise ResultsError(f"{where}: row is not an object")
    missing = sorted(set(fields) - set(row) - optional)
    extra = sorted(set(row) - set(fields))
    if missing or extra:
        raise ResultsError(f"{where}: missing fields {missing}, unknown fields {extra}")
    bad = [f"{k}={row[k]!r} (want {fields[k]})" for k in fields if k in row and not _type_ok(row[k], fields[k])]
    if bad:
        raise ResultsError(f"{where}: wrong types: {', '.join(bad)}")


def write_raw(results_dir: Path, run: dict, records: Iterable[RequestRecord],
              gpu_samples: Iterable[dict] = ()) -> Path:
    """Write one run's raw files. Refuses to overwrite an existing run. A warm-up pass (run.json warmup_pass true)
    goes under warmup/, every other run under raw/ (D-8)."""
    d = Path(results_dir) / (WARMUP_DIR if run.get("warmup_pass") is True else "raw") / run["run_id"]
    if d.exists():
        raise ResultsError(f"raw run {run['run_id']} already exists")
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"schema_version": SCHEMA_VERSION, **run}, indent=2, sort_keys=True))
    with (d / "requests.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps({k: _jsonable(v) for k, v in r.to_dict().items()}) + "\n")
    samples = list(gpu_samples)
    if samples:
        with (d / "gpu.jsonl").open("w") as f:
            for s in samples:
                f.write(json.dumps({k: _jsonable(v) for k, v in s.items()}) + "\n")
    return d


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ResultsError(f"{path}:{n}: not JSON: {exc.msg}") from exc
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame(rows: list[dict], fields: dict[str, str]) -> pd.DataFrame:
    """Rows already type-checked → a frame with exact dtypes (nullable numbers as float NaN)."""
    cols = {}
    for name, kind in fields.items():
        values = [r[name] for r in rows]
        base = kind.rstrip("?")
        if base == "num":
            cols[name] = pd.Series([math.nan if v is None else float(v) for v in values], dtype="float64")
        elif base == "str":
            cols[name] = pd.Series(values, dtype="str")  # missing values become NaN in the string dtype
        elif kind == "int?":
            cols[name] = pd.Series(values, dtype="Int64")  # nullable integer
        else:
            cols[name] = pd.Series(values, dtype=_PANDAS[base])
    return pd.DataFrame(cols)


def check_warmup_run(run: object, where: str) -> None:
    """A warm-up pass's run.json: every run field, warmup_pass true and repeat -1 (D-8)."""
    check_raw_row(run, WARMUP_RUN_FIELDS, where, RUN_OPTIONAL)
    if run["warmup_pass"] is not True or run["repeat"] != WARMUP_REPEAT:
        raise ResultsError(f"{where}: a run under {WARMUP_DIR}/ is a warm-up pass: warmup_pass must be true and repeat "
                           f"{WARMUP_REPEAT}, got warmup_pass={run['warmup_pass']!r}, repeat={run['repeat']!r} (D-8)")


def _read_rows(d: Path, name: str, fields: dict[str, str]) -> list[dict]:
    rows = []
    for n, r in enumerate(_read_jsonl(d / name), 1):
        check_raw_row(r, fields, f"{d.name}/{name}:{n}")
        if r["run_id"] != d.name:
            raise ResultsError(f"{d}/{name} has a row for run {r['run_id']!r}")
        rows.append(r)
    return rows


def _warmup_runs(results_dir: Path, scored: set[str]) -> list[str]:
    """Check every warm-up pass under warmup/ (types, ownership of rows); return their run ids. Not tabled."""
    folder = results_dir / WARMUP_DIR
    ids = []
    for d in sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []:
        try:
            run = json.loads((d / "run.json").read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ResultsError(f"{d}/run.json unreadable: {exc}") from exc
        check_warmup_run(run, f"{WARMUP_DIR}/{d.name}/run.json")
        if run["run_id"] != d.name:
            raise ResultsError(f"{d}/run.json run_id {run['run_id']!r} does not match its folder")
        if d.name in scored:
            raise ResultsError(f"run {d.name} is both a scored run and a warm-up pass")
        _read_rows(d, "requests.jsonl", REQUEST_FIELDS)
        _read_rows(d, "gpu.jsonl", GPU_FIELDS)
        ids.append(d.name)
    return ids


def build(results_dir: Path) -> dict:
    """Rebuild tidy tables and the manifest from every raw run. Writes nothing if any check fails. Warm-up passes
    (warmup/) are checked and listed in the manifest's `warmup_runs`, never tabled (D-8)."""
    results_dir = Path(results_dir)
    raw = results_dir / "raw"
    run_dirs = sorted(p for p in raw.iterdir() if p.is_dir()) if raw.is_dir() else []
    if not run_dirs:
        raise ResultsError(f"no raw runs under {raw}")
    runs, reqs, gpus = [], [], []
    for d in run_dirs:
        try:
            run = json.loads((d / "run.json").read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ResultsError(f"{d}/run.json unreadable: {exc}") from exc
        if isinstance(run, dict) and "warmup_pass" in run:
            raise ResultsError(f"{d.name}/run.json is a warm-up pass (warmup_pass): it belongs under {WARMUP_DIR}/ and "
                               "is never scored (D-8)")
        check_raw_row(run, RUN_FIELDS, f"{d.name}/run.json", RUN_OPTIONAL)
        if run["run_id"] != d.name:
            raise ResultsError(f"{d}/run.json run_id {run['run_id']!r} does not match its folder")
        runs.append({**dict.fromkeys(RUN_OPTIONAL), **run})
        for n, r in enumerate(_read_jsonl(d / "requests.jsonl"), 1):
            check_raw_row(r, REQUEST_FIELDS, f"{d.name}/requests.jsonl:{n}")
            if r["run_id"] != d.name:
                raise ResultsError(f"{d}/requests.jsonl has a row for run {r['run_id']!r}")
            reqs.append(r)
        for n, g in enumerate(_read_jsonl(d / "gpu.jsonl"), 1):
            check_raw_row(g, GPU_FIELDS, f"{d.name}/gpu.jsonl:{n}")
            if g["run_id"] != d.name:
                raise ResultsError(f"{d}/gpu.jsonl has a row for run {g['run_id']!r}")
            gpus.append(g)

    runs_df = validate("runs", _frame(runs, RUN_FIELDS))
    reqs_df = validate("requests", _frame(reqs, REQUEST_FIELDS))
    gpu_df = validate("gpu_samples", _frame(gpus, GPU_FIELDS))
    known = set(runs_df["run_id"])
    warmups = _warmup_runs(results_dir, known)

    tidy = results_dir / "tidy"
    tidy.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, df in [("runs", runs_df), ("requests", reqs_df), ("gpu_samples", gpu_df)]:
        path = tidy / f"{name}.parquet"
        df.to_parquet(path, index=False)
        tables[name] = {"path": str(path.relative_to(results_dir)), "rows": len(df), "sha256": _sha256(path)}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "ibench_version": __version__,
        "runs": sorted(known),
        "simulated_runs": sorted(runs_df.loc[runs_df["simulated"], "run_id"]),
        "warmup_runs": warmups,        # counted, never scored (D-8)
        "tables": tables,
    }
    (results_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def load_manifest(results_dir: Path) -> dict:
    manifest = json.loads((Path(results_dir) / "manifest.json").read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ResultsError(f"manifest schema_version {manifest.get('schema_version')!r} is not {SCHEMA_VERSION}")
    return manifest


for _table, _fields in [("runs", RUN_FIELDS), ("requests", REQUEST_FIELDS), ("gpu_samples", GPU_FIELDS)]:
    if set(_fields) != set(TABLES[_table].columns):
        raise RuntimeError(f"raw field list for {_table} is out of step with its schema")
