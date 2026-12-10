"""`ibench land`: take the owner's `n21_results.zip` from Kaggle into `results/`, or say every reason it cannot.

The zip is untrusted input. It is inspected before anything is written, extracted by this module's own streaming
loop (never `extractall`) into a fresh temp folder, and only read as data afterwards: JSON, JSONL and parquet are
parsed, nothing in it is imported or run. The tool never commits, never edits a catalog row or the compute log, and
never pushes: it copies results in and prints a drafted compute-log row and the next commands (N2.1, D-4, D-5).

The commit the runs must report is not baked in. It is the commit of the tag the notebook clones (its TAG constant,
or --tag), resolved in this checkout, or --sha (D-7).

Since v0.2.2 (D-8) a session has one untimed warm-up pass per level under results/warmup/: each is checked for
provenance like a scored run, landed and counted, and never scored. A second session lands next to the first with
--dest results/<name>; results/ itself keeps the first run (D-8).
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from .results import (
    GPU_FIELDS,
    REQUEST_FIELDS,
    RUN_FIELDS,
    RUN_FIELDS_V03,
    RUN_LANDED_D7,
    RUN_OPTIONAL,
    WARMUP_DIR,
    WARMUP_REPEAT,
    WARMUP_RUN_FIELDS,
    ResultsError,
    build,
    check_raw_row,
)
from .schema import SCHEMA_VERSION
from .server import (
    QUANTIZATION_LOG_NAMES,
    SGLANG_ATTENTION_BACKEND,
    SGLANG_RADIX_ON,
    SGLANG_SPEC_RESOLVED,
    sglang_speculative_args,
)
from .spread import spread_report

MiB = 1024 * 1024
TESTS_COMMAND = "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts= -p pytest_asyncio.plugin"


@dataclass(frozen=True)
class Limits:
    max_zip_bytes: int = 100 * MiB
    max_entries: int = 2000
    max_file_bytes: int = 64 * MiB
    max_total_bytes: int = 256 * MiB
    max_ratio: int = 200          # uncompressed / compressed, for members over 1 MiB
    max_name_len: int = 200


NOTEBOOK = Path("notebooks") / "kaggle" / "n21_first_gpu_run.ipynb"
SAMPLING = ('{"frequency_penalty": 0.0, "ignore_eos": true, "min_p": 0.0, "presence_penalty": 0.0, '
            '"repetition_penalty": 1.0, "temperature": 0.0, "top_k": -1, "top_p": 1.0}')


@dataclass(frozen=True)
class Contract:
    """What an N2.1 session must look like (spec, D-4, D-6, D-7, D-8). tag and git_sha are resolved when landing.
    The default is the rerun (D-8): one warm-up pass per level; `warmup_passes=0` is the first run's shape."""
    tag: str | None = None
    git_sha: str | None = None
    engine: str = "vllm"
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str = "7ae557604adf67be50417f59c2c2f167def9a775"
    gpus_used: int = 1
    cuda_visible_devices: str = "0"
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.85
    warmup: int = 20
    api: str = "completions"
    sampling: str = SAMPLING
    workload_version: int = 1
    precision: str = "fp16"
    cell: str = "short"
    provider: str = "kaggle"
    gpu_marker: str = "T4"
    concurrency: tuple[int, ...] = (1, 4, 16)
    repeats: int = 3
    requests: int = 64
    threshold_pct: float = 5.0
    warmup_passes: int = 1        # per level, before its first timed repeat (D-8)
    label: str = "N2.1 rerun with warm-up"
    # N3.1 sweep blocks (one contract per block); the defaults are N2.1's shape, so N21 is unchanged.
    tp_size: int = 1
    prefix_cache: bool = False
    spec_decode: str = "off"
    speculative_config: str | None = None     # canonical JSON, as bench records it
    quantization: str | None = None           # vLLM's --quantization, None for FP16
    require_v03: bool = False                 # run.json speculative_config required; engine log checked in full

    @property
    def expected_runs(self) -> int:
        return len(self.concurrency) * self.repeats

    @property
    def expected_warmup_runs(self) -> int:
        return len(self.concurrency) * self.warmup_passes

    def command_pairs(self) -> tuple[tuple[str, ...], ...]:
        """Flags (with their value) the engine command must carry."""
        if self.engine == "sglang":     # N4.1: SGLang 1.0.0's launch command (ibench.server._sglang_command)
            pairs = [("--sampling-defaults", "openai"), ("--attention-backend", SGLANG_ATTENTION_BACKEND),
                     ("--revision", self.revision), ("--dtype", "float16"), ("--tp-size", str(self.tp_size)),
                     ("--context-length", str(self.max_model_len)),
                     ("--mem-fraction-static", f"{self.gpu_memory_utilization:g}")]
            if not self.prefix_cache:
                pairs.append(("--disable-radix-cache",))
            if self.quantization is not None:
                pairs.append(("--quantization", self.quantization))
            if self.speculative_config is not None:
                args = sglang_speculative_args(json.loads(self.speculative_config))
                pairs += [tuple(args[i:i + 2]) for i in range(0, len(args), 2)]
            return tuple(pairs)
        pairs = [("--generation-config", "vllm"), ("--revision", self.revision), (self.prefix_cache_flag,),
                 ("--dtype", "float16"), ("--tensor-parallel-size", str(self.tp_size)),
                 ("--max-model-len", str(self.max_model_len)),
                 ("--gpu-memory-utilization", f"{self.gpu_memory_utilization:g}")]
        if self.quantization is not None:
            pairs.append(("--quantization", self.quantization))
        if self.speculative_config is not None:
            pairs.append(("--speculative-config", self.speculative_config))
        return tuple(pairs)

    @property
    def prefix_cache_flag(self) -> str:
        if self.engine == "sglang":
            return SGLANG_RADIX_ON if self.prefix_cache else "--disable-radix-cache"
        return "--enable-prefix-caching" if self.prefix_cache else "--no-enable-prefix-caching"

    @property
    def generation_config(self) -> str:
        """What run.json's generation_config must say: the engine's neutral sampling defaults (D-7, L-14)."""
        return "sglang:sampling-defaults=openai" if self.engine == "sglang" else "vllm"


N21 = Contract()


@dataclass
class LandResult:
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    partial: bool = False
    landed: bool = False
    checked_only: bool = False
    failed_step: str | None = None
    run_ids: list[str] = field(default_factory=list)
    warmup_run_ids: list[str] = field(default_factory=list)
    carried: list[str] = field(default_factory=list)      # raw/<id>, warmup/<id>, logs/<file>: the checkout's own
    archived_spread: str | None = None                    # where the zip's mixed-session spread.json was kept
    dest: str = "results"
    log_row: str = ""
    spread_line: str = ""
    expected_runs: int = 0


# What the Kaggle notebook writes to results/session.json (tests/test_n21_notebook.py runs that cell and checks it).
SESSION_STR_KEYS = ("provider", "tag", "commit", "model", "model_revision", "vllm_spec", "kernel_python", "vllm",
                    "torch", "torch_cuda", "venv_python", "prereg_sha256", "cuda_visible_devices", "started_at",
                    "finished_at", "bench_stop_reason")
SESSION_NUM_KEYS = ("driver_cuda", "session_hours", "deadline_s")
SESSION_NULLABLE_KEYS = ("failed_step", "error", "error_tail")      # present always; null when nothing failed
# A run may have this share of failed GPU reads (of failed + successful reads) and still land, with a warning (D-7.10).
SAMPLER_FAILURE_LIMIT = 0.05
_RID = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
_FILE_RE = re.compile(
    rf"^results/(?:(?:manifest|spread|session)\.json|pip-freeze\.txt|tidy/(?:runs|requests|gpu_samples)\.parquet"
    rf"|logs/[A-Za-z0-9][A-Za-z0-9._-]*\.(?:log|json)|(?:raw|warmup)/{_RID}/(?:run\.json|requests\.jsonl|gpu\.jsonl))$")
_DIR_RE = re.compile(rf"^results/(?:raw/|tidy/|logs/|warmup/|(?:raw|warmup)/{_RID}/)?$")
# Where a session lands: results/ (empty), or a new folder directly under it for a second session (D-8). The
# reserved names are matched case-insensitively: on macOS results/Warmup is results/warmup.
_DEST_RE = re.compile(r"^results(?:/[A-Za-z0-9][A-Za-z0-9_-]{0,63})?$")
_DEST_RESERVED = frozenset({"raw", "tidy", "logs", WARMUP_DIR})
_RAW_RE = re.compile(rf"^results/raw/({_RID})/")
# A zip whose checkout still held committed sessions: their copies are set aside, and the zip's own spread.json,
# built over every session in results/, is kept under this name, never as the result.
MIXED_SPREAD = "kaggle-spread-mixed-sessions.json"
_TIDY = ("runs", "requests", "gpu_samples")


def _clean(name: str) -> str:
    return "".join(c if c.isprintable() else "?" for c in name)[:120]


# ------------------------------------------------------------------ the archive

def _bad_path(name: str) -> str | None:
    if "\\" in name or re.match(r"^[A-Za-z]:", name):
        return "backslash or drive letter"
    if name.startswith("/"):
        return "absolute path"
    parts = name.rstrip("/").split("/")
    if ".." in parts:
        return "contains '..'"
    if "." in parts or "" in parts:
        return "empty or '.' path component"
    return None


def _header_problems(infos: list[zipfile.ZipInfo], limits: Limits, zip_size: int, file_re: re.Pattern = _FILE_RE,
                     dir_re: re.Pattern = _DIR_RE, layout: str = "results/ with raw/, warmup/, tidy/, logs/*.log and "
                     "*.json, manifest.json, spread.json, session.json, pip-freeze.txt") -> list[str]:
    problems: list[str] = []
    if zip_size > limits.max_zip_bytes:
        problems.append(f"the zip is {zip_size} bytes, over the {limits.max_zip_bytes}-byte cap")
    if len(infos) > limits.max_entries:
        problems.append(f"{len(infos)} entries, over the cap of {limits.max_entries}")
    total = sum(i.file_size for i in infos)
    if total > limits.max_total_bytes:
        problems.append(f"total uncompressed size {total} bytes is over the {limits.max_total_bytes}-byte cap")
    seen: set[str] = set()
    for info in infos:
        name, shown = info.filename, _clean(info.filename)
        if name in seen:
            problems.append(f"'{shown}': duplicate member")
        seen.add(name)
        if len(name) > limits.max_name_len:
            problems.append(f"'{shown[:40]}...': name is longer than {limits.max_name_len} characters")
        why = _bad_path(name)
        if why:
            problems.append(f"unsafe path '{shown}': {why}")
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            problems.append(f"'{shown}': symlink")
        elif mode and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            problems.append(f"'{shown}': not a regular file")
        if info.flag_bits & 0x1:
            problems.append(f"'{shown}': encrypted member")
        if info.file_size > limits.max_file_bytes:
            problems.append(f"'{shown}': size {info.file_size} bytes is over the {limits.max_file_bytes}-byte cap")
        if info.file_size > MiB and info.compress_size > 0 and info.file_size / info.compress_size > limits.max_ratio:
            problems.append(f"'{shown}': compression ratio {info.file_size // info.compress_size}:1 "
                            f"is over {limits.max_ratio}:1 (zip bomb?)")
        if why is None and not (dir_re.match(name) if name.endswith("/") else file_re.match(name)):
            problems.append(f"'{shown}' is outside the expected layout ({layout})")
    return problems


def _extract(zf: zipfile.ZipFile, dest: Path, limits: Limits) -> list[str]:
    """Write every file member under dest, counting the bytes actually written (a header can lie)."""
    problems: list[str] = []
    root = dest.resolve()
    written_total = 0
    for info in zf.infolist():
        if info.filename.endswith("/"):
            continue
        target = dest.joinpath(*info.filename.split("/"))
        if root not in target.resolve().parents:
            problems.append(f"'{_clean(info.filename)}': would land outside the extraction folder")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with zf.open(info) as src, target.open("xb") as out:
                n = 0
                while chunk := src.read(64 * 1024):
                    n += len(chunk)
                    written_total += len(chunk)
                    if n > limits.max_file_bytes or written_total > limits.max_total_bytes:
                        problems.append(f"'{_clean(info.filename)}': wrote more than the size caps allow while extracting")
                        return problems
                    out.write(chunk)
        except (zipfile.BadZipFile, OSError, RuntimeError, EOFError, ValueError) as exc:
            detail = str(exc) if isinstance(exc, (zipfile.BadZipFile, RuntimeError, EOFError)) else type(exc).__name__
            problems.append(f"'{_clean(info.filename)}': unreadable while extracting ({detail})")
            return problems
    return problems


# ------------------------------------------------------------------ reading extracted data

def _reject_constant(name: str):
    raise ValueError(f"{name} is not allowed (NaN or Infinity where a number is needed)")


def _load_json(path: Path, label: str, problems: list[str]):
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError) as exc:
        problems.append(f"{label}: unreadable ({exc if isinstance(exc, ValueError) else type(exc).__name__})")
        return None


def _load_jsonl(path: Path, label: str, problems: list[str]) -> list[dict] | None:
    rows = []
    try:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                rows.append(json.loads(line, parse_constant=_reject_constant))
    except (OSError, ValueError) as exc:
        problems.append(f"{label}: unreadable ({exc if isinstance(exc, ValueError) else type(exc).__name__})")
        return None
    return rows


def _is_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _grouped(problems: list[str], what: str, bad: dict[str, list[str]], want: str) -> None:
    for value, rids in bad.items():
        problems.append(f"run.json {what} is {value} in {len(rids)} run(s) ({', '.join(rids[:2])}"
                        f"{'...' if len(rids) > 2 else ''}), want {want}")


def _check_runs(root: Path, c: Contract, res: LandResult, partial: bool,
                cut: tuple[str, str] | None = None) -> tuple[list[dict], list[dict]]:
    """Validate every scored run folder (raw/) and warm-up pass (warmup/, D-8). Returns the good run.json rows of
    each. `cut` is (run id, stop reason) of the run the bench record says was cut short, in a partial session."""
    reads: dict[str, int] = {}
    runs, failed_requests, failed_runs = _read_run_dirs(root / "raw", c, res, partial, cut, reads, warmup=False)
    warmups, warm_failed, warm_failed_runs = _read_run_dirs(root / WARMUP_DIR, c, res, partial, None, reads,
                                                            warmup=True)
    if failed_requests:
        res.warnings.append(f"{failed_requests} failed request(s) in {failed_runs} run(s): kept in the results, "
                            "counted per run, and each makes its run invalid and its level unjudged (D-6)")
    if warm_failed:
        res.warnings.append(f"{warm_failed} failed request(s) in {warm_failed_runs} warm-up pass(es): published under "
                            f"{WARMUP_DIR}/, never scored, so no verdict changes (D-8)")
    warm = [(r["run_id"], r.get("warmup_failed")) for r in runs + warmups if _is_num(r.get("warmup_failed"))
            and r.get("warmup_failed") > 0]
    if warm:
        res.warnings.append(f"{sum(n for _, n in warm)} failed warm-up request(s) in {len(warm)} run(s) "
                            f"({', '.join(rid for rid, _ in warm[:2])}): published in run.json warmup_failed")
    _check_provenance(runs + warmups, c, res, cut, reads)
    _check_shape(runs, c, res, partial)
    _check_warmup_shape(warmups, c, res, partial)
    return runs, warmups


def _read_run_dirs(folder: Path, c: Contract, res: LandResult, partial: bool, cut: tuple[str, str] | None,
                   reads: dict[str, int], warmup: bool) -> tuple[list[dict], int, int]:
    """Read and type-check every run folder under `folder`. A warm-up pass's short or failed requests and missing
    GPU samples are warnings: it is never scored (D-8). Returns the run.json rows, failed requests and their runs."""
    problems = res.problems
    runs: list[dict] = []
    failed_requests = failed_runs = 0
    dirs = sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
    for d in dirs:
        label = f"{folder.name}/{d.name}"
        run_file = d / "run.json"
        if not run_file.is_file():
            problems.append(f"{label}/run.json is missing")
            continue
        run = _load_json(run_file, f"{label}/run.json", problems)
        if run is None:
            continue
        if not warmup and isinstance(run, dict) and "warmup_pass" in run:
            problems.append(f"{label}/run.json is a warm-up pass (run.json warmup_pass is {run['warmup_pass']!r}): it "
                            f"belongs under {WARMUP_DIR}/ and is never scored (D-8)")
            continue
        try:
            check_raw_row(run, WARMUP_RUN_FIELDS if warmup else RUN_FIELDS, f"{label}/run.json", RUN_OPTIONAL)
        except ResultsError as exc:
            problems.append(str(exc))
            continue
        if run["run_id"] != d.name:
            problems.append(f"{label}/run.json: run_id {run['run_id']!r} does not match its folder")
            continue
        if warmup and run["warmup_pass"] is not True:
            problems.append(f"run.json warmup_pass is {run['warmup_pass']!r} in {d.name}, want true: every run under "
                            f"{WARMUP_DIR}/ is a warm-up pass (D-8)")
            continue
        runs.append(run)
        reqs = _load_jsonl(d / "requests.jsonl", f"{label}/requests.jsonl", problems) \
            if (d / "requests.jsonl").is_file() else (problems.append(f"{label}/requests.jsonl is missing") or None)
        if reqs is not None:
            _check_requests(reqs, d.name, label, c, res, cut, warmup)
            bad = sum(1 for r in reqs if isinstance(r, dict) and r.get("ok") is False)
            failed_requests += bad
            failed_runs += bool(bad)
            if bad and warmup:
                res.warnings.append(f"warm-up pass {d.name}: {bad} failed request(s), published, never scored (D-8)")
        gpu = _load_jsonl(d / "gpu.jsonl", f"{label}/gpu.jsonl", problems) if (d / "gpu.jsonl").is_file() else []
        if gpu is not None:
            reads[d.name] = len({row.get("t_s") for row in gpu if isinstance(row, dict)})
            if not gpu:
                why = run.get("gpu_sampler_error")
                text = (f"{label}/gpu.jsonl is missing or empty (GPU samples belong to every run)"
                        + (f"; the run stored the sampler error: {why}" if isinstance(why, str) else ""))
                if partial or warmup:
                    res.warnings.append(text + ("; a warm-up pass, never scored" if warmup else ""))
                else:
                    problems.append(text + "; if the session failed, land it as partial with --failed-step TEXT")
            for n, row in enumerate(gpu, 1):
                try:
                    check_raw_row(row, GPU_FIELDS, f"{label}/gpu.jsonl:{n}")
                except ResultsError as exc:
                    problems.append(str(exc))
                    break
                if row["run_id"] != d.name:
                    problems.append(f"{label}/gpu.jsonl:{n}: row belongs to run {row['run_id']!r}")
                    break
    return runs, failed_requests, failed_runs


def _check_requests(reqs: list[dict], rid: str, label: str, c: Contract, res: LandResult,
                    cut: tuple[str, str] | None = None, warmup: bool = False) -> None:
    where = f"{label}/requests.jsonl"
    if cut is not None and rid == cut[0] and len(reqs) < c.requests:
        res.warnings.append(f"{where} has {len(reqs)} rows of {c.requests}: the run was cut short ({cut[1]}) and is "
                            "published, labelled partial")
    elif warmup and len(reqs) != c.requests:
        res.warnings.append(f"warm-up pass {rid}: {where} has {len(reqs)} rows of {c.requests}; published, never "
                            "scored (D-8)")
    elif len(reqs) != c.requests:
        res.problems.append(f"{where} has {len(reqs)} rows, want {c.requests} requests")
    seen: set = set()
    for n, row in enumerate(reqs, 1):
        try:
            check_raw_row(row, REQUEST_FIELDS, f"{where}:{n}")
        except ResultsError as exc:
            res.problems.append(str(exc))
            return
        if row["run_id"] != rid:
            res.problems.append(f"{where}:{n}: row belongs to run {row['run_id']!r}")
            return
        if row["req_id"] in seen:
            res.problems.append(f"{where}:{n}: duplicate req_id {row['req_id']}")
            return
        seen.add(row["req_id"])
        if row["ok"] and not (_is_num(row["ttft_ms"]) and _is_num(row["e2e_ms"])):
            res.problems.append(f"{where}:{n}: an ok request has no ttft_ms or e2e_ms number")
            return


def _check_provenance(runs: list[dict], c: Contract, res: LandResult, cut: tuple[str, str] | None = None,
                      reads: dict[str, int] | None = None) -> None:
    def bad_values(field_: str, ok) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for r in runs:
            if not ok(r[field_]):
                out.setdefault(repr(r[field_]), []).append(r["run_id"])
        return out

    p = res.problems
    _grouped(p, "git_sha", bad_values("git_sha", lambda v: v == c.git_sha), f"{c.git_sha} (tag {c.tag})")
    _grouped(p, "engine", bad_values("engine", lambda v: v == c.engine), repr(c.engine))
    _grouped(p, "simulated", bad_values("simulated", lambda v: v is False), "false")
    _grouped(p, "precision", bad_values("precision", lambda v: v == c.precision), repr(c.precision))
    _grouped(p, "model", bad_values("model", lambda v: v == c.model), repr(c.model))
    _grouped(p, "provider", bad_values("provider", lambda v: v == c.provider), repr(c.provider))
    _grouped(p, "cell", bad_values("cell", lambda v: v == c.cell), repr(c.cell))
    _grouped(p, "mode", bad_values("mode", lambda v: v == "closed"), "'closed'")
    _grouped(p, "tp_size", bad_values("tp_size", lambda v: v == c.tp_size), str(c.tp_size))
    _grouped(p, "prefix_cache", bad_values("prefix_cache", lambda v: v is c.prefix_cache),
             f"{str(c.prefix_cache).lower()}{'' if c.prefix_cache else ' (D-4.6)'}")
    _grouped(p, "spec_decode", bad_values("spec_decode", lambda v: v == c.spec_decode), repr(c.spec_decode))
    _grouped(p, "engine_version", bad_values("engine_version", lambda v: v.strip() not in ("", "unknown", "n/a")),
             "the engine's real version")
    _grouped(p, "gpu_name", bad_values("gpu_name", lambda v: c.gpu_marker in v), f"a {c.gpu_marker} (not 'none')")
    _grouped(p, "gpu_count", bad_values("gpu_count", lambda v: v == c.gpus_used), f"{c.gpus_used} (GPUs used)")
    _grouped(p, "driver", bad_values("driver", lambda v: v.strip() not in ("", "n/a", "unknown")), "a driver version")
    _grouped(p, "cuda", bad_values("cuda", lambda v: v.strip() not in ("", "n/a", "unknown")), "a CUDA version")
    _grouped(p, "concurrency", bad_values("concurrency", lambda v: v in c.concurrency), str(list(c.concurrency)))
    scored = [r for r in runs if "warmup_pass" not in r]
    warm = [r for r in runs if "warmup_pass" in r]
    bad_repeat: dict[str, list[str]] = {}
    for r in scored:
        if not 0 <= r["repeat"] < c.repeats:
            bad_repeat.setdefault(repr(r["repeat"]), []).append(r["run_id"])
    _grouped(p, "repeat", bad_repeat, f"0..{c.repeats - 1}")
    bad_repeat = {}
    for r in warm:
        if r["repeat"] != WARMUP_REPEAT:
            bad_repeat.setdefault(repr(r["repeat"]), []).append(r["run_id"])
    _grouped(p, "repeat", bad_repeat, f"{WARMUP_REPEAT} for a warm-up pass (D-8)")
    required = RUN_LANDED_D7 | (RUN_FIELDS_V03 if c.require_v03 else frozenset())
    missing = {k: [r["run_id"] for r in runs if k not in r] for k in sorted(required)}
    for key, rids in missing.items():
        if rids:
            p.append(f"run.json {key} is missing in {len(rids)} run(s) ({', '.join(rids[:2])}"
                     f"{'...' if len(rids) > 2 else ''}): the v0.2.1 bench records it")
    have = [r for r in runs if all(k in r for k in required)]

    def check(field_: str, ok, want: str, into: list[str] = p) -> None:
        out: dict[str, list[str]] = {}
        for r in have:
            if not ok(r[field_]):
                out.setdefault(repr(r[field_]), []).append(r["run_id"])
        _grouped(into, field_, out, want)

    check("model_revision", lambda v: v == c.revision, repr(c.revision))
    check("max_model_len", lambda v: v == c.max_model_len, str(c.max_model_len))
    check("gpu_memory_utilization", lambda v: v == c.gpu_memory_utilization, str(c.gpu_memory_utilization))
    check("generation_config", lambda v: v == c.generation_config, f"{c.generation_config!r} (the engine's neutral "
          "defaults, D-7)")
    check("prefix_cache_flag", lambda v: v == c.prefix_cache_flag, repr(c.prefix_cache_flag))
    if c.require_v03:
        check("speculative_config", lambda v: v == c.speculative_config, repr(c.speculative_config))
    else:                            # an N2.1 run never decodes speculatively
        _grouped(p, "speculative_config", bad_values("speculative_config", lambda v: v is None)
                 if all("speculative_config" in r for r in runs) else
                 {repr(r["speculative_config"]): [r["run_id"]] for r in runs if r.get("speculative_config") is not None},
                 "absent or null")
    check("engine_extra_args", lambda v: v == "[]", "'[]' (every engine setting is a recorded flag)")
    check("api", lambda v: v == c.api, repr(c.api))
    check("sampling", lambda v: v == c.sampling, c.sampling)
    check("warmup_requests", lambda v: v == c.warmup, str(c.warmup))
    check("requests", lambda v: v == c.requests, str(c.requests))
    check("workload_version", lambda v: v == c.workload_version, str(c.workload_version))
    check("gpu_index", lambda v: v == c.cuda_visible_devices, repr(c.cuda_visible_devices))
    check("host_gpu_count", lambda v: isinstance(v, int) and v >= c.gpus_used, f">= {c.gpus_used}")
    check("warmup_failed", lambda v: isinstance(v, int), "a count")
    cut_run = [r for r in have if cut is not None and r["run_id"] == cut[0] and r["stop_reason"] == cut[1]]
    for r in cut_run:
        res.warnings.append(f"run.json {r['run_id']}: stop_reason {r['stop_reason']!r}: the run was cut short and is "
                            "published, labelled partial")
    stopped: dict[str, list[str]] = {}
    for r in have:
        if r in cut_run or r["stop_reason"] == "completed":
            continue
        if "warmup_pass" in r:
            res.warnings.append(f"run.json {r['run_id']}: stop_reason {r['stop_reason']!r}: a warm-up pass cut short; "
                                "published, never scored (D-8)")
        else:
            stopped.setdefault(repr(r["stop_reason"]), []).append(r["run_id"])
    _grouped(p, "stop_reason", stopped, "'completed'")
    for key in ("measured_t0_unix", "sampler_t0_unix", "measured_offset_s"):
        check(key, _is_num, "a number (GPU samples and requests on one clock, D-7)")
    _check_sampler(have, reads or {}, res)
    for key in ("engine_version", "driver", "cuda", "gpu_name"):
        values = sorted({r[key] for r in runs})
        if len(values) > 1:
            p.append(f"run.json {key} differs between runs: {values}")
    by_conc: dict[int, set[str]] = {}
    for r in runs:
        by_conc.setdefault(r["concurrency"], set()).add(r["config_hash"])
    if any(len(v) > 1 for v in by_conc.values()) or len({h for v in by_conc.values() for h in v}) != len(by_conc):
        p.append("run.json config_hash: runs of one concurrency must share a hash and levels must differ")
    for r in runs:                   # bench names a run by its level, its pass and its hash (cli._bench_run)
        label = "warmup" if "warmup_pass" in r else f"r{r['repeat']}"
        want = f"-c{r['concurrency']}-{label}-{r['config_hash'][:8]}"
        if not r["run_id"].endswith(want):
            p.append(f"run id {r['run_id']} does not end in '{want}': bench names each run by its level, pass and "
                     "hash, so the id and run.json disagree (D-8)")
    for conc in c.concurrency:       # each level's warm-up pass runs just before its first timed repeat (D-8.2)
        firsts = [r for r in have if "warmup_pass" not in r and r["concurrency"] == conc and r["repeat"] == 0]
        for w in (r for r in have if "warmup_pass" in r and r["concurrency"] == conc):
            for r0 in firsts:
                if _is_num(w["measured_t0_unix"]) and _is_num(r0["measured_t0_unix"]) \
                        and not w["measured_t0_unix"] < r0["measured_t0_unix"]:
                    p.append(f"level c{conc}: warm-up pass {w['run_id']} started at {w['measured_t0_unix']:.3f}, "
                             f"not before its r0 {r0['run_id']} at {r0['measured_t0_unix']:.3f} (run.json "
                             "measured_t0_unix; D-8: the warm-up pass runs just before a level's first timed run)")


def _check_sampler(runs: list[dict], reads: dict[str, int], res: LandResult) -> None:
    """Failed GPU reads: a warning while they are at most SAMPLER_FAILURE_LIMIT of the run's reads and the run has
    samples; more is a problem (a warning in a partial session or a warm-up pass, which is never scored, D-8.4).
    A run with no samples is reported with gpu.jsonl."""
    for r in runs:
        rid, fails, err = r["run_id"], r["gpu_sampler_failures"], r["gpu_sampler_error"]
        if fails is not None and (not isinstance(fails, int) or isinstance(fails, bool) or fails < 0):
            res.problems.append(f"run.json {rid}: gpu_sampler_failures {fails!r} is not a count")
            continue
        fails = fails or 0
        if not fails and err is None:
            continue
        ok = reads.get(rid, 0)
        if not ok:
            continue
        share = fails / (fails + ok)
        if share <= SAMPLER_FAILURE_LIMIT:
            res.warnings.append(f"run.json {rid}: {fails} failed GPU read(s), {share:.1%} of {fails + ok} reads, within "
                                f"the {SAMPLER_FAILURE_LIMIT:.0%} limit; last error: {err}")
        elif "warmup_pass" in r:
            res.warnings.append(f"run.json {rid}: {share:.1%} of its GPU reads failed ({fails} of {fails + ok}), over "
                                f"the {SAMPLER_FAILURE_LIMIT:.0%} limit, in a warm-up pass: published, never scored "
                                f"(D-8.4); last error: {err}")
        else:
            (res.warnings if res.partial else res.problems).append(
                f"run.json {rid}: {share:.1%} of its GPU reads failed ({fails} of {fails + ok}), over the "
                f"{SAMPLER_FAILURE_LIMIT:.0%} limit; last error: {err}")


def _check_warmup_shape(warmups: list[dict], c: Contract, res: LandResult, partial: bool) -> None:
    """D-8: `c.warmup_passes` warm-up passes per level in a complete session; a partial one may have fewer."""
    for conc in c.concurrency:
        n = sum(1 for w in warmups if w["concurrency"] == conc)
        if n > c.warmup_passes or (not partial and n != c.warmup_passes):
            res.problems.append(f"concurrency {conc} has {n} warm-up pass(es), want {c.warmup_passes} per level before "
                                "its timed repeats (D-8)")


def _check_shape(runs: list[dict], c: Contract, res: LandResult, partial: bool) -> None:
    cells = [(r["concurrency"], r["repeat"]) for r in runs]
    for dup in sorted({x for x in cells if cells.count(x) > 1}):
        res.problems.append(f"run.json: concurrency {dup[0]} repeat {dup[1]} appears more than once")
    res.expected_runs = c.expected_runs
    if not partial and len(set(cells)) != c.expected_runs:
        res.problems.append(
            f"a complete run needs {c.expected_runs} runs ({len(c.concurrency)} concurrency levels x {c.repeats} "
            f"repeats), found {len(set(cells))}; if the run failed part-way, land it as partial with "
            "--failed-step TEXT")


# ------------------------------------------------------------------ session, tables, spread

def _check_session(path: Path, c: Contract, runs: list[dict], res: LandResult) -> dict | None:
    """A partial session may lack facts its failed step never reached (versions, the prereg hash, the command):
    a missing or null key is then a warning. A wrong value is a problem either way."""
    p = res.problems
    s = _load_json(path, "session.json", p)
    if s is None:
        return None
    if not isinstance(s, dict):
        p.append("session.json: not a JSON object")
        return None
    gaps = res.warnings if res.partial else p

    for key in SESSION_STR_KEYS:
        if key not in s or s[key] is None:
            gaps.append(f"session.json: field {key} is {'missing' if key not in s else 'null'}")
        elif not isinstance(s[key], str) or not s[key].strip():
            p.append(f"session.json: {key} must be a non-empty string, got {s[key]!r}")
    for key in SESSION_NUM_KEYS:
        if key not in s or s[key] is None:
            gaps.append(f"session.json: field {key} is {'missing' if key not in s else 'null'}")
        elif not _is_num(s[key]) or (key == "session_hours" and s[key] < 0):
            p.append(f"session.json: {key} must be a finite number{' >= 0' if key == 'session_hours' else ''}, "
                     f"got {s[key]!r}")
    for key in SESSION_NULLABLE_KEYS:
        if key not in s:
            p.append(f"session.json: field {key} is missing (the notebook writes it, null when nothing failed)")
    for key, want in (("provider", c.provider), ("tag", c.tag), ("model", c.model), ("commit", c.git_sha),
                      ("model_revision", c.revision), ("cuda_visible_devices", c.cuda_visible_devices)):
        if isinstance(s.get(key), str) and s[key].strip() and s[key] != want:
            p.append(f"session.json: {key} is {s[key]!r}, want {want!r}")
    for key in ("started_at", "finished_at"):
        if isinstance(s.get(key), str) and s[key].strip():
            try:
                datetime.strptime(s[key], "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                p.append(f"session.json: {key} {s[key]!r} is not YYYY-MM-DDTHH:MM:SSZ")
    cmd = s.get("engine_command")
    if cmd is None:
        gaps.append(f"session.json: field engine_command is {'missing' if 'engine_command' not in s else 'null'}")
    elif not isinstance(cmd, list) or not all(isinstance(a, str) for a in cmd):
        p.append("session.json: engine_command must be the engine's argument list")
    else:
        for problem in _command_problems(cmd, c):
            p.append(f"session.json: engine_command {problem}")
    gpus = s.get("gpus")
    drivers: set[str] = set()
    if "gpus" not in s:
        p.append("session.json: field gpus is missing")
    elif not isinstance(gpus, list) or not gpus or not all(isinstance(g, str) for g in gpus):
        p.append("session.json: gpus must be a non-empty list of 'name, driver, memory' strings")
    else:
        for g in gpus:
            parts = [x.strip() for x in g.split(",")]
            if len(parts) < 3 or not all(parts):
                p.append(f"session.json: gpus entry {g!r} is not 'name, driver, memory'")
            else:
                drivers.add(parts[1])
        if not any(c.gpu_marker in g for g in gpus):
            p.append(f"session.json: gpus has no {c.gpu_marker}: {gpus}")
    versions = {r["engine_version"] for r in runs}
    if isinstance(s.get("vllm"), str) and versions and versions != {s["vllm"]}:
        p.append(f"session.json: vllm {s['vllm']!r} differs from the runs' engine_version {sorted(versions)}")
    if drivers and any(r["driver"] not in drivers for r in runs):
        p.append(f"run.json driver {sorted({r['driver'] for r in runs})} is not among session.json gpus drivers "
                 f"{sorted(drivers)}")
    fs = s.get("failed_step")
    if "failed_step" in s and fs is not None and (not isinstance(fs, str) or not fs.strip()):
        p.append(f"session.json: failed_step must be a non-empty string or null, got {fs!r}")
    return s


def _command_problems(cmd: list[str], c: Contract) -> list[str]:
    out = []
    for pair in c.command_pairs():
        if not any(cmd[i:i + len(pair)] == list(pair) for i in range(len(cmd))):
            out.append(f"lacks {' '.join(pair)}")
    if c.engine == "sglang":
        if c.prefix_cache and "--disable-radix-cache" in cmd:
            out.append("turns the radix cache off")
        if c.quantization is None and "--quantization" in cmd:
            out.append("sets --quantization for an FP16 run")
        if c.speculative_config is None and "--speculative-algorithm" in cmd:
            out.append("turns speculative decoding on")
        return out
    other = "--no-enable-prefix-caching" if c.prefix_cache else "--enable-prefix-caching"
    if other in cmd:
        out.append(f"turns prefix caching {'off' if c.prefix_cache else 'on'}")
    if c.quantization is None and "--quantization" in cmd:
        out.append("sets --quantization for an FP16 run")
    if c.speculative_config is None and "--speculative-config" in cmd:
        out.append("turns speculative decoding on")
    return out


def _check_bench_record(root: Path, c: Contract, runs: list[dict], session: dict | None, res: LandResult,
                        warmups: list[dict] = ()) -> None:
    """The record `ibench bench` writes next to its engine log (logs/<stamp>-vllm.json)."""
    p = res.problems
    gaps = res.warnings if res.partial else p
    files = sorted((root / "logs").glob("*.json")) if (root / "logs").is_dir() else []
    if not files:
        gaps.append("logs/ has no bench record (*.json written by ibench bench)")
        return
    if len(files) > 1:
        p.append(f"logs/ has {len(files)} bench records; one bench session is one bench record")
        return
    rec = _load_json(files[0], f"bench record logs/{files[0].name}", p)
    if rec is None:
        return
    if not isinstance(rec, dict) or not isinstance(rec.get("engine_command"), list):
        p.append(f"bench record logs/{files[0].name}: not an object with an engine_command list")
        return
    for problem in _command_problems(rec["engine_command"], c):
        p.append(f"bench record engine_command {problem}")
    if not res.partial:
        if rec.get("stop_reason") != "completed":   # one that stopped early made the session partial already
            p.append(f"bench record stop_reason is {rec.get('stop_reason')!r}, want 'completed'")
        if rec.get("planned_runs") != c.expected_runs:
            p.append(f"bench record planned_runs is {rec.get('planned_runs')!r}, want {c.expected_runs}")
        if not isinstance(rec.get("run_ids"), list) or sorted(rec["run_ids"]) != sorted(r["run_id"] for r in runs):
            p.append("bench record run_ids differ from the raw runs")
        if rec.get("planned_warmup_runs", 0) != c.expected_warmup_runs:
            p.append(f"bench record planned_warmup_runs is {rec.get('planned_warmup_runs')!r}, want "
                     f"{c.expected_warmup_runs} (D-8)")
        if sorted(rec.get("warmup_run_ids", [])) != sorted(r["run_id"] for r in warmups):
            p.append("bench record warmup_run_ids differ from the warm-up passes under warmup/")
    t0 = {r["run_id"]: r.get("measured_t0_unix") for r in runs}
    listed = [i for i in rec.get("run_ids", []) if isinstance(i, str) and _is_num(t0.get(i))] \
        if isinstance(rec.get("run_ids"), list) else []
    late = next(((a, b) for a, b in itertools.pairwise(listed) if not t0[a] < t0[b]), None)
    if late:                         # bench appends each run as it ends, so the list is the order the runs ran
        p.append(f"bench record run_ids are not in start-time order (run.json measured_t0_unix): {late[0]} at "
                 f"{t0[late[0]]:.3f} is listed before {late[1]} at {t0[late[1]]:.3f}")
    if isinstance(session, dict):
        if isinstance(session.get("engine_command"), list) and session["engine_command"] != rec["engine_command"]:
            p.append("session.json engine_command differs from the bench record")
        stop = session.get("bench_stop_reason")
        if isinstance(stop, str) and stop.strip() and stop != rec.get("stop_reason"):
            p.append(f"session.json bench_stop_reason {stop!r} differs from the bench record's "
                     f"{rec.get('stop_reason')!r}")


def _peek_bench_record(root: Path) -> dict | None:
    """The single bench record, read before the runs are checked (it says whether a run was cut short).
    Everything about it is validated later in _check_bench_record."""
    files = sorted((root / "logs").glob("*.json")) if (root / "logs").is_dir() else []
    if len(files) != 1:
        return None
    rec = _load_json(files[0], "bench record", [])
    return rec if isinstance(rec, dict) else None


def _check_engine_log(root: Path, c: Contract, res: LandResult) -> None:
    """vLLM logs its engine config at start: prefix caching and the revision must show there (D-4.6, D-7). SGLang
    logs `server_args={...}`: every setting the block fixes must show there (N4.1)."""
    logs = sorted((root / "logs").glob("*.log")) if (root / "logs").is_dir() else []
    if not logs:
        return
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in logs)
    gaps = res.warnings if res.partial else res.problems
    if c.engine == "sglang":
        _check_sglang_log(text, c, res, gaps)
        return
    if f"enable_prefix_caching={not c.prefix_cache}" in text:
        res.problems.append(f"the engine log shows enable_prefix_caching={not c.prefix_cache}")
    elif f"enable_prefix_caching={c.prefix_cache}" not in text:
        gaps.append(f"the engine log never shows enable_prefix_caching={c.prefix_cache}")
    if f"revision={c.revision}" not in text:
        gaps.append(f"the engine log never shows revision={c.revision}")
    if not c.require_v03:
        return
    # N3.1: vLLM's engine config line also prints these (seen in the N2.1 rerun's log, vLLM 0.34.0 on a T4).
    if not re.search(rf"\btensor_parallel_size={c.tp_size}(?![\w.])", text):
        gaps.append(f"the engine log never shows tensor_parallel_size={c.tp_size}")
    names = QUANTIZATION_LOG_NAMES.get(c.quantization, (str(c.quantization),))
    if not re.search(rf"\bquantization=({'|'.join(map(re.escape, names))})(?![\w.])", text):
        gaps.append(f"the engine log never shows quantization={' or '.join(names)}")
    if (c.speculative_config is None) != ("speculative_config=None" in text):
        gaps.append("the engine log shows speculative_config=None" if c.speculative_config is not None else
                    "the engine log never shows speculative_config=None")


def _check_sglang_log(text: str, c: Contract, res: LandResult, gaps: list[str]) -> None:
    """SGLang 1.0.0's `server_args={...}` line (its shape: results/n41-start-check/s2/*/engine.log)."""
    if "server_args={" not in text:
        gaps.append("the engine log has no SGLang server_args line")
        return
    if f"'disable_radix_cache': {c.prefix_cache}" in text:
        res.problems.append(f"the engine log shows disable_radix_cache={c.prefix_cache}")
    spec = json.loads(c.speculative_config) if c.speculative_config else None
    want = {"revision": repr(c.revision), "dtype": "'float16'", "tp_size": str(c.tp_size),
            "disable_radix_cache": str(not c.prefix_cache), "attention_backend": repr(SGLANG_ATTENTION_BACKEND),
            "sampling_defaults": "'openai'", "context_length": str(c.max_model_len),
            "mem_fraction_static": f"{c.gpu_memory_utilization!r}", "quantization": repr(c.quantization),
            "speculative_algorithm": repr(spec["method"]) if spec else "None"}
    if spec and spec.get("model"):
        want.update(speculative_draft_model_path=repr(spec["model"]),
                    speculative_draft_model_revision=repr(spec["revision"]))
    # The settings amendment 3 states (the start check's resolved defaults), and the request cap: 48 for a speculative
    # block, none (SGLang's own 4096) for any other (the v0.5.0 review's B1 and S1).
    resolved = SGLANG_SPEC_RESOLVED[spec["method"]] if spec else {"max_running_requests": None}
    want.update({k: repr(v) for k, v in resolved.items()})
    for key, value in want.items():
        if not re.search(rf"'{key}': {re.escape(value)}(?=[,}}])", text):
            gaps.append(f"the engine log never shows {key} {value}")


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess | None:
    if not (repo / ".git").exists():
        return None
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _check_prereg(repo: Path, c: Contract, session: dict | None, res: LandResult) -> str:
    """The prereg sha256 the run used: from the repo at the run's commit; the working-tree file when the commit
    is not here. session.json's prereg_sha256 must equal it (its absence is checked with the session keys)."""
    tree = repo / "docs" / "prereg.md"
    working = tree.read_bytes() if tree.is_file() else None
    shown = _git(repo, "show", f"{c.git_sha}:docs/prereg.md")
    at_commit = shown.stdout if shown is not None and shown.returncode == 0 else None
    used = at_commit if at_commit is not None else working
    if used is None:
        res.warnings.append("docs/prereg.md not found: prereg sha256 could not be derived")
        return ""
    sha = hashlib.sha256(used).hexdigest()
    if at_commit is not None and working is not None and at_commit != working:
        res.warnings.append(f"docs/prereg.md differs from the version at commit {c.git_sha[:7]} that the run used")
    claimed = session.get("prereg_sha256") if session else None
    if claimed is not None and claimed != sha:
        res.problems.append(f"session.json prereg_sha256 {str(claimed)[:16]!r} is not the sha256 of the prereg the "
                            f"run used ({sha[:12]}...)")
    return sha


def _check_tables(root: Path, runs: list[dict], c: Contract, res: LandResult, partial: bool, work: Path,
                  warmups: list[dict] = ()) -> dict | None:
    """manifest.json, tidy tables and spread.json must agree with the raw runs. Returns the spread report."""
    p = res.problems
    have = {n: (root / n).is_file() for n in ("manifest.json", "spread.json")}
    have.update({f"tidy/{t}.parquet": (root / "tidy" / f"{t}.parquet").is_file() for t in _TIDY})
    for name, present in have.items():
        if not present and not partial:
            p.append(f"{name} is missing")
    if not runs or not any(have.values()):
        return None
    rebuilt = work / "rebuilt"
    shutil.copytree(root / "raw", rebuilt / "raw")
    if (root / WARMUP_DIR).is_dir():
        shutil.copytree(root / WARMUP_DIR, rebuilt / WARMUP_DIR)
    try:
        build(rebuilt)
    except Exception as exc:  # noqa: BLE001 - any failure here is a reason to refuse, reported in full
        p.append(f"the raw runs do not build into tidy tables ({type(exc).__name__}: "
                 f"{str(exc).replace(str(work), '<tmp>')[:300]})")
        return None
    manifest = _load_json(root / "manifest.json", "manifest.json", p) if have["manifest.json"] else None
    if isinstance(manifest, dict):
        if manifest.get("schema_version") != SCHEMA_VERSION:
            p.append(f"manifest.json schema_version {manifest.get('schema_version')!r} is not {SCHEMA_VERSION!r}")
        if manifest.get("runs") != sorted(r["run_id"] for r in runs):
            p.append("manifest.json runs differ from the raw runs")
        if manifest.get("simulated_runs") != []:
            p.append("manifest.json lists simulated runs")
        if manifest.get("warmup_runs", []) != sorted(r["run_id"] for r in warmups):
            p.append("manifest.json warmup_runs differ from the warm-up passes under warmup/ (D-8)")
    elif manifest is not None:
        p.append("manifest.json: not a JSON object")
    for t in _TIDY:
        rel = f"tidy/{t}.parquet"
        if not have[rel]:
            continue
        data = (root / rel).read_bytes()
        entry = (manifest or {}).get("tables", {}).get(t) if isinstance(manifest, dict) else None
        if isinstance(entry, dict) and entry.get("sha256") != hashlib.sha256(data).hexdigest():
            p.append(f"{rel} sha256 differs from manifest.json")
            continue
        try:
            same = _frames_equal(pd.read_parquet(root / rel), pd.read_parquet(rebuilt / rel))
        except Exception as exc:  # noqa: BLE001
            p.append(f"{rel}: unreadable ({type(exc).__name__}: {str(exc).replace(str(work), '<tmp>')[:200]})")
            continue
        if not same:
            p.append(f"{rel} does not match the tables rebuilt from the raw runs")
    if not have["spread.json"]:
        return None
    committed = _load_json(root / "spread.json", "spread.json", p)
    if not isinstance(committed, dict):
        if committed is not None:
            p.append("spread.json: not a JSON object")
        return None
    if committed.get("threshold_pct") != c.threshold_pct:
        p.append(f"spread.json threshold_pct is {committed.get('threshold_pct')!r}, the prereg says {c.threshold_pct}")
    expected = json.loads(json.dumps(spread_report(rebuilt, threshold_pct=c.threshold_pct,
                                                   expect_concurrency=c.concurrency, min_repeats=c.repeats,
                                                   write=False)))
    if committed != expected:
        p.append("spread.json does not match the spread recomputed from the raw runs (judged at every level of "
                 f"{list(c.concurrency)} with {c.repeats} repeats)")
    return expected


def _rebuild_tables(root: Path, runs: list[dict], c: Contract, res: LandResult, work: Path) -> dict | None:
    """Build the tidy tables, manifest and spread from this session's runs alone and put them in the landing tree,
    in place of the zip's (which covered every session in the checkout's results/). Returns the spread report."""
    if not runs:
        return None
    rebuilt = work / "rebuilt"
    shutil.copytree(root / "raw", rebuilt / "raw")
    if (root / WARMUP_DIR).is_dir():
        shutil.copytree(root / WARMUP_DIR, rebuilt / WARMUP_DIR)
    try:
        build(rebuilt)
        report = spread_report(rebuilt, threshold_pct=c.threshold_pct, expect_concurrency=c.concurrency,
                               min_repeats=c.repeats, write=True)
    except Exception as exc:  # noqa: BLE001 - any failure here is a reason to refuse, reported in full
        res.problems.append(f"this session's runs do not build into tidy tables ({type(exc).__name__}: "
                            f"{str(exc).replace(str(work), '<tmp>')[:300]})")
        return None
    shutil.copytree(rebuilt / "tidy", root / "tidy")
    for name in ("manifest.json", "spread.json"):
        shutil.copyfile(rebuilt / name, root / name)
    return json.loads(json.dumps(report))


def _frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
    except AssertionError:
        return False
    return True


# ------------------------------------------------------------------ the draft row

def _flat(text: str) -> str:
    return " ".join(text.replace("|", "/").split())


def _spread_line(report: dict | None) -> str:
    if report is None:
        return "spread not computed"
    judged = [v for v in report["configs"].values() if v["pass"] is not None]
    counts = f"{report['judged']} judged, {report['unjudged']} unjudged"
    if report["missing_concurrency"]:
        counts += f", levels missing {report['missing_concurrency']}"
    parts = [v for v in judged if v["spread_tokens_per_s_pct"] is not None]
    worst = (f"; worst tokens/s {max(v['spread_tokens_per_s_pct'] for v in parts):.2f}%, TTFT "
             f"{max((v['spread_ttft_pct'] or 0) for v in parts):.2f}% of {report['threshold_pct']:g}% allowed"
             if parts else "")
    return f"spread {'PASS' if report['all_pass'] else 'FAIL'} ({counts}){worst}"


def _draft_row(res: LandResult, runs: list[dict], session: dict | None, c: Contract, prereg: str,
               warmups: list[dict] = ()) -> str:
    first = min(runs, key=lambda r: r["started_at"]) if runs else None
    date = session["finished_at"][:10] if session and isinstance(session.get("finished_at"), str) \
        else (first["started_at"][:10] if first else "TBD")
    gpu = (f"{first['gpu_name']}, {first['gpu_count']} used of {first.get('host_gpu_count', '?')} on the host (TP=1)"
           if first else "unknown")
    hours = f"{session['session_hours']:g}" if session and _is_num(session.get("session_hours")) else "?"
    warm = (f"; {len(warmups)} untimed warm-up pass(es) first, one per level, never scored (D-8)" if warmups else "")
    what = (f"{c.label}: {c.engine} {first['engine_version'] if first else '?'}, {c.model}, FP16, "
            f"{c.cell} cell, concurrency {'/'.join(map(str, c.concurrency))} x{c.repeats} repeats{warm}; git "
            f"{c.git_sha[:7]} (tag {c.tag}); prereg sha256 {prereg[:12] or '?'}; "
            f"driver {first['driver'] if first else '?'}; {res.spread_line}")
    if res.partial:
        what = (f"PARTIAL ({len(runs)} of {res.expected_runs} runs; failed at: {res.failed_step}). " + what)
    ids = ", ".join(sorted(r["run_id"] for r in runs))
    if warmups:
        ids += "; warm-up passes (not scored): " + ", ".join(sorted(r["run_id"] for r in warmups))
    return f"| {date} | Kaggle | {_flat(gpu)} | {hours} | 0 | {_flat(what)} | {ids} |"


# ------------------------------------------------------------------ which commit

def notebook_tag(repo: Path) -> str | None:
    """The TAG constant of the Kaggle notebook in this checkout: the tag the owner's run cloned."""
    path = Path(repo) / NOTEBOOK
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for cell in nb.get("cells", []):
        m = re.search(r'^TAG = "([^"]+)"', "".join(cell.get("source", [])), re.MULTILINE)
        if cell.get("cell_type") == "code" and m:
            return m.group(1)
    return None


def _resolve(repo: Path, c: Contract, tag: str | None, sha: str | None, res: LandResult) -> Contract:
    """The tag (argument, contract, or the notebook's TAG) and the commit the runs must report (argument,
    contract, or that tag's commit in this checkout). A local tag that disagrees with a given sha is refused."""
    tag = tag or c.tag or notebook_tag(repo)
    want = sha or c.git_sha
    if tag is None:
        res.problems.append(f"no TAG constant in {NOTEBOOK} and no --tag: cannot tell which tag the run cloned")
    bad_sha = want is not None and not re.fullmatch(r"[0-9a-f]{40}", want)
    if bad_sha:
        res.problems.append(f"--sha {want!r} is not a commit: want 40 lowercase hex characters")
        want = None
    found = _git(repo, "rev-parse", "--verify", "-q", f"{tag}^{{commit}}") if tag else None
    local = found.stdout.decode().strip() if found is not None and found.returncode == 0 else None
    if want is None and local is None and tag and not bad_sha:
        res.problems.append(f"tag {tag} is not in this checkout: run `git fetch --tags`, or pass --sha with the "
                            "tag's commit")
    elif want is not None and local is not None and local != want:
        res.problems.append(f"local tag {tag} is commit {local[:10]}, not {want[:10]}: the tag moved")
    return dataclasses.replace(c, tag=tag, git_sha=want or local)


# ------------------------------------------------------------------ the checkout's own sessions

def _same_tree(a: Path, b: Path) -> bool:
    files = sorted(f.relative_to(a) for f in a.rglob("*") if f.is_file())
    if files != sorted(f.relative_to(b) for f in b.rglob("*") if f.is_file()):
        return False
    return all((a / f).read_bytes() == (b / f).read_bytes() for f in files)


def _set_aside_carried(repo: Path, root: Path, res: LandResult) -> None:
    """The notebook clones the repo, and a checkout holds the sessions committed under results/. A zip may carry
    copies of them next to this session's runs. This session is the bench record's runs (run_ids and
    warmup_run_ids). Every other run folder, and every log file named like a committed one, must be byte-identical
    to the committed copy and is set aside (never landed, never counted); a mismatch, or a run folder that is
    neither this session's nor committed, is a problem."""
    committed = repo / "results"
    logs = root / "logs"
    for f in sorted(logs.iterdir()) if logs.is_dir() else []:
        theirs = committed / "logs" / f.name
        if not f.is_file() or not theirs.is_file() or theirs.is_symlink():
            continue
        if f.read_bytes() == theirs.read_bytes():
            res.carried.append(f"logs/{f.name}")
            f.unlink()
        else:
            res.problems.append(f"logs/{f.name} in the zip differs from the committed results/logs/{f.name}: a file "
                                "carried over from the checkout must be byte-identical")
    # One record is left in a sound zip. If more are, the newest (its name starts with bench's UTC stamp) is this
    # session's for this check, and the bench record check refuses the zip for holding more than one.
    records = sorted(logs.glob("*.json"))[-1:] if logs.is_dir() else []
    record = _load_json(records[0], "", []) if records else None
    session = None
    if isinstance(record, dict) and isinstance(record.get("run_ids"), list):
        session = set(record["run_ids"]) | set(record.get("warmup_run_ids") or [])
    for folder in ("raw", WARMUP_DIR):
        base = root / folder
        for d in sorted(base.iterdir()) if base.is_dir() else []:
            if not d.is_dir() or (session is not None and d.name in session):
                continue
            rel, theirs = f"{folder}/{d.name}", committed / folder / d.name
            if theirs.is_dir() and not theirs.is_symlink():
                if _same_tree(d, theirs):
                    res.carried.append(rel)
                    shutil.rmtree(d)
                else:
                    res.problems.append(f"{rel} in the zip differs from the committed results/{rel}: a run folder "
                                        "carried over from the checkout must be byte-identical")
            elif session is not None:
                res.problems.append(f"{rel} is neither this session's (bench record logs/{records[0].name}) nor a "
                                    "committed run under results/: refused")
    res.carried.sort()


# ------------------------------------------------------------------ landing

def dest_problem(dest: str) -> str | None:
    """--dest is results/ or a new folder directly under it, never one of a session's own folders (D-8)."""
    if not _DEST_RE.fullmatch(dest or "") or dest.split("/")[-1].lower() in _DEST_RESERVED and dest != "results":
        return (f"--dest {dest!r} must be results or a new folder directly under it (results/<name>, letters, digits, "
                f"'-' and '_'; not {', '.join(sorted(_DEST_RESERVED))})")
    return None


def _repo_problems(repo: Path, run_ids: list[str], c: Contract, res: LandResult, dest: str = "results") -> None:
    results = repo / "results"
    target = repo / dest
    if results.is_symlink() or (results.exists() and not results.is_dir()):
        res.problems.append("results/ exists and is not a plain folder")
        return
    for rid in run_ids:              # anywhere a session keeps runs: results/ itself or a session folder under it
        hits = [h for pattern in (f"*/{rid}", f"*/*/{rid}", f"*/*/*/{rid}") for h in results.glob(pattern)] \
            if results.is_dir() else []       # N3.1 sessions keep runs one level deeper: results/<session>/<block>/
        if hits:
            res.problems.append(f"run_id {rid} already exists in {hits[0].parent.relative_to(repo)} (never overwritten)")
    if dest == "results" and results.is_dir() and any(results.iterdir()):
        res.problems.append("results/ is not empty (it holds a landed session): land a second session into its own "
                            "folder with --dest results/<name>, which leaves the first untouched (D-8)")
    elif dest != "results" and (target.is_symlink() or (target.exists() and not target.is_dir())):
        res.problems.append(f"{dest}/ exists and is not a plain folder")
    elif dest != "results" and target.is_dir() and any(target.iterdir()):
        res.problems.append(f"{dest}/ is not empty: a session lands only into a new or empty folder")
    log = repo / "docs" / "compute-log.md"
    text = log.read_text(encoding="utf-8") if log.is_file() else ""
    for rid in run_ids:
        if rid in text:
            res.problems.append(f"docs/compute-log.md already names run_id {rid}")


def _copy_in(src: Path, repo: Path, marker: dict | None, dest: str = "results") -> None:
    results = repo / dest
    results.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".ibench-land-", dir=repo))
    try:
        staged = stage / "results"
        shutil.copytree(src, staged, copy_function=shutil.copyfile)
        if marker is not None:
            (staged / "partial.json").write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
        staged.rename(results)  # an empty folder is replaced; a non-empty one was refused before this point
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def land(zip_path: Path, repo_root: Path, *, contract: Contract = N21, limits: Limits = Limits(),
         apply: bool = True, failed_step: str | None = None, tmp_parent: Path | None = None, tag: str | None = None,
         sha: str | None = None, dest: str = "results") -> LandResult:
    """Validate the zip and, on PASS with apply=True, copy its results into repo_root/<dest> (results/, or a new
    folder under it for a second session, D-8)."""
    res = LandResult(checked_only=not apply, dest=dest)
    zip_path, repo = Path(zip_path), Path(repo_root)
    why = dest_problem(dest)
    if why:
        res.problems.append(why)
        return res
    if not zip_path.is_file():
        res.problems.append(f"no such file: {zip_path}")
        return res
    contract = _resolve(repo, contract, tag, sha, res)
    if res.problems:
        return res
    work = Path(tempfile.mkdtemp(prefix="ibench-land-", dir=tmp_parent))
    try:
        _land(zip_path, repo, contract, limits, apply, failed_step, work, res)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return res


def _land(zip_path: Path, repo: Path, c: Contract, limits: Limits, apply: bool, failed_step: str | None,
          work: Path, res: LandResult) -> None:
    p = res.problems
    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as exc:
        p.append(f"not a readable zip: {exc}")
        return
    with zf:
        p.extend(_header_problems(zf.infolist(), limits, zip_path.stat().st_size))
        if p:
            return
        dest = work / "extracted"
        dest.mkdir()
        p.extend(_extract(zf, dest, limits))
    if p:
        return
    root = dest / "results"
    if not root.is_dir():
        p.append("the zip has no results/ folder")
        return
    _set_aside_carried(repo, root, res)
    mixed = any(not rel.startswith("logs/") for rel in res.carried)
    if mixed:     # the zip's tables, manifest and spread were built over every session in results/, not this one
        for name in ("manifest.json", "tidy"):
            target = root / name
            shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True)
        if (root / "spread.json").is_file():
            (root / "spread.json").rename(root / MIXED_SPREAD)
            res.archived_spread = f"{res.dest}/{MIXED_SPREAD}"

    session_file = root / "session.json"
    claimed_step = failed_step
    session = None
    if session_file.is_file():
        probe = _load_json(session_file, "session.json", [])
        if claimed_step is None and isinstance(probe, dict) and isinstance(probe.get("failed_step"), str):
            claimed_step = probe["failed_step"].strip() or None
    record = _peek_bench_record(root)
    record_stop = record.get("stop_reason") if record is not None else None
    stopped_early = isinstance(record_stop, str) and record_stop != "completed"
    if claimed_step is None and stopped_early:
        claimed_step = f"bench stopped early: {record_stop}"
    res.partial = claimed_step is not None
    res.failed_step = claimed_step
    # The run the bench was in when it stopped: the last one its record lists, cut short for the record's reason.
    cut = None
    if res.partial and stopped_early and isinstance(record.get("run_ids"), list) and record["run_ids"] \
            and isinstance(record["run_ids"][-1], str):
        cut = (record["run_ids"][-1], record_stop)
    runs, warmups = _check_runs(root, c, res, res.partial, cut)
    if session_file.is_file():
        session = _check_session(session_file, c, runs, res)
    elif res.partial:
        res.warnings.append("session.json is missing: hours and versions cannot be checked or logged")
    else:
        p.append("session.json is missing")
    if not (root / "logs").is_dir() or not any((root / "logs").glob("*.log")):
        p.append("logs/ has no engine log (*.log)")
    _check_engine_log(root, c, res)
    _check_bench_record(root, c, runs, session, res, warmups)
    if not (root / "pip-freeze.txt").is_file():
        res.warnings.append("pip-freeze.txt is missing")
    if res.partial and session and isinstance(session.get("failed_step"), str) and len(runs) == c.expected_runs:
        res.warnings.append("failed_step is set but all runs are present: landing as partial")
    prereg = _check_prereg(repo, c, session, res)
    report = _rebuild_tables(root, runs, c, res, work) if mixed else \
        _check_tables(root, runs, c, res, res.partial, work, warmups)
    res.spread_line = _spread_line(report)
    res.run_ids = sorted(r["run_id"] for r in runs)
    res.warmup_run_ids = sorted(r["run_id"] for r in warmups)
    _repo_problems(repo, res.run_ids + res.warmup_run_ids, c, res, res.dest)
    if p:
        return
    res.log_row = _draft_row(res, runs, session, c, prereg, warmups)
    if apply:
        marker = None
        if res.partial:
            marker = {"partial": True, "failed_step": res.failed_step, "run_ids": res.run_ids,
                      "expected_runs": c.expected_runs, "landed_by": "ibench land",
                      "note": "This run did not complete. Results are published pass or fail; the numbers here "
                              "are partial and do not satisfy the node's repeat requirement."}
        _copy_in(root, repo, marker, res.dest)
        res.landed = True


# ------------------------------------------------------------------ the report

def render(res: LandResult) -> str:
    if res.problems:
        lines = [f"REFUSED: {len(res.problems)} problem(s); nothing was copied.", ""]
        lines += [f"  {i}. {p}" for i, p in enumerate(res.problems, 1)]
        if res.warnings:
            lines += ["", "Warnings:"] + [f"  - {w}" for w in res.warnings]
        return "\n".join(lines)
    tags = ([f"PARTIAL: failed at {res.failed_step}"] if res.partial else []) + \
        (["check only; nothing copied"] if res.checked_only else [])
    head = "PASS" + (f" ({'; '.join(tags)})" if tags else "")
    where = "would land" if res.checked_only else "landed"
    lines = [f"{head}: {len(res.run_ids)} run(s) {where} in {res.dest}/.", f"  {res.spread_line}"]
    if res.warmup_run_ids:
        lines.insert(1, f"  plus {len(res.warmup_run_ids)} warm-up pass(es) {where} in {res.dest}/{WARMUP_DIR}/: landed "
                        "and counted, never scored (D-8)")
    folders = sum(1 for rel in res.carried if not rel.startswith("logs/"))
    if res.carried:
        lines.append(f"  set aside {folders} run folder(s) and {len(res.carried) - folders} log file(s) from the "
                     "checkout: byte-identical to the committed results/, not this session's, not landed")
    if folders:
        lines.append("  the zip's tidy tables and manifest.json covered every session in results/ and were dropped; "
                     "tables, manifest and spread.json were rebuilt from this session's runs alone")
    if res.archived_spread:
        lines.append(f"  the zip's own spread.json (every session in results/) is kept as {res.archived_spread}, "
                     "never the result")
    if res.warnings:
        lines += ["", "Warnings:"] + [f"  - {w}" for w in res.warnings]
    lines += ["", "Draft docs/compute-log.md row (paste it; this tool does not edit the log):", "", res.log_row, "",
              "Next steps. This tool never commits, edits a catalog row or pushes; those are yours:"]
    if res.partial:
        lines += ["  1. Paste the row above into the table in docs/compute-log.md.",
                  ("  2. This run is partial: the contract test and node_converge will not pass on it, and N2.1 "
                   "stays building. Record it in specs/N2.1-first-gpu-run/RUN-STATE.md."),
                  "  3. git add results docs/compute-log.md && git commit -m \"N2.1: partial Kaggle run (published, labelled)\""]
    else:
        lines += ["  1. Paste the row above into the table in docs/compute-log.md (the contract test looks for the run ids).",
                  f"  2. {TESTS_COMMAND} tests/test_n21_first_run.py -rs",
                  "  3. python3 harness/node_converge.py N2.1",
                  "  4. git add results docs/compute-log.md && git commit -m \"N2.1: GPU run results\""]
    return "\n".join(lines)
