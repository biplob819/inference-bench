"""Synthetic zips for `ibench land` tests (N2.1). Made up: every number, id and version here is a stand-in, and the
dates are in 2000 so nothing can pass for a real result. Run `python tests/fixtures/make_land_fixtures.py` to
rewrite the committed zips under tests/fixtures/land/."""
from __future__ import annotations

import functools
import json
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

SHA = "f1c7f1c7f1c7f1c7f1c7f1c7f1c7f1c7f1c7f1c7"   # a stand-in commit; tests pass it as the expected sha
TAG = "v0.2.2"                                      # the tag the notebook clones (tests also pass it explicitly)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SAMPLING = ('{"frequency_penalty": 0.0, "ignore_eos": true, "min_p": 0.0, "presence_penalty": 0.0, '
            '"repetition_penalty": 1.0, "temperature": 0.0, "top_k": -1, "top_p": 1.0}')
ENGINE_COMMAND = ["/tmp/ibvenv/bin/python", "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL,
                  "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", "8000", "--tensor-parallel-size", "1",
                  "--dtype", "float16", "--no-enable-prefix-caching", "--generation-config", "vllm", "--revision",
                  REVISION, "--max-model-len", "4096", "--gpu-memory-utilization", "0.85"]
ENGINE_LOG = (b"INFO 01-02 00:00:00 core.py:134] Initializing a V1 LLM engine (v0.0.0-fixture) with config: "
              b"model='Qwen/Qwen2.5-0.5B-Instruct', speculative_config=None, tokenizer='Qwen/Qwen2.5-0.5B-Instruct', "
              b"revision=7ae557604adf67be50417f59c2c2f167def9a775, tokenizer_revision=None, dtype=torch.float16, "
              b"enable_prefix_caching=False, enable_chunked_prefill=True\nfixture engine log\n")
PREREG = Path(__file__).resolve().parents[2] / "docs" / "prereg.md"


def n21_prereg() -> bytes:
    """The prereg the N2.1 runs ran under: docs/prereg.md before amendment 2 (N3.1). The file is append-only, so this
    is byte for byte the text the N2.1 notebook pins."""
    text = PREREG.read_text(encoding="utf-8")
    cut = text.find("\n## Amendment 2: the N3.1 sweep\n")
    return (text if cut < 0 else text[:cut].rstrip("\n") + "\n").encode("utf-8")


STAMP = "20000102T000000Z"
CONCURRENCY = (1, 4, 16)
REQUESTS = 64
FULL = [(c, r) for r in range(3) for c in CONCURRENCY]
PARTIAL = [(1, 0), (4, 0), (16, 0), (1, 1)]            # the engine died during repeat 1 at concurrency 4
OUT = Path(__file__).resolve().parent / "land"
_DATE = (1980, 1, 1, 0, 0, 0)


WARMUP = -1                                            # the repeat a warm-up pass records (D-8)


def run_id_for(conc: int, rep: int, stamp: str = STAMP) -> str:
    if rep == WARMUP:
        return warmup_id_for(conc, stamp)
    return f"{stamp}-vllm-short-c{conc}-r{rep}-{hash_for(conc)[:8]}"


def warmup_id_for(conc: int, stamp: str = STAMP) -> str:
    """The warm-up pass before a level's first timed repeat (D-8): results/warmup/<id>/."""
    return f"{stamp}-vllm-short-c{conc}-warmup-{hash_for(conc)[:8]}"


def hash_for(conc: int) -> str:
    """A level's stand-in config_hash. Its first 8 characters end the level's run ids, as `ibench bench` names them."""
    return f"{conc:08x}" + "0" * 56


def t0_for(conc: int, rep: int) -> float:
    """measured_t0_unix in the order `ibench bench` runs a session: repeat 0 level by level, each level's warm-up
    pass just before its r0, then repeats 1 and 2 level by level (D-8). One minute apart."""
    level, n = CONCURRENCY.index(conc), len(CONCURRENCY)
    slot = 2 * level if rep == WARMUP else 2 * level + 1 if rep == 0 else 2 * n + (rep - 1) * n + level
    return 946771200.0 + 60 * slot


def warmups_for(runs) -> list[tuple[int, int]]:
    """One warm-up pass for each level whose repeat 0 ran: bench runs it just before that repeat."""
    return [(c, WARMUP) for c, r in runs if r == 0]


def _run_files(conc: int, rep: int, ttft_step: float = 0.5, stamp: str = STAMP) -> tuple[dict, list[dict], list[dict]]:
    rid = run_id_for(conc, rep, stamp)
    run = {"schema_version": "1", "run_id": rid, "project": "inference-bench", "started_at": "2000-01-02T00:00:00+00:00",
           "git_sha": SHA, "provider": "kaggle", "gpu_name": "Tesla T4", "gpu_count": 1, "driver": "000.00-fixture",
           "cuda": "0.0", "engine": "vllm", "engine_version": "0.0.0-fixture", "model": MODEL, "precision": "fp16",
           "tp_size": 1, "prefix_cache": False, "spec_decode": "off", "workload_id": "v1", "cell": "short",
           "mode": "closed", "concurrency": conc, "arrival_rate_rps": None, "repeat": rep, "seed": 1,
           "config_hash": hash_for(conc), "simulated": False,
           "model_revision": REVISION, "max_model_len": 4096, "gpu_memory_utilization": 0.85,
           "generation_config": "vllm", "prefix_cache_flag": "--no-enable-prefix-caching", "engine_extra_args": "[]",
           "api": "completions", "sampling": SAMPLING, "warmup_requests": 20, "requests": REQUESTS,
           "workload_version": 1, "gpu_index": "0", "host_gpu_count": 2, "warmup_failed": 0,
           "stop_reason": "completed", "measured_t0_unix": t0_for(conc, rep), "sampler_t0_unix": t0_for(conc, rep) - 2.0,
           "measured_offset_s": 2.0, "gpu_sampler_error": None, "gpu_sampler_failures": 0}
    if rep == WARMUP:
        run["warmup_pass"] = True
    reqs = [{"run_id": rid, "req_id": i, "start_s": float(i // conc), "prompt_tokens": 100, "output_tokens": 128,
             "ttft_ms": 40.0 + rep * ttft_step, "itl_ms_mean": 7.0, "itl_ms_p95": 8.0, "tpot_ms": 7.0,
             "e2e_ms": 900.0 + rep * 5, "ok": True, "error": None} for i in range(REQUESTS)]
    gpu = [{"run_id": rid, "t_s": float(t), "gpu_idx": 0, "util_pct": 90.0, "mem_used_mb": 9000.0, "power_w": 60.0}
           for t in range(40)]
    return run, reqs, gpu


def _jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def stop_reason(failed_step: str | None) -> str:
    return "completed" if failed_step is None else "engine process exited (code 1)"


def session(failed_step: str | None = None) -> dict:
    """What the v0.2.2 notebook's session cell writes (tests/test_n21_notebook.py runs that cell)."""
    import hashlib

    return {"provider": "kaggle", "tag": TAG, "commit": SHA, "model": MODEL, "model_revision": REVISION,
            "vllm_spec": "vllm==0.0.0", "vllm_extra": "", "driver_cuda": 0.0,
            "gpus": ["Tesla T4, 000.00-fixture, 15360 MiB", "Tesla T4, 000.00-fixture, 15360 MiB"],
            "cuda_visible_devices": "0", "cuda_device_order": "PCI_BUS_ID", "kernel_python": "3.0.0",
            "vllm": "0.0.0-fixture", "torch": "0.0.0", "torch_cuda": "0.0", "venv_python": "3.0.0",
            "prereg_sha256": hashlib.sha256(n21_prereg()).hexdigest(), "engine_command": ENGINE_COMMAND,
            "bench_stop_reason": stop_reason(failed_step), "deadline_s": 10800,
            "steps_min": {"setup": 1.0, "bench": 1.0}, "step_exit": {"setup": 0, "bench": 0 if failed_step is None else 1},
            "failed_step": failed_step, "error": None if failed_step is None else f"step {failed_step} failed (exit 1)",
            "error_tail": None if failed_step is None else ["engine died"],
            "started_at": "2000-01-02T00:00:00Z", "session_hours": 0.5, "finished_at": "2000-01-02T00:30:00Z"}


def bench_record(run_ids: list[str], failed_step: str | None = None, warmup_ids: list[str] = ()) -> dict:
    """What `ibench bench` writes next to its engine log. With `--warmup-pass` (D-8) it plans one warm-up pass per
    level; without it, planned_warmup_runs is 0."""
    return {"engine_command": ENGINE_COMMAND, "engine_pgid": 4242, "engine_stopped": True,
            "stop_reason": stop_reason(failed_step), "deadline_s": 10800.0,
            "max_consecutive_failures": 3, "planned_runs": len(FULL), "run_ids": list(run_ids),  # execution order
            "planned_warmup_runs": len(CONCURRENCY) if warmup_ids else 0, "warmup_run_ids": list(warmup_ids),
            "started_at": "2000-01-02T00:00:00+00:00", "finished_at": "2000-01-02T00:20:00+00:00"}


def build_entries(runs: list[tuple[int, int]] = FULL, failed_step: str | None = None, tidy: bool = True,
                  ttft_step: float = 0.5, warmups: bool = True, stamp: str = STAMP) -> dict[str, bytes]:
    """Memoised: building the tidy tables is the slow part, and every test wants a private copy of the dict.
    `warmups` adds the v0.2.2 bench's warm-up passes (D-8); `warmups=False` is the first run's shape (v0.2.1)."""
    return dict(_build_entries(tuple(runs), failed_step, tidy, ttft_step, warmups, stamp))


@functools.lru_cache(maxsize=16)
def _build_entries(runs: tuple, failed_step: str | None, tidy: bool, ttft_step: float, warmups: bool,
                   stamp: str) -> dict[str, bytes]:
    """The members of a synthetic `n21_results.zip`: name -> bytes. Tidy tables, manifest and spread come from the
    real ibench code run on the synthetic raw files, as the notebook does."""
    from ibench.results import build
    from ibench.spread import spread_report

    entries: dict[str, bytes] = {}
    warm = warmups_for(runs) if warmups else []
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp) / "results"
        for conc, rep in [*runs, *warm]:
            run, reqs, gpu = _run_files(conc, rep, ttft_step, stamp)
            folder = "warmup" if rep == WARMUP else "raw"
            base = f"results/{folder}/{run['run_id']}"
            entries[f"{base}/run.json"] = json.dumps(run, indent=2, sort_keys=True).encode()
            entries[f"{base}/requests.jsonl"] = _jsonl(reqs)
            entries[f"{base}/gpu.jsonl"] = _jsonl(gpu)
            d = results / folder / run["run_id"]
            d.mkdir(parents=True)
            for name in ("run.json", "requests.jsonl", "gpu.jsonl"):
                (d / name).write_bytes(entries[f"{base}/{name}"])
        if tidy:
            manifest = build(results)
            spread_report(results, threshold_pct=5.0, expect_concurrency=CONCURRENCY, min_repeats=3)
            entries["results/manifest.json"] = (results / "manifest.json").read_bytes()
            entries["results/spread.json"] = (results / "spread.json").read_bytes()
            for name in manifest["tables"].values():
                entries[f"results/{name['path']}"] = (results / name["path"]).read_bytes()
    entries["results/session.json"] = json.dumps(session(failed_step), indent=2).encode()
    entries["results/pip-freeze.txt"] = b"fixture==0.0.0\n"
    entries[f"results/logs/{stamp}-vllm.log"] = ENGINE_LOG
    entries[f"results/logs/{stamp}-vllm.json"] = json.dumps(
        bench_record([run_id_for(c, r, stamp) for c, r in runs], failed_step,
                     [run_id_for(c, r, stamp) for c, r in warm]), indent=2).encode()
    return entries


SECOND = "20000103T000000Z"                             # the second session's stamp (its own run ids)


def derived(entries: dict[str, bytes]) -> dict[str, bytes]:
    """Tidy tables, manifest and spread built over every raw/ and warmup/ folder in `entries`, as the notebook's
    build and spread steps do over whatever results/ holds."""
    from ibench.results import build
    from ibench.spread import spread_report

    out = {k: v for k, v in entries.items()
           if not (k.startswith("results/tidy/") or k in ("results/manifest.json", "results/spread.json"))}
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp) / "results"
        for k, v in entries.items():
            if k.startswith(("results/raw/", "results/warmup/")):
                (results / k[len("results/"):]).parent.mkdir(parents=True, exist_ok=True)
                (results / k[len("results/"):]).write_bytes(v)
        manifest = build(results)
        spread_report(results, threshold_pct=5.0, expect_concurrency=CONCURRENCY, min_repeats=3)
        out["results/manifest.json"] = (results / "manifest.json").read_bytes()
        out["results/spread.json"] = (results / "spread.json").read_bytes()
        for name in manifest["tables"].values():
            out[f"results/{name['path']}"] = (results / name["path"]).read_bytes()
    return out


def mixed_entries() -> dict[str, bytes]:
    """The second session's zip as the v0.2.2 notebook made it: the checkout still held the committed first session
    (its raw/ folders and logs/, as `build_entries(warmups=False)` lands them in results/), bench added the second
    session next to it, and build and spread ran over both, so the zip's tables, manifest and spread mix sessions."""
    first = build_entries(warmups=False)
    carried = {k: v for k, v in first.items() if k.startswith(("results/raw/", "results/logs/"))}
    return derived({**build_entries(stamp=SECOND, tidy=False), **carried})


# The three ways `ibench bench` cuts a run short (D-7.5). The session stops at (4, 1): repeats 0 complete, then
# concurrency 1 of repeat 1, then the cut-short run. Build and spread never ran (the notebook skips them).
CUT_RUNS = [(1, 0), (4, 0), (16, 0), (1, 1), (4, 1)]
CUT = {
    "deadline": {"stop": "deadline reached", "keep": 40, "fail": 0, "error": None},
    "failures": {"stop": "3 consecutive failed requests", "keep": 50, "fail": 3, "error": "ReadTimeout: timed out"},
    "engine_died": {"stop": "engine process exited", "keep": 30, "fail": 2,
                    "error": "RemoteProtocolError: Server disconnected without sending a response."},
}


def cut_short_entries(kind: str) -> dict[str, bytes]:
    """A partial session whose last run was cut short `kind`'s way, as the v0.2.2 notebook and bench write it."""
    how = CUT[kind]
    e = build_entries(CUT_RUNS, failed_step="bench", tidy=False)
    rid = run_id_for(*CUT_RUNS[-1])
    run = json.loads(e[f"results/raw/{rid}/run.json"])
    run["stop_reason"] = how["stop"]
    reqs = [json.loads(ln) for ln in e[f"results/raw/{rid}/requests.jsonl"].decode().splitlines()][:how["keep"]]
    for r in reqs[len(reqs) - how["fail"]:] if how["fail"] else []:
        r.update(ok=False, error=how["error"], ttft_ms=None, itl_ms_mean=None, itl_ms_p95=None, tpot_ms=None,
                 e2e_ms=None, output_tokens=0)
    e[f"results/raw/{rid}/run.json"] = json.dumps(run, indent=2, sort_keys=True).encode()
    e[f"results/raw/{rid}/requests.jsonl"] = _jsonl(reqs)
    session_ = json.loads(e["results/session.json"])
    session_["bench_stop_reason"] = how["stop"]
    e["results/session.json"] = json.dumps(session_, indent=2).encode()
    name = f"results/logs/{STAMP}-vllm.json"
    record = json.loads(e[name])
    record["stop_reason"] = how["stop"]
    e[name] = json.dumps(record, indent=2).encode()
    return e


def write_zip(path: Path, entries: dict[str, bytes], *, extra: list[tuple[zipfile.ZipInfo, bytes]] = ()) -> Path:
    """Deterministic zip: fixed timestamps and modes, sorted members."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, _DATE)
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, entries[name])
        for info, data in extra:
            z.writestr(info, data)
    return path


def mark_encrypted(path: Path, name: str) -> None:
    """Set the 'encrypted' flag on one member's central-directory entry (zipfile will not write it)."""
    data = bytearray(path.read_bytes())
    at = data.index(b"PK\x01\x02")
    while at != -1:
        n = int.from_bytes(data[at + 28:at + 30], "little")
        if bytes(data[at + 46:at + 46 + n]) == name.encode():
            data[at + 8] |= 0x01
            path.write_bytes(bytes(data))
            return
        at = data.find(b"PK\x01\x02", at + 4)
    raise KeyError(name)


def raw_info(name: str, mode: int = stat.S_IFREG | 0o644) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, _DATE)
    info.external_attr = mode << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    good = build_entries()
    write_zip(OUT / "n21_valid.zip", good)
    write_zip(OUT / "n21_failed_step.zip",
              build_entries(PARTIAL, failed_step="bench: engine exited during repeat 1 at concurrency 4"))
    for kind in CUT:
        write_zip(OUT / f"n21_cut_{kind}.zip", cut_short_entries(kind))
    write_zip(OUT / "n21_mixed_sessions.zip", mixed_entries())
    write_zip(OUT / "n21_traversal.zip", good, extra=[(raw_info("results/../../evil.txt"), b"x"),
                                                      (raw_info("../evil2.txt"), b"x")])
    write_zip(OUT / "n21_absolute.zip", good, extra=[(raw_info("/tmp/ibench-evil.txt"), b"x")])
    write_zip(OUT / "n21_symlink.zip", {k: v for k, v in good.items() if k != "results/pip-freeze.txt"},
              extra=[(raw_info("results/pip-freeze.txt", stat.S_IFLNK | 0o777), b"/etc/passwd")])
    # About 110 MiB of zeros: a few hundred KiB on disk, so a bomb that is cheap to keep and never extracted.
    write_zip(OUT / "n21_oversize.zip", {**good, "results/logs/huge.log": b"\0" * (110 * 1024 * 1024)})
    for p in sorted(OUT.glob("*.zip")):
        print(f"{p.name}: {p.stat().st_size} bytes", file=sys.stderr)


if __name__ == "__main__":
    main()
