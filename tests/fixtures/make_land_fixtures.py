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

SHA = "0b5b9cd02d2704ef7525c46b436f654a007efb70"   # tag v0.2.0's commit: the only one the Kaggle run may report
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
STAMP = "20000102T000000Z"
CONCURRENCY = (1, 4, 16)
REQUESTS = 64
FULL = [(c, r) for r in range(3) for c in CONCURRENCY]
PARTIAL = [(1, 0), (4, 0), (16, 0), (1, 1)]            # the engine died during repeat 1 at concurrency 4
OUT = Path(__file__).resolve().parent / "land"
_DATE = (1980, 1, 1, 0, 0, 0)


def run_id_for(conc: int, rep: int) -> str:
    return f"{STAMP}-vllm-short-c{conc}-r{rep}-{conc:08x}"


def _run_files(conc: int, rep: int, ttft_step: float = 0.5) -> tuple[dict, list[dict], list[dict]]:
    rid = run_id_for(conc, rep)
    run = {"schema_version": "1", "run_id": rid, "project": "inference-bench", "started_at": "2000-01-02T00:00:00+00:00",
           "git_sha": SHA, "provider": "kaggle", "gpu_name": "Tesla T4", "gpu_count": 2, "driver": "000.00-fixture",
           "cuda": "0.0", "engine": "vllm", "engine_version": "0.0.0-fixture", "model": MODEL, "precision": "fp16",
           "tp_size": 1, "prefix_cache": False, "spec_decode": "off", "workload_id": "v1", "cell": "short",
           "mode": "closed", "concurrency": conc, "arrival_rate_rps": None, "repeat": rep, "seed": 1,
           "config_hash": f"{conc:064x}", "simulated": False}
    reqs = [{"run_id": rid, "req_id": i, "start_s": float(i // conc), "prompt_tokens": 100, "output_tokens": 128,
             "ttft_ms": 40.0 + rep * ttft_step, "itl_ms_mean": 7.0, "itl_ms_p95": 8.0, "tpot_ms": 7.0,
             "e2e_ms": 900.0 + rep * 5, "ok": True, "error": None} for i in range(REQUESTS)]
    gpu = [{"run_id": rid, "t_s": float(t), "gpu_idx": 0, "util_pct": 90.0, "mem_used_mb": 9000.0, "power_w": 60.0}
           for t in range(4)]
    return run, reqs, gpu


def _jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def session(failed_step: str | None = None) -> dict:
    s = {"provider": "kaggle", "tag": "v0.2.0", "model": MODEL, "vllm_spec": "vllm==0.0.0", "driver_cuda": 0.0,
         "gpus": ["Tesla T4, 000.00-fixture, 15360 MiB", "Tesla T4, 000.00-fixture, 15360 MiB"],
         "kernel_python": "3.0.0", "vllm": "0.0.0-fixture", "torch": "0.0.0", "torch_cuda": "0.0",
         "venv_python": "3.0.0", "session_hours": 0.5, "finished_at": "2000-01-02T00:30:00Z"}
    if failed_step is not None:
        s["failed_step"] = failed_step
    return s


def build_entries(runs: list[tuple[int, int]] = FULL, failed_step: str | None = None, tidy: bool = True,
                  ttft_step: float = 0.5) -> dict[str, bytes]:
    """Memoised: building the tidy tables is the slow part, and every test wants a private copy of the dict."""
    return dict(_build_entries(tuple(runs), failed_step, tidy, ttft_step))


@functools.lru_cache(maxsize=16)
def _build_entries(runs: tuple, failed_step: str | None, tidy: bool, ttft_step: float) -> dict[str, bytes]:
    """The members of a synthetic `n21_results.zip`: name -> bytes. Tidy tables, manifest and spread come from the
    real ibench code run on the synthetic raw files, as the notebook does."""
    from ibench.results import build
    from ibench.spread import spread_report

    entries: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp:
        results = Path(tmp) / "results"
        for conc, rep in runs:
            run, reqs, gpu = _run_files(conc, rep, ttft_step)
            base = f"results/raw/{run['run_id']}"
            entries[f"{base}/run.json"] = json.dumps(run, indent=2, sort_keys=True).encode()
            entries[f"{base}/requests.jsonl"] = _jsonl(reqs)
            entries[f"{base}/gpu.jsonl"] = _jsonl(gpu)
            d = results / "raw" / run["run_id"]
            d.mkdir(parents=True)
            for name in ("run.json", "requests.jsonl", "gpu.jsonl"):
                (d / name).write_bytes(entries[f"{base}/{name}"])
        if tidy:
            manifest = build(results)
            spread_report(results, threshold_pct=5.0)
            entries["results/manifest.json"] = (results / "manifest.json").read_bytes()
            entries["results/spread.json"] = (results / "spread.json").read_bytes()
            for name in manifest["tables"].values():
                entries[f"results/{name['path']}"] = (results / name["path"]).read_bytes()
    entries["results/session.json"] = json.dumps(session(failed_step), indent=2).encode()
    entries["results/pip-freeze.txt"] = b"fixture==0.0.0\n"
    entries[f"results/logs/{STAMP}-vllm.log"] = b"fixture engine log\n"
    return entries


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
