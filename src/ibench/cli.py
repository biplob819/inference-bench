"""`ibench mock | run | build`."""
from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from . import __version__
from .loadgen import ApiKeyError, check_api_key, is_mock_endpoint, run_closed_loop, run_open_loop
from .mock_server import MockConfig, MockServer, ProcessMockServer
from .prereg import prereg_unfilled
from .results import build, config_hash, write_raw
from .schema import SCHEMA_VERSION
from .workload import load_workload, prompts_for

WARMUP_INDEX_OFFSET = 1_000_000  # warm-up prompts never repeat a measured prompt


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def _git_sha(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                             check=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ibench", description="Inference benchmark harness.")
    p.add_argument("--version", action="version", version=f"ibench {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mock", help="serve the OpenAI-compatible mock with injected delays")
    m.add_argument("--host", default="127.0.0.1")
    m.add_argument("--port", type=int, default=8000)
    m.add_argument("--ttft-ms", type=float, default=50.0)
    m.add_argument("--itl-ms", type=float, default=10.0)

    r = sub.add_parser("run", help="run a workload cell against an endpoint and write raw results")
    r.add_argument("--workload", default="v1", help="built-in grid name (v1) or a YAML path")
    r.add_argument("--cell", required=True)
    target = r.add_mutually_exclusive_group(required=True)
    target.add_argument("--mock", action="store_true", help="start an in-process mock (simulated run)")
    target.add_argument("--base-url")
    r.add_argument("--mock-ttft-ms", type=float, default=50.0)
    r.add_argument("--mock-itl-ms", type=float, default=10.0)
    r.add_argument("--model", default="mock-model")
    r.add_argument("--engine", help="vllm | sglang | ... (required with --base-url)")
    r.add_argument("--engine-version", help="required with --base-url")
    r.add_argument("--precision", default="fp16")
    r.add_argument("--tp", type=int, default=1)
    r.add_argument("--prefix-cache", action="store_true")
    r.add_argument("--spec-decode", default="off", choices=["off", "ngram", "draft"])
    r.add_argument("--provider", default="local")
    r.add_argument("--gpu-name", default="none")
    r.add_argument("--gpu-count", type=int, default=0)
    r.add_argument("--driver", default="n/a")
    r.add_argument("--cuda", default="n/a")
    r.add_argument("--concurrency", type=_ints, help="comma list; default: the grid's")
    r.add_argument("--rates", type=_floats, default=[], help="open-loop Poisson rates (req/s), comma list")
    r.add_argument("--requests", type=int, help="requests per level; default: the grid's")
    r.add_argument("--warmup", type=int, help="warm-up requests per level; default: the grid's")
    r.add_argument("--repeats", type=int, help="default: the grid's")
    r.add_argument("--api", default="completions", choices=["completions", "chat"])
    r.add_argument("--timeout-s", type=float, default=120.0)
    r.add_argument("--project", default="inference-bench")
    r.add_argument("--results", type=Path, default=Path("results"))
    r.add_argument("--repo-root", type=Path, default=Path("."), help="where docs/prereg.md lives")

    b = sub.add_parser("build", help="raw results → tidy parquet + manifest")
    b.add_argument("--results", type=Path, default=Path("results"))
    return p


async def _serve_mock(args: argparse.Namespace) -> None:
    async with MockServer(MockConfig(ttft_ms=args.ttft_ms, itl_ms=args.itl_ms, host=args.host, port=args.port)) as s:
        print(f"mock serving at {s.base_url} (simulated; ttft {args.ttft_ms} ms, itl {args.itl_ms} ms)", flush=True)
        await asyncio.Event().wait()


async def _run(args: argparse.Namespace) -> list[str]:
    wl = load_workload(args.workload)
    cell = wl.cell(args.cell)
    try:
        api_key = check_api_key(os.environ.get("IBENCH_API_KEY"))  # never logged or written
    except ApiKeyError as exc:
        raise SystemExit(str(exc)) from None
    simulated = bool(args.mock)
    if not simulated and await is_mock_endpoint(args.base_url):
        print(f"{args.base_url} is the ibench mock: recording these runs as engine=mock, simulated=true", flush=True)
        simulated = True
    if not args.mock and not simulated:
        missing = [f for f in ("engine", "engine_version") if not getattr(args, f)]
        if missing:
            raise SystemExit(f"ibench run --base-url needs --{' --'.join(m.replace('_', '-') for m in missing)}")
        unfilled = prereg_unfilled(args.repo_root)
        if unfilled:
            raise SystemExit(f"refusing a measured run: prereg is not filled ({', '.join(unfilled)}). "
                             "Commit the owner's thresholds in docs/prereg.md first.")
    n = args.requests or wl.requests_per_level
    warm = wl.warmup_requests if args.warmup is None else args.warmup
    repeats = args.repeats or wl.repeats
    levels = args.concurrency or list(wl.concurrency)
    prompts = prompts_for(wl, cell, n)
    warmup = prompts_for(wl, cell, warm, start=WARMUP_INDEX_OFFSET) if warm else []
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    sha = _git_sha(args.repo_root)

    # The mock runs in its own process, as a real engine would, so it never competes with the client's timing.
    server = ProcessMockServer(MockConfig(ttft_ms=args.mock_ttft_ms, itl_ms=args.mock_itl_ms)) if args.mock else None
    base_url = server.start() if server else args.base_url
    engine = "mock" if simulated else args.engine
    engine_version = __version__ if simulated else args.engine_version
    plan = [("closed", c, None) for c in levels] + [("open", 0, rate) for rate in args.rates]
    run_ids = []
    try:
        for rep in range(repeats):
            for mode, conc, rate in plan:
                config = {"engine": engine, "engine_version": engine_version, "model": args.model,
                          "precision": args.precision, "tp_size": args.tp, "prefix_cache": args.prefix_cache,
                          "spec_decode": args.spec_decode, "workload_id": wl.workload_id,
                          "workload_version": wl.version, "cell": cell.name, "mode": mode, "concurrency": conc,
                          "arrival_rate_rps": rate, "requests": n, "seed": wl.seed, "gpu_name": args.gpu_name,
                          "gpu_count": args.gpu_count, "api": args.api}
                h = config_hash(config)
                level = f"c{conc}" if mode == "closed" else f"rate{rate:g}"
                run_id = f"{stamp}-{engine}-{cell.name}-{level}-r{rep}-{h[:8]}"
                started = datetime.now(UTC).isoformat(timespec="seconds")
                if mode == "closed":
                    records = await run_closed_loop(base_url, args.model, prompts, conc, cell.output_tokens,
                                                    run_id, api=args.api, timeout_s=args.timeout_s,
                                                    api_key=api_key, warmup=warmup)
                else:
                    records = await run_open_loop(base_url, args.model, prompts, rate, wl.seed + rep,
                                                  cell.output_tokens, run_id, api=args.api,
                                                  timeout_s=args.timeout_s, api_key=api_key)
                run = {"run_id": run_id, "project": args.project, "started_at": started, "git_sha": sha,
                       "provider": args.provider, "gpu_name": args.gpu_name, "gpu_count": args.gpu_count,
                       "driver": args.driver, "cuda": args.cuda, "engine": engine,
                       "engine_version": engine_version, "model": args.model, "precision": args.precision,
                       "tp_size": args.tp, "prefix_cache": args.prefix_cache, "spec_decode": args.spec_decode,
                       "workload_id": wl.workload_id, "cell": cell.name, "mode": mode, "concurrency": conc,
                       "arrival_rate_rps": rate, "repeat": rep, "seed": wl.seed, "config_hash": h,
                       "simulated": simulated}
                write_raw(args.results, run, records)
                ok = sum(r.ok for r in records)
                print(f"{run_id}: {ok}/{len(records)} ok{' (simulated)' if simulated else ''}", flush=True)
                run_ids.append(run_id)
    finally:
        if server:
            server.stop()
    return run_ids


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.cmd == "mock":
        try:
            asyncio.run(_serve_mock(args))
        except KeyboardInterrupt:
            pass
        return 0
    if args.cmd == "run":
        asyncio.run(_run(args))
        return 0
    manifest = build(args.results)
    print(f"built schema v{SCHEMA_VERSION}: {len(manifest['runs'])} runs "
          f"({len(manifest['simulated_runs'])} simulated) → {args.results / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
