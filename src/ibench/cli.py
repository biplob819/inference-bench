"""`ibench mock | run | bench | build | spread | land`."""
from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from . import __version__, gpu
from .land import land, render
from .loadgen import ApiKeyError, check_api_key, is_mock_endpoint, run_closed_loop, run_open_loop
from .mock_server import MockConfig, MockServer, ProcessMockServer
from .prereg import prereg_unfilled
from .results import build, config_hash, write_raw
from .schema import SCHEMA_VERSION
from .server import EngineError, EngineServer, EngineSpec
from .spread import spread_report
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

    bn = sub.add_parser("bench", help="start an engine, run repeats per concurrency with GPU sampling, stop it")
    bn.add_argument("--engine", required=True, choices=["vllm", "mock"])
    bn.add_argument("--model", required=True)
    bn.add_argument("--workload", default="v1")
    bn.add_argument("--cell", required=True)
    bn.add_argument("--precision", default="fp16", choices=["fp16", "awq", "gptq"])
    bn.add_argument("--tp", type=int, default=1)
    bn.add_argument("--prefix-cache", action="store_true")
    bn.add_argument("--port", type=int, default=0, help="0 = pick a free port")
    bn.add_argument("--engine-arg", action="append", default=[], help="extra engine argument (repeatable)")
    bn.add_argument("--health-timeout-s", type=float, default=900.0)
    bn.add_argument("--mock-ttft-ms", type=float, default=5.0)
    bn.add_argument("--mock-itl-ms", type=float, default=1.0)
    bn.add_argument("--concurrency", type=_ints, help="comma list; default: the grid's")
    bn.add_argument("--requests", type=int, help="requests per level; default: the grid's")
    bn.add_argument("--warmup", type=int, help="warm-up requests per level; default: the grid's")
    bn.add_argument("--repeats", type=int, help="default: the grid's")
    bn.add_argument("--api", default="completions", choices=["completions", "chat"])
    bn.add_argument("--timeout-s", type=float, default=300.0)
    bn.add_argument("--gpu-interval-s", type=float, default=1.0)
    bn.add_argument("--provider", default="local", help="kaggle | colab | local | ...")
    bn.add_argument("--project", default="inference-bench")
    bn.add_argument("--results", type=Path, default=Path("results"))
    bn.add_argument("--repo-root", type=Path, default=Path("."), help="where docs/prereg.md lives")

    b = sub.add_parser("build", help="raw results → tidy parquet + manifest")
    b.add_argument("--results", type=Path, default=Path("results"))

    ld = sub.add_parser("land", help="validate the Kaggle n21_results.zip and copy it into results/ (never commits)")
    ld.add_argument("zip", type=Path)
    ld.add_argument("--repo-root", type=Path, default=Path("."), help="the checkout to land into")
    ld.add_argument("--check-only", action="store_true", help="validate and draft the row; copy nothing")
    ld.add_argument("--failed-step", help="the run failed: name the step; lands the results marked partial")

    sp = sub.add_parser("spread", help="spread across repeats per configuration (D-4) → results/spread.json")
    sp.add_argument("--results", type=Path, default=Path("results"))
    sp.add_argument("--threshold-pct", type=float, required=True, help="the prereg spread threshold")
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


def _bench(args: argparse.Namespace) -> list[str]:
    simulated = args.engine == "mock"
    if not simulated:
        unfilled = prereg_unfilled(args.repo_root)
        if unfilled:
            raise SystemExit(f"refusing a measured run: prereg is not filled ({', '.join(unfilled)}). "
                             "Commit the owner's thresholds in docs/prereg.md first.")
    try:
        api_key = check_api_key(os.environ.get("IBENCH_API_KEY"))
    except ApiKeyError as exc:
        raise SystemExit(str(exc)) from None
    wl = load_workload(args.workload)
    cell = wl.cell(args.cell)
    n = args.requests or wl.requests_per_level
    warm = wl.warmup_requests if args.warmup is None else args.warmup
    repeats = args.repeats or wl.repeats
    levels = args.concurrency or list(wl.concurrency)
    prompts = prompts_for(wl, cell, n)
    warmup = prompts_for(wl, cell, warm, start=WARMUP_INDEX_OFFSET) if warm else []
    info = gpu.detect_gpu()
    reader = gpu.default_reader()
    gpu_name, gpu_count = (info.name, info.count) if info else ("none", 0)
    driver, cuda = (info.driver, info.cuda) if info else ("n/a", "n/a")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    sha = _git_sha(args.repo_root)
    spec = EngineSpec(args.engine, args.model, precision=args.precision, tp_size=args.tp, port=args.port,
                      prefix_cache=args.prefix_cache, extra_args=list(args.engine_arg))
    log_path = args.results / "logs" / f"{stamp}-{args.engine}.log"
    server = EngineServer(spec, log_path=log_path, health_timeout_s=args.health_timeout_s,
                          mock_config=MockConfig(ttft_ms=args.mock_ttft_ms, itl_ms=args.mock_itl_ms))
    run_ids = []
    try:
        try:
            base_url = server.start()
        except EngineError as exc:
            raise SystemExit(f"engine failed to start: {exc}") from None
        print(f"{args.engine} {server.version} healthy at {base_url}; GPU: {gpu_name} x{gpu_count}", flush=True)
        for rep in range(repeats):
            for conc in levels:
                config = {"engine": args.engine, "engine_version": server.version, "model": args.model,
                          "precision": args.precision, "tp_size": args.tp, "prefix_cache": args.prefix_cache,
                          "spec_decode": "off", "workload_id": wl.workload_id, "workload_version": wl.version,
                          "cell": cell.name, "mode": "closed", "concurrency": conc, "arrival_rate_rps": None,
                          "requests": n, "seed": wl.seed, "gpu_name": gpu_name, "gpu_count": gpu_count,
                          "api": args.api}
                h = config_hash(config)
                run_id = f"{stamp}-{args.engine}-{cell.name}-c{conc}-r{rep}-{h[:8]}"
                started = datetime.now(UTC).isoformat(timespec="seconds")
                sampler = gpu.GpuSampler(reader, args.gpu_interval_s) if reader else None
                if sampler:
                    sampler.start()
                try:
                    records = asyncio.run(run_closed_loop(base_url, args.model, prompts, conc, cell.output_tokens,
                                                          run_id, api=args.api, timeout_s=args.timeout_s,
                                                          api_key=api_key, warmup=warmup))
                finally:
                    samples = sampler.stop() if sampler else []
                run = {"run_id": run_id, "project": args.project, "started_at": started, "git_sha": sha,
                       "provider": args.provider, "gpu_name": gpu_name, "gpu_count": gpu_count, "driver": driver,
                       "cuda": cuda, "engine": args.engine, "engine_version": server.version,
                       "model": args.model, "precision": args.precision, "tp_size": args.tp,
                       "prefix_cache": args.prefix_cache, "spec_decode": "off", "workload_id": wl.workload_id,
                       "cell": cell.name, "mode": "closed", "concurrency": conc, "arrival_rate_rps": None,
                       "repeat": rep, "seed": wl.seed, "config_hash": h, "simulated": simulated}
                write_raw(args.results, run, records, [{"run_id": run_id, **row} for row in samples])
                ok = sum(r.ok for r in records)
                note = f"; sampler error: {sampler.last_error}" if sampler and sampler.last_error else ""
                print(f"{run_id}: {ok}/{len(records)} ok, {len(samples)} GPU samples"
                      f"{' (simulated)' if simulated else ''}{note}", flush=True)
                run_ids.append(run_id)
    finally:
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
    if args.cmd == "bench":
        _bench(args)
        return 0
    if args.cmd == "land":
        res = land(args.zip, args.repo_root, apply=not args.check_only, failed_step=args.failed_step)
        print(render(res))
        return 1 if res.problems else 0
    if args.cmd == "spread":
        report = spread_report(args.results, threshold_pct=args.threshold_pct)
        for h, c in report["configs"].items():
            verdict = {True: "PASS", False: "FAIL", None: "not judged"}[c["pass"]]
            print(f"{h[:8]} {c['engine']} c{c['concurrency']} x{c['repeats']}: spread tokens/s "
                  f"{c['spread_tokens_per_s_pct']}%, TTFT {c['spread_ttft_pct']}% -> {verdict}")
        print(f"spread threshold {report['threshold_pct']:g}%: {'all pass' if report['all_pass'] else 'FAIL'}"
              f" -> {args.results / 'spread.json'}")
        return 0
    manifest = build(args.results)
    print(f"built schema v{SCHEMA_VERSION}: {len(manifest['runs'])} runs "
          f"({len(manifest['simulated_runs'])} simulated) → {args.results / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
