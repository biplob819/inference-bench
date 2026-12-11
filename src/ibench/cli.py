"""`ibench mock | run | bench | build | spread | land`."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from . import __version__, gpu, loadgen
from .land import land, render
from .loadgen import ApiKeyError, StopRule, check_api_key, closed_loop, is_mock_endpoint, run_open_loop
from .mock_server import MockConfig, MockServer, ProcessMockServer
from .prereg import (
    AMENDMENTS,
    amendment_slots,
    n31_prereg_unfilled,
    n41_prereg_unfilled,
    prereg_through,
    prereg_unfilled,
)
from .results import WARMUP_REPEAT, build, config_hash, write_raw
from .schema import SCHEMA_VERSION
from .server import (
    PRECISION_ARGS,
    EngineError,
    EngineServer,
    EngineSpec,
    check_extra_args,
    prefix_cache_flag,
)
from .spread import spread_report
from .workload import load_workload, prompts_for

WARMUP_INDEX_OFFSET = 1_000_000  # warm-up prompts never repeat a measured prompt
SIGTERM_REASON = "terminated by SIGTERM (the notebook's step budget); the engine was stopped"

# The run.json fields `ibench bench` hashes into config_hash: everything that shapes the result, nothing about the
# session (time, git sha, driver). The hash is reproducible from run.json alone (D-7).
HASHED_FIELDS = ("engine", "engine_version", "model", "model_revision", "precision", "tp_size", "prefix_cache",
                 "prefix_cache_flag", "spec_decode", "generation_config", "max_model_len", "gpu_memory_utilization",
                 "engine_extra_args", "workload_id", "workload_version", "cell", "mode", "concurrency",
                 "arrival_rate_rps", "requests", "warmup_requests", "seed", "gpu_name", "gpu_count", "api", "sampling")
# Hashed only when set (N3.1), so every run without it keeps the hash it had: config_hash stays reproducible from the
# run.json of any run, old or new.
HASHED_WHEN_SET = ("speculative_config",)
# What makes a measured vLLM bench an N3.1 configuration, which runs only as a planned sweep block (--sweep).
N31_FEATURES = {"tp": lambda a: a.tp != 1, "prefix_cache": lambda a: a.prefix_cache,
                "spec_decode": lambda a: a.spec_decode != "off", "precision": lambda a: a.precision != "fp16"}


def hashed_config(run: dict) -> dict:
    """The run.json fields config_hash covers."""
    out = {k: run[k] for k in HASHED_FIELDS}
    out.update({k: run[k] for k in HASHED_WHEN_SET if run.get(k) is not None})
    return out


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
    bn.add_argument("--engine", required=True, choices=["vllm", "sglang", "mock"])
    bn.add_argument("--model", required=True)
    bn.add_argument("--workload", default="v1")
    bn.add_argument("--cell", required=True)
    bn.add_argument("--precision", default="fp16", choices=sorted(PRECISION_ARGS))
    bn.add_argument("--tp", type=int, default=1)
    bn.add_argument("--prefix-cache", action="store_true")
    bn.add_argument("--spec-decode", default="off", choices=["off", "ngram", "draft"],
                    help="speculative decoding; ngram and draft need --speculative-config (N3.1)")
    bn.add_argument("--speculative-config", help="vLLM --speculative-config JSON object, recorded in run.json")
    bn.add_argument("--sweep", help="the sweep plan this bench is a block of (n31 or a YAML path); measured N3.1 "
                                    "configurations run only this way")
    bn.add_argument("--block", help="the plan's block id (with --sweep)")
    bn.add_argument("--port", type=int, default=0, help="0 = pick a free port")
    bn.add_argument("--revision", help="model repo commit, 40 hex characters (required for vllm and sglang)")
    bn.add_argument("--max-model-len", type=int)
    bn.add_argument("--gpu-memory-utilization", type=float)
    bn.add_argument("--engine-arg", action="append", default=[],
                    help="extra engine argument (repeatable); flags ibench sets itself are refused")
    bn.add_argument("--health-timeout-s", type=float, default=900.0)
    bn.add_argument("--deadline-s", type=float, help="stop the whole session this many seconds after it starts")
    bn.add_argument("--max-consecutive-failures", type=int, default=loadgen.MAX_CONSECUTIVE_FAILURES,
                    help="stop after this many failed requests in a row (D-7)")
    bn.add_argument("--mock-ttft-ms", type=float, default=5.0)
    bn.add_argument("--mock-itl-ms", type=float, default=1.0)
    bn.add_argument("--mock-fail-every", type=int, default=0, help=argparse.SUPPRESS)
    bn.add_argument("--mock-die-after", type=int, default=0, help=argparse.SUPPRESS)
    bn.add_argument("--concurrency", type=_ints, help="comma list; default: the grid's")
    bn.add_argument("--requests", type=int, help="requests per level; default: the grid's")
    bn.add_argument("--warmup", type=int, help="warm-up requests per level; default: the grid's")
    bn.add_argument("--repeats", type=int, help="default: the grid's")
    bn.add_argument("--warmup-pass", action="store_true",
                    help="before each level's first timed repeat, one untimed warm-up pass with the same requests and "
                         "prompts, written under warmup/ and never scored (D-8)")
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
    ld.add_argument("--tag", help="the tag the notebook cloned; default: the notebook's TAG constant")
    ld.add_argument("--sha", help="the commit the runs must report (40 hex); default: the tag's commit here")
    ld.add_argument("--dest", default="results",
                    help="where to land: results (empty), or results/<name> for a second session next to the first (D-8)")

    sw = sub.add_parser("sweep", help="the N3.1 sweep plan: sessions and estimates, manifests, notebooks, report")
    sw.add_argument("action", choices=("plan", "manifest", "notebooks", "report", "prereg", "budget"),
                    help="prereg: print amendment 2's slots as the plan's decisions write them; budget: before a "
                         "session, refuse if the landed hours plus its worst case would pass the owner's hours (OD-10)")
    sw.add_argument("--plan", default="n31", help="a built-in plan name or a plan file")
    sw.add_argument("--session", help="manifest: the session to print (s1, s2, ...)")
    sw.add_argument("--running", default="", help="budget: sessions running now, not landed (comma list); each one's "
                                                   "worst case counts against the owner's hours")
    sw.add_argument("--proposal", action="store_true",
                    help="use the builder's proposal for the open owner decisions (a draft; never a measured run)")
    sw.add_argument("--check", action="store_true", help="notebooks: fail if a committed notebook differs; write nothing")
    sw.add_argument("--repo-root", type=Path, default=Path("."))
    sw.add_argument("--out", type=Path, default=None, help="report: where to write it (default: results/<sweep>-report)")

    ls = sub.add_parser("land-sweep", help="validate one N3.1 session's zip and copy it into results/n31-<session>/")
    ls.add_argument("zip", type=Path)
    ls.add_argument("--session", required=True, help="the session the zip is from (s1, s2, ...)")
    ls.add_argument("--plan", default="n31")
    ls.add_argument("--repo-root", type=Path, default=Path("."), help="the checkout to land into")
    ls.add_argument("--check-only", action="store_true", help="validate and draft the row; copy nothing")
    ls.add_argument("--tag", help="the tag the notebook cloned; default: the plan's tag")
    ls.add_argument("--sha", help="the commit the runs must report (40 hex); default: the tag's commit here")

    sc = sub.add_parser("start-check", help="N4.1 OD-2: start SGLang once for one start-check start; untimed, not "
                                            "scored (D-16)")
    sc.add_argument("--start", help="one of ibench.n41_check.STARTS")
    sc.add_argument("--results", type=Path, default=None, help="default: results/n41-start-check")
    sc.add_argument("--link-libcuda", type=Path, metavar="DIR",
                    help="instead of a start: link the driver's libcuda.so.1 as DIR/libcuda.so (L-18); exit 1 if none")
    sc.add_argument("--record", type=Path, default=None,
                    help="--link-libcuda: where its record goes (default: results/n41-start-check/libcuda.json)")

    n4 = sub.add_parser("n41", help="N4.1: the start-check notebook (OD-2, D-16)")
    n4.add_argument("action", choices=("notebook",))
    n4.add_argument("--check", action="store_true", help="fail if the committed notebook differs; write nothing")
    n4.add_argument("--repo-root", type=Path, default=Path("."))

    qa = sub.add_parser("quality", add_help=False, help="N5.1: quality next to speed (EvalKit); see ibench quality -h")
    qa.add_argument("rest", nargs=argparse.REMAINDER)

    sp = sub.add_parser("spread", help="spread across repeats per configuration (D-4) → results/spread.json")
    sp.add_argument("--results", type=Path, default=Path("results"))
    sp.add_argument("--threshold-pct", type=float, required=True, help="the prereg spread threshold")
    sp.add_argument("--expect-concurrency", type=_ints, required=True,
                    help="comma list: every level must be judged for all_pass (D-6)")
    sp.add_argument("--min-repeats", type=int, default=3, help="valid repeats needed to judge (prereg: 3)")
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
                          "gpu_count": args.gpu_count, "api": args.api, "sampling": loadgen.sampling_json(),
                          "warmup_requests": warm if mode == "closed" else 0}
                h = config_hash(config)
                level = f"c{conc}" if mode == "closed" else f"rate{rate:g}"
                run_id = f"{stamp}-{engine}-{cell.name}-{level}-r{rep}-{h[:8]}"
                started = datetime.now(UTC).isoformat(timespec="seconds")
                if mode == "closed":
                    records = (await closed_loop(base_url, args.model, prompts, conc, cell.output_tokens,
                                                 run_id, api=args.api, timeout_s=args.timeout_s,
                                                 api_key=api_key, warmup=warmup)).records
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
                       "simulated": simulated, "api": args.api, "sampling": config["sampling"], "requests": n,
                       "warmup_requests": config["warmup_requests"], "workload_version": wl.version}
                write_raw(args.results, run, records)
                ok = sum(r.ok for r in records)
                print(f"{run_id}: {ok}/{len(records)} ok{' (simulated)' if simulated else ''}", flush=True)
                run_ids.append(run_id)
    finally:
        if server:
            server.stop()
    return run_ids


def _refuse_bad_bench_args(args: argparse.Namespace) -> None:
    """Every refusal happens before the engine starts or anything is written."""
    try:
        check_extra_args(list(args.engine_arg), args.engine)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if args.engine in ("vllm", "sglang") and not re.fullmatch(r"[0-9a-f]{40}", args.revision or ""):
        name = {"vllm": "vLLM", "sglang": "SGLang"}[args.engine]
        raise SystemExit(f"a measured {name} run pins the model: --revision must be the model repo's 40-character "
                         f"commit sha, got {args.revision!r}")
    if bool(args.sweep) != bool(args.block):
        raise SystemExit("--sweep and --block go together: a sweep block names its plan and its id")
    if args.tp < 1:
        raise SystemExit(f"--tp must be at least 1, got {args.tp}")
    problem = speculative_problem(args.spec_decode, args.speculative_config, args.tp, args.engine)
    if problem:
        raise SystemExit(problem)


def speculative_problem(spec_decode: str, config: str | None, tp: int, engine: str = "vllm") -> str | None:
    """--spec-decode and --speculative-config must agree, and the config holds only what the plan allows (N3.1;
    SGLang's NGRAM and STANDALONE for N4.1)."""
    from .sweep import ENGINE_SPEC_METHODS, SPEC_KEYS, SPEC_METHODS

    if spec_decode == "off":
        return "--speculative-config needs --spec-decode ngram or draft" if config is not None else None
    if config is None:
        return f"--spec-decode {spec_decode} needs --speculative-config (the JSON vLLM gets, recorded in run.json)"
    try:
        cfg = json.loads(config)
    except ValueError:
        return f"--speculative-config is not JSON: {config!r}"
    if not isinstance(cfg, dict):
        return "--speculative-config must be a JSON object"
    method = cfg.get("method")
    allowed = ENGINE_SPEC_METHODS.get(engine, ENGINE_SPEC_METHODS["vllm"])
    if engine in ENGINE_SPEC_METHODS and method not in allowed:
        return f"--speculative-config method {method!r} is not a speculative method of {engine} {allowed}"
    if SPEC_METHODS.get(method) != spec_decode:
        return f"--speculative-config method {method!r} does not match --spec-decode {spec_decode}"
    extra = sorted(set(cfg) - SPEC_KEYS[method])
    if extra:
        return f"--speculative-config keys {extra} are not allowed for {method} (allowed: {sorted(SPEC_KEYS[method])})"
    if method == "STANDALONE":
        if not isinstance(cfg.get("model"), str) or not cfg["model"] or \
                not re.fullmatch(r"[0-9a-f]{40}", str(cfg.get("revision", ""))):
            return "--speculative-config for STANDALONE pins the draft model: a model and a 40-character revision"
        return None
    if method == "NGRAM":
        return None
    n = cfg.get("num_speculative_tokens")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        return f"--speculative-config num_speculative_tokens must be a positive integer, got {n!r}"
    if method == "draft_model":
        if not isinstance(cfg.get("model"), str) or not cfg["model"]:
            return "--speculative-config for draft_model names the draft model"
        if not re.fullmatch(r"[0-9a-f]{40}", str(cfg.get("revision", ""))):
            return "--speculative-config pins the draft model: revision must be a 40-character commit sha"
        if cfg.get("draft_tensor_parallel_size") not in (1, tp):
            return f"--speculative-config draft_tensor_parallel_size must be 1 or the target's {tp} (vLLM 0.34)"
    return None


def _refuse_unplanned_measured(args: argparse.Namespace) -> None:
    """A measured vLLM bench with an N3.1 configuration, and every measured SGLang bench, runs only as a block of a
    filled sweep plan of its engine, under that plan's filled prereg amendment (the prereg hashed through it), with
    exactly the block's settings (N3.1, N4.1)."""
    from .sweep import PlanError, check_bench_against_block, load_plan, prereg_drift

    if args.engine == "sglang" and not args.sweep:
        unfilled = n41_prereg_unfilled(args.repo_root)
        if unfilled:
            raise SystemExit(f"refusing a measured SGLang run: the N4.1 prereg is not filled ({'; '.join(unfilled)})")
        raise SystemExit("refusing a measured SGLang run: it runs only as a planned block of the N4.1 sweep "
                         "(--sweep n41 --block <id>)")
    features = [k for k, on in N31_FEATURES.items() if on(args)]
    if features and not args.sweep:
        raise SystemExit(f"refusing a measured run: {', '.join(features)} make this an N3.1 configuration, which runs "
                         "only as a planned sweep block (--sweep n31 --block <id>)")
    if not args.sweep:
        return
    try:
        plan = load_plan(args.sweep)
        plan.decisions(proposal=False)
    except PlanError as exc:
        raise SystemExit(f"refusing a measured sweep run: {exc}") from None
    if plan.engine != args.engine:
        raise SystemExit(f"refusing a measured sweep run: plan {plan.sweep_id} runs engine {plan.engine}, not "
                         f"{args.engine}")
    unfilled = (n41_prereg_unfilled if plan.amendment == 3 else n31_prereg_unfilled)(args.repo_root)
    if unfilled:
        raise SystemExit(f"refusing a measured sweep run: the {plan.label} prereg is not filled "
                         f"({'; '.join(unfilled)})")
    heading = AMENDMENTS[plan.amendment]
    prereg = (args.repo_root / "docs" / "prereg.md").read_text(encoding="utf-8")
    sha = hashlib.sha256(prereg_through(prereg, heading).encode("utf-8")).hexdigest()
    if sha != plan.raw["prereg_sha256"]:
        raise SystemExit(f"refusing a measured sweep run: docs/prereg.md through amendment {plan.amendment} has "
                         f"sha256 {sha[:12]}..., not the plan's prereg_sha256 {str(plan.raw['prereg_sha256'])[:12]}...")
    differs = prereg_drift(plan, amendment_slots(prereg, heading) or {})
    if differs:
        raise SystemExit(f"refusing a measured sweep run: the plan's decisions are not the prereg's: {'; '.join(differs)}")
    drift = check_bench_against_block(args, plan, args.block)
    if drift:
        raise SystemExit(f"refusing a measured sweep run: the bench differs from its block: {'; '.join(drift)}")


def _write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _bench(args: argparse.Namespace) -> list[str]:
    session_start = time.monotonic()
    simulated = args.engine == "mock"
    if not simulated:
        unfilled = prereg_unfilled(args.repo_root)
        if unfilled:
            raise SystemExit(f"refusing a measured run: prereg is not filled ({', '.join(unfilled)}). "
                             "Commit the owner's thresholds in docs/prereg.md first.")
    _refuse_bad_bench_args(args)
    if not simulated:
        _refuse_unplanned_measured(args)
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
    try:
        info = gpu.detect_gpu(args.tp)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    reader = gpu.default_reader(list(info.indices) if info and info.indices else None)
    gpu_name, gpu_count = (info.name, info.count) if info else ("none", 0)
    driver, cuda = (info.driver, info.cuda) if info else ("n/a", "n/a")
    gpu_index = ",".join(map(str, info.indices)) if info and info.indices else None
    host_gpus = info.host_count if info and info.host_count else (gpu_count if info else 0)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    sha = _git_sha(args.repo_root)
    spec = EngineSpec(args.engine, args.model, precision=args.precision, tp_size=args.tp, port=args.port,
                      prefix_cache=args.prefix_cache, extra_args=list(args.engine_arg), revision=args.revision,
                      max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                      speculative_config=json.loads(args.speculative_config) if args.speculative_config else None)
    log_path = args.results / "logs" / f"{stamp}-{args.engine}.log"
    record_path = log_path.with_suffix(".json")
    record: dict = {}

    def spawned(pgid: int) -> None:
        # Written before the health wait: a budget kill during a slow model load can still find the engine.
        record.update(engine_pgid=pgid, engine_stopped=False)
        _write_record(record_path, record)

    server = EngineServer(spec, log_path=log_path, health_timeout_s=args.health_timeout_s,
                          mock_config=MockConfig(ttft_ms=args.mock_ttft_ms, itl_ms=args.mock_itl_ms,
                                                 fail_every=args.mock_fail_every, die_after=args.mock_die_after),
                          on_spawn=spawned)
    deadline = session_start + args.deadline_s if args.deadline_s is not None else None
    stop = StopRule(max_consecutive_failures=args.max_consecutive_failures, deadline=deadline, alive=server.alive)
    scored = [(rep, conc) for rep in range(repeats) for conc in levels]
    # D-8: a level's warm-up pass runs just before its first timed repeat; the timed order is unchanged.
    planned = [step for rep, conc in scored
               for step in ([(WARMUP_REPEAT, conc)] if args.warmup_pass and rep == 0 else []) + [(rep, conc)]]
    record.update({"engine_command": list(server.command), "engine_pgid": None, "engine_stopped": None,
                   "stop_reason": None, "deadline_s": args.deadline_s,
                   "max_consecutive_failures": args.max_consecutive_failures, "planned_runs": len(scored),
                   "run_ids": [], "planned_warmup_runs": len(planned) - len(scored), "warmup_run_ids": [],
                   "started_at": datetime.now(UTC).isoformat(timespec="seconds"), "finished_at": None,
                   "sweep": args.sweep, "block": args.block})
    _write_record(record_path, record)
    run_ids: list[str] = record["run_ids"]
    warmup_ids: list[str] = record["warmup_run_ids"]

    def terminated(signum, frame) -> None:
        raise SystemExit(SIGTERM_REASON)

    # The notebook's step budget sends SIGTERM first: stop the engine (its own process group) before exiting.
    previous = signal.signal(signal.SIGTERM, terminated)
    try:
        try:
            base_url = server.start()
        except EngineError as exc:
            record["stop_reason"] = f"engine failed to start: {str(exc).splitlines()[0]}"
            raise SystemExit(f"engine failed to start: {exc}") from None
        record["engine_command"] = list(server.command)
        print(f"{args.engine} {server.version} healthy at {base_url}; GPU: {gpu_name} x{gpu_count} "
              f"(index {gpu_index}, {host_gpus} on the host)", flush=True)
        for rep, conc in planned:
            if not server.alive():
                stop.reason = stop.reason or f"engine process exited (code {server.exit_code()}) before the next run"
            if stop.check():
                break
            run = _bench_run(args, server, wl, cell, prompts, warmup, conc, rep, stamp, sha, api_key, stop, reader,
                             gpu_name, gpu_count, gpu_index, host_gpus, driver, cuda, simulated)
            (warmup_ids if rep == WARMUP_REPEAT else run_ids).append(run)
            if stop.reason:
                break
        record["stop_reason"] = stop.reason or "completed"
    except BaseException as exc:
        sigterm = isinstance(exc, SystemExit) and exc.code == SIGTERM_REASON
        record["stop_reason"] = record["stop_reason"] or (SIGTERM_REASON if sigterm else "interrupted")
        raise
    finally:
        server.stop()
        signal.signal(signal.SIGTERM, previous)
        record["engine_stopped"] = not server.alive()
        record["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        _write_record(record_path, record)
    if record["stop_reason"] != "completed":
        raise SystemExit(f"bench stopped early ({record['stop_reason']}) after {len(run_ids)} of {len(scored)} runs; "
                         f"see {record_path}")
    return run_ids


def _bench_run(args, server, wl, cell, prompts, warmup, conc, rep, stamp, sha, api_key, stop, reader, gpu_name,
               gpu_count, gpu_index, host_gpus, driver, cuda, simulated) -> str:
    """One run: GPU sampling around warm-up and measured requests, then run.json, requests and GPU rows. With rep -1
    it is a level's warm-up pass (D-8): the same configuration, requests and prompts, written under warmup/ with
    warmup_pass true, never scored. It shares its level's config_hash, which covers neither repeat nor warmup_pass."""
    warmup_pass = rep == WARMUP_REPEAT
    spec = server.spec
    run = {"project": args.project, "git_sha": sha, "provider": args.provider, "gpu_name": gpu_name,
           "gpu_count": gpu_count, "driver": driver, "cuda": cuda, "engine": args.engine,
           "engine_version": server.version, "model": args.model, "model_revision": spec.revision,
           "precision": args.precision, "tp_size": args.tp, "prefix_cache": args.prefix_cache,
           "prefix_cache_flag": prefix_cache_flag(server.command), "spec_decode": args.spec_decode,
           "speculative_config": spec.speculative_json(),
           "generation_config": spec.recorded_generation_config(), "max_model_len": spec.max_model_len,
           "gpu_memory_utilization": spec.gpu_memory_utilization,
           "engine_extra_args": json.dumps(list(spec.extra_args)), "workload_id": wl.workload_id,
           "workload_version": wl.version, "cell": cell.name, "mode": "closed", "concurrency": conc,
           "arrival_rate_rps": None, "requests": len(prompts), "warmup_requests": len(warmup), "seed": wl.seed,
           "api": args.api, "sampling": loadgen.sampling_json(), "gpu_index": gpu_index, "host_gpu_count": host_gpus,
           "repeat": rep, "simulated": simulated}
    if warmup_pass:
        run["warmup_pass"] = True
    h = config_hash(hashed_config(run))
    run_id = f"{stamp}-{args.engine}-{cell.name}-c{conc}-{'warmup' if warmup_pass else f'r{rep}'}-{h[:8]}"
    started = datetime.now(UTC).isoformat(timespec="seconds")
    sampler = gpu.GpuSampler(reader, args.gpu_interval_s) if reader else None
    if sampler:
        sampler.start()
    try:
        out = asyncio.run(closed_loop(server.base_url, args.model, prompts, conc, cell.output_tokens, run_id,
                                      api=args.api, timeout_s=args.timeout_s, api_key=api_key, warmup=warmup,
                                      stop=stop))
    finally:
        samples = sampler.stop() if sampler else []
    run.update(run_id=run_id, started_at=started, config_hash=h, warmup_failed=out.warmup_failed,
               stop_reason=out.stop_reason or "completed", measured_t0_unix=out.t0_unix,
               sampler_t0_unix=sampler.t0_unix if sampler else None,
               measured_offset_s=(out.t0_perf - sampler.t0_perf) if sampler else None,
               gpu_sampler_error=(sampler.last_error or None) if sampler else None,
               gpu_sampler_failures=sampler.failures if sampler else None)
    write_raw(args.results, run, out.records, [{"run_id": run_id, **row} for row in samples])
    ok = sum(r.ok for r in out.records)
    note = f"; sampler error: {sampler.last_error}" if sampler and sampler.last_error else ""
    warm_note = f"; {out.warmup_failed} of {out.warmup_sent} warm-up failed" if out.warmup_failed else ""
    stop_note = f"; STOPPED: {out.stop_reason}" if out.stop_reason else ""
    print(f"{'warm-up pass (not scored) ' if warmup_pass else ''}{run_id}: {ok}/{len(out.records)} ok, {len(samples)} GPU samples{' (simulated)' if simulated else ''}"
          f"{warm_note}{note}{stop_note}", flush=True)
    return run_id


def _sweep_budget(plan, args: argparse.Namespace) -> int:
    """The owner's Kaggle hours across sessions (N3.1 OD-10, N4.1 OD-11): landed session_hours plus the next
    session's worst case. Kaggle's own quota is checked by hand before each session (the D-14 rule)."""
    from . import sweep, sweep_notebook

    _, _, ss, _ = sweep.plan_sessions(plan, args.repo_root, False)
    match = [s for s in ss if s.id == args.session]
    if not match:
        raise SystemExit(f"--session {args.session!r} is not one of {[s.id for s in ss]}")
    limit = float(plan.decisions(proposal=False)["kaggle_hours"]["max_h"])
    used, landed, problems = 0.0, [], []
    for s in ss:
        path = args.repo_root / "results" / f"{plan.sweep_id}-{s.id}" / "session.json"
        if not path.is_file():
            continue
        hours = json.loads(path.read_text(encoding="utf-8")).get("session_hours")
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or hours < 0:
            problems.append(f"results/{plan.sweep_id}-{s.id}/session.json has no session_hours")
            continue
        used += float(hours)
        landed.append(s.id)
    worst = sweep_notebook.worst_case_h(plan, match[0])
    od = plan.owner_keys["kaggle_hours"]
    running = [r for r in args.running.split(",") if r.strip()]
    by_id = {s.id: s for s in ss}
    bad = [r for r in running if r not in by_id]
    if bad:
        raise SystemExit(f"--running {bad} is not one of {list(by_id)}")
    others = 0.0
    for r in running:
        if r in landed:
            problems.append(f"--running {r} has already landed (its hours are counted as landed)")
            continue
        w = sweep_notebook.worst_case_h(plan, by_id[r])
        others += w
        print(f"running {r} worst case {w:.2f} h (counted until it lands)")
    safety = float(plan.raw["estimate"]["safety_factor"])
    print(f"{used:.2f} h landed ({', '.join(landed) or 'none'}); {args.session} worst case {worst:.2f} h, estimate "
          f"{match[0].estimate_h:.2f} h (safety included), expected {match[0].estimate_h / safety:.2f} h; total "
          f"{used + others + worst:.2f} h of {limit:g} h ({od})")
    if plan.engine == "sglang":
        print(f"also by hand (the D-14 rule): `kaggle quota` must show at least {worst + 0.5:.2f} h left after the "
              "worst-case remainder of every session still running, in any repo")
    if args.session in landed:
        problems.append(f"{args.session} has already landed")
    if problems:
        print("STOP: " + "; ".join(problems))
        return 1
    if used + others + worst > limit:
        print(f"STOP: ask the owner before running {args.session}: its worst case would pass the owner's {limit:g} h")
        return 1
    print(f"OK: {args.session} fits the owner's {limit:g} h even if every step uses its whole budget")
    return 0


def _sweep(args: argparse.Namespace) -> int:
    from . import sweep, sweep_notebook, sweep_report

    try:
        plan = sweep.load_plan(args.plan)
        if args.action == "plan":
            print(sweep.summary(plan, args.repo_root, args.proposal))
            return 0
        if args.action == "budget":
            return _sweep_budget(plan, args)
        if args.action == "prereg":
            open_ = [u for u in plan.unfilled() if not u.startswith("prereg_sha256")]   # the sha comes after
            if open_ and not args.proposal:
                raise sweep.PlanError(f"the {plan.label} plan has unfilled owner decisions: {', '.join(open_)}")
            slots = sweep.prereg_slots(plan, plan.raw["proposal" if args.proposal else "owner"])
            print("\n".join([AMENDMENTS[plan.amendment], "", *(f"- **{k}**: {v}" for k, v in slots.items())]))
            return 0
        if args.action == "manifest":
            _, _, ss, _ = sweep.plan_sessions(plan, args.repo_root, args.proposal)
            match = [s for s in ss if s.id == args.session]
            if not match:
                raise SystemExit(f"--session {args.session!r} is not one of {[s.id for s in ss]}")
            print(json.dumps(sweep_notebook.manifest_for(plan, match[0], args.proposal), indent=2, sort_keys=True))
            return 0
        if args.action == "notebooks":
            files = sweep_notebook.render_all(plan, args.repo_root, args.proposal)
            folder = args.repo_root / sweep_notebook.notebook_dir(plan)
            stale = sorted(p.name for p in folder.glob(f"{plan.sweep_id}_s[0-9]*") if p.is_file()
                           and p.relative_to(args.repo_root) not in {f for f in files}) if folder.is_dir() else []
            differ = [str(rel) for rel, text in files.items() if not (args.repo_root / rel).is_file()
                      or (args.repo_root / rel).read_text(encoding="utf-8") != text]
            if args.check:
                for what, names in (("differs from the plan", differ), ("is not a session of the plan", stale)):
                    for name in names:
                        print(f"{name} {what}")
                print("notebooks match the plan" if not (differ or stale) else "re-render: ibench sweep notebooks")
                return 1 if differ or stale else 0
            for name in stale:
                (folder / name).unlink()
            for rel, text in files.items():
                (args.repo_root / rel).parent.mkdir(parents=True, exist_ok=True)
                (args.repo_root / rel).write_text(text, encoding="utf-8")
            print(f"wrote {len(files)} files to {folder} ({len(files) // 2} sessions); removed {len(stale)}")
            return 0
        args.out = args.out or Path("results") / f"{plan.sweep_id}-report"
        rep = sweep_report.write(args.repo_root, plan, args.repo_root / args.out, args.proposal)
    except (sweep.PlanError, ValueError) as exc:
        raise SystemExit(f"sweep {args.action}: {exc}") from None
    print(f"{rep['planned_cells']} planned cells: " + ", ".join(f"{k} {v}" for k, v in rep["counts"].items())
          + f" -> {args.out}/report.md")
    return 0


def _start_check(args: argparse.Namespace) -> int:
    """One start of the N4.1 start check. Exits 0 whether or not the engine started: that is the check's answer, in
    start.json. Exits non-zero only when the start cannot be checked (unknown start, already checked)."""
    from . import n41_check

    if args.link_libcuda is not None:
        rec = n41_check.link_libcuda(args.link_libcuda)
        out = args.record or Path(n41_check.RESULTS) / "libcuda.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        if rec["found"] is None:
            print(f"no libcuda.so.1 in {', '.join(rec['checked']) or 'ldconfig -p'}: the engines' JIT links would fail "
                  f"(L-18) -> {out}")
            return 1
        print(f"linked {rec['link']} -> {rec['found']} ({rec['real_path']}) -> {out}")
        return 0
    if not args.start:
        raise SystemExit("start-check needs --start or --link-libcuda")
    try:
        rec = n41_check.run_start(args.start, args.results or Path(n41_check.RESULTS),
                                  health_timeout_s=n41_check.HEALTH_TIMEOUT_S)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if rec["started"]:
        print(f"{rec['start']}: started, {rec['requests_ok']} of {len(rec['requests'])} requests ok "
              f"(exit {rec['engine_exit_code']} after stop)")
    else:
        lines = (rec["start_error"] or "").splitlines() or [""]
        why = next((ln for ln in lines if any(w in ln for w in ("cannot find", "Error", "error"))), lines[0])
        print(f"{rec['start']}: did not start (exit {rec['engine_exit_code']}): {why[:300]}")
    return 0


def _n41(args: argparse.Namespace) -> int:
    from . import n41_check, n41_check_notebook

    files = n41_check_notebook.files()
    folder = args.repo_root / n41_check_notebook.NOTEBOOK_DIR
    stale = sorted(p.name for p in folder.glob("n41_start_check*") if p.is_file()
                   and p.relative_to(args.repo_root) not in files) if folder.is_dir() else []
    differ = [rel.name for rel, text in files.items() if not (args.repo_root / rel).is_file()
              or (args.repo_root / rel).read_text(encoding="utf-8") != text]
    if args.check:
        for what, names in (("differs from what ibench.n41_check renders", differ), ("is not the start check's", stale)):
            for name in names:
                print(f"{name} {what}")
        print(f"start-check notebook matches (worst case {n41_check.worst_case_h():.2f} GPU hours)"
              if not (differ or stale) else "re-render: ibench n41 notebook")
        return 1 if differ or stale else 0
    for name in stale:
        (folder / name).unlink()
    for rel, text in files.items():
        (args.repo_root / rel).parent.mkdir(parents=True, exist_ok=True)
        (args.repo_root / rel).write_text(text, encoding="utf-8")
    print(f"wrote {', '.join(str(r) for r in files)}; worst case {n41_check.worst_case_h():.2f} GPU hours")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["quality"]:                 # its own parser (N5.1), options and -h included
        from . import quality_cli

        return quality_cli.main(argv[1:])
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
        res = land(args.zip, args.repo_root, apply=not args.check_only, failed_step=args.failed_step, tag=args.tag,
                   sha=args.sha, dest=args.dest)
        print(render(res))
        return 1 if res.problems else 0
    if args.cmd == "sweep":
        return _sweep(args)
    if args.cmd == "land-sweep":
        from . import sweep, sweep_land

        try:
            plan = sweep.load_plan(args.plan)
        except sweep.PlanError as exc:
            raise SystemExit(str(exc)) from None
        res = sweep_land.land_sweep(args.zip, args.repo_root, args.session, plan=plan, apply=not args.check_only,
                                    tag=args.tag, sha=args.sha)
        print(sweep_land.render(res))
        return 1 if res.problems else 0
    if args.cmd == "start-check":
        return _start_check(args)
    if args.cmd == "n41":
        return _n41(args)
    if args.cmd == "spread":
        report = spread_report(args.results, threshold_pct=args.threshold_pct,
                               expect_concurrency=args.expect_concurrency, min_repeats=args.min_repeats)
        for h, c in report["configs"].items():
            verdict = {True: "PASS", False: "FAIL", None: "not judged"}[c["pass"]]
            print(f"{h[:8]} {c['engine']} c{c['concurrency']} x{c['repeats']} ({c['valid_repeats']} valid): spread "
                  f"tokens/s {c['spread_tokens_per_s_pct']}%, TTFT {c['spread_ttft_pct']}% -> {verdict}")
        missing = f", missing levels {report['missing_concurrency']}" if report["missing_concurrency"] else ""
        print(f"spread threshold {report['threshold_pct']:g}%: {'all pass' if report['all_pass'] else 'FAIL'} "
              f"({report['judged']} judged, {report['unjudged']} unjudged{missing}) -> {args.results / 'spread.json'}")
        return 0
    manifest = build(args.results)
    print(f"built schema v{SCHEMA_VERSION}: {len(manifest['runs'])} runs "
          f"({len(manifest['simulated_runs'])} simulated) → {args.results / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
