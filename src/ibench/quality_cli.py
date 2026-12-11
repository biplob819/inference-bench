"""`ibench quality ...`: N5.1's commands (run, score, budget, prereg, notebooks, land, report).

`run` is the measured quality run of one configuration: refused unless the plan and the prereg allow it
(`ibench.n51.refusal`), then vLLM with N3.1's settings, every question through EvalKit's adapter, one record per
question written as it completes, the run record and the engine log. Nothing in this module commits or pushes.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from . import __version__, gpu, n51, quality
from .server import EngineServer, EngineSpec, engine_command, prefix_cache_flag

RUN_KEYS = ("eval_id", "session_id", "config_id", "role", "model", "model_revision", "precision", "tp", "passes",
            "engine", "engine_version", "engine_command", "generation_config", "prefix_cache_flag", "max_model_len",
            "gpu_memory_utilization", "gpu_name", "gpu_count", "host_gpu_count", "gpu_index", "driver", "cuda", "task",
            "eval_set", "dataset_sha256", "evalkit_version", "template_sha256", "questions", "seed",
            "case_ids_sha256", "sampling", "max_tokens", "structured_output", "concurrency", "prereg_sha256",
            "git_sha", "ibench_version", "simulated", "started_at", "finished_at", "stop_reason", "pass_records")


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_sha(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10,
                             check=False)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def _write(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def records_name(pass_no: int) -> str:
    return f"records-p{pass_no}.jsonl"


# ---------------------------------------------------------------- run

def run(args: argparse.Namespace) -> int:
    repo = args.repo_root
    try:
        plan = n51.load_plan(args.plan)
    except n51.PlanError as exc:
        raise SystemExit(str(exc)) from None
    problems = n51.refusal(plan, repo, args.session, args.config)
    if problems:
        raise SystemExit("refusing a measured quality run:\n  " + "\n  ".join(problems))
    d = n51.decisions(plan, "owner")
    cfg = next(c for c in n51.session_configs(plan, d, args.session) if c.id == args.config)
    eng = plan.raw["engine"]
    s = n51.settings(d)
    settings = quality.Settings(sampling=s.sampling, max_tokens=s.max_tokens, structured_output=s.structured_output,
                                concurrency=s.concurrency, timeout_s=float(eng["timeout_s"]))
    quality.check_evalkit()
    cases = quality.select(quality.load_cases(), d["questions"]["n"], d["questions"]["seed"])
    out = repo / args.results / cfg.id
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds a run; a quality run never writes over one")
    info = gpu.detect_gpu(use=cfg.tp)
    if info is None or info.count < cfg.tp:
        raise SystemExit(f"{cfg.id} needs {cfg.tp} GPU(s); nvidia-smi shows {info.count if info else 0}")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    record_path = out / "logs" / "engine.json"
    spec = EngineSpec("vllm", cfg.model, cfg.precision, cfg.tp, port=0, prefix_cache=bool(eng["prefix_cache"]),
                      revision=cfg.revision, max_model_len=int(eng["max_model_len"]),
                      gpu_memory_utilization=float(eng["gpu_memory_utilization"]),
                      generation_config=str(eng["generation_config"]))
    ek = plan.raw["evalkit"]
    rec = {"eval_id": plan.eval_id, "session_id": args.session, "config_id": cfg.id, "role": cfg.role,
           "model": cfg.model, "model_revision": cfg.revision, "precision": cfg.precision, "tp": cfg.tp,
           "passes": cfg.passes, "engine": "vllm", "engine_version": None, "engine_command": None,
           "generation_config": spec.recorded_generation_config(), "prefix_cache_flag": None,
           "max_model_len": spec.max_model_len, "gpu_memory_utilization": spec.gpu_memory_utilization,
           "gpu_name": info.name, "gpu_count": cfg.tp, "host_gpu_count": info.host_count,
           "gpu_index": list(info.indices[:cfg.tp]), "driver": info.driver, "cuda": info.cuda, "task": ek["task"],
           "eval_set": ek["eval_set"], "dataset_sha256": quality.DATASET_SHA256, "evalkit_version": quality.EVALKIT_VERSION,
           "template_sha256": quality.template_sha256(), "questions": len(cases), "seed": d["questions"]["seed"],
           "case_ids_sha256": quality.case_ids_sha256(cases), "sampling": dict(settings.sampling),
           "max_tokens": settings.max_tokens, "structured_output": settings.structured_output,
           "concurrency": settings.concurrency, "prereg_sha256": plan.raw["prereg_sha256"], "git_sha": _git_sha(repo),
           "ibench_version": __version__, "simulated": False, "started_at": _now(), "finished_at": None,
           "stop_reason": "running", "pass_records": []}
    _write(out / "run.json", rec)
    engine_rec = {"config_id": cfg.id, "engine_pgid": None, "engine_stopped": False, "engine_command": None}

    def on_spawn(pgid: int) -> None:
        engine_rec["engine_pgid"] = pgid
        _write(record_path, engine_rec)

    stop: dict[str, str | None] = {"reason": None}
    deadline = time.monotonic() + float(args.deadline_s)

    def on_term(_sig, _frame):
        stop["reason"] = "terminated by SIGTERM (step budget)"

    old_term = signal.signal(signal.SIGTERM, on_term)
    server = EngineServer(spec, out / "engine.log", health_timeout_s=float(eng["health_timeout_s"]), on_spawn=on_spawn)
    command = engine_command(spec)              # what ibench launches (spec.port is set by now)
    engine_rec["engine_command"] = command
    rec["engine_command"] = command
    rec["prefix_cache_flag"] = prefix_cache_flag(command)
    try:
        try:
            base_url = server.start()
        except Exception as exc:  # noqa: BLE001 - recorded, then the step fails
            rec.update(stop_reason=f"engine did not start: {str(exc)[:300]}", finished_at=_now())
            _write(out / "run.json", rec)
            return 3
        rec["engine_version"] = server.version

        def should_stop() -> str | None:
            if stop["reason"] is None and time.monotonic() > deadline:
                stop["reason"] = f"deadline ({args.deadline_s} s)"
            if stop["reason"] is None and not server.alive():
                stop["reason"] = f"engine exited ({server.exit_code()})"
            return stop["reason"]

        for k in range(cfg.passes):
            path = out / records_name(k)
            started = _now()
            with path.open("w", encoding="utf-8") as fh:
                def keep(r: dict, fh=fh) -> None:
                    fh.write(json.dumps(r, sort_keys=True) + "\n")
                    fh.flush()

                records = asyncio.run(quality.evaluate(cases, f"{base_url}/v1", cfg.model, settings, pass_no=k,
                                                       should_stop=should_stop, on_record=keep))
            rec["pass_records"].append({"pass": k, "file": path.name, "records": len(records), "started_at": started,
                                        "finished_at": _now(), "stop_reason": stop["reason"] or "completed"})
            _write(out / "run.json", rec)
            if stop["reason"]:
                break
    finally:
        server.stop()
        engine_rec["engine_stopped"] = True
        _write(record_path, engine_rec)
        signal.signal(signal.SIGTERM, old_term)
    rec.update(stop_reason=stop["reason"] or "completed", finished_at=_now())
    _write(out / "run.json", rec)
    done = sum(p["records"] for p in rec["pass_records"])
    print(f"{cfg.id}: {done} records over {len(rec['pass_records'])} pass(es), {rec['stop_reason']} -> {out}")
    return 0 if rec["stop_reason"] == "completed" else 3


# ---------------------------------------------------------------- score

def read_records(path: Path) -> list[dict]:
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        except ValueError as exc:
            raise quality.QualityError(f"{path.name} line {i}: not JSON ({exc})") from None
        if not isinstance(r, dict):
            raise quality.QualityError(f"{path.name} line {i}: not an object")
        out.append(r)
    return out


def score_config(folder: Path, cases: list) -> dict:
    """Every pass of one configuration's folder scored (quality.score), with its run's stop reason; a pass whose
    records do not cover the questions is scored as None with the reason."""
    run_rec = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    passes = []
    for p in range(int(run_rec["passes"])):
        path = folder / records_name(p)
        if not path.is_file():
            passes.append({"pass": p, "score": None, "reason": "no records"})
            continue
        try:
            passes.append({"pass": p, "score": quality.score(read_records(path), cases), "reason": None})
        except quality.QualityError as exc:
            passes.append({"pass": p, "score": None, "reason": str(exc)[:300]})
    return {"config_id": run_rec["config_id"], "stop_reason": run_rec["stop_reason"], "passes": passes}


def score_session(repo: Path, plan: n51.Plan, d: dict, sid: str, results: Path) -> dict:
    cases = quality.select(quality.load_cases(), d["questions"]["n"], d["questions"]["seed"])
    out = {"eval_id": plan.eval_id, "session_id": sid, "configs": {}}
    for c in n51.session_configs(plan, d, sid):
        folder = repo / results / c.id
        if not (folder / "run.json").is_file():
            out["configs"][c.id] = {"config_id": c.id, "stop_reason": None, "passes": [], "missing": True}
            continue
        out["configs"][c.id] = score_config(folder, cases)
    return out


def score(args: argparse.Namespace) -> int:
    plan = n51.load_plan(args.plan)
    d = n51.decisions(plan, "owner")
    out = score_session(args.repo_root, plan, d, args.session, args.results)
    _write(args.repo_root / args.results / "scores.json", out)
    for cid, c in out["configs"].items():
        first = (c["passes"] or [{}])[0].get("score")
        print(cid, "missing" if c.get("missing") else
              (f"{first['score']:.1f} [{first['ci_low']:.1f}, {first['ci_high']:.1f}]" if first else "no score"),
              c.get("stop_reason"))
    return 0


# ---------------------------------------------------------------- budget, prereg

def landed_hours(repo: Path, eval_id: str) -> dict[str, float]:
    out = {}
    for sj in sorted(repo.glob(f"results/{eval_id}-s*/session.json")):
        hours = json.loads(sj.read_text(encoding="utf-8")).get("session_hours")
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or hours < 0:
            raise SystemExit(f"{sj}: session_hours is not a number of hours")
        out[sj.parent.name.split("-", 1)[1]] = float(hours)
    return out


def budget(args: argparse.Namespace) -> int:
    plan = n51.load_plan(args.plan)
    d = n51.decisions(plan, args.source)
    order = d["kaggle"]["order"]
    for sid in order:
        e = n51.estimate(plan, d, args.repo_root, sid)
        print(f"{sid}: {len(e['configs'])} configurations, expected {e['expected_h']:.2f} h, worst case "
              f"{e['worst_case_h']:.2f} h ({', '.join(r['config'] for r in e['configs'])})")
    if not args.session:
        return 0
    landed = landed_hours(args.repo_root, plan.eval_id)
    if args.session in landed:
        raise SystemExit(f"session {args.session} has landed already ({landed[args.session]} h)")
    worst = {s: n51.estimate(plan, d, args.repo_root, s)["worst_case_h"] for s in order}
    running = sum(worst[s] for s in args.running or [])
    used = sum(landed.values())
    limit = float(d["kaggle"]["max_h"])
    print(f"landed {used:.2f} h + running worst {running:.2f} h + {args.session} worst {worst[args.session]:.2f} h "
          f"against {limit:.2f} h (OD-11); check `kaggle quota` covers {worst[args.session] + 0.5:.2f} h")
    if round(used + running + worst[args.session], 3) > limit:      # hours to the plan's precision, not float noise
        print("REFUSE: stop and ask the owner before running")
        return 1
    return 0


def prereg_cmd(args: argparse.Namespace) -> int:
    from . import prereg

    plan = n51.load_plan(args.plan)
    if args.draft:
        path = args.repo_root / prereg.N51_DRAFT
        path.write_text(n51.draft_text(plan), encoding="utf-8")
        print(f"wrote {path}")
        return 0
    d = n51.decisions(plan, "owner")
    path = args.repo_root / "docs" / "prereg.md"
    text = path.read_text(encoding="utf-8")
    if prereg.N51_AMENDMENT in text:
        raise SystemExit("docs/prereg.md already has the N5.1 amendment")
    text = text.rstrip("\n") + "\n\n" + n51.amendment_text(plan, d)
    import hashlib

    sha = hashlib.sha256(prereg.prereg_through(text, prereg.N51_AMENDMENT).encode("utf-8")).hexdigest()
    if args.append:
        path.write_text(text, encoding="utf-8")
        print(f"appended the N5.1 amendment to {path}; pin it in the plan: prereg_sha256: {sha}")
    else:
        print(n51.amendment_text(plan, d))
        print(f"(not written; --append writes it; its pin would be {sha})")
    return 0


# ---------------------------------------------------------------- the command line

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ibench quality", description="N5.1: quality next to speed (EvalKit)")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one configuration's measured quality run (refused unless the plan allows it)")
    r.add_argument("--plan", default="n51")
    r.add_argument("--session", required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--results", type=Path, required=True, help="the session folder, e.g. results/n51-s1")
    r.add_argument("--deadline-s", type=float, required=True, help="no new request after this many seconds")
    r.add_argument("--repo-root", type=Path, default=Path("."))
    s = sub.add_parser("score", help="score every configuration of a session folder with EvalKit")
    s.add_argument("--plan", default="n51")
    s.add_argument("--session", required=True)
    s.add_argument("--results", type=Path, required=True)
    s.add_argument("--repo-root", type=Path, default=Path("."))
    b = sub.add_parser("budget", help="expected and worst-case hours per session; with --session, the OD-11 check")
    b.add_argument("--plan", default="n51")
    b.add_argument("--source", choices=("owner", "proposal"), default="owner")
    b.add_argument("--session")
    b.add_argument("--running", nargs="*", help="sessions still running (their worst cases count)")
    b.add_argument("--repo-root", type=Path, default=Path("."))
    pr = sub.add_parser("prereg", help="the N5.1 amendment: --draft (every slot OWNER TO SET) or from the owner")
    pr.add_argument("--plan", default="n51")
    pr.add_argument("--draft", action="store_true")
    pr.add_argument("--append", action="store_true", help="append it to docs/prereg.md (owner's answers only)")
    pr.add_argument("--repo-root", type=Path, default=Path("."))
    nb = sub.add_parser("notebooks", help="render the session notebooks (owner's answers, or --source proposal)")
    nb.add_argument("--plan", default="n51")
    nb.add_argument("--source", choices=("owner", "proposal"), default="owner")
    nb.add_argument("--check", action="store_true", help="fail if the committed notebooks differ; write nothing")
    nb.add_argument("--repo-root", type=Path, default=Path("."))
    ld = sub.add_parser("land", help="validate one session's zip and copy it into results/n51-<session>/")
    ld.add_argument("zip", type=Path)
    ld.add_argument("--session", required=True)
    ld.add_argument("--plan", default="n51")
    ld.add_argument("--check-only", action="store_true")
    ld.add_argument("--tag", help="the tag the notebook cloned; default: the plan's tag")
    ld.add_argument("--sha", help="the commit the runs must report (40 hex); default: the tag's commit here")
    ld.add_argument("--repo-root", type=Path, default=Path("."))
    rp = sub.add_parser("report", help="quality next to N3.1's speed, from every landed session")
    rp.add_argument("--plan", default="n51")
    rp.add_argument("--repo-root", type=Path, default=Path("."))
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.cmd == "run":
            return run(args)
        if args.cmd == "score":
            return score(args)
        if args.cmd == "budget":
            return budget(args)
        if args.cmd == "prereg":
            return prereg_cmd(args)
        if args.cmd == "notebooks":
            from . import n51_notebook

            return n51_notebook.command(args)
        if args.cmd == "land":
            from . import n51_land

            res = n51_land.land(args.zip, args.repo_root, args.session, plan=n51.load_plan(args.plan),
                                apply=not args.check_only, tag=args.tag, sha=args.sha)
            print(n51_land.render(res))
            return 1 if res.problems else 0
        from . import n51_report

        return n51_report.command(args)
    except (n51.PlanError, quality.QualityError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    sys.exit(main())
