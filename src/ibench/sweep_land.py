"""`ibench land-sweep`: land one N3.1 Kaggle session's zip into results/n31-<session>/, or say every reason it cannot.

`ibench land`'s rules, applied per block: the zip is untrusted (inspected, then extracted by land's own loop, only
parsed as data), every block is checked against its own contract (the commit of the plan's tag, model, revision,
precision and kernel, tensor parallel size and GPUs used, prefix cache, speculative config, run shape, neutral sampling,
the bench record, the engine log), its tables and spread are recomputed from its raw runs, a run folder its bench record
does not list is refused, and a run id already anywhere under results/ is never overwritten. The L-15 rule: anything in
the zip outside this session's blocks must be a byte-identical copy of a committed one and is set aside, never landed.
A block that failed, was skipped, or stopped early lands as partial, labelled; a missing block is reported. The tool
never commits, edits the catalog or the compute log, or pushes.

N4.1 lands with the same code into results/n41-<session>/: the plan's engine sets the session record's engine keys,
each block's contract (SGLang's command, run fields and `server_args=` line, ibench.land) and the row's wording.
"""
from __future__ import annotations

import dataclasses
import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import land, sweep, sweep_notebook
from .land import Contract, LandResult, Limits, _is_num, _load_json
from .server import PRECISION_QUANTIZATION, SGLANG_PRECISION_ARGS

SWEEP_TOP = ("session.json", "pip-freeze.txt", "sweep-manifest.json")
_SEG = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"
_RID = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
_INNER = (rf"(?:(?:manifest|spread|session|partial)\.json|pip-freeze\.txt|NOTE\.md|{re.escape(land.MIXED_SPREAD)}"
          rf"|tidy/(?:runs|requests|gpu_samples)\.parquet|logs/{_SEG}\.(?:log|json)"
          rf"|(?:raw|warmup)/{_RID}/(?:run\.json|requests\.jsonl|gpu\.jsonl))")
FILE_RE = re.compile(rf"^results/(?:(?:session|sweep-manifest)\.json|pip-freeze\.txt|(?:{_SEG}/){{0,2}}{_INNER})$")
DIR_RE = re.compile(rf"^results/(?:{_SEG}/){{0,4}}$")
LAYOUT = ("results/ with session.json, sweep-manifest.json, pip-freeze.txt and one folder per block holding raw/, "
          "warmup/, tidy/, logs/, manifest.json and spread.json")
SESSION_STR_KEYS = ("provider", "sweep_id", "session_id", "tag", "commit", "vllm_spec", "kernel_python", "vllm",
                    "torch", "torch_cuda", "venv_python", "prereg_sha256", "cuda_device_order", "started_at",
                    "finished_at")
SESSION_STR_KEYS_SGLANG = tuple({"vllm_spec": "sglang_spec", "vllm": "sglang"}.get(k, k) for k in SESSION_STR_KEYS)
SESSION_NUM_KEYS = ("driver_cuda", "session_hours")
SGLANG_QUANTIZATION = {k: (v[v.index("--quantization") + 1] if "--quantization" in v else None)
                       for k, v in SGLANG_PRECISION_ARGS.items()}


def session_str_keys(plan: sweep.Plan) -> tuple[str, ...]:
    return SESSION_STR_KEYS_SGLANG if plan.engine == "sglang" else SESSION_STR_KEYS


def dest_for(plan: sweep.Plan, session_id: str) -> str:
    return f"results/{plan.sweep_id}-{session_id}"
SESSION_NULLABLE_KEYS = ("failed_step", "error", "error_tail")
BLOCK_KEYS = ("failed_step", "error", "error_tail", "skipped", "engine_command", "bench_stop_reason", "minutes",
              "exit")


@dataclass
class SweepLandResult:
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    session_id: str = ""
    dest: str = ""
    partial: bool = False
    landed: bool = False
    checked_only: bool = False
    blocks: dict[str, str] = field(default_factory=dict)        # block id -> landed | partial | missing
    spread_lines: dict[str, str] = field(default_factory=dict)
    run_ids: list[str] = field(default_factory=list)
    warmup_run_ids: list[str] = field(default_factory=list)
    carried: list[str] = field(default_factory=list)
    log_row: str = ""
    label: str = "N3.1"


def contract_for(block: dict, tag: str | None, sha: str | None, threshold_pct: float, plan: sweep.Plan) -> Contract:
    """The N2.1 landing contract, set to one block of the session manifest."""
    shape = plan.raw["run_shape"]
    quant = (SGLANG_QUANTIZATION if plan.engine == "sglang" else PRECISION_QUANTIZATION)[block["precision"]]
    return Contract(tag=tag, git_sha=sha, engine=plan.engine, model=block["model"], revision=block["revision"], gpus_used=block["tp"],
                    cuda_visible_devices=block["cuda_visible_devices"], max_model_len=int(shape["max_model_len"]),
                    gpu_memory_utilization=float(shape["gpu_memory_utilization"]), warmup=block["warmup"],
                    api=str(shape["api"]), workload_version=1, precision=block["precision"], cell=block["cell"],
                    concurrency=tuple(block["concurrency"]), repeats=block["repeats"], requests=block["requests"],
                    threshold_pct=threshold_pct, warmup_passes=1 if block["warmup_pass"] else 0,
                    label=f"{plan.label} {block['id']}", tp_size=block["tp"], prefix_cache=block["prefix_cache"],
                    spec_decode=block["spec_decode"], speculative_config=block["speculative_config"],
                    quantization=quant, require_v03=True)


def _expected_manifest(plan: sweep.Plan, repo: Path, session_id: str) -> dict | None:
    _, _, ss, _ = sweep.plan_sessions(plan, repo, proposal=False)
    match = [s for s in ss if s.id == session_id]
    return json.loads(json.dumps(sweep_notebook.manifest_for(plan, match[0], False))) if match else None


def _same(a: Path, b: Path) -> bool:
    if a.is_file() and b.is_file() and not b.is_symlink():
        return a.read_bytes() == b.read_bytes()
    if a.is_dir() and b.is_dir() and not b.is_symlink():
        return land._same_tree(a, b)
    return False


def _set_aside(repo: Path, root: Path, blocks: set[str], res: SweepLandResult) -> None:
    for e in sorted(root.iterdir()):
        if e.name in SWEEP_TOP or e.name in blocks:
            continue
        theirs = repo / "results" / e.name
        if _same(e, theirs):
            res.carried.append(e.name)
            shutil.rmtree(e) if e.is_dir() else e.unlink()
        else:
            res.problems.append(f"results/{e.name} in the zip is not a block of this session and not a byte-identical "
                                "copy of a committed results/ entry: refused (L-15)")


def _check_session(s: object, plan: sweep.Plan, manifest: dict, sha: str, res: SweepLandResult) -> dict | None:
    p = res.problems
    if not isinstance(s, dict):
        p.append("session.json: not a JSON object")
        return None
    gaps = res.warnings if s.get("failed_step") else p
    for key in session_str_keys(plan):
        if key not in s or s[key] is None:
            gaps.append(f"session.json: field {key} is {'missing' if key not in s else 'null'}")
        elif not isinstance(s[key], str) or not s[key].strip():
            p.append(f"session.json: {key} must be a non-empty string, got {s[key]!r}")
    for key in SESSION_NUM_KEYS:
        if key not in s or s[key] is None:
            gaps.append(f"session.json: field {key} is {'missing' if key not in s else 'null'}")
        elif not _is_num(s[key]) or s[key] < 0:
            p.append(f"session.json: {key} must be a finite number >= 0, got {s[key]!r}")
    for key in SESSION_NULLABLE_KEYS:
        if key not in s:
            p.append(f"session.json: field {key} is missing (the notebook writes it, null when nothing failed)")
    for key, want in (("provider", "kaggle"), ("sweep_id", plan.sweep_id), ("session_id", manifest["session_id"]),
                      ("tag", sweep.session_tag(plan, manifest["session_id"])), ("commit", sha), ("cuda_device_order", "PCI_BUS_ID"),
                      ("prereg_sha256", plan.raw["prereg_sha256"])):
        if isinstance(s.get(key), str) and s[key].strip() and s[key] != want:
            p.append(f"session.json: {key} is {s[key]!r}, want {want!r}")
    for key in ("started_at", "finished_at"):
        if isinstance(s.get(key), str) and s[key].strip():
            try:
                datetime.strptime(s[key], "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                p.append(f"session.json: {key} {s[key]!r} is not YYYY-MM-DDTHH:MM:SSZ")
    gpus = s.get("gpus")
    if not isinstance(gpus, list) or not all(isinstance(g, str) for g in gpus):
        gaps.append("session.json: gpus must be the list nvidia-smi gave")
    elif sum("T4" in g for g in gpus) < 2:
        gaps.append(f"session.json: gpus lists fewer than two T4s: {gpus}")
    blocks = s.get("blocks")
    ids = [b["id"] for b in manifest["blocks"]]
    if not isinstance(blocks, dict) or sorted(blocks) != sorted(ids):
        p.append(f"session.json: blocks must name exactly this session's blocks {ids}")
        return None
    for bid, info in blocks.items():
        if not isinstance(info, dict) or any(k not in info for k in BLOCK_KEYS):
            p.append(f"session.json: blocks.{bid} must have {list(BLOCK_KEYS)}")
            return None
    return s


def _listed_runs(block_root: Path, res: LandResult) -> None:
    """A run folder in a block that its bench record does not list is refused (no other session writes there)."""
    rec = land._peek_bench_record(block_root)
    if rec is None or not isinstance(rec.get("run_ids"), list):
        return
    listed = set(rec["run_ids"]) | set(rec.get("warmup_run_ids") or [])
    for folder in ("raw", "warmup"):
        base = block_root / folder
        for d in sorted(base.iterdir()) if base.is_dir() else []:
            if d.name not in listed:
                res.problems.append(f"{folder}/{d.name} is not a run of this block's bench record: refused (L-15)")


def _land_block(root: Path, block: dict, c: Contract, info: dict, session_failed: bool, work: Path,
                res: SweepLandResult) -> tuple[list[dict], list[dict]]:
    bid = block["id"]
    broot = root / bid
    why_not = info.get("failed_step") or info.get("skipped") or (session_failed and "the session's setup failed")
    if not broot.is_dir():
        if why_not:
            res.warnings.append(f"{bid}: not run ({why_not}); published as missing, never invented")
            res.blocks[bid] = "missing"
            res.partial = True
        else:
            res.problems.append(f"{bid}: no results/{bid}/ folder, and session.json says nothing failed or skipped")
        return [], []
    rec = land._peek_bench_record(broot)
    stop = rec.get("stop_reason") if rec else None
    stopped = isinstance(stop, str) and stop != "completed"
    partial = bool(why_not) or stopped
    br = LandResult(partial=partial, failed_step=str(why_not or (f"bench stopped early: {stop}" if stopped else "")))
    cut = (rec["run_ids"][-1], stop) if partial and stopped and rec and isinstance(rec.get("run_ids"), list) \
        and rec["run_ids"] and isinstance(rec["run_ids"][-1], str) else None
    _listed_runs(broot, br)
    runs, warmups = land._check_runs(broot, c, br, partial, cut)
    if not (broot / "logs").is_dir() or not any((broot / "logs").glob("*.log")):
        br.problems.append("logs/ has no engine log (*.log)")
    land._check_engine_log(broot, c, br)
    land._check_bench_record(broot, c, runs, info, br, warmups)
    if isinstance(rec, dict) and (rec.get("sweep") is None or rec.get("block") != bid):
        br.problems.append(f"bench record block is {rec.get('block')!r}, want {bid!r} (ibench bench --sweep --block)")
    (work / bid).mkdir(parents=True)
    report = land._check_tables(broot, runs, c, br, partial, work / bid, warmups)
    res.spread_lines[bid] = land._spread_line(report)
    res.problems += [f"{bid}: {x}" for x in br.problems]
    res.warnings += [f"{bid}: {x}" for x in br.warnings]
    res.blocks[bid] = "partial" if partial else "landed"
    res.partial = res.partial or partial
    return runs, warmups


def _draft_row(res: SweepLandResult, session: dict, runs: list[dict], warmups: list[dict], manifest: dict,
               plan: sweep.Plan) -> str:
    date = session["finished_at"][:10] if isinstance(session.get("finished_at"), str) else "TBD"
    hours = f"{session['session_hours']:g}" if _is_num(session.get("session_hours")) else "?"
    tps = sorted({b["tp"] for b in manifest["blocks"]})
    gpu = f"Tesla T4 x2 on the host, {' and '.join(f'TP={t}' for t in tps)} blocks"
    first = min(runs, key=lambda r: r["started_at"]) if runs else None
    states = "; ".join(f"{bid} {state}" for bid, state in res.blocks.items())
    what = (f"{plan.label} sweep session {res.session_id}: {plan.engine} {first['engine_version'] if first else '?'}, "
            f"{len(manifest['blocks'])} blocks ({states}); git {str(session.get('commit'))[:7]} (tag {session.get('tag')}); "
            f"prereg sha256 {str(session.get('prereg_sha256'))[:12]}; driver {first['driver'] if first else '?'}; "
            + "; ".join(f"{bid}: {line}" for bid, line in res.spread_lines.items()))
    if res.partial:
        what = "PARTIAL. " + what
    ids = ", ".join(sorted(r["run_id"] for r in runs))
    if warmups:
        ids += "; warm-up passes (not scored): " + ", ".join(sorted(r["run_id"] for r in warmups))
    return f"| {date} | Kaggle (free tier) | {land._flat(gpu)} | {hours} | 0 | {land._flat(what)} | {ids} |"


DEFAULT_LIMITS = Limits()


def land_sweep(zip_path: Path, repo_root: Path, session_id: str, *, plan: sweep.Plan | None = None,
               apply: bool = True, tag: str | None = None, sha: str | None = None, limits: Limits = DEFAULT_LIMITS,
               tmp_parent: Path | None = None) -> SweepLandResult:
    """Validate one session's zip and, on PASS with apply=True, copy it into repo_root/results/<sweep>-<session>/."""
    repo, zip_path = Path(repo_root), Path(zip_path)
    plan = plan or sweep.load_plan("n31")
    res = SweepLandResult(session_id=session_id, checked_only=not apply, dest=dest_for(plan, session_id))
    res.label = plan.label
    try:
        manifest = _expected_manifest(plan, repo, session_id)          # refuses a plan with open owner decisions
    except sweep.PlanError as exc:
        res.problems.append(f"the plan cannot land a session: {exc}")
        return res
    if manifest is None:
        res.problems.append(f"session {session_id!r} is not in plan {plan.sweep_id}")
        return res
    if not zip_path.is_file():
        res.problems.append(f"no such file: {zip_path}")
        return res
    resolved = LandResult()
    base = land._resolve(repo, Contract(tag=sweep.session_tag(plan, session_id)), tag, sha, resolved)
    res.problems += resolved.problems
    if res.problems:
        return res
    work = Path(tempfile.mkdtemp(prefix="ibench-land-sweep-", dir=tmp_parent))
    try:
        _land_sweep(zip_path, repo, plan, manifest, base, limits, apply, work, res)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return res


def _land_sweep(zip_path: Path, repo: Path, plan: sweep.Plan, manifest: dict, base: Contract, limits: Limits,
                apply: bool, work: Path, res: SweepLandResult) -> None:
    p = res.problems
    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as exc:
        p.append(f"not a readable zip: {exc}")
        return
    with zf:
        p.extend(land._header_problems(zf.infolist(), limits, zip_path.stat().st_size, FILE_RE, DIR_RE, LAYOUT))
        if p:
            return
        dest = work / "extracted"
        dest.mkdir()
        p.extend(land._extract(zf, dest, limits))
    if p:
        return
    root = dest / "results"
    if not root.is_dir():
        p.append("the zip has no results/ folder")
        return
    ids = [b["id"] for b in manifest["blocks"]]
    _set_aside(repo, root, set(ids), res)
    if not (root / "session.json").is_file():
        p.append("session.json is missing")
        return
    session = _check_session(_load_json(root / "session.json", "session.json", p), plan, manifest, base.git_sha, res)
    if session is None:
        return
    got = _load_json(root / "sweep-manifest.json", "sweep-manifest.json", p) \
        if (root / "sweep-manifest.json").is_file() else None
    if got is None and not session.get("failed_step"):
        p.append("sweep-manifest.json is missing")
    elif got is not None and got != manifest:
        p.append("sweep-manifest.json differs from the plan's manifest for this session: the notebook ran another plan")
    threshold = float(manifest["spread_threshold_pct"])
    runs: list[dict] = []
    warmups: list[dict] = []
    for block in manifest["blocks"]:
        c = contract_for(block, base.tag, base.git_sha, threshold, plan)
        r, w = _land_block(root, block, c, session["blocks"][block["id"]], bool(session.get("failed_step")), work, res)
        runs += r
        warmups += w
    prereg_res = LandResult()
    prereg = land._check_prereg(repo, dataclasses.replace(base), session, prereg_res)
    p.extend(prereg_res.problems)
    res.warnings += prereg_res.warnings
    if prereg and prereg != plan.raw["prereg_sha256"]:
        p.append(f"the prereg at the run's commit ({prereg[:12]}...) is not the plan's prereg_sha256")
    res.run_ids = sorted(r["run_id"] for r in runs)
    res.warmup_run_ids = sorted(r["run_id"] for r in warmups)
    repo_res = LandResult()
    land._repo_problems(repo, res.run_ids + res.warmup_run_ids, base, repo_res, res.dest)
    p.extend(repo_res.problems)
    if not any(state != "missing" for state in res.blocks.values()):
        p.append("no block of this session has results: nothing to land (the session record is kept on Kaggle)")
    if p:
        return
    res.log_row = _draft_row(res, session, runs, warmups, manifest, plan)
    if apply:
        marker = None
        if res.partial:
            marker = {"partial": True, "session_id": res.session_id, "blocks": res.blocks,
                      "landed_by": "ibench land-sweep",
                      "note": "Some blocks of this session did not complete. Results are published pass or fail; a "
                              "partial or missing block does not meet the node's repeat requirement."}
        land._copy_in(root, repo, marker, res.dest)
        res.landed = True


def render(res: SweepLandResult) -> str:
    if res.problems:
        lines = [f"REFUSED: {len(res.problems)} problem(s); nothing was copied.", ""]
        lines += [f"  {i}. {x}" for i, x in enumerate(res.problems, 1)]
        if res.warnings:
            lines += ["", "Warnings:"] + [f"  - {w}" for w in res.warnings]
        return "\n".join(lines)
    head = "PASS" + (" (PARTIAL)" if res.partial else "") + (" (check only; nothing copied)" if res.checked_only else "")
    where = "would land" if res.checked_only else "landed"
    lines = [(f"{head}: session {res.session_id}, {len(res.run_ids)} run(s) and {len(res.warmup_run_ids)} warm-up "
             f"pass(es) {where} in {res.dest}/.")]
    lines += [f"  {bid}: {state}; {res.spread_lines.get(bid, 'spread not computed')}" for bid, state in res.blocks.items()]
    if res.carried:
        lines.append(f"  set aside from the checkout (byte-identical to committed results/, not landed): "
                     f"{', '.join(res.carried)}")
    if res.warnings:
        lines += ["", "Warnings:"] + [f"  - {w}" for w in res.warnings]
    lines += ["", "Draft docs/compute-log.md row (paste it; this tool does not edit the log):", "", res.log_row, "",
              "Next steps. This tool never commits, edits a catalog row or pushes; those are yours:",
              "  1. Paste the row above into the table in docs/compute-log.md.",
              "  2. uv run ibench sweep report",
              (f"  3. git add {res.dest} docs/compute-log.md && git commit -m \"{res.label}: session {res.session_id} "
              "results\"")]
    return "\n".join(lines)
