"""`ibench quality land`: land one N5.1 session's zip into results/n51-<session>/ (never commits).

The zip is untrusted (ibench.land's safe extraction and caps). Every planned configuration's run record is checked
against the plan and the session (provenance, settings, the engine command and log); the questions are re-selected
from the verified dataset; every record is re-scored with EvalKit and the zip's scores must match. A configuration
that failed or was skipped lands as missing, one that stopped early as partial; either is published, never invented.
A session that has landed is never landed over.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from . import land as L
from . import n51, quality, quality_cli
from .server import PRECISION_ARGS, PRECISION_QUANTIZATION, QUANTIZATION_LOG_NAMES

SESSION_KEYS = ("provider", "eval_id", "session_id", "source", "tag", "commit", "vllm_spec", "evalkit_spec",
                "prereg_sha256", "gpus", "cuda_device_order", "kernel_python", "steps_min", "step_exit", "failed_step",
                "error", "error_tail", "score_error", "libcuda", "configs", "started_at", "session_hours",
                "diagnostics", "finished_at")
RECORD_KEYS = ("case_id", "pass", "raw_text", "label", "citations", "error", "error_detail", "tokens_in", "tokens_out",
               "latency_ms", "finish_reason")
STATES = ("landed", "partial", "missing")


@dataclass
class LandResult:
    session: str
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    states: dict[str, dict] = field(default_factory=dict)
    row: str | None = None
    applied: bool = False


def _layout(sid: str, ids: list[str]) -> tuple[re.Pattern, re.Pattern]:
    cid = "|".join(map(re.escape, ids)) or "(?!)"
    top = rf"results/n51-{re.escape(sid)}"
    files = re.compile(rf"^{top}/(?:session\.json|manifest\.json|scores\.json|libcuda\.json|pip-freeze\.txt|"
                       rf"(?:{cid})/(?:run\.json|records-p[0-9]\.jsonl|engine\.log|logs/engine\.json))$")
    dirs = re.compile(rf"^results/(?:n51-{re.escape(sid)}/(?:(?:{cid})/(?:logs/)?)?)?$")
    return files, dirs


def _tag_sha(repo: Path, tag: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", f"{tag}^{{commit}}"], capture_output=True,
                             text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _check_session(s: dict, plan: n51.Plan, sid: str, tag: str, sha: str, res: LandResult) -> None:
    missing = [k for k in SESSION_KEYS if k not in s]
    if missing:
        res.problems.append(f"session.json has no {', '.join(missing)}")
    want = {"provider": "kaggle", "eval_id": plan.eval_id, "session_id": sid, "source": "owner", "tag": tag,
            "commit": sha, "vllm_spec": plan.raw["engine"]["spec"], "evalkit_spec": plan.raw["evalkit"]["spec"],
            "prereg_sha256": plan.raw["prereg_sha256"], "cuda_device_order": "PCI_BUS_ID"}
    for k, v in want.items():
        if k in s and s[k] != v:
            res.problems.append(f"session.json {k} is {s[k]!r}, want {v!r}")
    hours = s.get("session_hours")
    if not L._is_num(hours) or hours < 0:
        res.problems.append("session.json session_hours is not a number of hours")


def _check_command(cmd: list, c: n51.Config, eng: dict) -> list[str]:
    out = []
    if not isinstance(cmd, list) or not all(isinstance(a, str) for a in cmd):
        return ["engine_command is not a list of strings"]

    def val(flag):
        return cmd[cmd.index(flag) + 1] if flag in cmd and cmd.index(flag) + 1 < len(cmd) else None

    for flag, want in (("--model", c.model), ("--revision", c.revision), ("--tensor-parallel-size", str(c.tp)),
                       ("--generation-config", str(eng["generation_config"])),
                       ("--max-model-len", str(eng["max_model_len"])),
                       ("--gpu-memory-utilization", f"{float(eng['gpu_memory_utilization']):g}"),
                       ("--quantization", PRECISION_QUANTIZATION[c.precision]), ("--dtype", "float16")):
        if val(flag) != want:
            out.append(f"engine_command {flag} is {val(flag)!r}, want {want!r}")
    if "--no-enable-prefix-caching" not in cmd or "--enable-prefix-caching" in cmd:
        out.append("engine_command does not turn prefix caching off explicitly")
    if "--speculative-config" in cmd:
        out.append("engine_command has a speculative config")
    if not set(PRECISION_ARGS[c.precision]) <= set(cmd):
        out.append(f"engine_command lacks {PRECISION_ARGS[c.precision]}")
    return out


def _check_log(text: str, c: n51.Config) -> list[str]:
    out = []
    if "enable_prefix_caching=False" not in text:
        out.append("the engine log never shows enable_prefix_caching=False")
    if f"revision={c.revision}" not in text:
        out.append(f"the engine log never shows revision={c.revision}")
    if not re.search(rf"\btensor_parallel_size={c.tp}(?![\w.])", text):
        out.append(f"the engine log never shows tensor_parallel_size={c.tp}")
    q = PRECISION_QUANTIZATION[c.precision]
    names = QUANTIZATION_LOG_NAMES.get(q, (str(q),))
    if not re.search(rf"\bquantization=({'|'.join(map(re.escape, names))})(?![\w.])", text):
        out.append(f"the engine log never shows quantization={' or '.join(names)}")
    return out


def _check_config(folder: Path, c: n51.Config, plan: n51.Plan, d: dict, session: dict, sha: str, tag: str,
                  cases: list, res: LandResult) -> dict:
    """One configuration's folder: provenance, settings, command, log, records, scores. Returns its state."""
    probs: list[str] = []
    rec = L._load_json(folder / "run.json", f"{c.id}/run.json", probs)
    if not isinstance(rec, dict):
        res.problems += probs or [f"{c.id}/run.json is not an object"]
        return {"state": "missing", "reason": "run.json unreadable"}
    keys = set(rec) ^ set(quality_cli.RUN_KEYS)
    if keys:
        probs.append(f"{c.id}/run.json keys differ from the run record's: {sorted(keys)}")
    eng, ek, dec = plan.raw["engine"], plan.raw["evalkit"], d["decoding"]
    engine_version = str(rec.get("engine_version") or "")
    want = {"eval_id": plan.eval_id, "session_id": res.session, "config_id": c.id, "role": c.role, "model": c.model,
            "model_revision": c.revision, "precision": c.precision, "tp": c.tp, "passes": c.passes, "engine": "vllm",
            "generation_config": eng["generation_config"], "prefix_cache_flag": "--no-enable-prefix-caching",
            "max_model_len": eng["max_model_len"], "gpu_memory_utilization": eng["gpu_memory_utilization"],
            "gpu_name": "Tesla T4", "gpu_count": c.tp, "task": ek["task"], "eval_set": ek["eval_set"],
            "dataset_sha256": ek["dataset_sha256"], "evalkit_version": ek["version"],
            "template_sha256": ek["template_sha256"], "questions": d["questions"]["n"],
            "seed": d["questions"]["seed"], "case_ids_sha256": quality.case_ids_sha256(cases),
            "sampling": dict(dec["sampling"]), "max_tokens": dec["max_tokens"],
            "structured_output": dec["structured_output"], "concurrency": dec["concurrency"],
            "prereg_sha256": plan.raw["prereg_sha256"], "git_sha": sha, "ibench_version": tag.removeprefix("v"),
            "simulated": False}
    for k, v in want.items():
        if rec.get(k) != v:
            probs.append(f"{c.id}/run.json {k} is {rec.get(k)!r}, want {v!r}")
    if engine_version != session.get("vllm") or engine_version.split("-")[0] != eng["spec"].split("==")[1]:
        probs.append(f"{c.id}/run.json engine_version {engine_version!r} is not the session's vLLM "
                     f"{session.get('vllm')!r} ({eng['spec']})")
    probs += [f"{c.id}: {p}" for p in _check_command(rec.get("engine_command"), c, eng)]
    log = folder / "engine.log"
    probs += [f"{c.id}: {p}" for p in _check_log(log.read_text(errors="replace") if log.is_file() else "", c)]
    erec = L._load_json(folder / "logs" / "engine.json", f"{c.id}/logs/engine.json", probs)
    if isinstance(erec, dict) and erec.get("engine_stopped") is not True:
        probs.append(f"{c.id}/logs/engine.json says the engine was not stopped")
    stop = rec.get("stop_reason")
    completed = stop == "completed"
    pass_recs = rec.get("pass_records") if isinstance(rec.get("pass_records"), list) else []
    if completed and len(pass_recs) != c.passes:
        probs.append(f"{c.id}: {len(pass_recs)} pass records, want {c.passes}")
    scores = []
    for k in range(c.passes):
        path = folder / quality_cli.records_name(k)
        if not path.is_file():
            if completed:
                probs.append(f"{c.id}: no {path.name}")
            continue
        rows = L._load_jsonl(path, f"{c.id}/{path.name}", probs) or []
        bad = [i for i, r in enumerate(rows) if not isinstance(r, dict) or set(r) != set(RECORD_KEYS)
               or r.get("pass") != k]
        if bad:
            probs.append(f"{c.id}/{path.name}: {len(bad)} record(s) without exactly the record fields of pass {k}")
            continue
        if k < len(pass_recs) and pass_recs[k].get("records") != len(rows):
            probs.append(f"{c.id}/{path.name} holds {len(rows)} records, its pass record says "
                         f"{pass_recs[k].get('records')}")
        try:
            scores.append(quality.score(rows, cases))
        except quality.QualityError as exc:
            (probs if completed else res.warnings).append(f"{c.id}/{path.name}: {exc}")
    res.problems += probs
    if completed and not probs:
        return {"state": "landed", "reason": None, "scores": scores}
    if not completed:
        res.warnings.append(f"{c.id} stopped early ({stop}): published as partial, unjudged")
        return {"state": "partial", "reason": stop, "scores": scores}
    return {"state": "landed", "reason": None, "scores": scores}


def land(zip_path: Path, repo_root: Path, sid: str, *, plan: n51.Plan, apply: bool = True, tag: str | None = None,
         sha: str | None = None, limits: L.Limits | None = None) -> LandResult:
    limits = limits or L.Limits()
    res = LandResult(session=sid)
    try:
        d = n51.decisions(plan, "owner")
        cfgs = n51.session_configs(plan, d, sid)
    except n51.PlanError as exc:
        res.problems.append(str(exc))
        return res
    tag = tag or plan.tag
    sha = sha or _tag_sha(repo_root, tag)
    if not sha or not re.fullmatch(r"[0-9a-f]{40}", sha):
        res.problems.append(f"no commit for tag {tag} here; pass --sha (40 hex)")
        return res
    dest = repo_root / "results" / f"{plan.eval_id}-{sid}"
    if dest.exists():
        res.problems.append(f"{dest.relative_to(repo_root)} exists: a session is never landed over")
        return res
    try:
        zf = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        res.problems.append(f"{zip_path}: not a readable zip ({exc})")
        return res
    with zf, tempfile.TemporaryDirectory(prefix="ibench-n51-land-") as tmp:
        files, dirs = _layout(sid, [c.id for c in cfgs])
        res.problems += L._header_problems(zf.infolist(), limits, zip_path.stat().st_size, files, dirs,
                                           f"results/n51-{sid}/ with session, manifest, scores, libcuda and each "
                                           "planned configuration's run.json, records, engine.log and logs/engine.json")
        if res.problems:
            return res
        res.problems += L._extract(zf, Path(tmp), limits)
        if res.problems:
            return res
        root = Path(tmp) / "results" / f"{plan.eval_id}-{sid}"
        session = L._load_json(root / "session.json", "session.json", res.problems)
        if not isinstance(session, dict):
            res.problems.append("the zip has no readable session.json")
            return res
        _check_session(session, plan, sid, tag, sha, res)
        try:
            cases = quality.select(quality.load_cases(), d["questions"]["n"], d["questions"]["seed"])
        except quality.QualityError as exc:
            res.problems.append(f"the eval set: {exc}")
            return res
        recorded = session.get("configs") if isinstance(session.get("configs"), dict) else {}
        for c in cfgs:
            folder = root / c.id
            info = recorded.get(c.id) or {}
            if not (folder / "run.json").is_file():
                why = info.get("failed_step") or info.get("skipped") or session.get("failed_step")
                if not why:
                    res.problems.append(f"{c.id}: no run and session.json records no failed or skipped step for it")
                else:
                    res.warnings.append(f"{c.id}: missing ({why}), published as missing")
                res.states[c.id] = {"state": "missing", "reason": str(why) if why else None, "scores": []}
                continue
            res.states[c.id] = _check_config(folder, c, plan, d, session, sha, tag, cases, res)
        zscores = L._load_json(root / "scores.json", "scores.json", []) if (root / "scores.json").is_file() else None
        landed = {"eval_id": plan.eval_id, "session_id": sid, "configs": {}}
        for c in cfgs:
            st = res.states[c.id]
            mine = {"config_id": c.id, "state": st["state"], "reason": st["reason"],
                    "passes": [{"pass": i, "score": s} for i, s in enumerate(st.get("scores") or [])]}
            landed["configs"][c.id] = mine
            if zscores is None or st["state"] != "landed":
                continue
            theirs = ((zscores.get("configs") or {}).get(c.id) or {}).get("passes") or []
            if [p.get("score") for p in theirs] != [p["score"] for p in mine["passes"]]:
                res.problems.append(f"{c.id}: the zip's scores.json is not what its records score")
        if zscores is None:
            res.warnings.append("the zip has no scores.json (score step failed?); landing scored every record")
        res.row = _row(session, plan, sid, sha, tag, res)
        if res.problems or not apply:
            return res
        shutil.copytree(root, dest)
        (dest / "landing.json").write_text(json.dumps(landed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        res.applied = True
    return res


def _row(session: dict, plan: n51.Plan, sid: str, sha: str, tag: str, res: LandResult) -> str:
    states = ", ".join(f"{cid} {st['state']}" for cid, st in res.states.items())
    first = []
    for cid, st in res.states.items():
        if st.get("scores"):
            s = st["scores"][0]
            first.append(f"{cid} {s['score']:.1f} [{s['ci_low']:.1f}, {s['ci_high']:.1f}]")
    driver = next(iter(session.get("gpus") or []), "").split(",")
    tps = sorted({c.tp for c in n51.configs(plan, n51.decisions(plan, "owner")) if c.id in res.states})
    gpu = "Tesla T4 x2 on the host, " + " and ".join(f"TP={t}" for t in tps) + " configurations"
    return (f"| {str(session.get('started_at', ''))[:10]} | Kaggle (free tier) | {gpu} | {session.get('session_hours')} | 0 | N5.1 quality session {sid}: vllm "
            f"{session.get('vllm')}, EvalKit {session.get('evalkit')}, PubMedQA PQA-L, {len(res.states)} "
            f"configurations ({states}); git {sha[:7]} (tag {tag}); prereg sha256 "
            f"{str(plan.raw['prereg_sha256'])[:12]}; driver {driver[1].strip() if len(driver) > 1 else '?'}; label "
            f"accuracy x 100, first pass: {'; '.join(first) or 'none'} | {', '.join(res.states)} |")


def render(res: LandResult) -> str:
    lines = [f"N5.1 session {res.session}: " + ("PASS" if not res.problems else "REFUSED")
             + (" (landed)" if res.applied else "")]
    lines += [f"  problem: {p}" for p in res.problems]
    lines += [f"  warning: {w}" for w in res.warnings]
    for cid, st in res.states.items():
        lines.append(f"  {cid}: {st['state']}" + (f" ({st['reason']})" if st.get("reason") else ""))
    if res.row and not res.problems:
        lines += ["compute-log row (add it to docs/compute-log.md):", res.row]
    return "\n".join(lines)
