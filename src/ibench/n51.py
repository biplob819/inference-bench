"""N5.1: the quality plan (src/ibench/evals/n51.yaml): owner slots, configurations, the estimate, sessions, manifests,
the prereg amendment's slots and the guard on a measured quality run.

The owner's answers to OD-1 to OD-11 go in `owner:`; until then every slot is OWNER TO SET and only the builder's
`proposal:` sizes sessions and renders draft notebooks (as N3.1's plan did, D-9.2). Estimates come from N3.1's
measured minutes and tokens/s on the same T4s, with every assumption named in the plan (spec, "GPU-hour estimate").
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import prereg, quality

PLAN_DIR = Path(__file__).parent / "evals"
OWNER_TO_SET = "OWNER TO SET"
OD = {"task": "OD-1", "questions": "OD-2", "score": "OD-3", "configs": "OD-4", "decoding": "OD-5", "rule": "OD-6",
      "int8": "OD-7", "unjudged": "OD-8", "passes": "OD-9", "rerun": "OD-10", "kaggle": "OD-11"}
ROLES = ("small", "mid", "large")
PRECISIONS = ("fp16", "awq-int4", "gptq-int4", "gptq-int8")
N31_LEVELS = (1, 4, 16, 64)
_SHA40 = re.compile(r"^[0-9a-f]{40}$")
_SID = re.compile(r"^s[1-9][0-9]?$")


class PlanError(ValueError):
    """The N5.1 plan, or a decision in it, cannot be used as written."""


@dataclass(frozen=True)
class Config:
    id: str              # <role>-<precision>-tp<k>, the prefix of N3.1's block for the same checkpoint and TP
    role: str
    precision: str
    tp: int
    model: str
    revision: str
    passes: int

    @property
    def n31_block(self) -> str:
        return f"{self.id}-short"


@dataclass
class Plan:
    raw: dict
    path: Path

    @property
    def eval_id(self) -> str:
        return self.raw["eval_id"]

    @property
    def tag(self) -> str:
        return self.raw["tag"]

    def checkpoint(self, role: str, precision: str) -> tuple[str, str]:
        m = self.raw["models"][role]
        if precision == "fp16":
            return m["id"], m["revision"]
        v = m["variants"].get(precision)
        if v is None:
            raise PlanError(f"{role} has no {precision} checkpoint in the plan")
        return v["id"], v["revision"]


def load_plan(name_or_path: str | Path = "n51") -> Plan:
    path = Path(name_or_path)
    if not path.is_file():
        path = PLAN_DIR / f"{name_or_path}.yaml"
    if not path.is_file():
        raise PlanError(f"no quality plan {name_or_path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PlanError("a quality plan is a mapping")
    for key in ("eval_id", "tag", "prereg_sha256", "engine", "evalkit", "prereg_threshold_points", "kaggle",
                "estimate", "models", "owner", "proposal"):
        if key not in raw:
            raise PlanError(f"the quality plan has no {key!r}")
    pin = raw["prereg_sha256"]
    if pin is not None and not (isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{64}", pin)):
        raise PlanError("prereg_sha256 must be null or a 64-character sha256")
    ek = raw["evalkit"]
    if (ek.get("version"), ek.get("spec"), ek.get("dataset_sha256"), ek.get("template_sha256")) != (
            quality.EVALKIT_VERSION, quality.EVALKIT_SPEC, quality.DATASET_SHA256, quality.TEMPLATE_SHA256):
        raise PlanError("the plan's EvalKit pin, dataset or template sha256 is not ibench.quality's")
    for role in ROLES:
        m = raw["models"].get(role)
        if not isinstance(m, dict):
            raise PlanError(f"the plan has no {role} model")
        for prec in PRECISIONS:
            _, rev = Plan(raw, path).checkpoint(role, prec)
            if not isinstance(rev, str) or not _SHA40.match(rev):
                raise PlanError(f"{role} {prec}: revision must be a 40-character commit sha")
    for side in ("owner", "proposal"):
        missing = [k for k in OD if k not in raw[side]]
        if missing:
            raise PlanError(f"{side}: no slot for {', '.join(f'{k} ({OD[k]})' for k in missing)}")
    return Plan(raw, path)


def unfilled(plan: Plan) -> list[str]:
    """Owner slots that are missing or still hold a placeholder of any kind (ibench.prereg.PLACEHOLDER)."""
    out = []
    for key, od in OD.items():
        value = plan.raw["owner"].get(key)
        if value is None or any(prereg.PLACEHOLDER.search(s) for s in _strings(value)):
            out.append(f"{key} ({od})")
    return out


def _strings(value) -> list[str]:
    """Every string in a slot's value, keys included (a placeholder can sit anywhere in it)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in _strings(k) + _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


# ---------------------------------------------------------------- decisions

def _int(v, lo: int, hi: int | None, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        raise PlanError(f"{what} must be an integer from {lo}" + (f" to {hi}" if hi is not None else "") + f", got {v!r}")
    return v


def decisions(plan: Plan, source: str = "owner") -> dict:
    """The owner's answers (refused while any is unfilled), or the builder's proposal; checked either way."""
    if source == "owner":
        missing = unfilled(plan)
        if missing:
            raise PlanError(f"the N5.1 plan has unfilled owner decisions: {', '.join(missing)} ({OWNER_TO_SET})")
    elif source != "proposal":
        raise PlanError(f"unknown decisions source {source!r}")
    d = plan.raw[source]
    if d["task"] != quality.TASK:
        raise PlanError(f"task {d['task']!r} is not built (OD-1 (a) is {quality.TASK!r})")
    _int(d["questions"].get("n"), 1, quality.DATASET_ROWS, "questions.n")
    _int(d["questions"].get("seed"), 0, None, "questions.seed")
    if d["score"] != {"metric": quality.METRIC, "judges": "none"}:
        raise PlanError(f"score {d['score']!r} is not built (OD-3 (a) is label accuracy, no judges)")
    c = d["configs"]
    if not c.get("roles") or any(r not in ROLES for r in c["roles"]) or len(set(c["roles"])) != len(c["roles"]):
        raise PlanError(f"configs.roles must be distinct roles from {ROLES}")
    if not c.get("precisions") or any(p not in PRECISIONS for p in c["precisions"]) or "fp16" not in c["precisions"]:
        raise PlanError(f"configs.precisions must be from {PRECISIONS} and include fp16 (the reference)")
    for extra in c.get("extra_tp2") or []:
        role, _, prec = str(extra).partition("/")
        if role not in c["roles"] or prec not in c["precisions"] or extra in plan.raw["models"]["tp2"]:
            raise PlanError(f"configs.extra_tp2 {extra!r} must be a planned role/precision that runs on one T4")
    dec = d["decoding"]
    try:
        quality.Settings(sampling=dict(dec["sampling"]), max_tokens=dec["max_tokens"],
                         structured_output=dec["structured_output"], concurrency=dec["concurrency"])
    except (quality.QualityError, KeyError, TypeError) as exc:
        raise PlanError(f"decoding: {exc}") from None
    if d["rule"] not in quality.RULES:
        raise PlanError(f"rule must be one of {quality.RULES} (OD-6)")
    if d["int8"] not in ("labelled", "unlabelled"):
        raise PlanError("int8 must be labelled or unlabelled (OD-7)")
    u = d["unjudged"]
    if u.get("failed_requests") is not True:
        raise PlanError("unjudged.failed_requests must be true: a configuration that lost a request is never judged")
    pct = u.get("schema_error_pct")
    if pct is not None and (isinstance(pct, bool) or not isinstance(pct, (int, float)) or not 0 <= pct <= 100):
        raise PlanError("unjudged.schema_error_pct must be null or a share from 0 to 100 (OD-8)")
    _int(d["passes"].get("fp16"), 1, 3, "passes.fp16")
    _int(d["passes"].get("other"), 1, 3, "passes.other")
    if d["rerun"] not in ("none", "one"):
        raise PlanError("rerun must be none or one (OD-10)")
    sessions, order = d["kaggle"].get("sessions") or {}, d["kaggle"].get("order") or []
    if sorted(order) != sorted(sessions) or not sessions or any(not _SID.match(s) for s in sessions):
        raise PlanError("kaggle.order must list every session id (s1, s2, ...) once")
    placed = [r for s in order for r in sessions[s]]
    if sorted(placed) != sorted(c["roles"]):
        raise PlanError("kaggle.sessions must place every planned role in exactly one session")
    mh = d["kaggle"].get("max_h")
    if isinstance(mh, bool) or not isinstance(mh, (int, float)) or mh <= 0:
        raise PlanError("kaggle.max_h must be a positive number of Kaggle GPU hours (OD-11)")
    return d


def configs(plan: Plan, d: dict) -> list[Config]:
    out = []
    tp2 = set(plan.raw["models"]["tp2"])
    extra = set(d["configs"].get("extra_tp2") or [])
    for role in d["configs"]["roles"]:
        for prec in d["configs"]["precisions"]:
            model, rev = plan.checkpoint(role, prec)
            passes = d["passes"]["fp16" if prec == "fp16" else "other"]
            for tp in ([2] if f"{role}/{prec}" in tp2 else [1] + ([2] if f"{role}/{prec}" in extra else [])):
                out.append(Config(f"{role}-{prec}-tp{tp}", role, prec, tp, model, rev, passes))
    return out


def session_configs(plan: Plan, d: dict, sid: str) -> list[Config]:
    sessions = d["kaggle"]["sessions"]
    if sid not in sessions:
        raise PlanError(f"no session {sid!r} ({sorted(sessions)})")
    roles = sessions[sid]
    return [c for c in configs(plan, d) if c.role in roles]


def settings(d: dict) -> quality.Settings:
    dec = d["decoding"]
    return quality.Settings(sampling=dict(dec["sampling"]), max_tokens=dec["max_tokens"],
                            structured_output=dec["structured_output"], concurrency=dec["concurrency"])


# ---------------------------------------------------------------- estimate (from N3.1's measurements)

def measured(plan: Plan, repo_root: Path, cfgs: list[Config], concurrency: int) -> dict[str, dict]:
    """Per configuration, from N3.1 on the same T4s: tokens/s on the short cell at the largest measured level not
    above `concurrency`, the checkpoint's largest fetch minutes, and the engine start (bench start to its first run's
    sampler start, which includes 20 warm-up requests, so an upper bound on the start alone)."""
    est = plan.raw["estimate"]
    report = json.loads((repo_root / est["source"]).read_text(encoding="utf-8"))
    level = max(lv for lv in N31_LEVELS if lv <= concurrency)
    speed = {(c["block"], c["concurrency"]): c["tokens_per_s_median"] for c in report["cells"]}
    steps: dict[str, float] = {}
    starts: dict[str, float] = {}
    for session in sorted(repo_root.glob(est["sessions_glob"])):
        sj = session / "session.json"
        if not sj.is_file():
            continue
        steps.update(json.loads(sj.read_text(encoding="utf-8")).get("steps_min") or {})
        for rec_path in session.glob("*/logs/*.json"):
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            runs = [json.loads(p.read_text(encoding="utf-8")) for p in rec_path.parent.parent.glob("*/*/run.json")]
            t0s = [r.get("sampler_t0_unix") for r in runs if r.get("sampler_t0_unix")]
            if t0s and rec.get("started_at"):
                from datetime import datetime

                begun = datetime.fromisoformat(rec["started_at"]).timestamp()
                starts[rec_path.parent.parent.name] = (min(t0s) - begun) / 60
    out = {}
    for c in cfgs:
        tps = speed.get((c.n31_block, level))
        if not tps:
            raise PlanError(f"{c.id}: N3.1 has no tokens/s for {c.n31_block} at c{level}; nothing to size it from")
        fetch = [v for k, v in steps.items() if re.fullmatch(rf"fetch:{re.escape(c.id)}-(short|medium|long)", k)]
        if not fetch or c.n31_block not in starts:
            raise PlanError(f"{c.id}: N3.1 has no fetch minutes or engine start for its checkpoint")
        out[c.id] = {"tokens_per_s": tps, "level": level, "fetch_min": max(fetch),
                     "start_min": round(starts[c.n31_block], 2)}
    return out


def _eval_min(n: int, passes: int, out_tokens: int, est: dict, tps: float) -> float:
    per_q = out_tokens + float(est["prefill_weight"]) * float(est["prompt_tokens"])
    return n * passes * per_q / tps / 60 * float(est["structured_factor"])


def estimate(plan: Plan, d: dict, repo_root: Path, sid: str) -> dict:
    """Per configuration of session `sid`: measured inputs, expected minutes, budgets; and the session's expected and
    worst-case hours. Worst case: every step at its full budget, capped at Kaggle's session limit."""
    est, k = plan.raw["estimate"], plan.raw["kaggle"]
    cfgs = session_configs(plan, d, sid)
    n, dec = d["questions"]["n"], d["decoding"]
    meas = measured(plan, repo_root, cfgs, dec["concurrency"])
    safety = float(est["safety_factor"])
    rows = []
    for c in cfgs:
        m = meas[c.id]
        expected_eval = _eval_min(n, c.passes, int(est["output_tokens"]), est, m["tokens_per_s"])
        worst_eval = _eval_min(n, c.passes, int(dec["max_tokens"]), est, m["tokens_per_s"])
        deadline_s = math.ceil((float(k["start_budget_min"]) + worst_eval * safety) * 60)
        rows.append({"config": c.id, **m, "eval_expected_min": round(expected_eval, 2),
                     "eval_worst_min": round(worst_eval, 2),
                     "expected_min": round((m["fetch_min"] + m["start_min"] + expected_eval) * safety, 2),
                     "fetch_budget_min": round(m["fetch_min"] * float(k["fetch_slowdown"]) + float(k["fetch_floor_min"]), 1),
                     "deadline_s": deadline_s,
                     "run_budget_min": math.ceil(deadline_s / 60 + float(k["run_slack_min"]))})
    expected_h = (float(est["setup_min"]) * safety + sum(r["expected_min"] for r in rows)) / 60
    worst_min = (float(k["setup_budget_min"]) + sum(r["fetch_budget_min"] + r["run_budget_min"] for r in rows)
                 + float(k["score_budget_min"]) + float(k["package_budget_min"]))
    return {"session": sid, "configs": rows, "expected_h": round(expected_h, 2),
            "worst_case_h": round(min(worst_min / 60, float(k["session_max_h"])), 2),
            "worst_case_uncapped_h": round(worst_min / 60, 2)}


def manifest(plan: Plan, d: dict, repo_root: Path, sid: str, source: str) -> dict:
    """What a session notebook runs: every configuration with its fetch, its `ibench quality run` arguments and its
    budgets. `source` says whether it was rendered from the owner's answers or, as a draft, from the proposal."""
    e = estimate(plan, d, repo_root, sid)
    k = plan.raw["kaggle"]
    rows = {r["config"]: r for r in e["configs"]}
    out_dir = f"results/{plan.eval_id}-{sid}"
    cfgs = []
    for c in session_configs(plan, d, sid):
        r = rows[c.id]
        cfgs.append({"id": c.id, "role": c.role, "precision": c.precision, "tp": c.tp, "model": c.model,
                     "revision": c.revision, "passes": c.passes,
                     "cuda_visible_devices": ",".join(str(i) for i in range(c.tp)), "fetch": [[c.model, c.revision]],
                     "fetch_budget_min": r["fetch_budget_min"], "run_budget_min": r["run_budget_min"],
                     "argv": ["--plan", plan.eval_id, "--session", sid, "--config", c.id, "--results", out_dir,
                              "--deadline-s", str(r["deadline_s"])]})
    return {"eval_id": plan.eval_id, "session_id": sid, "source": source, "tag": plan.tag,
            "label": "owner's decisions" if source == "owner" else "DRAFT from the builder's proposal: refused until "
                                                                    "the owner answers OD-1 to OD-11",
            "results": out_dir, "engine_spec": plan.raw["engine"]["spec"], "evalkit_spec": plan.raw["evalkit"]["spec"],
            "prereg_sha256": plan.raw["prereg_sha256"], "libcuda_dir": k["libcuda_dir"],
            "session_max_h": k["session_max_h"],
            "budget_min": {"setup": k["setup_budget_min"], "score": k["score_budget_min"],
                           "package": k["package_budget_min"]},
            "expected_h": e["expected_h"], "worst_case_h": e["worst_case_h"], "configs": cfgs}


# ---------------------------------------------------------------- the prereg amendment

AMENDMENT_INTRO = (
    "Written and committed before any N5.1 measured run. Each slot is the owner's answer to the OD it names "
    "(specs/N5.1-quality-next-to-speed/spec.md), as src/ibench/evals/n51.yaml `owner:` says, written by `ibench "
    "quality prereg`. `ibench quality run` refuses a measured run unless this file, hashed through this amendment, "
    "is the plan's prereg_sha256 and every slot below is exactly the plan's. The base threshold above is unchanged: "
    "4-bit is labelled acceptable only if its EvalKit score is within 2 points (0-100 EvalKit score) of FP16. Results "
    "are published pass or fail.")


def prereg_slots(plan: Plan, d: dict | None) -> dict[str, str]:
    """The amendment's slots, label -> text, from decisions `d`; every slot OWNER TO SET when `d` is None."""
    if d is None:
        return {label: f"{OWNER_TO_SET} ({od})" for label, od in prereg.N51_SLOTS.items()}
    eng, ek = plan.raw["engine"], plan.raw["evalkit"]
    cfgs = configs(plan, d)
    dec = d["decoding"]
    samp = ", ".join(f"{k} {v}" for k, v in dec["sampling"].items())
    n = d["questions"]["n"]
    qtext = (f"all {n} PQA-L questions" if n == quality.DATASET_ROWS
             else f"{n} of the 1000 PQA-L questions, EvalKit's label-stratified sample at seed {d['questions']['seed']}")
    pct = d["unjudged"]["schema_error_pct"]
    hours = float(d["kaggle"]["max_h"])
    sessions = "; ".join(f"{s}: {', '.join(d['kaggle']['sessions'][s])}" for s in d["kaggle"]["order"])
    return {
        "Task and eval set": (f"EvalKit {ek['version']} (PyPI evalkit-harness {ek['version']} with its openai extra, git tag "
                              f"{quality.EVALKIT_TAG}) built-in "
                              f"`{ek['task']}` task on PubMedQA PQA-L (MIT), verified against sha256 "
                              f"{ek['dataset_sha256']}; prompt template sha256 {ek['template_sha256']}"),
        "Questions": f"{qtext}, the same questions for every configuration",
        "Score": ("label accuracy x 100 (EvalKit's label_correct; a failed request or a reply that is not the "
                  "answer JSON counts as wrong), with EvalKit's percentile bootstrap 95% interval (10000 "
                  "resamples, seed 7); citation validity published beside it, not judged; no model judges"),
        "Configurations": (", ".join(f"{c.id} ({c.model} at {c.revision[:12]})" for c in cfgs)),
        "Engine": (f"{eng['spec']}, --dtype float16, --quantization explicit, prefix caching off, "
                   f"--generation-config {eng['generation_config']}, max model length {eng['max_model_len']}, GPU "
                   f"memory {eng['gpu_memory_utilization']}, chat completions"),
        "Decoding": (f"{samp}, sent in every request; structured output "
                     f"{'on (EvalKit answer schema, strict)' if dec['structured_output'] else 'off'}; at most "
                     f"{dec['max_tokens']} output tokens; {dec['concurrency']} requests in flight"),
        "Two-point rule": ("on the point estimate: acceptable when the score is at least its model's fp16 score "
                           "minus 2.0, the paired 95% interval published beside it" if d["rule"] == "point" else
                           "on the interval: acceptable when the lower end of the paired 95% interval of the "
                           "difference to fp16 is at least -2.0"),
        "8-bit": ("GPTQ int8 is labelled by the same rule (an extension of the prereg's 4-bit wording)"
                  if d["int8"] == "labelled" else "GPTQ int8 is published with its difference and no label"),
        "Unjudged": ("a configuration with any failed request, or that stopped early, or whose fp16 did, is unjudged "
                     "and published with the reason; schema errors count as wrong and their share is published"
                     + ("" if pct is None else f"; a schema-error share above {pct}% is also unjudged")),
        "Passes": (f"{d['passes']['fp16']} pass(es) of each fp16 configuration, {d['passes']['other']} of each other; "
                   "the first pass is the score, a second fp16 pass is the noise floor"),
        "Re-run rule": ("none: a configuration that fails, is skipped or is unjudged is published as such"
                        if d["rerun"] == "none" else "one re-run in a later session, both published"),
        "Kaggle hours": (f"up to {hours:.2f} Kaggle GPU hours (the sessions' worst cases: {sessions}); each session "
                         "starts only when `kaggle quota` covers its worst case plus 0.5 h after the worst-case "
                         "remainder of every session still running; sessions in the order "
                         f"{', '.join(d['kaggle']['order'])} (smallest first), after N4.1's sessions still running"),
    }


def amendment_text(plan: Plan, d: dict | None) -> str:
    body = "\n".join(f"- **{label}**: {text}" for label, text in prereg_slots(plan, d).items())
    return f"{prereg.N51_AMENDMENT}\n\n{AMENDMENT_INTRO}\n\n{body}\n"


def draft_text(plan: Plan) -> str:
    return ("# Draft: the N5.1 prereg amendment\n\nNot in force. This is the amendment N5.1 adds to docs/prereg.md "
            "once the owner answers OD-1 to OD-11 (specs/N5.1-quality-next-to-speed/spec.md). Every slot is OWNER TO "
            "SET. docs/prereg.md is unchanged until then, so the prereg N3.1 and N4.1 pin keeps its bytes (as "
            "D-9.7 and D-15.1). The amendment's number is the next free one when it is written.\n\n"
            + amendment_text(plan, None))


def prereg_problems(plan: Plan, d: dict, repo_root: Path) -> list[str]:
    """Why a measured N5.1 run is refused on the prereg: unfilled amendment or slots, a pin that is missing or not
    the file through the amendment, or a slot that is not exactly the plan's."""
    out = prereg.n51_prereg_unfilled(repo_root)
    if out:
        return out
    text = (repo_root / "docs" / "prereg.md").read_text(encoding="utf-8")
    pin = plan.raw["prereg_sha256"]
    if pin is None:
        return ["the plan has no prereg_sha256 (write the amendment, then pin it: ibench quality prereg)"]
    sha = hashlib.sha256(prereg.prereg_through(text, prereg.N51_AMENDMENT).encode("utf-8")).hexdigest()
    if sha != pin:
        return [f"docs/prereg.md through the N5.1 amendment hashes to {sha[:12]}..., not the plan's {pin[:12]}..."]
    slots = prereg.amendment_slots(text, prereg.N51_AMENDMENT) or {}
    want = prereg_slots(plan, d)
    return [f"amendment slot '{label}' is not the plan's" for label, t in want.items() if slots.get(label) != t]


def refusal(plan: Plan, repo_root: Path, sid: str, config_id: str) -> list[str]:
    """Every reason a measured quality run of `config_id` in session `sid` is refused (empty: it may run)."""
    try:
        d = decisions(plan, "owner")
    except PlanError as exc:
        return [str(exc)]
    out = prereg_problems(plan, d, repo_root)
    try:
        ids = [c.id for c in session_configs(plan, d, sid)]
    except PlanError as exc:
        return out + [str(exc)]
    if config_id not in ids:
        out.append(f"{config_id} is not a configuration of session {sid} ({ids})")
    return out
