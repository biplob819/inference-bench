"""N3.1 sweep plan: owner decisions, grid expansion into blocks, GPU-time estimates, Kaggle sessions and manifests.

A *block* is one engine start: one model at one precision, tensor parallel size, prefix-cache setting, speculative
config and workload cell, run at every concurrency level for N timed repeats, each level after one untimed warm-up
pass (the N2.1 rerun's shape, D-8). A *cell* is a block at one concurrency level. A *session* is one Kaggle notebook
run: blocks in order, inside the session cap.

The plan (`ibench/sweeps/n31.yaml`) keeps every owner decision as OWNER TO SET until the owner answers. The builder's
`proposal` sizes the sessions and renders draft notebooks; a measured run never uses it (`decisions(proposal=False)`
refuses while any owner slot is unfilled, and `ibench bench --sweep` calls exactly that).
"""
from __future__ import annotations

import json
import math
import re
import shlex
from dataclasses import dataclass, field, replace
from datetime import datetime
from importlib import resources
from pathlib import Path

import yaml

from .prereg import PLACEHOLDER
from .server import PRECISION_ARGS, canonical_json
from .workload import load_workload

OWNER_TO_SET = "OWNER TO SET"
# Every owner decision the plan needs, with its number in the spec. One refusal test per key (L-11).
OWNER_KEYS = {"models": "OD-1", "precisions": "OD-2", "concurrency": "OD-3", "repeats": "OD-4a",
              "spread_rule": "OD-4b", "spec_decode": "OD-5", "rerun_failed": "OD-6", "cells": "OD-7",
              "tp_comparison": "OD-8", "prefix_cache": "OD-9", "kaggle_hours": "OD-10"}
ROLES = ("small", "mid", "large")
SPEC_METHODS = {"ngram": "ngram", "draft_model": "draft"}      # vLLM method -> run.json spec_decode
SPEC_KEYS = {"ngram": {"method", "num_speculative_tokens", "prompt_lookup_max", "prompt_lookup_min"},
             "draft_model": {"method", "model", "revision", "num_speculative_tokens", "draft_tensor_parallel_size"}}
RERUN_RULES = ("none", "once")
LICENCES = ("apache-2.0", "mit")                             # the PRD's rule (DATA_CARD.md)
_ID_RE = re.compile(r"[a-z0-9][a-z0-9.-]{0,63}")
_SHA_RE = re.compile(r"[0-9a-f]{40}")


class PlanError(ValueError):
    """The sweep plan is invalid, or a measured run asked for a decision that is not made."""


def _unfilled(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip() or bool(PLACEHOLDER.search(value))     # PLACEHOLDER matches OWNER TO SET too
    return False


# ------------------------------------------------------------------ plan

@dataclass(frozen=True)
class Model:
    key: str
    id: str
    revision: str
    licence: str
    params_b: float
    vocab: int
    variants: dict[str, tuple[str, str]]

    def repo(self, precision: str) -> tuple[str, str]:
        """(HF id, revision) of this model at a precision."""
        if precision == "fp16":
            return self.id, self.revision
        if precision not in self.variants:
            raise PlanError(f"model {self.key} has no {precision} variant ({sorted(self.variants)})")
        return self.variants[precision]


@dataclass
class Plan:
    raw: dict
    path: str
    models: dict[str, Model] = field(default_factory=dict)

    @property
    def sweep_id(self) -> str:
        return self.raw["sweep_id"]

    @property
    def tag(self) -> str:
        return self.raw["tag"]

    def unfilled(self) -> list[str]:
        """Owner slots still to set: every OWNER_KEYS entry and the plan's prereg sha256. Empty when all are set."""
        owner = self.raw.get("owner") if isinstance(self.raw.get("owner"), dict) else {}
        out = [f"{od} {key}" for key, od in OWNER_KEYS.items() if key not in owner or _unfilled(owner[key])]
        sha = self.raw.get("prereg_sha256")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            out.append("prereg_sha256 (sha256 of docs/prereg.md with amendment 2)")
        return out

    def decisions(self, proposal: bool = False) -> dict:
        """The owner's decisions; with proposal=True the builder's recommendation (sizing only, never a run)."""
        if proposal:
            return dict(self.raw["proposal"])
        missing = self.unfilled()
        if missing:
            raise PlanError(f"the N3.1 plan has unfilled owner decisions: {', '.join(missing)} ({OWNER_TO_SET})")
        return dict(self.raw["owner"])


def builtin_plans() -> list[str]:
    return sorted(p.name[:-5] for p in resources.files("ibench.sweeps").iterdir() if p.name.endswith(".yaml"))


def load_plan(name_or_path: str | Path = "n31") -> Plan:
    p = Path(name_or_path)
    if not p.exists() and str(name_or_path) in builtin_plans():
        text = (resources.files("ibench.sweeps") / f"{name_or_path}.yaml").read_text(encoding="utf-8")
    elif p.is_file():
        text = p.read_text(encoding="utf-8")
    else:
        raise PlanError(f"no sweep plan {name_or_path} and no built-in plan of that name ({builtin_plans()})")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise PlanError("a sweep plan is a mapping")
    for key in ("sweep_id", "tag", "kaggle", "run_shape", "estimate", "models", "owner", "proposal"):
        if key not in raw:
            raise PlanError(f"the sweep plan has no {key!r}")
    plan = Plan(raw, str(name_or_path))
    for key, m in raw["models"].items():
        variants = {}
        for prec, v in (m.get("variants") or {}).items():
            if prec not in PRECISION_ARGS:
                raise PlanError(f"model {key}: unknown precision {prec!r}")
            if not _SHA_RE.fullmatch(str(v.get("revision", ""))):
                raise PlanError(f"model {key} {prec}: revision must be a 40-character commit sha")
            variants[prec] = (v["id"], v["revision"])
        if not _SHA_RE.fullmatch(str(m.get("revision", ""))):
            raise PlanError(f"model {key}: revision must be a 40-character commit sha")
        if m.get("licence") not in LICENCES:
            raise PlanError(f"model {key}: licence {m.get('licence')!r} is not one the PRD allows {LICENCES}; record "
                            "it in DATA_CARD.md and leave the model out")
        plan.models[key] = Model(key, m["id"], m["revision"], m["licence"], float(m["params_b"]), int(m["vocab"]),
                                 variants)
    return plan


# ------------------------------------------------------------------ blocks

@dataclass(frozen=True)
class Block:
    id: str
    role: str
    model_key: str
    model: str
    revision: str
    precision: str
    tp: int
    prefix_cache: bool
    spec_decode: str                       # off | ngram | draft (run.json)
    speculative_config: dict | None
    cell: str
    concurrency: tuple[int, ...]
    repeats: int
    requests: int
    warmup: int
    warmup_pass: bool
    max_model_len: int
    gpu_memory_utilization: float
    api: str
    weights_gb: float
    draft_weights_gb: float = 0.0
    draft_key: str | None = None
    group: str | None = None               # a comparison (on vs off, TP 1 vs 2) that must share one session

    @property
    def cuda_visible_devices(self) -> str:
        return ",".join(str(i) for i in range(self.tp))

    @property
    def speculative_json(self) -> str | None:
        return canonical_json(self.speculative_config) if self.speculative_config is not None else None

    @property
    def runs(self) -> int:
        return len(self.concurrency) * self.repeats

    @property
    def warmup_runs(self) -> int:
        return len(self.concurrency) if self.warmup_pass else 0

    def bench_argv(self, *, sweep: str, deadline_s: int, results: str) -> list[str]:
        """The `ibench bench` arguments (after the word bench) that run this block, and nothing else."""
        argv = ["--engine", "vllm", "--model", self.model, "--revision", self.revision, "--precision", self.precision,
                "--tp", str(self.tp), "--cell", self.cell, "--concurrency", ",".join(map(str, self.concurrency)),
                "--requests", str(self.requests), "--warmup", str(self.warmup), "--repeats", str(self.repeats)]
        if self.warmup_pass:
            argv.append("--warmup-pass")
        if self.prefix_cache:
            argv.append("--prefix-cache")
        argv += ["--spec-decode", self.spec_decode]
        if self.speculative_config is not None:
            argv += ["--speculative-config", self.speculative_json]
        argv += ["--api", self.api, "--provider", "kaggle", "--max-model-len", str(self.max_model_len),
                 "--gpu-memory-utilization", f"{self.gpu_memory_utilization:g}", "--deadline-s", str(deadline_s),
                 "--sweep", sweep, "--block", self.id, "--results", results]
        return argv


def _weights_gb(model: Model, precision: str, est: dict) -> float:
    return round(model.params_b * float(est["bytes_per_param"][precision]), 3)


def _block(plan: Plan, dec: dict, role: str, precision: str, cell: str, *, tp: int | None = None,
           prefix_cache: bool = False, spec: dict | None = None) -> Block:
    est, shape = plan.raw["estimate"], plan.raw["run_shape"]
    model = plan.models[dec["models"][role]]
    repo, rev = model.repo(precision)
    gb = _weights_gb(model, precision, est)
    need = 1 if gb <= float(est["fit_gb_per_gpu"]) else 2
    if tp is None:
        tp = need
    elif tp < need:
        raise PlanError(f"{model.key} {precision} ({gb} GB) does not fit {tp} GPU(s)")
    if tp > int(plan.raw["kaggle"]["host_gpus"]):
        raise PlanError(f"{model.key} {precision} needs {tp} GPUs; the host has {plan.raw['kaggle']['host_gpus']}")
    spec_decode, config, draft_gb, draft_key = "off", None, 0.0, None
    if spec is not None:
        method = spec["method"]
        if method not in SPEC_METHODS:
            raise PlanError(f"speculative method {method!r} is not planned ({sorted(SPEC_METHODS)})")
        config = {k: v for k, v in spec.items() if k != "draft"}
        if method == "draft_model":
            draft = plan.models[dec["models"][spec["draft"]]]
            if draft.vocab != model.vocab:
                raise PlanError(f"draft {draft.key} (vocab {draft.vocab}) cannot draft for {model.key} (vocab "
                                f"{model.vocab}): vLLM 0.34 needs the same vocabulary size")
            config.update(model=draft.id, revision=draft.revision, draft_tensor_parallel_size=1)
            draft_gb, draft_key = _weights_gb(draft, "fp16", est), draft.key
        extra = set(config) - SPEC_KEYS[method]
        if extra:
            raise PlanError(f"speculative config keys {sorted(extra)} are not allowed for {method}")
        spec_decode = SPEC_METHODS[method]
    bid = f"{role}-{precision}-tp{tp}-{cell}" + ("-pc" if prefix_cache else "") + \
        (f"-sd-{spec_decode}" if spec_decode != "off" else "")
    if not _ID_RE.fullmatch(bid):
        raise PlanError(f"block id {bid!r} is not a safe folder name")
    return Block(bid, role, model.key, repo, rev, precision, tp, prefix_cache, spec_decode, config, cell,
                 tuple(int(c) for c in dec["concurrency"]), int(dec["repeats"]), int(shape["requests"]),
                 int(shape["warmup"]), bool(shape["warmup_pass"]), int(shape["max_model_len"]),
                 float(shape["gpu_memory_utilization"]), str(shape["api"]), gb, draft_gb, draft_key)


def expand(plan: Plan, dec: dict) -> list[Block]:
    """Every block the decisions imply, in run order (grouped by model so a session downloads each model once)."""
    cells = load_workload(plan.raw["run_shape"]["workload"])
    for name in [*dec["cells"]["grid"], *dec["cells"].get("extra", []), dec["prefix_cache"]["cell"],
                 dec["spec_decode"]["cell"]]:
        cells.cell(name)                     # refuses an unknown cell
    for role in ROLES:
        if dec["models"].get(role) not in plan.models:
            raise PlanError(f"OD-1: role {role} names {dec['models'].get(role)!r}, not a model in the plan")
    for p in dec["precisions"]:
        if p not in PRECISION_ARGS:
            raise PlanError(f"OD-2: unknown precision {p!r}")
    if dec.get("rerun_failed") not in RERUN_RULES:
        raise PlanError(f"OD-6: rerun_failed must be one of {RERUN_RULES}")
    blocks: list[Block] = []

    def add(b: Block) -> None:
        if b.id not in {x.id for x in blocks}:
            blocks.append(b)

    def add_group(name: str, members: list[Block]) -> None:
        """A comparison runs in one session, on one host: its blocks move together, after the role's others. A
        block already in another group merges that group into this one."""
        ids = {b.id for b in members}
        merged = {b.group for b in blocks if b.id in ids and b.group}
        keep = [b for b in blocks if b.id not in ids and b.group not in merged]
        moved = [b for b in blocks if b.id not in ids and b.group in merged]
        blocks[:] = keep + [replace(b, group=name) for b in moved + members]

    for role in ROLES:
        model = plan.models[dec["models"][role]]
        for p in dec["precisions"]:
            if p != "fp16" and p not in model.variants:
                continue                     # no such checkpoint: listed by missing_variants(), never invented
            for cell in dec["cells"]["grid"]:
                add(_block(plan, dec, role, p, cell))
        if role in dec["cells"].get("extra_roles", ROLES):
            for cell in dec["cells"].get("extra", []):
                add(_block(plan, dec, role, dec["cells"]["extra_precision"], cell))
        tpc = dec["tp_comparison"]
        if tpc["model"] == role:
            add_group(f"{role}-tp", [_block(plan, dec, role, tpc["precision"], dec["cells"]["grid"][0], tp=tp)
                                     for tp in (1, 2)])
        pc = dec["prefix_cache"]
        if pc["model"] == role:
            add_group(f"{role}-pc", [_block(plan, dec, role, pc["precision"], pc["cell"], prefix_cache=on)
                                     for on in (False, True)])
        sd = dec["spec_decode"]
        if sd["target"] == role:              # the speculative-off baseline, then one block per method
            add_group(f"{role}-sd", [_block(plan, dec, role, sd["precision"], sd["cell"])]
                      + [_block(plan, dec, role, sd["precision"], sd["cell"], spec=m) for m in sd["methods"]])
    return blocks


def missing_variants(plan: Plan, dec: dict) -> list[str]:
    """Model x precision pairs the grid asks for that have no checkpoint in the plan (published, never invented)."""
    out = []
    for role in ROLES:
        model = plan.models[dec["models"][role]]
        out += [f"{role} {model.key} {p}" for p in dec["precisions"] if p != "fp16" and p not in model.variants]
    return out


# ------------------------------------------------------------------ estimates

@dataclass(frozen=True)
class Baseline:
    """N2.1's measured rerun: seconds per run at each level (from run.json started_at), engine start, setup."""
    run_s: dict[int, float]
    engine_start_s: float
    setup_s: float
    params_b: float
    weights_gb: float
    source: str
    requests: int = 64             # requests per timed run in the baseline (run time scales with it)


def _ts(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def baseline(repo: Path, plan: Plan) -> Baseline:
    base = Path(repo) / plan.raw["estimate"]["baseline"]
    record = json.loads(next((base / "logs").glob("*.json")).read_text())
    session = json.loads((base / "session.json").read_text())
    runs = []
    requests = set()
    for folder in ("raw", "warmup"):
        for f in sorted((base / folder).glob("*/run.json")):
            r = json.loads(f.read_text())
            runs.append((_ts(r["started_at"]), int(r["concurrency"]), folder))
            if folder == "raw":
                requests.add(int(r["requests"]))
    if len(requests) != 1:
        raise PlanError(f"baseline {plan.raw['estimate']['baseline']}: runs differ in requests per run {requests}")
    runs.sort()
    ends = [t for t, _, _ in runs[1:]] + [_ts(record["finished_at"])]
    per: dict[int, list[float]] = {}
    for (t, c, folder), end in zip(runs, ends, strict=True):
        if folder == "raw":          # timed runs only: a warm-up pass sends fewer requests
            per.setdefault(c, []).append(end - t)
    model = plan.models[plan.raw["estimate"]["baseline_model"]]
    return Baseline({c: round(sum(v) / len(v), 3) for c, v in sorted(per.items())},
                    round(runs[0][0] - _ts(record["started_at"]), 3), round(float(session["steps_min"]["setup"]) * 60, 3),
                    model.params_b, _weights_gb(model, "fp16", plan.raw["estimate"]), plan.raw["estimate"]["baseline"],
                    requests.pop())


def run_seconds(base: Baseline, conc: int) -> float:
    """A measured level's run time; log-log interpolation between measured levels; above the highest measured
    level the time stays flat (assumed: no throughput gain past it, and none lost)."""
    levels = sorted(base.run_s)
    if conc in base.run_s:
        return base.run_s[conc]
    if conc >= levels[-1]:
        return base.run_s[levels[-1]]
    if conc <= levels[0]:
        return base.run_s[levels[0]]
    lo = max(c for c in levels if c < conc)
    hi = min(c for c in levels if c > conc)
    w = (math.log(conc) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return math.exp(math.log(base.run_s[lo]) + w * (math.log(base.run_s[hi]) - math.log(base.run_s[lo])))


def cell_factor(plan: Plan, cell_name: str) -> float:
    est = plan.raw["estimate"]
    wl = load_workload(plan.raw["run_shape"]["workload"])
    base, cell = wl.cell("short"), wl.cell(cell_name)
    pw = float(est["prefill_weight"])
    cost = cell.output_tokens + (cell.prompt_tokens + cell.prefix_tokens) * pw
    return cost / (base.output_tokens + base.prompt_tokens * pw)


@dataclass(frozen=True)
class Estimate:
    start_s: float
    runs_s: float
    total_s: float                 # safety factor included
    factor: float


def estimate(plan: Plan, base: Baseline, block: Block, download: bool = True) -> Estimate:
    est = plan.raw["estimate"]
    factor = plan.models[block.model_key].params_b / base.params_b
    factor *= float(est["precision_time_factor"][block.precision])
    if block.tp > 1:
        factor /= block.tp * float(est["tp2_efficiency"])
    factor = max(1.0, factor) * cell_factor(plan, block.cell)        # never faster than the measured baseline
    gb = block.weights_gb + block.draft_weights_gb
    start = base.engine_start_s + max(0.0, gb - base.weights_gb) * float(est["load_s_per_gb"])
    if download:
        start += max(0.0, gb - base.weights_gb) / float(est["download_gb_per_s"])
    if block.tp > 1:
        start += float(est["tp2_start_extra_s"])
    runs = sum(run_seconds(base, c) for c in block.concurrency) * block.repeats
    if block.warmup_pass:            # a warm-up pass sends the warm-up requests, not a timed run's
        runs += sum(run_seconds(base, c) for c in block.concurrency) * block.warmup / block.requests
    runs *= factor * block.requests / base.requests
    total = (start + runs + float(est["block_overhead_s"])) * float(est["safety_factor"])
    return Estimate(round(start, 1), round(runs, 1), round(total, 1), round(factor, 4))


# ------------------------------------------------------------------ sessions

@dataclass
class Session:
    id: str
    blocks: list[Block]
    estimates: dict[str, Estimate]
    setup_s: float

    @property
    def estimate_h(self) -> float:
        return round((self.setup_s + sum(e.total_s for e in self.estimates.values())) / 3600, 3)


def sessions(plan: Plan, base: Baseline, blocks: list[Block]) -> list[Session]:
    """Pack blocks, in order, into sessions whose estimate (safety included) stays at or under the session cap. A
    model is downloaded once per session (its first block there pays the download). A block that alone exceeds the
    cap gets a session of its own, and `over_cap` reports it."""
    cap_s = float(plan.raw["kaggle"]["session_cap_h"]) * 3600
    setup = base.setup_s * float(plan.raw["estimate"]["safety_factor"])
    units: list[list[Block]] = []
    for b in blocks:                          # a group is one unit: its blocks never split across sessions
        if units and b.group is not None and units[-1][-1].group == b.group:
            units[-1].append(b)
        else:
            units.append([b])

    def est_in(s: Session | None, unit: list[Block]) -> dict[str, Estimate]:
        seen = {x.model for x in s.blocks} if s else set()
        out_: dict[str, Estimate] = {}
        for b in unit:
            out_[b.id] = estimate(plan, base, b, download=b.model not in seen)
            seen.add(b.model)
        return out_

    out: list[Session] = []
    cur: Session | None = None
    for unit in units:
        e = est_in(cur, unit)
        used = cur.setup_s + sum(x.total_s for x in cur.estimates.values()) if cur else 0.0
        if cur is None or used + sum(x.total_s for x in e.values()) > cap_s:
            cur = Session(f"s{len(out) + 1}", [], {}, setup)
            out.append(cur)
            e = est_in(cur, unit)
        cur.blocks.extend(unit)
        cur.estimates.update(e)
    return out


def over_cap(plan: Plan, ss: list[Session]) -> list[str]:
    cap = float(plan.raw["kaggle"]["session_cap_h"])
    return [s.id for s in ss if s.estimate_h > cap]


def block_deadline_s(plan: Plan, e: Estimate) -> int:
    return math.ceil(e.total_s * float(plan.raw["kaggle"]["deadline_factor"]))


def session_manifest(plan: Plan, session: Session, proposal: bool) -> dict:
    """What a session runs: its blocks in order, each one's exact bench command, GPUs and estimate. The notebook
    embeds it and writes it to results/sweep-manifest.json; `ibench land-sweep` checks the zip against it."""
    blocks = []
    for b in session.blocks:
        e = session.estimates[b.id]
        deadline = block_deadline_s(plan, e)
        blocks.append({
            "id": b.id, "model": b.model, "model_key": b.model_key, "revision": b.revision, "precision": b.precision,
            "tp": b.tp, "cuda_visible_devices": b.cuda_visible_devices, "prefix_cache": b.prefix_cache,
            "spec_decode": b.spec_decode, "speculative_config": b.speculative_json, "cell": b.cell,
            "concurrency": list(b.concurrency), "repeats": b.repeats, "requests": b.requests, "warmup": b.warmup,
            "warmup_pass": b.warmup_pass, "runs": b.runs, "warmup_runs": b.warmup_runs,
            "weights_gb": b.weights_gb + b.draft_weights_gb, "estimate_h": round(e.total_s / 3600, 3),
            "deadline_s": deadline,
            "step_budget_min": math.ceil(deadline / 60) + int(plan.raw["kaggle"]["step_slack_min"]),
            "bench_argv": b.bench_argv(sweep=plan.sweep_id, deadline_s=deadline, results=f"results/{b.id}"),
        })
    return {"sweep_id": plan.sweep_id, "session_id": session.id, "tag": plan.tag,
            "prereg_sha256": plan.raw.get("prereg_sha256"),
            "source": "proposal (owner decisions open; never a measured run)" if proposal else "owner decisions",
            "estimate_h": session.estimate_h, "blocks": blocks}


def plan_sessions(plan: Plan, repo: Path, proposal: bool) -> tuple[dict, list[Block], list[Session], Baseline]:
    dec = plan.decisions(proposal=proposal)
    base = baseline(repo, plan)
    blocks = expand(plan, dec)
    return dec, blocks, sessions(plan, base, blocks), base


def bench_command(argv: list[str], cuda_visible_devices: str, venv: str = "{VENV}") -> str:
    return f"CUDA_VISIBLE_DEVICES={cuda_visible_devices} {venv}/bin/ibench bench {shlex.join(argv)}"


def summary(plan: Plan, repo: Path, proposal: bool) -> str:
    dec, blocks, ss, base = plan_sessions(plan, repo, proposal)
    lines = [(f"sweep {plan.sweep_id} ({'PROPOSAL, owner decisions open' if proposal else 'owner decisions'}): "
              f"{len(blocks)} blocks, {sum(b.runs for b in blocks)} timed runs, "
              f"{sum(b.warmup_runs for b in blocks)} warm-up passes, {len(ss)} sessions"),
             (f"baseline {base.source}: run seconds per level {base.run_s}, engine start {base.engine_start_s} s, "
              f"setup {base.setup_s} s")]
    for s in ss:
        lines.append(f"  {s.id}: {s.estimate_h:.2f} h  " + ", ".join(
            f"{b.id} ({s.estimates[b.id].total_s / 3600:.2f} h)" for b in s.blocks))
    total = sum(s.estimate_h for s in ss)
    lines.append(f"total {total:.2f} h of {plan.raw['kaggle']['week_quota_h']} h a week (quota resets "
                 f"{plan.raw['kaggle']['quota_resets']}); over the session cap: {over_cap(plan, ss) or 'none'}")
    hours = dec.get("kaggle_hours")
    if isinstance(hours, dict) and "max_h" in hours:
        lines.append(f"OD-10 allows up to {hours['max_h']} h from {hours.get('from')}: "
                     + ("fits" if total <= float(hours["max_h"]) else f"OVER by {total - float(hours['max_h']):.2f} h"))
    gaps = missing_variants(plan, dec)
    if gaps:
        lines.append(f"no checkpoint for: {', '.join(gaps)}")
    return "\n".join(lines)


def check_bench_against_block(args, plan: Plan, block_id: str) -> list[str]:
    """Every bench setting a block fixes must be exactly the block's (a notebook cannot drift from the plan)."""
    dec = plan.decisions(proposal=False)
    blocks = {b.id: b for b in expand(plan, dec)}
    if block_id not in blocks:
        return [f"--block {block_id!r} is not a block of plan {plan.sweep_id} ({len(blocks)} blocks)"]
    b = blocks[block_id]
    want = {"engine": "vllm", "model": b.model, "revision": b.revision, "precision": b.precision, "tp": b.tp,
            "prefix_cache": b.prefix_cache, "spec_decode": b.spec_decode,
            "speculative_config": b.speculative_json, "cell": b.cell, "concurrency": list(b.concurrency),
            "requests": b.requests, "warmup": b.warmup, "repeats": b.repeats, "warmup_pass": b.warmup_pass,
            "max_model_len": b.max_model_len, "gpu_memory_utilization": b.gpu_memory_utilization, "api": b.api,
            "engine_arg": []}
    got = {k: getattr(args, k) for k in want}
    if got["speculative_config"] is not None:
        try:
            got["speculative_config"] = canonical_json(json.loads(got["speculative_config"]))
        except ValueError:
            pass
    return [f"--{k.replace('_', '-')} is {got[k]!r}, block {block_id} plans {v!r}" for k, v in want.items()
            if got[k] != v]


# ------------------------------------------------------------------ prereg amendment 2, from the plan

def _pct(v: object) -> str:
    return f"{float(v):g}%"


def _spec_method(m: dict, dec: dict, plan: Plan) -> str:
    if m["method"] == "ngram":
        return (f"ngram (num_speculative_tokens {m['num_speculative_tokens']}, prompt_lookup_max "
                f"{m['prompt_lookup_max']}, prompt_lookup_min {m['prompt_lookup_min']})")
    draft = plan.models[dec["models"][m["draft"]]]
    return (f"draft_model with the {m['draft']} model {draft.id} at {draft.revision} as the draft "
            f"(num_speculative_tokens {m['num_speculative_tokens']}, draft_tensor_parallel_size 1)")


def prereg_slots(plan: Plan, dec: dict) -> dict[str, str]:
    """Amendment 2's slot values, written from the plan's decisions. `ibench bench --sweep` refuses a measured run
    unless docs/prereg.md's amendment 2 says exactly this, so a plan whose decisions differ from the prereg never
    runs (`ibench sweep prereg` prints the section)."""
    shape, models = plan.raw["run_shape"], plan.models
    rule = dec["spread_rule"]
    spread = f"{_pct(rule['base_pct'])} for tokens/s and for TTFT at every concurrency level"
    if rule.get("ttft_pct_high") is not None and rule.get("high_from_concurrency") is not None:
        spread = (f"{_pct(rule['base_pct'])} for tokens/s at every concurrency level; TTFT {_pct(rule['base_pct'])} "
                  f"below concurrency {rule['high_from_concurrency']} and {_pct(rule['ttft_pct_high'])} from "
                  f"concurrency {rule['high_from_concurrency']} on")
    sd, cells, tpc, pc = dec["spec_decode"], dec["cells"], dec["tp_comparison"], dec["prefix_cache"]
    extra = (f"; {' and '.join(cells['extra'])} also for the {' and '.join(cells.get('extra_roles', ROLES))} models at "
             f"{cells['extra_precision']}") if cells.get("extra") else ""
    rerun = {"none": "none: a cell that fails its spread is published as FAIL and not re-run",
             "once": "once: a cell that fails its spread is re-run once in a later session; both runs are published"}
    return {
        "Models": "; ".join(f"{role} {models[dec['models'][role]].id} at {models[dec['models'][role]].revision}"
                            for role in ROLES) + " (each quantised precision from the checkpoint the plan pins)",
        "Precisions": ", ".join(dec["precisions"]) or "none on the grid (only the comparison blocks run)",
        "Concurrency levels": ", ".join(str(c) for c in dec["concurrency"]) + " (closed loop)",
        "Repeats": (f"{dec['repeats']} timed repeats per level of {shape['requests']} requests after "
                    f"{shape['warmup']} warm-up requests, after one untimed warm-up pass per level"),
        "Spread rule": f"{spread}, the spread as in D-4 and D-6",
        "Speculative decoding": (f"on the {sd['target']} model at {sd['precision']}, {sd['cell']} cell: "
                                 + " and ".join(_spec_method(m, dec, plan) for m in sd["methods"])
                                 + ", each against the same block with speculative decoding off"),
        "Re-run rule": rerun[dec["rerun_failed"]],
        "Workload cells": f"{', '.join(cells['grid'])} for every block{extra}",
        "Tensor parallel comparison": (f"the {tpc['model']} model at {tpc['precision']}, {cells['grid'][0]} cell, "
                                       "tensor parallel 1 vs 2"),
        "Prefix caching comparison": (f"the {pc['model']} model at {pc['precision']}, {pc['cell']} cell, prefix "
                                      "caching off vs on"),
    }


def prereg_drift(plan: Plan, slots: dict[str, str]) -> list[str]:
    """Each amendment 2 slot whose text is not what the plan's decisions say."""
    want = prereg_slots(plan, plan.decisions(proposal=False))
    return [f"amendment 2 slot '{label}' says {slots.get(label)!r}, the plan says {text!r}"
            for label, text in want.items() if slots.get(label) != text]
