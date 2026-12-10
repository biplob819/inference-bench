"""N4.1 (SGLang comparison): what SGLang v1.0.0 can run on Kaggle's T4 for N3.1's grid, and the GPU-hour estimate of
each grid option from N3.1's measured per-block minutes on the same T4s.

The estimate takes each block's measured vLLM minutes (fetch, bench, build and spread steps in
results/n31-<session>/session.json), multiplies them by an engine factor (SGLang over vLLM on the same block: not
measured, so the table shows 1.0, 1.5 and 2.0), adds a setup per session (SGLang's install and first JIT compiles: not
measured, assumed) and applies the N3.1 planner's safety factor. Sessions keep N3.1's session split, so each SGLang
block runs in a session of its own N3.1 session's shape. Every assumption is a named key of ASSUMPTIONS.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import sweep

# What SGLang v1.0.0 cannot run on sm75, with the source read at tag v1.0.0 (spec.md, "SGLang on a T4").
SGLANG_T4_UNSUPPORTED = {
    "gptq-int4": "GPTQ runs only as gptq_marlin on CUDA since v0.5.20 (#32114); GPTQMarlinConfig.get_min_capability "
                 "is 80 and query_marlin_supported_quant_types returns nothing below 80 "
                 "(python/sglang/srt/layers/quantization/gptq/gptq.py, marlin_utils.py)",
    "gptq-int8": "as gptq-int4 (uint8b128 is a Marlin type; no non-Marlin GPTQ kernel on CUDA)",
}
ASSUMPTIONS = {
    "setup_min_per_session": 15.0,     # assumed: SGLang install plus first JIT compiles; vLLM's setup was 1.2-3.9 min
    "safety": 1.5,                     # as the N3.1 planner (D-9.3)
    "engine_factors": (1.0, 1.5, 2.0),  # SGLang minutes over vLLM minutes per block: not measured
    "start_check_starts": 6,           # OD-2 (a): engine starts in the start check
    "start_min_per_start": 5.0,        # assumed: download, load and health check of a small model
}
GRID_OPTIONS = {
    "full": "every N3.1 block (needs sm80 for GPTQ: a rented L4, OD-1 b)",
    "t4": "N3.1's blocks without GPTQ (OD-4 a)",
    "t4-no-sd": "as t4, without the two speculative blocks (OD-4 a with OD-6 c)",
    "t4-fp16-tp": "fp16 blocks and the 7B AWQ TP 1 vs 2 group, no speculative blocks (OD-4 b)",
}


def _blocks(repo: Path) -> list[sweep.Block]:
    plan = sweep.load_plan("n31")
    _, blocks, _, _ = sweep.plan_sessions(plan, repo, proposal=False)
    return blocks


def grid(repo: Path, option: str) -> list[str]:
    """The N3.1 block ids an N4.1 grid option keeps, in N3.1's order."""
    if option not in GRID_OPTIONS:
        raise ValueError(f"unknown grid option {option!r} ({sorted(GRID_OPTIONS)})")
    blocks = _blocks(repo)
    if option == "full":
        return [b.id for b in blocks]
    keep = [b for b in blocks if b.precision not in SGLANG_T4_UNSUPPORTED]
    if option in ("t4-no-sd", "t4-fp16-tp"):
        keep = [b for b in keep if b.spec_decode == "off"]
    if option == "t4-fp16-tp":
        keep = [b for b in keep if b.precision == "fp16" or (b.group or "").endswith("-tp")]
    return [b.id for b in keep]


def _landed_sessions(repo: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((repo / "results").glob("n31-s*/session.json"))]


def measured_block_minutes(repo: Path) -> dict[str, float]:
    """block id -> measured minutes of its fetch, bench, build and spread steps, from the landed N3.1 sessions."""
    return {b: float(sum(info["minutes"].values())) for s in _landed_sessions(repo) for b, info in s["blocks"].items()}


def _session_of(repo: Path) -> dict[str, str]:
    return {b: s["session_id"] for s in _landed_sessions(repo) for b in s["blocks"]}


def estimate(repo: Path, option: str, engine_factor: float = 1.0) -> dict:
    blocks = grid(repo, option)
    minutes = measured_block_minutes(repo)
    missing = [b for b in blocks if b not in minutes]
    if missing:
        raise ValueError(f"no measured N3.1 minutes for {missing}")
    sessions = sorted({_session_of(repo)[b] for b in blocks})
    total = (sum(minutes[b] for b in blocks) * engine_factor
             + len(sessions) * ASSUMPTIONS["setup_min_per_session"]) * ASSUMPTIONS["safety"]
    return {"option": option, "blocks": len(blocks), "cells": 4 * len(blocks), "sessions": len(sessions),
            "engine_factor": engine_factor, "vllm_block_minutes": round(sum(minutes[b] for b in blocks), 2),
            "hours": round(total / 60, 2)}


def start_check_hours() -> float:
    a = ASSUMPTIONS
    return round((a["setup_min_per_session"] + a["start_check_starts"] * a["start_min_per_start"]) * a["safety"] / 60,
                 2)
