"""N4.1 OD-2 (D-16): the SGLang start check on Kaggle's 2x T4. A start check, not a scored run.

Six engine starts of SGLang 1.0.0 (OD-3 a) on the T4, the ones OD-2 (a) names: 0.5B fp16, 0.5B AWQ, 0.5B fp16 at
TP 2, 0.5B fp16 with the radix cache on, and NGRAM and STANDALONE on 1.5B fp16, all with triton attention (OD-5 a).
Each start launches the engine with the N4.1 launch command (`ibench.server`), waits for health, sends a few untimed
requests, records start or no start, each request's status and text, and keeps the engine log; then stops it.

No timing is taken or written: no TTFT, ITL, tokens/s or wall time per request (the notebook's step minutes and
session hours are compute accounting for docs/compute-log.md, as in every session). Nothing here is scored, and no
run record, tidy table or spread report is written, so nothing can be landed or reported as a result. What started
sets the N4.1 plan and amendment 3 (OD-2, D-16).

A start counts only if it started, every request came back ok, and the engine was still alive before ibench stopped
it (`counts`). Session s1 (tag v0.4.0) counted none: every engine died in flashinfer's JIT link, `cannot find -lcuda`,
because the Kaggle image has the driver's libcuda.so.1 but no linkable libcuda.so (L-18). Setup now links one
(`link_libcuda`) and exports it to every start, and fails fast, recorded, when there is none.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from . import server, sweep

# The start check is finished: session s2 ran from tag v0.4.1 (results/n41-start-check/s2). Its notebook is pinned to
# that tag and that ibench version, not to this checkout's version, so it stays the one that ran (N4.1 record fix
# made in N5.1's sequence on the orchestrator's call, 2026-12-11).
TAG = "v0.4.1"                        # the inference-bench tag the start-check notebook clones
IBENCH_VERSION = "0.4.1"              # the ibench version that tag carries
SGLANG_SPEC = "sglang==1.0.0"         # OD-3 a: PyPI 1.0.0 = tag v1.0.0, commit below (spec, "SGLang on a T4")
SGLANG_COMMIT = "168f85b3a1d85935da845cef2dd7fdd777329db1"
RESULTS = "results/n41-start-check"
LABEL = "start check, not scored"
MAX_MODEL_LEN = 4096                  # as N3.1's blocks
MEM_FRACTION = 0.85                   # as N3.1's gpu_memory_utilization, as --mem-fraction-static
REQUESTS = 3
MAX_TOKENS = 16
PROMPTS = ("The capital of France is", "Write one sentence about the sea.", "1, 2, 3, 4, 5,")
BUDGET = {
    "setup_min": 30,       # clone, uv, a venv with SGLang 1.0.0 (torch, flashinfer, sglang-kernel) and ibench
    "gpu_wait_min": 2,     # per start: wait for its GPUs to be free of the last engine (GPU_WAIT_S), then go on
    "start_min": 20,       # per start: engine start (first JIT compiles, CUDA graphs), requests, stop
    "package_min": 5,      # session record, pip freeze and the zip
    "session_min": 2,      # the session-record cell
}
HEALTH_TIMEOUT_S = 900     # inside start_min: the engine must be healthy in 15 min
GPU_FREE_MAX_USED_MIB = 500  # a GPU counts as free of the last start's engine below this (an idle T4 shows ~0-3 MiB)
GPU_WAIT_S = 120           # inside gpu_wait_min: how long a start waits for that, polling; then it runs anyway
# Where the NVIDIA driver puts libcuda.so.1 on Linux images, after `ldconfig -p` (session s1, L-18).
LIBCUDA_DIRS = ("/usr/lib/x86_64-linux-gnu", "/usr/local/nvidia/lib64", "/usr/lib64", "/usr/local/nvidia/lib")
LIBCUDA_DIR = "/tmp/iblibcuda"   # writable, outside /kaggle/working: holds the libcuda.so link the JIT links against
REQUEST_TIMEOUT_S = 120


@dataclass(frozen=True)
class Start:
    id: str
    role: str                    # N3.1 plan role: small = Qwen2.5-0.5B-Instruct, mid = Qwen2.5-1.5B-Instruct
    precision: str
    tp: int
    radix: bool                  # SGLang's radix (prefix) cache: on is SGLang's default, off is --disable-radix-cache
    speculative: str | None      # None, NGRAM or STANDALONE (SGLang's own defaults for each, recorded in the command)
    what: str


STARTS = (
    Start("small-fp16-tp1", "small", "fp16", 1, False, None, "0.5B fp16"),
    Start("small-awq-int4-tp1", "small", "awq-int4", 1, False, None, "0.5B AWQ int4 (SGLang's awq: dequantize path)"),
    Start("small-fp16-tp2", "small", "fp16", 2, False, None, "0.5B fp16 at TP 2 (both T4s)"),
    Start("small-fp16-tp1-radix-on", "small", "fp16", 1, True, None, "0.5B fp16 with the radix cache on"),
    Start("mid-fp16-tp1-ngram", "mid", "fp16", 1, False, "NGRAM", "1.5B fp16 with NGRAM speculative decoding"),
    Start("mid-fp16-tp1-standalone", "mid", "fp16", 1, False, "STANDALONE",
          "1.5B fp16 with STANDALONE speculative decoding, Qwen2.5-0.5B-Instruct fp16 drafting"),
)
DRAFT_ROLE = "small"             # OD-6 (a): Qwen2.5-0.5B drafting for 1.5B fp16, as N3.1's draft block


def _plan() -> tuple[sweep.Plan, dict]:
    plan = sweep.load_plan("n31")
    return plan, plan.decisions(proposal=False)


def _start(start_id: str) -> Start:
    for s in STARTS:
        if s.id == start_id:
            return s
    raise ValueError(f"--start {start_id!r} is not one of the start check's starts {[s.id for s in STARTS]}")


def manifest() -> dict:
    """Every start with its model, revision, draft and weights (from the N3.1 plan's checkpoints), and its command."""
    plan, dec = _plan()
    est = plan.raw["estimate"]
    out = []
    for s in STARTS:
        model = plan.models[dec["models"][s.role]]
        repo, rev = model.repo(s.precision)
        draft = plan.models[dec["models"][DRAFT_ROLE]] if s.speculative == "STANDALONE" else None
        out.append({**asdict(s), "model": repo, "revision": rev,
                    "draft_model": draft.id if draft else None, "draft_revision": draft.revision if draft else None,
                    "weights_gb": sweep._weights_gb(model, s.precision, est),
                    "draft_weights_gb": sweep._weights_gb(draft, "fp16", est) if draft else None,
                    "cuda_visible_devices": ",".join(str(i) for i in range(s.tp)),
                    "argv": ["--start", s.id, "--results", RESULTS]})
    k = plan.raw["kaggle"]
    seen: set[tuple[str, str]] = set()
    for m in out:
        want = [(m["model"], m["revision"], m["weights_gb"])]
        if m["draft_model"]:
            want.append((m["draft_model"], m["draft_revision"], m["draft_weights_gb"]))
        new = [w for w in want if (w[0], w[1]) not in seen]
        seen.update((w[0], w[1]) for w in want)
        m["fetch"] = [[r, v] for r, v, _ in new]
        gb = sum(g for _, _, g in new)
        m["fetch_budget_min"] = (math.ceil(gb / float(est["download_gb_per_s"]) * float(k["fetch_slowdown"]) / 60)
                                 + int(k["fetch_floor_min"])) if new else 0
    return {"check": "n41-start-check", "label": LABEL, "tag": TAG, "sglang": SGLANG_SPEC,
            "sglang_commit": SGLANG_COMMIT, "requests_per_start": REQUESTS, "max_tokens": MAX_TOKENS,
            "budget_min": dict(BUDGET), "health_timeout_s": HEALTH_TIMEOUT_S, "libcuda_dir": LIBCUDA_DIR,
            "gpu_free_max_used_mib": GPU_FREE_MAX_USED_MIB, "gpu_wait_s": GPU_WAIT_S,
            "session_max_h": float(k["session_max_h"]), "starts": out}


def worst_case_h(man: dict | None = None) -> float:
    """The most GPU hours the check can use: every step at its full budget, capped at Kaggle's session limit."""
    man = man or manifest()
    b = man["budget_min"]
    minutes = (b["setup_min"] + b["session_min"] + b["package_min"]
               + sum(s["fetch_budget_min"] + b["gpu_wait_min"] + b["start_min"] for s in man["starts"]))
    return round(min(minutes / 60, man["session_max_h"]), 2)


def counts(rec: dict) -> bool:
    """The reading rule: a start counts only if it started, every request it sent came back ok (3 of 3), and the
    engine was still alive just before ibench stopped it. The requests sent are the record's requests list; a record
    that also names `requests_sent` (from v0.5.0) must agree with it (v0.4.1's records have no such field)."""
    sent = len(rec.get("requests") or [])
    named = rec.get("requests_sent")
    return (rec.get("started") is True and sent == REQUESTS and rec.get("requests_ok") == sent
            and (named is None or named == sent) and rec.get("engine_alive_before_stop") is True)


def _ldconfig_text() -> str:
    for exe in ("ldconfig", "/sbin/ldconfig", "/usr/sbin/ldconfig"):
        try:
            return subprocess.run([exe, "-p"], capture_output=True, text=True, check=False, timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            continue
    return ""


def find_libcuda(ldconfig_text: str, dirs: tuple[str, ...] | list[str] = LIBCUDA_DIRS) -> tuple[str | None, list[str]]:
    """The driver's libcuda.so.1: `ldconfig -p`'s entries first (x86-64 before others), then the driver folders.
    Returns (the first that is a file, every path checked)."""
    entries = [ln.strip() for ln in ldconfig_text.splitlines() if ln.strip().startswith("libcuda.so.1 ") and "=>" in ln]
    entries.sort(key=lambda ln: "x86-64" not in ln)
    checked = [ln.split("=>", 1)[1].strip() for ln in entries] + [f"{d}/libcuda.so.1" for d in dirs]
    checked = list(dict.fromkeys(checked))
    return next((c for c in checked if os.path.isfile(c)), None), checked


def link_env(dest: Path) -> dict[str, str]:
    """What the engines' JIT links need: gcc's LIBRARY_PATH and flashinfer's FLASHINFER_EXTRA_LDFLAGS (read by
    flashinfer 0.7.4's flashinfer/jit/cpp_ext.py) both name the folder with libcuda.so, ahead of what was set."""
    lp, fl = os.environ.get("LIBRARY_PATH"), os.environ.get("FLASHINFER_EXTRA_LDFLAGS")
    return {"LIBRARY_PATH": ":".join([str(dest)] + ([lp] if lp else [])),
            "FLASHINFER_EXTRA_LDFLAGS": " ".join([f"-L{dest}"] + ([fl] if fl else []))}


def link_libcuda(dest: Path, ldconfig_text: str | None = None,
                 dirs: tuple[str, ...] | list[str] | None = None) -> dict:
    """Find the driver's libcuda.so.1 and link it as <dest>/libcuda.so, so `-lcuda` resolves at link time (L-18).
    The record says what was found, where it points, every path checked, and the environment to export; with none
    found it links nothing and its env is empty."""
    found, checked = find_libcuda(_ldconfig_text() if ldconfig_text is None else ldconfig_text,
                                  LIBCUDA_DIRS if dirs is None else dirs)
    rec = {"found": found, "real_path": os.path.realpath(found) if found else None, "link": None, "checked": checked,
           "env": {}}
    if found:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        link = dest / "libcuda.so"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(found)
        rec.update(link=str(link), env=link_env(dest))
    return rec


def command(start_id: str, port: int, host: str = "127.0.0.1") -> list[str]:
    """The SGLang launch command of one start: the N4.1 command (every recorded setting explicit), plus SGLang's
    speculative algorithm for the two speculative starts, with SGLang's own defaults for its step and token counts."""
    s = _start(start_id)
    m = next(x for x in manifest()["starts"] if x["id"] == s.id)
    spec = server.EngineSpec(engine="sglang", model=m["model"], precision=s.precision, tp_size=s.tp, port=port,
                             host=host, prefix_cache=s.radix, revision=m["revision"], max_model_len=MAX_MODEL_LEN,
                             gpu_memory_utilization=MEM_FRACTION)
    cmd = server.engine_command(spec)
    if s.speculative == "NGRAM":
        cmd += ["--speculative-algorithm", "NGRAM"]
    elif s.speculative == "STANDALONE":
        cmd += ["--speculative-algorithm", "STANDALONE", "--speculative-draft-model-path", m["draft_model"],
                "--speculative-draft-model-revision", m["draft_revision"]]
    return cmd


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def run_start(start_id: str, results: Path, cmd: list[str] | None = None, port: int = 0,
              health_timeout_s: float = HEALTH_TIMEOUT_S) -> dict:
    """One start: launch, wait for health, send REQUESTS untimed completions, stop. Writes <results>/<start>/start.json
    (no timing) and keeps the engine log there; logs/engine.json names the engine's process group for the notebook's
    kill step. Returns the record. Never raises on an engine that does not start: that is the check's answer."""
    s = _start(start_id)
    folder = Path(results) / s.id
    if folder.exists():
        raise ValueError(f"{folder} exists: each start is checked once per session")
    m = next(x for x in manifest()["starts"] if x["id"] == s.id)
    if port == 0:
        port = server._free_port("127.0.0.1")
    cmd = cmd or command(s.id, port)
    log = folder / "engine.log"
    pg = folder / "logs" / "engine.json"
    spec = server.EngineSpec(engine="sglang", model=m["model"], port=port, revision=m["revision"])
    eng = server.EngineServer(spec, log, health_timeout_s=health_timeout_s, command=cmd,
                              on_spawn=lambda pgid: _write(pg, {"engine_pgid": pgid, "engine_stopped": False}))
    rec = {"check": "n41-start-check", "label": LABEL, "start": s.id, "what": s.what, "model": m["model"],
           "revision": m["revision"], "draft_model": m["draft_model"], "draft_revision": m["draft_revision"],
           "engine_command": cmd, "engine_version": server.engine_version("sglang"), "started": False,
           "start_error": None, "requests": [], "requests_ok": 0, "engine_exit_code": None,
           "engine_log": "engine.log",
           "link_env": {k: os.environ.get(k) for k in ("LIBRARY_PATH", "FLASHINFER_EXTRA_LDFLAGS", "CUDA_HOME")}}
    try:
        eng.start()
        rec["started"] = True
        for prompt in PROMPTS[:REQUESTS]:
            rec["requests"].append(_request(eng.base_url, m["model"], prompt))
    except server.EngineError as exc:
        rec["start_error"] = str(exc)
    finally:
        rec["engine_alive_before_stop"] = eng.alive()
        eng.stop()
        rec["engine_exit_code"] = eng.exit_code()
        if pg.is_file():
            _write(pg, {**json.loads(pg.read_text()), "engine_stopped": True})
    rec["requests_ok"] = sum(r["ok"] for r in rec["requests"])
    rec["requests_sent"] = len(rec["requests"])
    _write(folder / "start.json", rec)
    return rec


def _request(base_url: str, model: str, prompt: str) -> dict:
    """One untimed completion: its HTTP status, whether it returned text, its text and token count; no timing."""
    body = {"model": model, "prompt": prompt, "max_tokens": MAX_TOKENS, "temperature": 0.0, "stream": False}
    try:
        r = httpx.post(f"{base_url}/v1/completions", json=body, timeout=REQUEST_TIMEOUT_S)
    except httpx.HTTPError as exc:
        return {"prompt": prompt, "status": None, "ok": False, "text": None, "output_tokens": None,
                "error": f"{type(exc).__name__}: {exc}"}
    try:
        data = r.json()
        text = data["choices"][0]["text"]
        tokens = (data.get("usage") or {}).get("completion_tokens")
    except (ValueError, KeyError, IndexError, TypeError):
        return {"prompt": prompt, "status": r.status_code, "ok": False, "text": None, "output_tokens": None,
                "error": r.text[:500]}
    ok = r.status_code == 200 and isinstance(text, str) and bool(text.strip())
    return {"prompt": prompt, "status": r.status_code, "ok": ok, "text": text, "output_tokens": tokens,
            "error": None if ok else r.text[:500]}
