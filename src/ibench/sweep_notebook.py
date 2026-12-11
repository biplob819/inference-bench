"""Render one Kaggle notebook per N3.1 session from the plan (`ibench sweep notebooks`).

Built from the N2.1 notebook and its fixes: the step helper (own process group, time budget, SIGTERM then SIGKILL,
engine groups named in bench records killed after every step), `rm -rf results` after the clone (L-15),
CUDA_DEVICE_ORDER=PCI_BUS_ID, the prereg sha256 pin, session.json and the zip always written, and no cell that raises.
What is new for a sweep: one bench, build and spread step per block, a block's failure recorded without stopping the
next block, a session clock that skips a block it cannot finish, a fetch step before the first bench of each checkpoint,
a model's weights deleted after its last block, and the clone kept out of /kaggle/working, which Kaggle saves (L-16).
The committed notebooks must equal what this renders (tests/test_n31_notebook.py), so they never drift from the plan.

N4.1's notebooks (plan `engine: sglang`) are the same cells with SGLang in vLLM's place: no wheel picker (the driver's
CUDA version is still probed for the session record), `ENGINE_SPEC` installed, the driver's libcuda.so.1 linked under
/tmp and exported to every bench (L-18), SGLang's versions and the link in session.json, and n41_<session> names. They
are made from the N3.1 templates by exact replacements (`_swap`), so the N3.1 notebooks render byte for byte as before.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import __version__, sweep

NOTEBOOK_DIR = Path("notebooks") / "kaggle" / "n31"


def notebook_dir(plan: sweep.Plan | None = None) -> Path:
    return Path("notebooks") / "kaggle" / (plan.sweep_id if plan else "n31")


def notebook_path(session_id: str, plan: sweep.Plan | None = None) -> Path:
    sid = plan.sweep_id if plan else "n31"
    return notebook_dir(plan) / f"{sid}_{session_id}.ipynb"


def manifest_path(session_id: str, plan: sweep.Plan | None = None) -> Path:
    sid = plan.sweep_id if plan else "n31"
    return notebook_dir(plan) / f"{sid}_{session_id}.manifest.json"


def _swap(text: str, pairs: list[tuple[str, str]]) -> str:
    """Exact replacements, each of a string that occurs exactly once (a template change cannot slip through)."""
    for old, new in pairs:
        if text.count(old) != 1:
            raise ValueError(f"template text occurs {text.count(old)} times, want 1: {old[:60]!r}")
        text = text.replace(old, new)
    return text


_HELPERS = r'''import collections
import hashlib
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import threading
import time

TAG = "{tag}"            # the inference-bench tag this session clones (N3.1)
SESSION = "{session}"
PREREG_SHA256 = "{prereg}"  # docs/prereg.md with amendment 2 (N3.1); setup refuses any other prereg
WORK = "/kaggle/working"   # Kaggle saves this folder as the session's output: only the results zip goes here (L-16)
REPO = "/tmp/ibclone"      # the clone, its .git and its results/ stay outside the saved output
VENV = "/tmp/ibvenv"      # outside /kaggle/working, so the venv is not saved as notebook output
HF_HOME = "/tmp/hf"       # model weights outside /kaggle/working: never saved as output, deleted after last use
VLLM_SPEC = None          # None = choose from the driver's CUDA version below
SESSION_MAX_S = {session_max_s}    # Kaggle's GPU session limit (the shorter published one); blocks that cannot finish
PACKAGE_RESERVE_S = 900   # before it are skipped, recorded, and the session record and zip are still written
KILL_GRACE_S = 30         # after SIGTERM at a budget, before SIGKILL: ibench bench stops its engine in this time
MANIFEST = json.loads(r"""{manifest}""")
BUDGET_MIN = {{"setup": {setup_min}, "package": {package_min}}}
for _b in MANIFEST["blocks"]:
    BUDGET_MIN.update({{f"fetch:{{_b['id']}}": _b["fetch_budget_min"], f"bench:{{_b['id']}}": _b["step_budget_min"],
                       f"build:{{_b['id']}}": {build_min}, f"spread:{{_b['id']}}": {spread_min}}})
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"    # CUDA's GPU i is nvidia-smi's GPU i, which ibench samples
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"        # the host's two T4s; each bench command narrows it to its block's
os.environ["HF_HOME"] = HF_HOME
T0 = time.time()
STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
STEPS = {{}}                            # minutes per step
EXIT = {{}}                             # last exit code per step
TAIL = collections.deque(maxlen=60)   # the last output lines, for session.json if a step fails
FAILED = None                         # a failed session step (setup): every block is skipped
BLOCKS = {{}}                           # per block: what happened (session.json "blocks")


def _killpg(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _engine_groups():
    """Engine process groups that a bench record names and that bench has not marked stopped (any block)."""
    groups = []
    for root, _dirs, files in os.walk(f"{{REPO}}/results"):
        if os.path.basename(root) != "logs":
            continue
        for name in sorted(n for n in files if n.endswith(".json")):
            try:
                with open(f"{{root}}/{{name}}") as f:
                    rec = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(rec, dict) and isinstance(rec.get("engine_pgid"), int) and rec.get("engine_stopped") is not True:
                groups.append(rec["engine_pgid"])
    return groups


def run(step, cmd, cwd=None):
    """One step as its own process group, streamed. At its time budget it gets SIGTERM, then SIGKILL after
    KILL_GRACE_S; after every step, SIGKILL goes to its group and to any engine group bench left running. Records
    the exit code; raises on failure. (The N2.1 notebook's helper.)"""
    cwd = REPO if cwd is None else cwd
    print(f"== {{step}} (budget {{BUDGET_MIN[step]}} min): {{cmd}}", flush=True)
    start = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)

    def kill():
        _killpg(p.pid, signal.SIGKILL)
        for group in _engine_groups():   # the engine has its own group; bench names it in its record
            _killpg(group, signal.SIGKILL)

    def over_budget():
        _killpg(p.pid, signal.SIGTERM)   # ibench bench stops its engine on SIGTERM
        try:
            p.wait(timeout=KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            pass
        kill()

    left = BUDGET_MIN[step] * 60 - STEPS.get(step, 0.0) * 60
    timer = threading.Timer(max(1.0, left), over_budget)
    timer.start()
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            TAIL.append(line.rstrip())
        p.wait()
    finally:
        timer.cancel()
        kill()  # no orphan, engine included, may keep the pipe or the GPU after the step
        STEPS[step] = round(STEPS.get(step, 0.0) + (time.time() - start) / 60, 2)
        EXIT[step] = p.returncode
    if p.returncode != 0:
        over = " (killed at its time budget)" if STEPS[step] >= BUDGET_MIN[step] else ""
        raise RuntimeError(f"step {{step}} failed (exit {{p.returncode}}){{over}} after {{STEPS[step]}} min")


def measured(step, cmd, cwd=None):
    """A session step (setup): a failure is recorded and every block is skipped; the session record and the zip
    are still written (results are published pass or fail)."""
    global FAILED
    if FAILED is not None:
        print(f"== {{step}}: skipped, {{FAILED['step']}} failed", flush=True)
        return False
    try:
        run(step, cmd, cwd)
        return True
    except Exception as exc:  # noqa: BLE001 - recorded, then packaged
        FAILED = {{"step": step, "error": str(exc), "tail": list(TAIL)[-40:]}}
        print(f"!! {{step}} FAILED: {{exc}}", flush=True)
        return False


def block_step(block_id, step, cmd):
    """A block's step: a failure is recorded for that block only, its later steps are skipped, and the next block
    still runs (a kernel that will not start on a T4 is a result, published, not the end of the session)."""
    info = BLOCKS.setdefault(block_id, {{"failed_step": None, "error": None, "error_tail": None, "skipped": None}})
    if FAILED is not None:
        info["skipped"] = info["skipped"] or f"session step {{FAILED['step']}} failed"
        return False
    if info["failed_step"] or info["skipped"]:
        return False
    try:
        run(step, cmd)
        return True
    except Exception as exc:  # noqa: BLE001 - recorded, then packaged
        info.update(failed_step=step, error=str(exc), error_tail=list(TAIL)[-40:])
        print(f"!! {{step}} FAILED: {{exc}}", flush=True)
        return False
'''

_CUDA = r'''import re

# PyPI's vLLM wheels after 0.32 target CUDA 13: on a CUDA 13 driver take vllm==0.34.0, pinned (N2.1 ran on it). On an
# older driver take the CUDA 12.9 build of 0.32.0 from the vLLM wheel index; PyPI's own vllm==0.32.0 would pull a CUDA
# 13 torch and fail to start.
EXTRA = ""
cuda = None
try:
    head = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True, timeout=60).stdout
    cuda = float(re.search(r"CUDA Version:\s*([\d.]+)", head).group(1))
except Exception as exc:  # noqa: BLE001 - no GPU: recorded, and every step below is skipped
    FAILED = {"step": "detect-gpu", "error": f"{type(exc).__name__}: {exc}", "tail": []}
    print(f"!! detect-gpu FAILED: {exc}", flush=True)
if VLLM_SPEC is None and cuda is not None:
    if cuda >= 13.0:
        VLLM_SPEC, EXTRA = "vllm==0.34.0", ""
    else:
        VLLM_SPEC, EXTRA = "vllm==0.32.0", "--extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129"
print(f"driver supports CUDA {cuda} -> installing {VLLM_SPEC} {EXTRA}")
'''

_SETUP = r'''measured("setup", f"rm -rf {REPO} && git clone -q --depth 1 --branch {TAG} https://github.com/biplob819/inference-bench {REPO}", cwd=WORK)
measured("setup", f"python3 -c \"import hashlib, sys; h = hashlib.sha256(open('docs/prereg.md', 'rb').read()).hexdigest(); sys.exit(None if h == '{PREREG_SHA256}' else 'prereg sha256 ' + h + ' is not the pinned {PREREG_SHA256} (N3.1)')\"")
# The checkout carries the sessions committed under results/. This session starts from an empty results/, so every
# block's build, spread and the zip cover this session alone (L-15).
measured("setup", "rm -rf results && mkdir results")
measured("setup", "pip install -q uv", cwd=WORK)
measured("setup", f"uv venv -q --python 3.11 {VENV}", cwd=WORK)
measured("setup", f'uv pip install -q --python {VENV}/bin/python {EXTRA} "{VLLM_SPEC}" -e {REPO}', cwd=WORK)
measured("setup", f"{VENV}/bin/python -c \"import torch, vllm, ibench; assert torch.cuda.device_count() >= 2, 'want two T4s'; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda, '| ibench', ibench.__version__)\"", cwd=WORK)
if FAILED is None:
    os.makedirs(f"{REPO}/results", exist_ok=True)
    with open(f"{REPO}/results/sweep-manifest.json", "w") as f:
        json.dump(MANIFEST, f, indent=2, sort_keys=True)
'''

_BLOCKS = r'''# Every block of this session, in order: one engine start each (bench), then its tables (build) and its spread report
# (spread), into results/<block>/. A block's failure is recorded and the next block still runs. A block that cannot
# finish inside Kaggle's session limit is skipped, recorded, so the session record and the zip are still written.
# A checkpoint the session has not used yet is fetched first, in its own step and budget, so the engine start (and its
# health timeout) only loads weights from the cache.
last_use = {}
for i, b in enumerate(MANIFEST["blocks"]):
    for repo_id in [b["model"]] + ([b["draft_model"]] if b["draft_model"] else []):
        last_use[repo_id] = i
fetched = set()
for i, b in enumerate(MANIFEST["blocks"]):
    bid = b["id"]
    BLOCKS.setdefault(bid, {"failed_step": None, "error": None, "error_tail": None, "skipped": None})
    want = [(b["model"], b["revision"])] + ([(b["draft_model"], b["draft_revision"])] if b["draft_model"] else [])
    need = [w for w in want if w not in fetched]
    fetched.update(want)
    left = SESSION_MAX_S - PACKAGE_RESERVE_S - (time.time() - T0)
    budget_s = (b["step_budget_min"] + BUDGET_MIN[f"build:{bid}"] + BUDGET_MIN[f"spread:{bid}"]
                + (BUDGET_MIN[f"fetch:{bid}"] if need else 0)) * 60
    if FAILED is None and budget_s > left:
        BLOCKS[bid]["skipped"] = f"not enough session time left ({left / 60:.0f} min) for its budget"
        print(f"== {bid}: skipped, {BLOCKS[bid]['skipped']}", flush=True)
    else:
        bench = f"CUDA_VISIBLE_DEVICES={b['cuda_visible_devices']} {VENV}/bin/ibench bench " + shlex.join(b["bench_argv"])
        fetch = (f"{VENV}/bin/python -c \"import sys; from huggingface_hub import snapshot_download; "
                 "[snapshot_download(r, revision=v) for r, v in zip(sys.argv[1::2], sys.argv[2::2])]\" "
                 + shlex.join([x for pair in need for x in pair]))
        if (not need or block_step(bid, f"fetch:{bid}", fetch)) and block_step(bid, f"bench:{bid}", bench):
            block_step(bid, f"build:{bid}", f"{VENV}/bin/ibench build --results results/{bid}")
            block_step(bid, f"spread:{bid}", f"{VENV}/bin/ibench spread --results results/{bid} --threshold-pct "
                       f"{MANIFEST['spread_threshold_pct']:g} --expect-concurrency "
                       f"{','.join(map(str, b['concurrency']))} --min-repeats {b['repeats']}")
    for repo_id, last in last_use.items():         # weights go once no later block of this session needs them
        if last == i:
            shutil.rmtree(f"{HF_HOME}/hub/models--{repo_id.replace('/', '--')}", ignore_errors=True)
'''

_SESSION = r'''# Always runs, pass or fail: everything docs/compute-log.md needs, next to the results so it travels in the zip.
def _out(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False, timeout=300).stdout.strip()
    except Exception:  # noqa: BLE001 - a missing tool leaves its field null
        return ""


def _sha256(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _bench_record(block_id):
    logs = f"{REPO}/results/{block_id}/logs"
    names = sorted(n for n in os.listdir(logs) if n.endswith(".json")) if os.path.isdir(logs) else []
    if not names:
        return {}
    try:
        with open(f"{logs}/{names[-1]}") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return {}
    return rec if isinstance(rec, dict) else {}


probe = "import json, platform, importlib.metadata as md, torch; print(json.dumps({'vllm': md.version('vllm'), 'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'venv_python': platform.python_version()}))"
try:
    versions = json.loads(_out(f"{VENV}/bin/python -c \"{probe}\"") or "{}")
except ValueError:
    versions = {}
blocks = {}
for b in MANIFEST["blocks"]:
    info = dict(BLOCKS.get(b["id"]) or {"failed_step": None, "error": None, "error_tail": None,
                                        "skipped": f"session step {FAILED['step']} failed" if FAILED else "never reached"})
    rec = _bench_record(b["id"])
    info.update(engine_command=rec.get("engine_command"), bench_stop_reason=rec.get("stop_reason"),
                minutes={k.split(":", 1)[0]: v for k, v in STEPS.items() if k.endswith(":" + b["id"])},
                exit={k.split(":", 1)[0]: v for k, v in EXIT.items() if k.endswith(":" + b["id"])})
    blocks[b["id"]] = info
session = {
    "provider": "kaggle", "sweep_id": MANIFEST["sweep_id"], "session_id": SESSION, "tag": TAG,
    "commit": _out(f"git -C {REPO} rev-parse HEAD") or None, "vllm_spec": VLLM_SPEC, "vllm_extra": EXTRA,
    "driver_cuda": cuda, "gpus": _out("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader").splitlines(),
    "cuda_device_order": os.environ["CUDA_DEVICE_ORDER"], "kernel_python": platform.python_version(),
    "vllm": versions.get("vllm"), "torch": versions.get("torch"), "torch_cuda": versions.get("torch_cuda"),
    "venv_python": versions.get("venv_python"), "prereg_sha256": _sha256(f"{REPO}/docs/prereg.md"),
    "steps_min": STEPS, "step_exit": EXIT, "failed_step": FAILED["step"] if FAILED else None,
    "error": FAILED["error"] if FAILED else None, "error_tail": FAILED["tail"] if FAILED else None,
    "blocks": blocks, "started_at": STARTED_AT, "session_hours": round((time.time() - T0) / 3600, 3),
    "diagnostics": {"nvidia_smi_topo": _out("nvidia-smi topo -m"), "dev_shm": _out("df -h /dev/shm")},   # not checked
    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
os.makedirs(f"{REPO}/results", exist_ok=True)
with open(f"{REPO}/results/session.json", "w") as f:
    json.dump(session, f, indent=2)
_out(f"uv pip freeze --python {VENV}/bin/python > {REPO}/results/pip-freeze.txt")
print(json.dumps({k: v for k, v in session.items() if k not in ("error_tail", "blocks")}, indent=2))
for bid, info in blocks.items():
    print(bid, "->", info["failed_step"] or info["skipped"] or info["bench_stop_reason"])
'''

_PACKAGE = r'''# Always runs, pass or fail, and never raises: Kaggle may not keep the output of a version that errors.
ZIP = f"{WORK}/n31_{SESSION}_results.zip"
PACKAGE_ERROR = None
try:
    run("package", f"cd {REPO} && zip -qr {ZIP} results", cwd=WORK)
except Exception as exc:  # noqa: BLE001 - reported below
    PACKAGE_ERROR = str(exc)
print(f"download {ZIP} from the saved version's Output tab;", STEPS)
bad = {bid: i for bid, i in blocks.items() if i["failed_step"] or i["skipped"]}
if FAILED or PACKAGE_ERROR or bad:
    what = (f"step {FAILED['step']}: {FAILED['error']}" if FAILED else f"step package: {PACKAGE_ERROR}" if PACKAGE_ERROR
            else f"{len(bad)} block(s): {', '.join(bad)}")
    print("!" * 78)
    print(f"!! FAILED {what}")
    print("!! session.json records it; hand back the zip anyway: it lands as a partial session")
    print("!" * 78)
'''


def _intro(plan: sweep.Plan, manifest: dict, proposal: bool) -> str:
    k = plan.raw["kaggle"]
    rows = "\n".join(f"| {b['id']} | {b['model']} | {b['precision']} | {b['tp']} | "
                     f"{'on' if b['prefix_cache'] else 'off'} | {b['spec_decode']} | {b['cell']} | "
                     f"{b['estimate_h']:.2f} | {b['step_budget_min']} |" for b in manifest["blocks"])
    draft = ("**DRAFT: rendered from the builder's proposal while the owner decisions (OD-1 to OD-10) are open. It "
             "cannot run: `PREREG_SHA256` is unset, and `ibench bench --sweep` refuses every block until the owner "
             "fills the plan and prereg amendment 2. It is re-rendered from the owner's decisions before the tag.**\n\n"
             if proposal else "")
    return (f"# inference-bench N3.1 session {manifest['session_id']}: full vLLM sweep, Kaggle 2x T4\n\n{draft}"
            f"Session {manifest['session_id']} of the N3.1 sweep (plan `{plan.sweep_id}`, tag `{plan.tag}`): "
            f"{len(manifest['blocks'])} blocks, estimated {manifest['estimate_h']:.2f} GPU hours with the plan's "
            "safety factor. Each block is one engine start: one model, precision, tensor parallel size, prefix-cache "
            "setting and speculative config, run on one workload cell at each concurrency level, with one untimed "
            "warm-up pass per level before its timed repeats (the N2.1 rerun's shape, D-8).\n\n"
            "Kaggle settings: **Accelerator: GPU T4 x2**, **Internet: on**. Run it with **Save Version -> Save & Run "
            "All**. Then open the saved version's Output tab and download "
            f"`n31_{manifest['session_id']}_results.zip`, whether the session passed or failed.\n\n"
            "| Block | Model | Precision | TP | Prefix cache | Speculative | Cell | Estimate (h) | Budget (min) |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n" + rows + "\n\n"
            "What this does:\n"
            "- clones inference-bench at tag `TAG` into `/tmp/ibclone`, outside the saved output (only the results zip "
            "is written to `/kaggle/working`), and stops if `docs/prereg.md` is not the one `PREREG_SHA256` pins\n"
            "- empties the checkout's `results/` (it holds the committed sessions), so this session's results stand "
            "alone (L-15)\n"
            "- installs vLLM (pinned by the driver's CUDA version) and ibench into their own venv; model weights go to "
            f"`HF_HOME` ({'/tmp/hf'}), outside the saved output, and are deleted after their last block\n"
            "- before a block's bench, fetches any checkpoint the session has not used yet in its own step and budget, "
            "so the engine start only loads from the cache\n"
            "- runs each block with `ibench bench --sweep ... --block ...`, which refuses anything that is not exactly "
            "the planned block; then builds its tables and its spread report\n"
            "- records a block's failure and goes on to the next block; skips, recorded, a block that cannot finish "
            f"inside Kaggle's {k['session_max_h']} h session limit\n"
            "- always writes `results/session.json` (with `nvidia-smi topo -m` and the `/dev/shm` size as diagnostics) "
            "and the zip, and never raises: the last cell prints a `!! FAILED` "
            "banner if anything failed\n\n"
            "Every step runs as its own process group with a time budget: SIGTERM at the budget (bench stops its "
            "engine), SIGKILL 30 s later, and after every step SIGKILL to any engine group a bench record names that "
            "bench did not mark stopped.\n")


def _code(src: str) -> dict:
    lines = src.splitlines(keepends=True)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def manifest_for(plan: sweep.Plan, session: sweep.Session, proposal: bool) -> dict:
    """The session manifest the notebook embeds and writes to results/sweep-manifest.json."""
    manifest = sweep.session_manifest(plan, session, proposal)
    dec = plan.decisions(proposal=proposal)
    manifest["spread_threshold_pct"] = float(dec["spread_rule"]["base_pct"])
    for b in manifest["blocks"]:
        cfg = json.loads(b["speculative_config"]) if b["speculative_config"] else {}
        b["draft_model"] = cfg.get("model")
        b["draft_revision"] = cfg.get("revision")
        draft = next((m for m in plan.models.values() if m.id == b["draft_model"]), None)
        b["draft_weights_gb"] = round(draft.params_b * float(plan.raw["estimate"]["bytes_per_param"]["fp16"]), 3) \
            if draft else None
    k, est = plan.raw["kaggle"], plan.raw["estimate"]
    need = first_use(manifest)
    for b in manifest["blocks"]:
        gb = sum(b["weights_gb"] if repo == b["model"] else b["draft_weights_gb"] for repo, _ in need[b["id"]])
        b["fetch_budget_min"] = (math.ceil(gb / float(est["download_gb_per_s"]) * float(k["fetch_slowdown"]) / 60)
                                 + int(k["fetch_floor_min"])) if need[b["id"]] else 0
    return manifest


def first_use(manifest: dict) -> dict[str, list[tuple[str, str]]]:
    """Per block, the checkpoints (repo, revision) no earlier block of the session used: what its fetch step gets."""
    seen: set[tuple[str, str]] = set()
    out: dict[str, list[tuple[str, str]]] = {}
    for b in manifest["blocks"]:
        want = [(b["model"], b["revision"])] + ([(b["draft_model"], b["draft_revision"])] if b["draft_model"] else [])
        out[b["id"]] = [w for w in want if w not in seen]
        seen.update(want)
    return out


def worst_case_h(plan: sweep.Plan, session: sweep.Session) -> float:
    """The most GPU hours a session can use: every step at its full budget, capped at Kaggle's session limit."""
    k = plan.raw["kaggle"]
    manifest = manifest_for(plan, session, proposal=False)
    minutes = k["setup_budget_min"] + k["package_budget_min"] + sum(
        b["fetch_budget_min"] + b["step_budget_min"] + k["build_budget_min"] + k["spread_budget_min"]
        for b in manifest["blocks"])
    return min(minutes / 60, float(k["session_max_h"]))


def render(plan: sweep.Plan, session: sweep.Session, proposal: bool) -> tuple[str, str]:
    """(notebook JSON, manifest JSON) for one session, deterministic."""
    manifest = manifest_for(plan, session, proposal)
    mtext = json.dumps(manifest, indent=1, sort_keys=True)
    if '"""' in mtext or "\\" in mtext.replace('\\"', ""):
        raise ValueError("the manifest cannot be embedded as a raw string")
    k = plan.raw["kaggle"]
    prereg = plan.raw["prereg_sha256"] if not proposal else "OWNER TO SET"
    tag = sweep.session_tag(plan, session.id)
    helpers = _HELPERS.format(tag=tag, session=session.id, prereg=prereg, manifest=mtext,
                              session_max_s=int(float(k["session_max_h"]) * 3600),
                              setup_min=k["setup_budget_min"], package_min=k["package_budget_min"],
                              build_min=k["build_budget_min"], spread_min=k["spread_budget_min"])
    if plan.engine == "sglang":
        dec = plan.decisions(proposal=proposal)
        cells = [_sglang_intro(plan, session, manifest, proposal),
                 *_sglang_cells(helpers, dec["engine_version"], tag.lstrip("v"))]
    else:
        cells = [_intro(plan, manifest, proposal), helpers, "!nvidia-smi\n", _CUDA, _SETUP, _BLOCKS, _SESSION,
                 _PACKAGE]
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": cells[0].splitlines(keepends=True)}]
          + [_code(c) for c in cells[1:]],
          "metadata": {"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True},
                       "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, indent=1, sort_keys=True) + "\n", json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def render_all(plan: sweep.Plan, repo: Path, proposal: bool) -> dict[Path, str]:
    """Every session's notebook and manifest, keyed by their path in the repo."""
    _, _, ss, _ = sweep.plan_sessions(plan, repo, proposal)
    out: dict[Path, str] = {}
    for s in ss:
        nb, man = render(plan, s, proposal)
        out[notebook_path(s.id, plan if plan.sweep_id != "n31" else None)] = nb
        out[manifest_path(s.id, plan if plan.sweep_id != "n31" else None)] = man
    return out


# ------------------------------------------------------------------ N4.1: the SGLang session notebook

LIBCUDA_DIR = "/tmp/iblibcuda"

_DETECT = r'''import re

# The driver's CUDA version, for the session record (SGLang's PyPI package needs a CUDA 13 driver: N4.1 spec).
cuda = None
try:
    head = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True, timeout=60).stdout
    cuda = float(re.search(r"CUDA Version:\s*([\d.]+)", head).group(1))
except Exception as exc:  # noqa: BLE001 - no GPU: recorded, and every step below is skipped
    FAILED = {"step": "detect-gpu", "error": f"{type(exc).__name__}: {exc}", "tail": []}
    print(f"!! detect-gpu FAILED: {exc}", flush=True)
print(f"driver supports CUDA {cuda} -> installing {ENGINE_SPEC}")
'''


def _sglang_cells(helpers: str, engine_spec: str, version: str = __version__) -> list[str]:
    """helpers, GPU print, driver probe, setup, blocks, session record, package: N3.1's cells with SGLang."""
    h = _swap(helpers, [
        ("# the inference-bench tag this session clones (N3.1)", "# the inference-bench tag this session clones (N4.1)"),
        ("# docs/prereg.md with amendment 2 (N3.1); setup refuses any other prereg",
         "# docs/prereg.md with amendment 3 (N4.1); setup refuses any other prereg"),
        ("VLLM_SPEC = None          # None = choose from the driver's CUDA version below",
         (f'ENGINE_SPEC = "{engine_spec}"   # N4.1 OD-3 a\nIBENCH_VERSION = "{version}"  # the ibench the tag carries; '
         f'setup refuses any other\nLIBCUDA_DIR = "{LIBCUDA_DIR}"   # gets a libcuda.so link: the image has only '
         'libcuda.so.1 (L-18)\nLIBCUDA = None            # the link record, in session.json')),
    ])
    setup = _swap(_SETUP, [
        ("is not the pinned {PREREG_SHA256} (N3.1)", "is not the pinned {PREREG_SHA256} (N4.1)"),
        ('uv pip install -q --python {VENV}/bin/python {EXTRA} "{VLLM_SPEC}" -e {REPO}',
         'uv pip install -q --python {VENV}/bin/python "{ENGINE_SPEC}" -e {REPO}'),
        (("import torch, vllm, ibench; assert torch.cuda.device_count() >= 2, 'want two T4s'; print('vllm', "
         "vllm.__version__,"),
         ("import importlib.metadata as md, torch, ibench; assert torch.cuda.device_count() >= 2, 'want two T4s'; "
         "assert ibench.__version__ == '{IBENCH_VERSION}', 'ibench ' + ibench.__version__ + ' is not "
         "{IBENCH_VERSION} (tag {TAG})'; print('sglang', md.version('sglang'),")),
        ("""if FAILED is None:
    os.makedirs(f"{REPO}/results", exist_ok=True)""",
         """# N4.1 start check s1: flashinfer's JIT link needs a libcuda.so the image does not have (L-18). Link the
# driver's libcuda.so.1 under /tmp and export it to every bench; with none found setup fails here, recorded.
measured("setup", f"{VENV}/bin/ibench start-check --link-libcuda {LIBCUDA_DIR} --record {LIBCUDA_DIR}/libcuda.json")
if FAILED is None:
    with open(f"{LIBCUDA_DIR}/libcuda.json") as f:
        LIBCUDA = json.load(f)
    os.environ.update(LIBCUDA["env"])   # LIBRARY_PATH and FLASHINFER_EXTRA_LDFLAGS, inherited by every bench
    os.makedirs(f"{REPO}/results", exist_ok=True)"""),
    ])
    session = _swap(_SESSION, [
        (("probe = \"import json, platform, importlib.metadata as md, torch; print(json.dumps({'vllm': md.version('vllm'), "
         "'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'venv_python': platform.python_version()}))\""),
         ("probe = \"import json, platform, importlib.metadata as md, torch; print(json.dumps({'sglang': md.version('sglang'), "
         "'sglang_kernel': md.version('sglang-kernel'), 'flashinfer': md.version('flashinfer-python'), "
         "'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'venv_python': platform.python_version()}))\"")),
        ('"commit": _out(f"git -C {REPO} rev-parse HEAD") or None, "vllm_spec": VLLM_SPEC, "vllm_extra": EXTRA,',
         '"commit": _out(f"git -C {REPO} rev-parse HEAD") or None, "sglang_spec": ENGINE_SPEC, "libcuda": LIBCUDA,'),
        ('"vllm": versions.get("vllm"), "torch": versions.get("torch"),',
         ('"sglang": versions.get("sglang"), "sglang_kernel": versions.get("sglang_kernel"), '
         '"flashinfer": versions.get("flashinfer"), "torch": versions.get("torch"),')),
    ])
    package = _swap(_PACKAGE, [('ZIP = f"{WORK}/n31_{SESSION}_results.zip"', 'ZIP = f"{WORK}/n41_{SESSION}_results.zip"')])
    return [h, "!nvidia-smi\n", _DETECT, setup, _BLOCKS, session, package]


def _sglang_intro(plan: sweep.Plan, session: sweep.Session, manifest: dict, proposal: bool) -> str:
    k = plan.raw["kaggle"]
    dec = plan.decisions(proposal=proposal)
    rows = "\n".join(f"| {b['id']} | {b['model']} | {b['precision']} | {b['tp']} | "
                     f"{'on' if b['prefix_cache'] else 'off'} | {b['spec_decode']} | {b['cell']} | "
                     f"{b['estimate_h']:.2f} | {b['step_budget_min']} |" for b in manifest["blocks"])
    est = plan.raw["estimate"]
    how = (f"{est['measured_from']}'s measured minutes for the same blocks x {est['engine_factor']:g} engine factor x "
           f"{est['safety_factor']:g} safety" if est.get("measured_from") else "from the N2.1 baseline, safety included")
    return (f"# inference-bench N4.1 session {manifest['session_id']}: SGLang sweep, Kaggle 2x T4\n\n"
            f"Session {manifest['session_id']} of the N4.1 sweep (plan `{plan.sweep_id}`, tag `{sweep.session_tag(plan, session.id)}`): "
            f"{len(manifest['blocks'])} blocks, estimated {manifest['estimate_h']:.2f} GPU hours ({how}), worst case "
            f"{worst_case_h(plan, session):.2f} "
            "h if every step uses its whole budget. Each block is one SGLang engine start, run on one workload cell "
            "at each concurrency level, with one untimed warm-up pass per level before its timed repeats, as N3.1.\n\n"
            "Kaggle settings: **Accelerator: GPU T4 x2**, **Internet: on**. Run it with **Save Version -> Save & Run "
            "All**. Then open the saved version's Output tab and download "
            f"`n41_{manifest['session_id']}_results.zip`, whether the session passed or failed.\n\n"
            "Before starting it: `kaggle quota` must show this session's worst case plus 0.5 h left, after the "
            "worst-case remainder of every session still running (the D-14 rule), and `ibench sweep budget --plan n41 "
            f"--session {manifest['session_id']}` must say OK.\n\n"
            "| Block | Model | Precision | TP | Radix cache | Speculative | Cell | Estimate (h) | Budget (min) |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n" + rows + "\n\n"
            "What this does:\n"
            f"- clones inference-bench at tag `{sweep.session_tag(plan, session.id)}` into `/tmp/ibclone`, outside the saved output, stops if "
            "`docs/prereg.md` is not the one `PREREG_SHA256` pins, and empties the checkout's `results/` (L-15)\n"
            f"- installs `{dec['engine_version']}` and ibench into their own venv and stops unless ibench is the "
            "version the tag carries; weights go to `/tmp/hf` and are deleted after their last block\n"
            f"- links the driver's `libcuda.so.1` as `{LIBCUDA_DIR}/libcuda.so` and exports `LIBRARY_PATH` and "
            "`FLASHINFER_EXTRA_LDFLAGS` to every bench (the start check's session s1 failed without it, L-18)\n"
            "- runs each block with `ibench bench --engine sglang --sweep n41 --block ...`, which refuses anything "
            "that is not exactly the planned block (triton attention, `--sampling-defaults openai`, float16, the "
            "pinned revision and every setting explicit); then builds its tables and its spread report\n"
            "- records a block's failure and goes on to the next block; skips, recorded, a block that cannot finish "
            f"inside Kaggle's {k['session_max_h']} h session limit\n"
            "- always writes `results/session.json` and the zip, and never raises: the last cell prints a "
            "`!! FAILED` banner if anything failed\n")

