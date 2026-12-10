"""Render the N4.1 start-check notebook (OD-2, D-16) from `ibench.n41_check` (`ibench n41 notebook`).

One Kaggle session on 2x T4: install SGLang 1.0.0, then six engine starts, each through `ibench start-check`, which
records start or no start, a few untimed requests and the engine log, and never a timing. It is a start check, not a
scored run: no bench, build, spread or land step runs, and nothing it writes is a result.

Built from the N3.1 session notebook (`ibench.sweep_notebook`) and its fixes: the step helper (own process group,
time budget, SIGTERM then SIGKILL, engine groups named in a record killed after every step), the clone, venv and
weights outside /kaggle/working (L-16), `rm -rf results` after the clone (L-15), CUDA_DEVICE_ORDER=PCI_BUS_ID, a
step's failure recorded without stopping the next start, a session clock that skips a start it cannot finish, a fetch
step before a checkpoint's first use, weights deleted after their last use, and the session record and zip always
written. The committed notebook must equal what this renders (tests/test_n41_start_check.py).
"""
from __future__ import annotations

import json
from pathlib import Path

from . import __version__, n41_check

NOTEBOOK_DIR = Path("notebooks") / "kaggle" / "n41"
NOTEBOOK = NOTEBOOK_DIR / "n41_start_check.ipynb"
MANIFEST = NOTEBOOK_DIR / "n41_start_check.manifest.json"
ZIP_NAME = "n41_start_check_results.zip"

_HELPERS = r'''import collections
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import threading
import time

TAG = "{tag}"            # the inference-bench tag this start check clones (N4.1 OD-2, D-16)
IBENCH_VERSION = "{version}"  # the ibench version that tag carries; setup refuses any other
SGLANG_SPEC = "{sglang}"  # OD-3 a; tag v1.0.0, commit {sglang_commit}
WORK = "/kaggle/working"   # Kaggle saves this folder as the session's output: only the results zip goes here (L-16)
REPO = "/tmp/ibclone"      # the clone, its .git and its results/ stay outside the saved output
VENV = "/tmp/ibvenv"      # outside /kaggle/working, so the venv is not saved as notebook output
HF_HOME = "/tmp/hf"       # model weights outside /kaggle/working: never saved as output, deleted after last use
OUT = "{results}"   # inside the clone: every start's record and engine log
LIBCUDA_DIR = "{libcuda_dir}"  # gets a libcuda.so link: the image has only libcuda.so.1 (L-18)
SESSION_MAX_S = {session_max_s}    # Kaggle's GPU session limit (the shorter published one); a start that cannot finish
PACKAGE_RESERVE_S = 600   # before it is skipped, recorded, and the session record and zip are still written
KILL_GRACE_S = 30         # after SIGTERM at a budget, before SIGKILL: ibench start-check stops its engine in this time
MANIFEST = json.loads(r"""{manifest}""")
GPU_FREE_MAX_USED_MIB = MANIFEST["gpu_free_max_used_mib"]  # a start's GPUs count as free below this, per GPU
GPU_WAIT_S = MANIFEST["gpu_wait_s"]   # how long a start waits for that before it runs anyway (recorded either way)
GPU_POLL_S = 5
BUDGET_MIN = {{"setup": MANIFEST["budget_min"]["setup_min"], "package": MANIFEST["budget_min"]["package_min"]}}
for _s in MANIFEST["starts"]:
    BUDGET_MIN.update({{f"fetch:{{_s['id']}}": _s["fetch_budget_min"],
                       f"start:{{_s['id']}}": MANIFEST["budget_min"]["start_min"]}})
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"    # CUDA's GPU i is nvidia-smi's GPU i
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"        # the host's two T4s; each start narrows it to its TP size
os.environ["HF_HOME"] = HF_HOME
T0 = time.time()
STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
STEPS = {{}}                            # minutes per step (compute accounting, not a result)
EXIT = {{}}                             # last exit code per step
TAIL = collections.deque(maxlen=60)   # the last output lines, for the session record if a step fails
FAILED = None                         # a failed session step (setup): every start is skipped
LIBCUDA = None                        # the libcuda link record (setup), in the session record
STARTS = {{}}                           # per start: what happened to its steps (the session record's "starts")


def _killpg(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _engine_groups():
    """Engine process groups a start record names and has not marked stopped."""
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
    KILL_GRACE_S; after every step, SIGKILL goes to its group and to any engine group a start record left running.
    Records the exit code; raises on failure. (The N3.1 notebook's helper.)"""
    cwd = REPO if cwd is None else cwd
    print(f"== {{step}} (budget {{BUDGET_MIN[step]}} min): {{cmd}}", flush=True)
    start = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)

    def kill():
        _killpg(p.pid, signal.SIGKILL)
        for group in _engine_groups():
            _killpg(group, signal.SIGKILL)

    def over_budget():
        _killpg(p.pid, signal.SIGTERM)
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
        kill()
        STEPS[step] = round(STEPS.get(step, 0.0) + (time.time() - start) / 60, 2)
        EXIT[step] = p.returncode
    if p.returncode != 0:
        over = " (killed at its time budget)" if STEPS[step] >= BUDGET_MIN[step] else ""
        raise RuntimeError(f"step {{step}} failed (exit {{p.returncode}}){{over}} after {{STEPS[step]}} min")


def measured(step, cmd, cwd=None):
    """A session step (setup): a failure is recorded and every start is skipped; the session record and the zip
    are still written."""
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


def _gpu_used(devices):
    """MiB used per GPU index in devices ("0" or "0,1"), from nvidia-smi."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True, timeout=60).stdout
    used = {{}}
    for line in out.strip().splitlines():
        idx, mib = (x.strip() for x in line.split(","))
        if idx in devices.split(","):
            used[idx] = int(float(mib))
    return used


def wait_gpus_free(devices):
    """Before a start: poll until each of its GPUs is under GPU_FREE_MAX_USED_MIB (the last engine has let go), for
    up to GPU_WAIT_S. The start runs either way; what was seen is recorded."""
    deadline = time.time() + GPU_WAIT_S
    polls = 0
    while True:
        polls += 1
        try:
            used = _gpu_used(devices)
        except Exception as exc:  # noqa: BLE001 - recorded
            return {{"free": None, "memory_used_mib": None, "polls": polls, "error": str(exc)}}
        free = bool(used) and all(v < GPU_FREE_MAX_USED_MIB for v in used.values())
        if free or time.time() >= deadline:
            return {{"free": free, "memory_used_mib": used, "polls": polls, "error": None}}
        time.sleep(GPU_POLL_S)


def start_step(start_id, step, cmd):
    """A start's step: a failure is recorded for that start only, and the next start still runs. An engine that does
    not start is not a step failure: ibench start-check records it in start.json and exits 0."""
    info = STARTS.setdefault(start_id, {{"failed_step": None, "error": None, "error_tail": None, "skipped": None}})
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

_SETUP = r'''measured("setup", f"rm -rf {REPO} && git clone -q --depth 1 --branch {TAG} https://github.com/biplob819/inference-bench {REPO}", cwd=WORK)
# The checkout carries committed results under results/. This session starts from an empty results/, so the zip
# holds this start check alone (L-15).
measured("setup", "rm -rf results && mkdir results")
measured("setup", "pip install -q uv", cwd=WORK)
measured("setup", f"uv venv -q --python 3.11 {VENV}", cwd=WORK)
measured("setup", f'uv pip install -q --python {VENV}/bin/python "{SGLANG_SPEC}" -e {REPO}', cwd=WORK)
measured("setup", f"{VENV}/bin/python -c \"import importlib.metadata as md, torch, ibench; assert torch.cuda.device_count() >= 2, 'want two T4s'; assert ibench.__version__ == '{IBENCH_VERSION}', 'ibench ' + ibench.__version__ + ' is not {IBENCH_VERSION} (tag {TAG})'; print('sglang', md.version('sglang'), '| torch', torch.__version__, '| cuda', torch.version.cuda, '| ibench', ibench.__version__)\"", cwd=WORK)
# Session s1 (v0.4.0): every engine died at flashinfer's JIT link, "/usr/bin/ld: cannot find -lcuda": the image has the
# driver's libcuda.so.1 but no libcuda.so to link against (L-18). Link one under /tmp and export it to every start;
# with none found, setup fails here, recorded, and every start is skipped.
os.makedirs(f"{REPO}/{OUT}", exist_ok=True)
measured("setup", f"{VENV}/bin/ibench start-check --link-libcuda {LIBCUDA_DIR} --record {OUT}/libcuda.json")
if FAILED is None:
    with open(f"{REPO}/{OUT}/libcuda.json") as f:
        LIBCUDA = json.load(f)
    os.environ.update(LIBCUDA["env"])   # LIBRARY_PATH and FLASHINFER_EXTRA_LDFLAGS, inherited by every start
    print("libcuda:", LIBCUDA["link"], "->", LIBCUDA["found"], LIBCUDA["env"])
    with open(f"{REPO}/{OUT}/manifest.json", "w") as f:
        json.dump(MANIFEST, f, indent=2, sort_keys=True)
'''

_STARTS = r'''# Every start, in order: fetch any checkpoint not used yet (its own step and budget, so the engine start only loads
# from the cache), then `ibench start-check` (launch, health, untimed requests, stop; start.json and the engine log).
# A start's failed step is recorded and the next start still runs; a start that cannot finish inside Kaggle's session
# limit is skipped, recorded. Weights go once no later start needs them.
last_use = {}
for i, s in enumerate(MANIFEST["starts"]):
    for repo_id in [s["model"]] + ([s["draft_model"]] if s["draft_model"] else []):
        last_use[repo_id] = i
for i, s in enumerate(MANIFEST["starts"]):
    sid = s["id"]
    STARTS.setdefault(sid, {"failed_step": None, "error": None, "error_tail": None, "skipped": None})
    left = SESSION_MAX_S - PACKAGE_RESERVE_S - (time.time() - T0)
    budget_s = (BUDGET_MIN[f"start:{sid}"] + (BUDGET_MIN[f"fetch:{sid}"] if s["fetch"] else 0)) * 60 + GPU_WAIT_S
    if FAILED is None and budget_s > left:
        STARTS[sid]["skipped"] = f"not enough session time left ({left / 60:.0f} min) for its budget"
        print(f"== {sid}: skipped, {STARTS[sid]['skipped']}", flush=True)
    else:
        fetch = (f"{VENV}/bin/python -c \"import sys; from huggingface_hub import snapshot_download; "
                 "[snapshot_download(r, revision=v) for r, v in zip(sys.argv[1::2], sys.argv[2::2])]\" "
                 + shlex.join([x for pair in s["fetch"] for x in pair]))
        check = f"CUDA_VISIBLE_DEVICES={s['cuda_visible_devices']} {VENV}/bin/ibench start-check " + shlex.join(s["argv"])
        if not s["fetch"] or start_step(sid, f"fetch:{sid}", fetch):
            if FAILED is None:
                STARTS[sid]["gpu_before"] = wait_gpus_free(s["cuda_visible_devices"])
            start_step(sid, f"start:{sid}", check)
    for repo_id, last in last_use.items():
        if last == i:
            shutil.rmtree(f"{HF_HOME}/hub/models--{repo_id.replace('/', '--')}", ignore_errors=True)
'''

_SESSION = r'''# Always runs, pass or fail: what docs/compute-log.md needs, and what each start recorded, next to the starts.
def _out(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False, timeout=300).stdout.strip()
    except Exception:  # noqa: BLE001 - a missing tool leaves its field empty
        return ""


def _start_record(start_id):
    try:
        with open(f"{REPO}/{OUT}/{start_id}/start.json") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return {}
    return rec if isinstance(rec, dict) else {}


if LIBCUDA is None:
    try:
        with open(f"{REPO}/{OUT}/libcuda.json") as f:
            LIBCUDA = json.load(f)
    except (OSError, ValueError):
        pass
probe = ("import json, platform, importlib.metadata as md, torch; v = lambda d: md.version(d) if d in "
         "{x.metadata['Name'] for x in md.distributions()} else None; print(json.dumps({'sglang': v('sglang'), "
         "'sglang_kernel': v('sglang-kernel'), 'flashinfer': v('flashinfer-python'), 'torch': torch.__version__, "
         "'torch_cuda': torch.version.cuda, 'venv_python': platform.python_version()}))")
try:
    versions = json.loads(_out(f"{VENV}/bin/python -c \"{probe}\"") or "{}")
except ValueError:
    versions = {}
starts = {}
for s in MANIFEST["starts"]:
    info = dict(STARTS.get(s["id"]) or {"failed_step": None, "error": None, "error_tail": None,
                                        "skipped": f"session step {FAILED['step']} failed" if FAILED else "never reached"})
    rec = _start_record(s["id"])
    info.update(started=rec.get("started"), requests_ok=rec.get("requests_ok"),
                requests=len(rec.get("requests") or []), engine_exit_code=rec.get("engine_exit_code"),
                minutes={k.split(":", 1)[0]: v for k, v in STEPS.items() if k.endswith(":" + s["id"])},
                exit={k.split(":", 1)[0]: v for k, v in EXIT.items() if k.endswith(":" + s["id"])})
    starts[s["id"]] = info
session = {
    "provider": "kaggle", "check": MANIFEST["check"], "label": MANIFEST["label"], "tag": TAG,
    "commit": _out(f"git -C {REPO} rev-parse HEAD") or None, "sglang_spec": SGLANG_SPEC,
    "gpus": _out("nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader").splitlines(),
    "cuda_device_order": os.environ["CUDA_DEVICE_ORDER"], "kernel_python": platform.python_version(), **versions,
    "steps_min": STEPS, "step_exit": EXIT, "failed_step": FAILED["step"] if FAILED else None,
    "error": FAILED["error"] if FAILED else None, "error_tail": FAILED["tail"] if FAILED else None,
    "libcuda": LIBCUDA, "starts": starts, "started_at": STARTED_AT, "session_hours": round((time.time() - T0) / 3600, 3),
    "diagnostics": {"nvidia_smi": _out("nvidia-smi"), "nvcc": _out("nvcc --version"),
                    "cuda_home": os.environ.get("CUDA_HOME"),
                    "nvcc_at_cuda_home": _out('"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" --version'),
                    "ldconfig_libcuda": _out("ldconfig -p | grep libcuda"),
                    "cuda_dirs": _out("ls -d /usr/local/cuda*"), "nvidia_smi_topo": _out("nvidia-smi topo -m"),
                    "dev_shm": _out("df -h /dev/shm")},
    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
os.makedirs(f"{REPO}/{OUT}", exist_ok=True)
with open(f"{REPO}/{OUT}/session.json", "w") as f:
    json.dump(session, f, indent=2)
_out(f"uv pip freeze --python {VENV}/bin/python > {REPO}/{OUT}/pip-freeze.txt")
print(json.dumps({k: v for k, v in session.items() if k not in ("error_tail", "starts", "diagnostics")}, indent=2))
for sid, info in starts.items():
    answer = f"started, {info['requests_ok']} of {info['requests']} requests ok" if info["started"] else "did not start"
    print(sid, "->", info["failed_step"] or info["skipped"] or answer)
'''

_PACKAGE = r'''# Always runs, pass or fail, and never raises: Kaggle may not keep the output of a version that errors.
ZIP = f"{WORK}/{ZIP_NAME}"
PACKAGE_ERROR = None
try:
    run("package", f"cd {REPO} && zip -qr {ZIP} results", cwd=WORK)
except Exception as exc:  # noqa: BLE001 - reported below
    PACKAGE_ERROR = str(exc)
print(f"download {ZIP} from the saved version's Output tab;", STEPS)
bad = {sid: i for sid, i in starts.items() if i["failed_step"] or i["skipped"]}
if FAILED or PACKAGE_ERROR or bad:
    what = (f"step {FAILED['step']}: {FAILED['error']}" if FAILED else f"step package: {PACKAGE_ERROR}" if PACKAGE_ERROR
            else f"{len(bad)} start(s) with a failed or skipped step: {', '.join(bad)}")
    print("!" * 78)
    print(f"!! FAILED {what}")
    print("!! session.json records it; hand back the zip anyway")
    print("!" * 78)
'''


def _intro(man: dict) -> str:
    rows = "\n".join(f"| {s['id']} | {s['model']} | {s['precision']} | {s['tp']} | {'on' if s['radix'] else 'off'} | "
                     f"{s['speculative'] or 'off'} | {s['fetch_budget_min']} | {man['budget_min']['start_min']} |"
                     for s in man["starts"])
    return (f"# inference-bench N4.1 SGLang start check: Kaggle 2x T4 ({man['label']})\n\n"
            "**A start check, not a scored run (N4.1 OD-2, D-16).** It records, for each of six SGLang 1.0.0 "
            "configurations, whether the engine starts on the T4 and answers a few untimed requests, with its engine "
            "log. No timing is taken or published; no bench, build, spread or land step runs. What started sets the "
            "N4.1 plan and prereg amendment 3, which stays a draft until this check lands.\n\n"
            "Kaggle settings: **Accelerator: GPU T4 x2**, **Internet: on**. Run it with **Save Version -> Save & Run "
            f"All**. Then open the saved version's Output tab and download `{ZIP_NAME}`, whether it passed or "
            "failed.\n\n"
            f"Worst case: {n41_check.worst_case_h(man):.2f} GPU hours (every step at its full budget).\n\n"
            "| Start | Model | Precision | TP | Radix cache | Speculative | Fetch budget (min) | Start budget (min) |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n" + rows + "\n\n"
            "What this does:\n"
            f"- clones inference-bench at tag `{man['tag']}` into `/tmp/ibclone`, outside the saved output, and "
            "empties the checkout's `results/` (L-15)\n"
            f"- installs `{man['sglang']}` and ibench into their own venv and stops unless ibench is the version the "
            "tag carries; weights go to `HF_HOME` (`/tmp/hf`), outside the saved output, deleted after last use\n"
            f"- links the driver's `libcuda.so.1` as `{man['libcuda_dir']}/libcuda.so` and exports `LIBRARY_PATH` and "
            "`FLASHINFER_EXTRA_LDFLAGS` to every start, so the engines' JIT links find `-lcuda` (session s1 failed "
            "there, L-18); with no `libcuda.so.1` setup stops, recorded\n"
            f"- before each start, waits up to {man['gpu_wait_s']} s for its GPUs to be under "
            f"{man['gpu_free_max_used_mib']} MiB used, and records what it saw\n"
            "- for each start: fetches a checkpoint not used yet in its own step, then runs `ibench start-check "
            "--start <id>`, which launches SGLang with triton attention, `--sampling-defaults openai`, the model "
            "revision and every setting explicit, waits on SGLang's `/health` for up to "
            f"{man['health_timeout_s'] // 60} min for health, sends {man['requests_per_start']} untimed requests of "
            f"{man['max_tokens']} tokens, stops the engine and writes `start.json` and the engine log\n"
            "- records a failed step and goes on to the next start; skips, recorded, a start that cannot finish "
            f"inside Kaggle's {man['session_max_h']:g} h session limit\n"
            "- always writes `session.json` (versions, step minutes, `nvidia-smi`, `nvcc --version`, the CUDA "
            "folders, `nvidia-smi topo -m`, `/dev/shm`) and the zip, and never raises\n")


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def render() -> tuple[str, str]:
    """(notebook JSON, manifest JSON), deterministic."""
    man = n41_check.manifest()
    mtext = json.dumps(man, indent=1, sort_keys=True)
    if '"""' in mtext or "\\" in mtext.replace('\\"', ""):
        raise ValueError("the manifest cannot be embedded as a raw string")
    helpers = _HELPERS.format(tag=man["tag"], version=__version__, sglang=man["sglang"], libcuda_dir=man["libcuda_dir"],
                              sglang_commit=man["sglang_commit"], results=n41_check.RESULTS,
                              session_max_s=int(man["session_max_h"] * 3600), manifest=mtext)
    package = _PACKAGE.replace("{ZIP_NAME}", ZIP_NAME)
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": _intro(man).splitlines(keepends=True)},
                    _code(helpers), _code("!nvidia-smi\n"), _code(_SETUP), _code(_STARTS), _code(_SESSION),
                    _code(package)],
          "metadata": {"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True},
                       "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, indent=1, sort_keys=True) + "\n", json.dumps(man, indent=2, sort_keys=True) + "\n"


def files() -> dict[Path, str]:
    nb, man = render()
    return {NOTEBOOK: nb, MANIFEST: man}
