"""Render N5.1's Kaggle session notebooks from the quality plan (`ibench quality notebooks`).

One notebook per session (notebooks/kaggle/n51/n51_<session>.ipynb, with its manifest). Built from the N3.1 session
notebook and N4.1's start check, with their fixes: the step helper (own process group, a time budget per step,
SIGTERM then SIGKILL, engine groups named in a record killed after every step), the clone, venv, weights and the
EvalKit data cache under /tmp and only the zip in /kaggle/working (L-16), `rm -rf results` after the clone (L-15),
CUDA_DEVICE_ORDER=PCI_BUS_ID, D-18's libcuda link (recorded; vLLM ran N3.1 without it, so none found is not a
failure), a fetch step before each checkpoint's use and its weights deleted after, a session clock that skips a
configuration it cannot finish, a configuration's failure recorded without stopping the next, and the session record
and zip always written, never raising. Every measured run goes through `ibench quality run`, which refuses it unless
the plan and the prereg allow it, so a draft notebook rendered from the proposal cannot run one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__, n51, prereg

NOTEBOOK_DIR = Path("notebooks") / "kaggle" / "n51"


def zip_name(sid: str) -> str:
    return f"n51_{sid}_results.zip"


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

TAG = "{tag}"            # the inference-bench tag this session clones (N5.1)
IBENCH_VERSION = "{version}"  # the ibench version the tag carries (vX.Y.Z -> X.Y.Z); setup refuses any other
VLLM_SPEC = "{vllm}"     # N3.1's engine (D-10)
EVALKIT_SPEC = "{evalkit}"  # ibench's optional extra `quality` pins this (D-20)
SESSION = "{sid}"
PREREG_SHA256 = "{prereg}"  # docs/prereg.md through amendment 4 (N5.1); setup refuses any other prereg
N51_AMENDMENT = "{amendment}"
WORK = "/kaggle/working"   # Kaggle saves this folder as the session's output: only the results zip goes here (L-16)
REPO = "/tmp/ibclone"      # the clone, its .git and its results/ stay outside the saved output
VENV = "/tmp/ibvenv"      # outside /kaggle/working, so the venv is not saved as notebook output
HF_HOME = "/tmp/hf"       # model weights outside /kaggle/working: never saved as output, deleted after use
EVALKIT_CACHE = "/tmp/evalkit"  # EvalKit's PubMedQA download (verified against its sha256), outside the output
OUT = "{results}"   # inside the clone: every configuration's records, run record and engine log
LIBCUDA_DIR = "{libcuda_dir}"  # gets a libcuda.so link if the image has only libcuda.so.1 (D-18, L-18)
SESSION_MAX_S = {session_max_s}    # Kaggle's GPU session limit (the shorter published one); a configuration that cannot
PACKAGE_RESERVE_S = 900   # finish before it is skipped, recorded; the score step, the record and the zip still run
KILL_GRACE_S = 30         # after SIGTERM at a budget, before SIGKILL: ibench quality run stops its engine in this time
MANIFEST = json.loads(r"""{manifest}""")
BUDGET_MIN = {{"setup": MANIFEST["budget_min"]["setup"], "score": MANIFEST["budget_min"]["score"],
              "package": MANIFEST["budget_min"]["package"]}}
for _c in MANIFEST["configs"]:
    BUDGET_MIN.update({{f"fetch:{{_c['id']}}": _c["fetch_budget_min"], f"run:{{_c['id']}}": _c["run_budget_min"]}})
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"    # CUDA's GPU i is nvidia-smi's GPU i
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"        # the host's two T4s; each configuration narrows it to its TP size
os.environ["HF_HOME"] = HF_HOME
os.environ["EVALKIT_CACHE"] = EVALKIT_CACHE
T0 = time.time()
STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
STEPS = {{}}                            # minutes per step (compute accounting, not a result)
EXIT = {{}}                             # last exit code per step
TAIL = collections.deque(maxlen=60)   # the last output lines, for the session record if a step fails
FAILED = None                         # a failed session step (setup): every configuration is skipped
LIBCUDA = None                        # the libcuda link record (setup), in the session record
CONFIGS = {{}}                          # per configuration: what happened to its steps (the session record's "configs")


def _killpg(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _engine_groups():
    """Engine process groups a run record names and has not marked stopped."""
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
    KILL_GRACE_S; after every step, SIGKILL goes to its group and to any engine group a run record left running.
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
    """A session step (setup): a failure is recorded and every configuration is skipped; the session record and the
    zip are still written."""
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


def config_step(config_id, step, cmd):
    """A configuration's step: a failure is recorded for that configuration only, and the next one still runs."""
    info = CONFIGS.setdefault(config_id, {{"failed_step": None, "error": None, "error_tail": None, "skipped": None}})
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
# holds this session alone (L-15).
measured("setup", "rm -rf results && mkdir results")
# The clone's prereg, hashed through amendment 4 (as ibench.prereg.prereg_through: up to the next "## Amendment"
# heading), must be the one the plan pins, so a moved tag stops here, recorded, not only at landing.
measured("setup", f"python3 -c \"import hashlib, sys; t = open('docs/prereg.md', encoding='utf-8').read(); h = '\\n' + sys.argv[1] + '\\n'; i = t.find(h); j = t.find('\\n## Amendment ', i + len(h)) if i >= 0 else -1; d = hashlib.sha256((t if j < 0 else t[:j]).encode()).hexdigest() if i >= 0 else 'no N5.1 amendment'; sys.exit(None if d == '{PREREG_SHA256}' else 'prereg through amendment 4 is ' + d + ', not the pinned {PREREG_SHA256} (N5.1)')\" " + shlex.quote(N51_AMENDMENT))
measured("setup", "pip install -q uv", cwd=WORK)
measured("setup", f"uv venv -q --python 3.11 {VENV}", cwd=WORK)
measured("setup", f'uv pip install -q --python {VENV}/bin/python "{VLLM_SPEC}" -e "{REPO}[quality]"', cwd=WORK)
measured("setup", f"{VENV}/bin/python -c \"import importlib.metadata as md, torch, ibench; assert torch.cuda.device_count() >= 2, 'want two T4s'; assert ibench.__version__ == '{IBENCH_VERSION}', 'ibench ' + ibench.__version__ + ' is not {IBENCH_VERSION} (tag {TAG})'; assert md.version('evalkit-harness') == '{EVALKIT_SPEC.split('==')[1]}', 'evalkit-harness ' + md.version('evalkit-harness'); print('vllm', md.version('vllm'), '| evalkit-harness', md.version('evalkit-harness'), '| torch', torch.__version__, '| cuda', torch.version.cuda, '| ibench', ibench.__version__)\"", cwd=WORK)
# The eval set, once, before any engine: EvalKit downloads PubMedQA PQA-L and refuses any copy that is not its
# pinned sha256.
measured("setup", f"{VENV}/bin/python -c \"from ibench import quality; quality.check_evalkit(); print(len(quality.load_cases()), 'PQA-L questions, sha256', quality.DATASET_SHA256)\"")
# vLLM ran N3.1 without a JIT link against -lcuda; structured output is new here. Link the driver's libcuda.so.1 as
# libcuda.so under /tmp and export it, as N4.1's start check does (D-18); none found is recorded, not a failure.
os.makedirs(f"{REPO}/{OUT}", exist_ok=True)
if FAILED is None:
    subprocess.run(f"{VENV}/bin/ibench start-check --link-libcuda {LIBCUDA_DIR} --record {OUT}/libcuda.json",
                   shell=True, cwd=REPO, check=False)
    try:
        with open(f"{REPO}/{OUT}/libcuda.json") as f:
            LIBCUDA = json.load(f)
    except (OSError, ValueError):
        LIBCUDA = {"found": None, "env": {}}
    os.environ.update(LIBCUDA.get("env") or {})
    print("libcuda:", LIBCUDA.get("link"), "->", LIBCUDA.get("found"), LIBCUDA.get("env"))
    with open(f"{REPO}/{OUT}/manifest.json", "w") as f:
        json.dump(MANIFEST, f, indent=2, sort_keys=True)
'''

_CONFIGS = r'''# Every configuration, in order: fetch its checkpoint (its own step and budget, so the engine start only loads from
# the cache), then `ibench quality run` (refused unless the plan and the prereg allow it; vLLM, every question through
# EvalKit's adapter, the records, the run record and the engine log). A configuration's failed step is recorded and
# the next one still runs; one that cannot finish inside Kaggle's session limit is skipped, recorded. Its weights go
# after its run.
for c in MANIFEST["configs"]:
    cid = c["id"]
    CONFIGS.setdefault(cid, {"failed_step": None, "error": None, "error_tail": None, "skipped": None})
    left = SESSION_MAX_S - PACKAGE_RESERVE_S - (time.time() - T0)
    budget_s = (BUDGET_MIN[f"fetch:{cid}"] + BUDGET_MIN[f"run:{cid}"]) * 60
    if FAILED is None and budget_s > left:
        CONFIGS[cid]["skipped"] = f"not enough session time left ({left / 60:.0f} min) for its budget"
        print(f"== {cid}: skipped, {CONFIGS[cid]['skipped']}", flush=True)
        continue
    fetch = (f"{VENV}/bin/python -c \"import sys; from huggingface_hub import snapshot_download; "
             "[snapshot_download(r, revision=v) for r, v in zip(sys.argv[1::2], sys.argv[2::2])]\" "
             + shlex.join([x for pair in c["fetch"] for x in pair]))
    quality_run = f"CUDA_VISIBLE_DEVICES={c['cuda_visible_devices']} {VENV}/bin/ibench quality run " + shlex.join(c["argv"])
    if config_step(cid, f"fetch:{cid}", fetch):
        config_step(cid, f"run:{cid}", quality_run)
    for repo_id, _rev in c["fetch"]:
        shutil.rmtree(f"{HF_HOME}/hub/models--{repo_id.replace('/', '--')}", ignore_errors=True)
'''

_SCORE = r'''# Score every configuration that ran, on this host's CPU, with EvalKit (landing re-scores every record anyway).
SCORE_ERROR = None
if FAILED is None:
    try:
        run("score", f"{VENV}/bin/ibench quality score --plan {MANIFEST['eval_id']} --session {SESSION} --results {OUT}")
    except Exception as exc:  # noqa: BLE001 - recorded, then packaged
        SCORE_ERROR = str(exc)
        print(f"!! score FAILED: {exc}", flush=True)
'''

_SESSION = r'''# Always runs, pass or fail: what docs/compute-log.md needs, and what each configuration recorded.
def _out(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False, timeout=300).stdout.strip()
    except Exception:  # noqa: BLE001 - a missing tool leaves its field empty
        return ""


def _run_record(config_id):
    try:
        with open(f"{REPO}/{OUT}/{config_id}/run.json") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return {}
    return rec if isinstance(rec, dict) else {}


probe = ("import json, platform, importlib.metadata as md, torch; v = lambda d: md.version(d) if d in "
         "{x.metadata['Name'] for x in md.distributions()} else None; print(json.dumps({'vllm': v('vllm'), "
         "'evalkit': v('evalkit-harness'), 'torch': torch.__version__, 'torch_cuda': torch.version.cuda, "
         "'venv_python': platform.python_version()}))")
try:
    versions = json.loads(_out(f"{VENV}/bin/python -c \"{probe}\"") or "{}")
except ValueError:
    versions = {}
sha_probe = ("import hashlib, pathlib; from ibench import prereg; t = pathlib.Path('docs/prereg.md').read_text("
             "encoding='utf-8'); print(hashlib.sha256(prereg.prereg_through(t, prereg.N51_AMENDMENT).encode()).hexdigest()"
             " if prereg.N51_AMENDMENT in t else '')")
configs = {}
for c in MANIFEST["configs"]:
    info = dict(CONFIGS.get(c["id"]) or {"failed_step": None, "error": None, "error_tail": None,
                                         "skipped": f"session step {FAILED['step']} failed" if FAILED else "never reached"})
    rec = _run_record(c["id"])
    info.update(stop_reason=rec.get("stop_reason"),
                minutes={k.split(":", 1)[0]: v for k, v in STEPS.items() if k.endswith(":" + c["id"])},
                exit={k.split(":", 1)[0]: v for k, v in EXIT.items() if k.endswith(":" + c["id"])})
    configs[c["id"]] = info
session = {
    "provider": "kaggle", "eval_id": MANIFEST["eval_id"], "session_id": SESSION, "source": MANIFEST["source"],
    "tag": TAG, "commit": _out(f"git -C {REPO} rev-parse HEAD") or None, "vllm_spec": VLLM_SPEC,
    "evalkit_spec": EVALKIT_SPEC, "prereg_sha256": _out(f"cd {REPO} && {VENV}/bin/python -c \"{sha_probe}\"") or None,
    "gpus": _out("nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader").splitlines(),
    "cuda_device_order": os.environ["CUDA_DEVICE_ORDER"], "kernel_python": platform.python_version(), **versions,
    "steps_min": STEPS, "step_exit": EXIT, "failed_step": FAILED["step"] if FAILED else None,
    "error": FAILED["error"] if FAILED else None, "error_tail": FAILED["tail"] if FAILED else None,
    "score_error": SCORE_ERROR, "libcuda": LIBCUDA, "configs": configs, "started_at": STARTED_AT,
    "session_hours": round((time.time() - T0) / 3600, 3),
    "diagnostics": {"nvidia_smi": _out("nvidia-smi"), "nvcc": _out("nvcc --version"),
                    "cuda_home": os.environ.get("CUDA_HOME"),
                    "ldconfig_libcuda": _out("ldconfig -p | grep libcuda"), "nvidia_smi_topo": _out("nvidia-smi topo -m"),
                    "dev_shm": _out("df -h /dev/shm")},
    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
os.makedirs(f"{REPO}/{OUT}", exist_ok=True)
with open(f"{REPO}/{OUT}/session.json", "w") as f:
    json.dump(session, f, indent=2)
_out(f"uv pip freeze --python {VENV}/bin/python > {REPO}/{OUT}/pip-freeze.txt")
print(json.dumps({k: v for k, v in session.items() if k not in ("error_tail", "configs", "diagnostics")}, indent=2))
for cid, info in configs.items():
    print(cid, "->", info["failed_step"] or info["skipped"] or info["stop_reason"])
'''

_PACKAGE = r'''# Always runs, pass or fail, and never raises: Kaggle may not keep the output of a version that errors.
ZIP = f"{WORK}/{ZIP_NAME}"
PACKAGE_ERROR = None
try:
    run("package", f"cd {REPO} && zip -qr {ZIP} results", cwd=WORK)
except Exception as exc:  # noqa: BLE001 - reported below
    PACKAGE_ERROR = str(exc)
print(f"download {ZIP} from the saved version's Output tab;", STEPS)
bad = {cid: i for cid, i in configs.items() if i["failed_step"] or i["skipped"]}
if FAILED or PACKAGE_ERROR or SCORE_ERROR or bad:
    what = (f"step {FAILED['step']}: {FAILED['error']}" if FAILED else f"step package: {PACKAGE_ERROR}" if PACKAGE_ERROR
            else f"step score: {SCORE_ERROR}" if SCORE_ERROR
            else f"{len(bad)} configuration(s) with a failed or skipped step: {', '.join(bad)}")
    print("!" * 78)
    print(f"!! FAILED {what}")
    print("!! session.json records it; hand back the zip anyway")
    print("!" * 78)
'''


def _intro(man: dict) -> str:
    rows = "\n".join(f"| {c['id']} | {c['model']} | {c['precision']} | {c['tp']} | {c['passes']} | "
                     f"{c['fetch_budget_min']} | {c['run_budget_min']} |" for c in man["configs"])
    draft = ("**DRAFT, rendered from the builder's proposal. `ibench quality run` refuses every configuration until "
             "the owner answers OD-1 to OD-11 and the N5.1 amendment is in docs/prereg.md; do not run this.**\n\n"
             if man["source"] != "owner" else "")
    return (f"# inference-bench N5.1 quality next to speed: session {man['session_id']} (Kaggle 2x T4)\n\n" + draft +
            f"Scores each configuration below on PubMedQA PQA-L with EvalKit ({man['evalkit_spec']}), on "
            f"{man['engine_spec']} with N3.1's settings, so each quantised precision's score sits next to its N3.1 "
            "speed. Nothing here is timed for a verdict.\n\n"
            "Kaggle settings: **Accelerator: GPU T4 x2**, **Internet: on**. Run it with **Save Version -> Save & Run "
            f"All**. Then open the saved version's Output tab and download `{zip_name(man['session_id'])}`, whether "
            "it passed or failed, and list the saved output (`kaggle kernels files`): anything but the zip is a "
            "finding (L-16).\n\n"
            f"Expected: {man['expected_h']:.2f} GPU hours. Worst case: {man['worst_case_h']:.2f} GPU hours (every "
            "step at its full budget).\n\n"
            "| Configuration | Model | Precision | TP | Passes | Fetch budget (min) | Run budget (min) |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n" + rows + "\n\n"
            "What this does:\n"
            f"- clones inference-bench at tag `{man['tag']}` into `/tmp/ibclone`, outside the saved output, and "
            "empties the checkout's `results/` (L-15)\n"
            f"- installs `{man['engine_spec']}` and ibench with its `quality` extra into their own venv and stops "
            "unless ibench is the version the tag carries and EvalKit is the pinned release; weights go to `/tmp/hf` "
            "and EvalKit's data to `/tmp/evalkit`, outside the saved output\n"
            "- stops, recorded, unless the clone's `docs/prereg.md`, hashed through amendment 4, is the one "
            "`PREREG_SHA256` pins\n"
            "- downloads PubMedQA PQA-L once through EvalKit, which refuses any copy that is not its pinned sha256\n"
            f"- links the driver's `libcuda.so.1` as `{man['libcuda_dir']}/libcuda.so` and exports it (D-18); none "
            "found is recorded, not a failure\n"
            "- for each configuration: fetches its checkpoint in its own step, then runs `ibench quality run`, which "
            "refuses it unless the plan and the prereg allow it, starts vLLM, sends every question with every "
            "sampling field explicit, writes one record per question as it completes, and stops the engine\n"
            "- records a failed step and goes on to the next configuration; skips, recorded, one that cannot finish "
            f"inside Kaggle's {man['session_max_h']:g} h session limit\n"
            "- scores every configuration with EvalKit (`ibench quality score`), then always writes `session.json` "
            "and the zip, and never raises\n")


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def render(man: dict) -> str:
    """The notebook JSON for one session's manifest, deterministic."""
    if man["source"] == "owner" and man["tag"] != f"v{__version__}":
        raise ValueError(f"the plan's tag {man['tag']} is not v{__version__}, the ibench this checkout carries: bump the "
                         "version with the tag (a draft from the proposal may differ: it cannot run)")
    mtext = json.dumps(man, indent=1, sort_keys=True)
    if '"""' in mtext or "\\" in mtext.replace('\\"', ""):
        raise ValueError("the manifest cannot be embedded as a raw string")
    helpers = _HELPERS.format(prereg=man["prereg_sha256"], amendment=prereg.N51_AMENDMENT,
                              tag=man["tag"], version=man["tag"].removeprefix("v"), vllm=man["engine_spec"], evalkit=man["evalkit_spec"],
                              sid=man["session_id"], results=man["results"], libcuda_dir=man["libcuda_dir"],
                              session_max_s=int(float(man["session_max_h"]) * 3600), manifest=mtext)
    package = _PACKAGE.replace("{ZIP_NAME}", zip_name(man["session_id"]))
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": _intro(man).splitlines(keepends=True)},
                    _code(helpers), _code("!nvidia-smi\n"), _code(_SETUP), _code(_CONFIGS), _code(_SCORE),
                    _code(_SESSION), _code(package)],
          "metadata": {"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True},
                       "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, indent=1, sort_keys=True) + "\n"


def files(plan: n51.Plan, repo_root: Path, source: str = "owner") -> dict[Path, str]:
    d = n51.decisions(plan, source)
    out: dict[Path, str] = {}
    for sid in d["kaggle"]["order"]:
        man = n51.manifest(plan, d, repo_root, sid, source)
        out[NOTEBOOK_DIR / f"n51_{sid}.ipynb"] = render(man)
        out[NOTEBOOK_DIR / f"n51_{sid}.manifest.json"] = json.dumps(man, indent=2, sort_keys=True) + "\n"
    return out


def command(args: argparse.Namespace) -> int:
    plan = n51.load_plan(args.plan)
    want = files(plan, args.repo_root, args.source)
    folder = args.repo_root / NOTEBOOK_DIR
    stale = sorted(p.name for p in folder.glob("n51_*") if p.is_file() and p.relative_to(args.repo_root) not in want) \
        if folder.is_dir() else []
    differ = [rel.name for rel, text in want.items() if not (args.repo_root / rel).is_file()
              or (args.repo_root / rel).read_text(encoding="utf-8") != text]
    if args.check:
        for what, names in (("differs from what the plan renders", differ), ("is not a planned session's", stale)):
            for name in names:
                print(f"{name} {what}")
        print("N5.1 notebooks match" if not (differ or stale) else "re-render: ibench quality notebooks")
        return 1 if differ or stale else 0
    for name in stale:
        (folder / name).unlink()
    for rel, text in want.items():
        (args.repo_root / rel).parent.mkdir(parents=True, exist_ok=True)
        (args.repo_root / rel).write_text(text, encoding="utf-8")
    print(f"wrote {len(want)} files under {NOTEBOOK_DIR} ({args.source})")
    return 0
