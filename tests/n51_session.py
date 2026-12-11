"""Run a rendered N5.1 session notebook on the CPU, end to end, and hand back its zip (loaded with importlib).

The notebook's own cells run: its step helper, its configuration loop, its score step, its session record and its
zip. What stands in for Kaggle: the clone is a local git repo tagged like the plan, holding the prereg with the N5.1
amendment; `ibench` in the venv is a shim that runs this checkout's `ibench` with vLLM served by tests/n51_support.py
and two stand-in T4s, the eval set a synthetic one; the venv's `python` answers the version probe and the fetch with
stand-ins and runs everything else for real; `nvidia-smi` prints two T4 lines. Every number is a stand-in.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import n31_session as base

cells, cell, git, saved_output, relocate = base.cells, base.cell, base.git, base.saved_output, base.relocate

SHIM = '''"""ibench for the CPU run of an N5.1 notebook (tests/n51_session.py)."""
import os
import sys

sys.path.insert(0, {tests!r})
sys.path.insert(0, {src!r})
import n51_support as sup
from evalkit.datasets.pubmedqa import parse_pqa_l
from ibench import cli, gpu, n51, quality, quality_cli

PLAN = n51.load_plan(os.environ["IBENCH_TEST_N51_PLAN"])
_load = n51.load_plan
n51.load_plan = lambda name="n51": PLAN if str(name) == "n51" else _load(name)
CASES = parse_pqa_l(sup.synthetic_rows(int(os.environ.get("IBENCH_TEST_N51_QUESTIONS", "30"))))
quality.load_cases = lambda path=None: CASES
gpu.detect_gpu = sup.t4s
quality_cli.EngineServer = sup.standin_class(fail_every=int(os.environ.get("IBENCH_TEST_N51_FAIL_EVERY", "0")))
argv = sys.argv[1:]
if argv[:2] == ["start-check", "--link-libcuda"] and os.environ.get("IBENCH_TEST_LIBCUDA_PATH"):
    import json
    record = argv[argv.index("--record") + 1]
    os.makedirs(os.path.dirname(record), exist_ok=True)
    with open(record, "w") as f:
        json.dump({{"found": "/standin/libcuda.so.1", "link": argv[2] + "/libcuda.so", "checked": [],
                   "env": {{"LIBRARY_PATH": os.environ["IBENCH_TEST_LIBCUDA_PATH"]}}}}, f)
    sys.exit(0)
if argv[:2] == ["quality", "run"] and os.environ.get("IBENCH_TEST_ENV_LOG"):
    with open(os.environ["IBENCH_TEST_ENV_LOG"], "a") as f:
        f.write(str(os.environ.get("LIBRARY_PATH")) + "\\n")
if argv[:2] == ["quality", "run"] and argv[argv.index("--config") + 1] == os.environ.get("IBENCH_TEST_FAIL_CONFIG"):
    print("stand-in: the engine would not start on this GPU", flush=True)
    sys.exit(3)
sys.exit(cli.main(argv))
'''

VENV_PYTHON = '''#!/bin/sh
case "$*" in
  *snapshot_download*) [ -n "$IBENCH_TEST_FAIL_FETCH" ] && case "$*" in *"$IBENCH_TEST_FAIL_FETCH"*) exit 4;; esac; exit 0;;
  *torch.__version__*) echo '{{"vllm": "0.34.0-standin", "evalkit": "0.4.1", "torch": "0.0.0-standin", "torch_cuda": "0.0", "venv_python": "3.11.0"}}'; exit 0;;
esac
PYTHONPATH={src} exec {python} "$@"
'''
SMI = base.SMI


def origin(tmp: Path, repo_with_prereg: Path, tag: str, change=None) -> tuple[Path, str]:
    """The repo the notebook clones: the filled plan's docs/prereg.md (`change(text)` applied), committed and tagged."""
    repo = tmp / "origin"
    (repo / "docs").mkdir(parents=True)
    text = (repo_with_prereg / "docs" / "prereg.md").read_text()
    (repo / "docs" / "prereg.md").write_text(change(text) if change else text)
    (repo / "results").mkdir()
    (repo / "results" / "carried.txt").write_text("a committed result the session must not carry (L-15)\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "prereg")
    git(repo, "tag", tag)
    return repo, git(repo, "rev-parse", "HEAD").strip()


def run_session(tmp: Path, nb_text: str, plan_path: Path, origin_repo: Path, env: dict[str, str] | None = None,
                setup_fails: bool = False, overrides: dict | None = None) -> tuple[Path, dict]:
    """Every cell of the notebook but the GPU print, against the stand-ins. Returns (zip, namespace)."""
    cs = cells(nb_text)
    ns: dict = {}
    exec(cs[0], ns)                       # noqa: S102 - our own rendered notebook
    ns.update({k: relocate(ns[k], tmp) for k in ("WORK", "REPO", "VENV", "HF_HOME", "EVALKIT_CACHE", "LIBCUDA_DIR")})
    ns.update(overrides or {})
    os.makedirs(ns["WORK"], exist_ok=True)
    repo = Path(ns["REPO"])
    subprocess.run(["git", "clone", "-q", str(origin_repo), str(repo)], check=True)
    venv = Path(ns["VENV"]) / "bin"
    venv.mkdir(parents=True)
    (venv / "ibench_shim.py").write_text(SHIM.format(tests=str(HERE), src=str(ROOT / "src")))
    (venv / "ibench").write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(venv / "ibench_shim.py"))} "$@"\n')
    (venv / "python").write_text(VENV_PYTHON.format(src=shlex.quote(str(ROOT / "src")), python=shlex.quote(sys.executable)))
    tools = tmp / "tools"
    tools.mkdir()
    (tools / "nvidia-smi").write_text(SMI)
    for f in (venv / "ibench", venv / "python", tools / "nvidia-smi"):
        f.chmod(0o755)
    saved_env = dict(os.environ)
    os.environ.update({"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "IBENCH_TEST_N51_PLAN": str(plan_path),
                       **(env or {})})
    setup = []

    real_measured = ns["measured"]

    def measured(step, cmd, cwd=None):    # clone, installs and probes are the stand-ins above; the wipe and the
        setup.append(cmd)                 # prereg check run for real
        if setup_fails and "uv pip install" in cmd:
            ns["FAILED"] = {"step": step, "error": "stand-in: the install failed", "tail": []}
            return False
        if "rm -rf results" in cmd or "docs/prereg.md" in cmd:
            return real_measured(step, cmd, cwd)
        return ns.get("FAILED") is None

    ns["measured"] = measured
    try:
        exec(cell(cs, "git clone"), ns)       # noqa: S102
        for needle in ('for c in MANIFEST["configs"]', 'run("score"', '"provider": "kaggle"', 'run("package"'):
            exec(cell(cs, needle), ns)        # noqa: S102
    finally:
        os.environ.clear()                    # nothing a session set leaks into the next test
        os.environ.update(saved_env)
    ns["setup_commands"] = setup
    return Path(ns["WORK"]) / f"n51_{ns['SESSION']}_results.zip", ns
