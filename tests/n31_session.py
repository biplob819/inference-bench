"""Run a rendered N3.1 session notebook on the CPU, end to end, and hand back its zip (loaded with importlib).

The notebook's own cells run: its step helper, its block loop, its session record and its zip. What stands in for
Kaggle: the clone is a local git repo tagged like the plan, `ibench` in the venv is a shim that runs this checkout's
`ibench` with the vLLM path served by the mock (tests/n31_support.VllmStandIn) and two stand-in T4s, and
`nvidia-smi` prints two T4 lines. The engine log gets the config line vLLM 0.34 prints at start, built from the
engine spec, so landing reads what a real log would show. Every number is a stand-in.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SHIM = '''"""ibench for the CPU run of an N3.1 notebook (tests/n31_session.py)."""
import os
import shlex
import sys

sys.path.insert(0, {tests!r})
import n31_support as sup
from ibench import cli, gpu, server, sweep

PLAN = sweep.load_plan(os.environ["IBENCH_TEST_PLAN"])
_load = sweep.load_plan
sweep.load_plan = lambda name="n31": PLAN if str(name) == PLAN.sweep_id else _load(name)
LOGGED = {{"awq": "awq_marlin", "gptq": "gptq_marlin"}}     # what vLLM 0.34 prints after resolving the alias


def config_line(spec):
    q = server.PRECISION_QUANTIZATION[spec.precision]
    sd = "None" if spec.speculative_config is None else "SpeculativeConfig(method=%r)" % spec.speculative_config["method"]
    return ("INFO 01-02 00:00:00 core.py:1] Initializing a V1 LLM engine (v0.34.0-standin) with config: "
            f"model={{spec.model!r}}, speculative_config={{sd}}, revision={{spec.revision}}, dtype=torch.float16, "
            f"tensor_parallel_size={{spec.tp_size}}, quantization={{LOGGED.get(q, q)}}, "
            f"enable_prefix_caching={{spec.prefix_cache}}, enable_chunked_prefill=True")


class Logged(sup.VllmStandIn):
    def __init__(self, spec, log_path, *a, **k):
        super().__init__(spec, log_path, *a, **k)
        self.command = ["sh", "-c", f"printf '%s\\\\n' {{shlex.quote(config_line(spec))}}; exec {{shlex.join(self.command)}}"]


def detect(use=None):
    n = use or 1
    return gpu.GpuInfo("Tesla T4", n, "580.00-standin", "13.0", indices=tuple(range(n)), host_count=2)


cli.EngineServer = Logged
gpu.detect_gpu = detect
gpu.default_reader = lambda indices=None: (lambda t: sup.two_t4s(t)[:len(indices or [0])])
argv = sys.argv[1:]
if argv[:1] == ["bench"]:
    block = argv[argv.index("--block") + 1]
    if block == os.environ.get("IBENCH_TEST_FAIL_BLOCK"):
        print("stand-in: the engine would not start on this GPU", flush=True)
        sys.exit(3)
    if block == os.environ.get("IBENCH_TEST_STOP_BLOCK"):
        argv[argv.index("--deadline-s") + 1] = "0.05"              # stops before its runs finish
    argv += ["--mock-ttft-ms", "1", "--mock-itl-ms", "0.1"]
sys.exit(cli.main(argv))
'''

VENV_PYTHON = '''#!/bin/sh
echo '{"vllm": "0.34.0-standin", "torch": "0.0.0-standin", "torch_cuda": "0.0", "venv_python": "3.11.0"}'
'''
SMI = '''#!/bin/sh
echo "Tesla T4, 580.00-standin, 15360 MiB"
echo "Tesla T4, 580.00-standin, 15360 MiB"
'''


def git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env).stdout


def origin(tmp: Path, prereg: bytes, tag: str) -> tuple[Path, str]:
    """The repo the notebook clones and the session lands into: docs/prereg.md committed and tagged."""
    repo = tmp / "origin"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "prereg.md").write_bytes(prereg)
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "prereg")
    git(repo, "tag", tag)
    return repo, git(repo, "rev-parse", "HEAD").strip()


def cells(nb_text: str) -> list[str]:
    nb = json.loads(nb_text)
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def cell(cs: list[str], needle: str) -> str:
    return next(c for c in cs if needle in c)


def relocate(path: str, tmp: Path) -> str:
    """A notebook path moved under tmp, keeping where it lives: /kaggle/working/x -> tmp/working/x (the folder Kaggle
    saves as output), /tmp/x -> tmp/tmp/x. A path the notebook puts under the saved folder stays under it here."""
    for root, to in (("/kaggle/working", tmp / "working"), ("/tmp", tmp / "tmp")):
        if path == root or path.startswith(root + "/"):
            return str(to) + path[len(root):]
    raise ValueError(f"the notebook uses a path outside /kaggle/working and /tmp: {path}")


def namespace(cs: list[str], tmp: Path) -> dict:
    """The first code cell (constants, helpers), with Kaggle's folders moved under tmp (relocate)."""
    ns: dict = {}
    exec(cs[0], ns)                       # noqa: S102 - our own rendered notebook
    ns.update({k: relocate(ns[k], tmp) for k in ("WORK", "REPO", "VENV", "HF_HOME")})
    os.makedirs(ns["WORK"], exist_ok=True)
    return ns


def saved_output(ns: dict) -> list[str]:
    """Every file left in the folder Kaggle saves (WORK), relative to it."""
    work = Path(ns["WORK"])
    return sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.is_file() or p.is_symlink())


def run_session(tmp: Path, nb_text: str, plan_path: Path, origin_repo: Path, env: dict[str, str] | None = None,
                capsys=None) -> tuple[Path, dict]:
    """Every cell of the notebook but the GPU print, against the stand-ins. Returns (zip, namespace)."""
    cs = cells(nb_text)
    ns = namespace(cs, tmp)
    repo = Path(ns["REPO"])
    subprocess.run(["git", "clone", "-q", str(origin_repo), str(repo)], check=True)
    venv = Path(ns["VENV"]) / "bin"
    venv.mkdir(parents=True)
    (venv / "ibench_shim.py").write_text(SHIM.format(tests=str(HERE)))
    (venv / "ibench").write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(venv / "ibench_shim.py"))} "$@"\n')
    (venv / "python").write_text(VENV_PYTHON)
    tools = tmp / "tools"
    tools.mkdir()
    (tools / "nvidia-smi").write_text(SMI)
    for f in (venv / "ibench", venv / "python", tools / "nvidia-smi"):
        f.chmod(0o755)
    os.environ.update({"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "IBENCH_TEST_PLAN": str(plan_path),
                       **(env or {})})
    ns.update(cuda=13.0, VLLM_SPEC="vllm==0.34.0", EXTRA="")         # what the CUDA cell sets on a CUDA 13 driver
    setup = []

    def measured(step, cmd, cwd=None):    # the clone, install and probe are the stand-ins above; the wipe runs
        setup.append(cmd)
        if "rm -rf results" in cmd:
            ns["run"](step, cmd, cwd)
        return True

    ns["measured"] = measured
    exec(cell(cs, "git clone"), ns)       # noqa: S102
    for needle in ('for i, b in enumerate(MANIFEST["blocks"])', '"provider": "kaggle"', 'run("package"'):
        exec(cell(cs, needle), ns)        # noqa: S102
    ns["setup_commands"] = setup
    return Path(ns["WORK"]) / f"n31_{ns['SESSION']}_results.zip", ns


def shlex_bench(cmd: str) -> list[str]:
    """The arguments after `ibench bench` in a notebook's bench command."""
    words = shlex.split(cmd)
    return words[words.index("bench") + 1:]
