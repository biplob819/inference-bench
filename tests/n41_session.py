"""Run a rendered N4.1 (SGLang) session notebook on the CPU, end to end, and hand back its zip (loaded with importlib).

As tests/n31_session.py, with SGLang in place of vLLM: `ibench` in the venv is a shim that runs this checkout's
`ibench` with the SGLang path served by the mock, and the engine log gets the `server_args=` line SGLang 1.0.0 prints
at start (its shape copied from results/n41-start-check/s2/*/engine.log), built from the engine spec. The libcuda link
step writes the record it would write on Kaggle. Every number is a stand-in.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base = _load("n31_session", HERE / "n31_session.py")
cells, cell, git, origin, saved_output = base.cells, base.cell, base.git, base.origin, base.saved_output

SHIM = '''"""ibench for the CPU run of an N4.1 notebook (tests/n41_session.py)."""
import os
import shlex
import sys

sys.path.insert(0, {tests!r})
import n31_support as sup
from ibench import cli, gpu, server, sweep
from ibench.server import EngineServer, EngineSpec, engine_command

PLAN = sweep.load_plan(os.environ["IBENCH_TEST_PLAN"])
_load = sweep.load_plan
sweep.load_plan = lambda name="n31": PLAN if str(name) == PLAN.sweep_id else _load(name)
QUANT = {{"fp16": None, "awq-int4": "awq"}}


# What SGLang 1.0.0 resolved for each speculative method on the T4, copied from results/n41-start-check/s2 (not from
# ibench, so a change there is caught): steps, top-k, draft tokens, and the request cap it resets to.
RESOLVED = {{"NGRAM": (1, 10, 12, 48), "STANDALONE": (3, 1, 4, 48), None: (None, None, None, None)}}


def server_args_line(spec):
    sd = spec.speculative_config or {{}}
    steps, topk, tokens, mrr = RESOLVED[sd.get("method")]
    return ("[2026-12-12 00:00:00] server_args={{'model_path': %r, 'revision': %r, 'dtype': 'float16', "
            "'quantization': %r, 'mem_fraction_static': %r, 'context_length': %d, 'disable_radix_cache': %r, "
            "'tp_size': %d, 'sampling_defaults': 'openai', 'attention_backend': 'triton', "
            "'speculative_algorithm': %r, 'speculative_draft_model_path': %r, "
            "'speculative_draft_model_revision': %r, 'speculative_num_steps': %r, 'speculative_eagle_topk': %r, "
            "'speculative_num_draft_tokens': %r, 'max_running_requests': %r}}" % (
                spec.model, spec.revision, QUANT[spec.precision], spec.gpu_memory_utilization, spec.max_model_len,
                not spec.prefix_cache, spec.tp_size, sd.get("method"), sd.get("model"), sd.get("revision"), steps,
                topk, tokens, mrr))


class SglangStandIn(EngineServer):
    """The real SGLang command and flags, served by the mock."""

    def __init__(self, spec, log_path, health_timeout_s=900.0, command=None, mock_config=None, on_spawn=None):
        super().__init__(spec, log_path, health_timeout_s, command, mock_config, on_spawn)
        self.sglang_command = engine_command(spec)
        mock = server.engine_command(EngineSpec("mock", spec.model, port=spec.port), mock_config)
        self.command = ["sh", "-c", f"printf '%s\\\\n' {{shlex.quote(server_args_line(spec))}}; exec {{shlex.join(mock)}}"]

    def start(self):
        url = super().start()
        self.version = "1.0.0-standin"
        self.command = self.sglang_command
        return url


def detect(use=None):
    n = use or 1
    return gpu.GpuInfo("Tesla T4", n, "580.00-standin", "13.0", indices=tuple(range(n)), host_count=2)


cli.EngineServer = SglangStandIn
gpu.detect_gpu = detect
gpu.default_reader = lambda indices=None: (lambda t: sup.two_t4s(t)[:len(indices or [0])])
argv = sys.argv[1:]
if argv[:1] == ["bench"]:
    block = argv[argv.index("--block") + 1]
    if block == os.environ.get("IBENCH_TEST_FAIL_BLOCK"):
        print("stand-in: the engine would not start on this GPU", flush=True)
        sys.exit(3)
    argv += ["--mock-ttft-ms", "1", "--mock-itl-ms", "0.1"]
sys.exit(cli.main(argv))
'''

VENV_PYTHON = '''#!/bin/sh
echo '{"sglang": "1.0.0-standin", "sglang_kernel": "0.0.0-standin", "flashinfer": "0.0.0-standin", "torch": "0.0.0-standin", "torch_cuda": "0.0", "venv_python": "3.11.0"}'
'''


def relocate(path: str, tmp: Path) -> str:
    return base.relocate(path, tmp)


def namespace(cs: list[str], tmp: Path) -> dict:
    ns: dict = {}
    exec(cs[0], ns)                       # noqa: S102 - our own rendered notebook
    ns.update({k: relocate(ns[k], tmp) for k in ("WORK", "REPO", "VENV", "HF_HOME", "LIBCUDA_DIR")})
    os.makedirs(ns["WORK"], exist_ok=True)
    return ns


def run_session(tmp: Path, nb_text: str, plan_path: Path, origin_repo: Path, env: dict[str, str] | None = None
                ) -> tuple[Path, dict]:
    """Every cell of the notebook but the GPU print and the driver probe, against the stand-ins."""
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
    (tools / "nvidia-smi").write_text(base.SMI)
    for f in (venv / "ibench", venv / "python", tools / "nvidia-smi"):
        f.chmod(0o755)
    os.environ.update({"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "IBENCH_TEST_PLAN": str(plan_path),
                       **(env or {})})
    ns.update(cuda=13.0)                  # what the driver probe sets on a CUDA 13 driver
    setup = []

    def measured(step, cmd, cwd=None):    # clone, install, probe and link are stand-ins; the wipe runs
        setup.append(cmd)
        if "rm -rf results" in cmd:
            ns["run"](step, cmd, cwd)
        if "--link-libcuda" in cmd:
            os.makedirs(ns["LIBCUDA_DIR"], exist_ok=True)
            with open(f"{ns['LIBCUDA_DIR']}/libcuda.json", "w") as f:
                json.dump({"found": "/usr/local/nvidia/lib64/libcuda.so.1", "link": f"{ns['LIBCUDA_DIR']}/libcuda.so",
                           "real_path": "/usr/local/nvidia/lib64/libcuda.so.580.00", "checked": [],
                           "env": {"LIBRARY_PATH": ns["LIBCUDA_DIR"],
                                   "FLASHINFER_EXTRA_LDFLAGS": f"-L{ns['LIBCUDA_DIR']}"}}, f)
        return True

    ns["measured"] = measured
    exec(cell(cs, "git clone"), ns)       # noqa: S102
    for needle in ('for i, b in enumerate(MANIFEST["blocks"])', '"provider": "kaggle"', 'run("package"'):
        exec(cell(cs, needle), ns)        # noqa: S102
    ns["setup_commands"] = setup
    return Path(ns["WORK"]) / f"{ns['MANIFEST']['sweep_id']}_{ns['SESSION']}_results.zip", ns
