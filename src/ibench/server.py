"""Start and stop an inference engine (vLLM, SGLang or the mock) as a subprocess with health checks."""
from __future__ import annotations

import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Self

import httpx

from . import __version__
from .mock_server import MockConfig

PRECISION_ARGS = {
    "fp16": ["--dtype", "float16"],  # T4 (Turing) has no bf16
    "awq": ["--quantization", "awq", "--dtype", "float16"],
    "gptq": ["--quantization", "gptq", "--dtype", "float16"],
    # N3.1: the bit width is in the label, because it is a property of the quantised model repo. vLLM 0.34 treats
    # `awq` and `gptq` as aliases and picks the kernel itself (auto_awq / auto_gptq, Marlin where it fits, and Marlin
    # runs on compute capability 7.5); the spec cites the source. Which kernel a T4 really gets, only the GPU will show.
    "awq-int4": ["--quantization", "awq", "--dtype", "float16"],
    "gptq-int4": ["--quantization", "gptq", "--dtype", "float16"],
    "gptq-int8": ["--quantization", "gptq", "--dtype", "float16"],
}
# The value vLLM's engine config line prints for each precision (`quantization=...`), checked when landing.
PRECISION_QUANTIZATION = {k: (v[v.index("--quantization") + 1] if "--quantization" in v else None)
                          for k, v in PRECISION_ARGS.items()}
# The names vLLM may print for each --quantization value after it resolves the alias to a kernel.
QUANTIZATION_LOG_NAMES = {"awq": ("awq", "awq_marlin", "auto_awq"), "gptq": ("gptq", "gptq_marlin", "auto_gptq")}


# Engine flags ibench sets and records itself (D-7). Passing one through --engine-arg would change the run while
# run.json said otherwise, so it is refused. vLLM accepts underscores for dashes and a few short aliases.
RESERVED_ENGINE_ARGS = ("--model", "--served-model-name", "--host", "--port", "--tensor-parallel-size", "-tp",
                        "--dtype", "--quantization", "-q", "--enable-prefix-caching", "--no-enable-prefix-caching",
                        "--generation-config", "--revision", "--max-model-len", "--gpu-memory-utilization",
                        "--speculative-config")
PREFIX_CACHE_FLAGS = ("--enable-prefix-caching", "--no-enable-prefix-caching")

# N4.1: SGLang v1.0.0 (spec, "SGLang on a T4"). fp16 and quantised weights in float16 (sm75 has no bf16). AWQ uses
# SGLang's `awq` (Marlin AWQ needs sm80, so a T4 gets the dequantize path); GPTQ has only `gptq_marlin` on CUDA since
# v0.5.20 (#32114), which needs sm80: on a T4 the N4.1 plan leaves GPTQ out (ibench.n41.SGLANG_T4_UNSUPPORTED).
SGLANG_PRECISION_ARGS = {
    "fp16": ["--dtype", "float16"],
    "awq-int4": ["--quantization", "awq", "--dtype", "float16"],
    "gptq-int4": ["--quantization", "gptq_marlin", "--dtype", "float16"],
    "gptq-int8": ["--quantization", "gptq_marlin", "--dtype", "float16"],
}
# SGLang's default attention backend is FlashInfer where available; vLLM 0.34 floors FlashInfer at sm80 ("broken on
# SM75") and SGLang's install guide names triton as the fallback on sm75. ibench passes it explicitly (N4.1 OD-5).
SGLANG_ATTENTION_BACKEND = "triton"
# SGLang's radix (prefix) cache is on by default and has only a flag to turn it off; "on" is recorded as this.
SGLANG_RADIX_ON = "(sglang radix cache on: default, no flag)"
SGLANG_RESERVED_ENGINE_ARGS = ("--model-path", "--model", "--served-model-name", "--host", "--port", "--tp-size",
                               "--tp", "--tensor-parallel-size", "--dtype", "--quantization", "--disable-radix-cache",
                               "--sampling-defaults", "--attention-backend", "--prefill-attention-backend",
                               "--decode-attention-backend", "--revision", "--context-length", "--mem-fraction-static",
                               "--speculative-algorithm", "--speculative-draft-model-path",
                               "--speculative-draft-model-revision", "--speculative-num-steps",
                               "--speculative-num-draft-tokens", "--speculative-eagle-topk")


def check_extra_args(args: list[str], engine: str = "vllm") -> None:
    """Refuse any extra engine argument that sets a flag ibench sets and records itself."""
    reserved = SGLANG_RESERVED_ENGINE_ARGS if engine == "sglang" else RESERVED_ENGINE_ARGS
    for arg in args:
        name = arg.split("=", 1)[0]
        name = "--" + name[2:].replace("_", "-") if name.startswith("--") else name
        if name in reserved:
            raise ValueError(f"--engine-arg {arg!r}: {name} is a flag ibench sets itself and records in run.json; "
                             "use the bench flag instead")


def prefix_cache_flag(command: list[str]) -> str | None:
    """The prefix-cache flag actually on the engine command line, if any. SGLang's cache is on unless disabled."""
    if "sglang.launch_server" in command:
        return "--disable-radix-cache" if "--disable-radix-cache" in command else SGLANG_RADIX_ON
    found = [a for a in command if a in PREFIX_CACHE_FLAGS]
    return found[-1] if found else None


def canonical_json(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


class EngineError(RuntimeError):
    """The engine failed to start or become healthy. The message carries the tail of its log."""


@dataclass
class EngineSpec:
    engine: str                    # vllm | mock | custom
    model: str
    precision: str = "fp16"
    tp_size: int = 1
    port: int = 8000               # 0 = pick a free port
    host: str = "127.0.0.1"
    prefix_cache: bool = False
    extra_args: list[str] = field(default_factory=list)
    revision: str | None = None            # the model repo commit (vLLM --revision)
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    generation_config: str = "vllm"        # vLLM's neutral defaults, never the model's generation_config.json
    speculative_config: dict | None = None  # vLLM --speculative-config (N3.1); None = no speculative decoding

    def speculative_json(self) -> str | None:
        """The speculative config as ibench passes and records it: canonical JSON (sorted keys), or None."""
        return canonical_json(self.speculative_config) if self.speculative_config is not None else None

    def recorded_generation_config(self) -> str | None:
        if self.engine == "sglang":
            return "sglang:sampling-defaults=openai"      # never the model's generation_config.json (L-14)
        return self.generation_config if self.engine == "vllm" else None


def _free_port(host: str) -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def engine_command(spec: EngineSpec, mock_config: MockConfig | None = None) -> list[str]:
    if spec.engine == "vllm":
        if spec.precision not in PRECISION_ARGS:
            raise ValueError(f"precision {spec.precision!r} not supported on this path ({sorted(PRECISION_ARGS)})")
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", spec.model,
               "--served-model-name", spec.model, "--host", spec.host, "--port", str(spec.port),
               "--tensor-parallel-size", str(spec.tp_size), *PRECISION_ARGS[spec.precision]]
        # vLLM turns prefix caching on by default, so "off" must be explicit or every repeat reuses cached prompts.
        cmd.append("--enable-prefix-caching" if spec.prefix_cache else "--no-enable-prefix-caching")
        # vLLM's default "auto" takes sampling defaults from the model's generation_config.json (D-7).
        cmd += ["--generation-config", spec.generation_config]
        if spec.revision:
            cmd += ["--revision", spec.revision]
        if spec.max_model_len is not None:
            cmd += ["--max-model-len", str(spec.max_model_len)]
        if spec.gpu_memory_utilization is not None:
            cmd += ["--gpu-memory-utilization", f"{spec.gpu_memory_utilization:g}"]
        if spec.speculative_config is not None:
            cmd += ["--speculative-config", spec.speculative_json()]
        check_extra_args(list(spec.extra_args))
        return cmd + list(spec.extra_args)
    if spec.engine == "sglang":
        return _sglang_command(spec)
    if spec.engine == "mock":
        cfg = asdict(mock_config or MockConfig())
        cfg.update(host=spec.host, port=spec.port, model=spec.model)
        return [sys.executable, "-m", "ibench.mock_server", "--config-json", json.dumps(cfg)]
    raise ValueError(f"no command for engine {spec.engine!r}; pass command= explicitly")


def _sglang_command(spec: EngineSpec) -> list[str]:
    """SGLang v1.0.0's launch command, every setting ibench records explicit (N4.1)."""
    if spec.precision not in SGLANG_PRECISION_ARGS:
        raise ValueError(f"precision {spec.precision!r} not supported on the sglang path "
                         f"({sorted(SGLANG_PRECISION_ARGS)})")
    if not spec.revision:
        raise ValueError("the sglang path pins the model: give the model repo's commit as revision")
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", spec.model, "--served-model-name", spec.model,
           "--host", spec.host, "--port", str(spec.port), "--tp-size", str(spec.tp_size),
           *SGLANG_PRECISION_ARGS[spec.precision],
           # SGLang's default "model" takes sampling defaults from the model's generation_config.json (L-14).
           "--sampling-defaults", "openai", "--attention-backend", SGLANG_ATTENTION_BACKEND]
    if not spec.prefix_cache:
        cmd.append("--disable-radix-cache")        # on by default: "off" must be explicit (L-9)
    cmd += ["--revision", spec.revision]
    if spec.max_model_len is not None:
        cmd += ["--context-length", str(spec.max_model_len)]
    if spec.gpu_memory_utilization is not None:
        cmd += ["--mem-fraction-static", f"{spec.gpu_memory_utilization:g}"]
    cmd += sglang_speculative_args(spec.speculative_config)
    check_extra_args(list(spec.extra_args), "sglang")
    return cmd + list(spec.extra_args)


SGLANG_SPEC_METHODS = ("NGRAM", "STANDALONE")     # N4.1 OD-6 (a), both started on the T4 (start check s2, D-19)
# What SGLang 1.0.0 resolved for each method on the T4 from its own defaults (results/n41-start-check/s2/*/engine.log
# server_args): amendment 3 states it and `ibench land-sweep` checks each block's engine log for it. With speculative
# decoding SGLang also resets its max running requests to 48 (D-19, the v0.5.0 review's B1).
SGLANG_SPEC_RESOLVED = {
    "NGRAM": {"speculative_num_steps": 1, "speculative_eagle_topk": 10, "speculative_num_draft_tokens": 12,
              "max_running_requests": 48},
    "STANDALONE": {"speculative_num_steps": 3, "speculative_eagle_topk": 1, "speculative_num_draft_tokens": 4,
                   "max_running_requests": 48},
}


def sglang_speculative_args(config: dict | None) -> list[str]:
    """SGLang's speculative flags for a planned config: only the algorithm (and the draft model and revision for
    STANDALONE), with SGLang 1.0.0's own defaults for its step and token counts, as the start check ran them."""
    if config is None:
        return []
    method = config.get("method")
    if method not in SGLANG_SPEC_METHODS:
        raise ValueError(f"speculative method {method!r} is not an SGLang speculative method {SGLANG_SPEC_METHODS}")
    args = ["--speculative-algorithm", method]
    if method == "STANDALONE":
        args += ["--speculative-draft-model-path", config["model"], "--speculative-draft-model-revision",
                 config["revision"]]
    return args


def engine_version(engine: str) -> str:
    if engine == "mock":
        return __version__
    if engine in ("vllm", "sglang"):
        # The installed distribution's version, read without importing the engine (it runs in this interpreter).
        try:
            return importlib.metadata.version(engine)
        except importlib.metadata.PackageNotFoundError:
            return "unknown"
    return "unknown"


def _tail(path: Path, n: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


class EngineServer:
    """Runs the engine in its own process group; stop() ends the group, so engine workers go with it."""

    def __init__(self, spec: EngineSpec, log_path: Path, health_timeout_s: float = 900.0,
                 command: list[str] | None = None, mock_config: MockConfig | None = None,
                 on_spawn: Callable[[int], None] | None = None):
        if spec.port == 0:
            spec.port = _free_port(spec.host)
        self.spec, self.log_path, self.health_timeout_s = spec, Path(log_path), health_timeout_s
        self.command = command or engine_command(spec, mock_config)
        self.base_url = f"http://{spec.host}:{spec.port}"
        # SGLang answers /v1/models before its warm-up is done and /health with 503 until then (N4.1 start check s1
        # review); vLLM and the mock are checked on /v1/models, as before.
        self.health_path = "/health" if spec.engine == "sglang" else "/v1/models"
        self.version = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._log = None
        self.on_spawn = on_spawn        # called with the engine's process group id as soon as it is spawned

    @property
    def pid(self) -> int:
        assert self._proc is not None
        return self._proc.pid

    def alive(self) -> bool:
        """The engine process is running (Popen.poll() has no exit code yet)."""
        return self._proc is not None and self._proc.poll() is None

    def exit_code(self) -> int | None:
        return self._proc.poll() if self._proc is not None else None

    def start(self) -> str:
        """Start the engine and wait for health. On any failure or interrupt the engine is stopped, never orphaned."""
        try:
            return self._start()
        except BaseException:
            self.stop()
            raise

    def _start(self) -> str:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("wb")
        self._proc = subprocess.Popen(self.command, stdout=self._log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        if self.on_spawn is not None:
            self.on_spawn(self._proc.pid)   # its own session: the pgid is the pid
        deadline = time.monotonic() + self.health_timeout_s
        while time.monotonic() < deadline:
            code = self._proc.poll()
            if code is not None:
                self._close_log()
                raise EngineError(f"engine exited with code {code} before it was healthy. Log tail:\n"
                                  f"{_tail(self.log_path)}")
            try:
                if httpx.get(f"{self.base_url}{self.health_path}", timeout=2).status_code == 200:
                    self.version = engine_version(self.spec.engine)
                    return self.base_url
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise EngineError(f"engine not healthy after {self.health_timeout_s:g} s. Log tail:\n{_tail(self.log_path)}")

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                os.killpg(self._proc.pid, signal.SIGTERM)
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self._proc.pid, signal.SIGKILL)
                self._proc.wait(timeout=10)
            except ProcessLookupError:
                pass
        self._close_log()

    def _close_log(self) -> None:
        if self._log:
            self._log.close()
            self._log = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
