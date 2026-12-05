"""Start and stop an inference engine (vLLM, SGLang later, or the mock) as a subprocess with health checks."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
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
}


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
        return cmd + list(spec.extra_args)
    if spec.engine == "mock":
        cfg = asdict(mock_config or MockConfig())
        cfg.update(host=spec.host, port=spec.port, model=spec.model)
        return [sys.executable, "-m", "ibench.mock_server", "--config-json", json.dumps(cfg)]
    raise ValueError(f"no command for engine {spec.engine!r}; pass command= explicitly")


def engine_version(engine: str) -> str:
    if engine == "mock":
        return __version__
    if engine == "vllm":
        out = subprocess.run([sys.executable, "-c", "import vllm; print(vllm.__version__)"], capture_output=True,
                             text=True, check=False, timeout=120)
        return out.stdout.strip() or "unknown"
    return "unknown"


def _tail(path: Path, n: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


class EngineServer:
    """Runs the engine in its own process group; stop() ends the group, so engine workers go with it."""

    def __init__(self, spec: EngineSpec, log_path: Path, health_timeout_s: float = 900.0,
                 command: list[str] | None = None, mock_config: MockConfig | None = None):
        if spec.port == 0:
            spec.port = _free_port(spec.host)
        self.spec, self.log_path, self.health_timeout_s = spec, Path(log_path), health_timeout_s
        self.command = command or engine_command(spec, mock_config)
        self.base_url = f"http://{spec.host}:{spec.port}"
        self.version = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._log = None

    @property
    def pid(self) -> int:
        assert self._proc is not None
        return self._proc.pid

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
        deadline = time.monotonic() + self.health_timeout_s
        while time.monotonic() < deadline:
            code = self._proc.poll()
            if code is not None:
                self._close_log()
                raise EngineError(f"engine exited with code {code} before it was healthy. Log tail:\n"
                                  f"{_tail(self.log_path)}")
            try:
                if httpx.get(f"{self.base_url}/v1/models", timeout=2).status_code == 200:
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
