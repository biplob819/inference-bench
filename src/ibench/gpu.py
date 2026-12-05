"""GPU detection and a ~1 Hz sampler: NVML when pynvml is installed, nvidia-smi otherwise, nothing without a GPU."""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

Reader = Callable[[float], list[dict]]  # t_s -> rows of {t_s, gpu_idx, util_pct, mem_used_mb, power_w}

SMI_SAMPLE_ARGS = ["--query-gpu=index,utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"]
SMI_INFO_ARGS = ["--query-gpu=name,driver_version", "--format=csv,noheader"]


@dataclass(frozen=True)
class GpuInfo:
    name: str
    count: int
    driver: str
    cuda: str


def _num(text: str) -> float:
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        return math.nan  # "[N/A]", "[Not Supported]"


def parse_smi_sample(text: str, t_s: float) -> list[dict]:
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        rows.append({"t_s": t_s, "gpu_idx": int(parts[0]), "util_pct": _num(parts[1]),
                     "mem_used_mb": _num(parts[2]), "power_w": _num(parts[3])})
    return rows


def parse_smi_info(info_text: str, header_text: str) -> GpuInfo | None:
    lines = [ln.strip() for ln in info_text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    name, driver = (p.strip() for p in lines[0].split(",", 1))
    m = re.search(r"CUDA Version:\s*([\d.]+)", header_text)
    return GpuInfo(name=name, count=len(lines), driver=driver, cuda=m.group(1) if m else "unknown")


def _smi(args: list[str]) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, check=True, timeout=10).stdout


def detect_gpu() -> GpuInfo | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        return parse_smi_info(_smi(SMI_INFO_ARGS), _smi([]))
    except (OSError, subprocess.SubprocessError):
        return None


def _nvml_reader() -> Reader | None:
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
    except Exception:  # noqa: BLE001 - no NVML library or no driver: fall back
        return None

    def read(t_s: float) -> list[dict]:
        rows = []
        for i, h in enumerate(handles):
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
            except pynvml.NVMLError:
                power = math.nan
            rows.append({"t_s": t_s, "gpu_idx": i, "util_pct": float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu),
                         "mem_used_mb": pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20, "power_w": power})
        return rows

    return read


def default_reader() -> Reader | None:
    nvml = _nvml_reader()
    if nvml is not None:
        return nvml
    if shutil.which("nvidia-smi") is not None:
        return lambda t_s: parse_smi_sample(_smi(SMI_SAMPLE_ARGS), t_s)
    return None


class GpuSampler:
    """Calls the reader every interval_s on a background thread; stop() returns the rows (t_s from start)."""

    def __init__(self, reader: Reader, interval_s: float = 1.0):
        self.reader, self.interval_s = reader, interval_s
        self.rows: list[dict] = []
        self.last_error = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="ibench-gpu", daemon=True)

    def _loop(self) -> None:
        t0 = time.perf_counter()
        tick = 0
        while not self._stop.is_set():
            try:
                self.rows.extend(self.reader(time.perf_counter() - t0))
            except Exception as exc:  # noqa: BLE001 - a flaky sampler must not end a benchmark
                self.last_error = f"{type(exc).__name__}: {exc}"
            tick += 1
            self._stop.wait(max(0.0, t0 + tick * self.interval_s - time.perf_counter()))

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> list[dict]:
        self._stop.set()
        self._thread.join(timeout=10)
        return list(self.rows)
