"""GPU detection and a ~1 Hz sampler: NVML when pynvml is installed, nvidia-smi otherwise, nothing without a GPU.

The GPUs a run uses are the first tp_size of those visible to the engine (CUDA_VISIBLE_DEVICES), recorded apart from
the GPUs on the host, and only those are sampled (D-7). Indices are nvidia-smi's (and NVML's), which are PCI bus
order; CUDA's own numbering matches them only with CUDA_DEVICE_ORDER=PCI_BUS_ID, so integer CUDA_VISIBLE_DEVICES on a
host with more than one GPU needs that setting (UUIDs need nothing).
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Reader = Callable[[float], list[dict]]  # t_s -> rows of {t_s, gpu_idx, util_pct, mem_used_mb, power_w}

SMI_SAMPLE_ARGS = ["--query-gpu=index,utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"]
SMI_INFO_ARGS = ["--query-gpu=index,uuid,name,driver_version", "--format=csv,noheader"]


@dataclass(frozen=True)
class GpuInfo:
    name: str                       # of the GPUs used
    count: int                      # GPUs used (runs.gpu_count; Tech Spec section 6 prices these)
    driver: str
    cuda: str
    indices: tuple[int, ...] = ()   # nvidia-smi indices of the GPUs used (runs.gpu_index)
    host_count: int = 0             # GPUs on the host (runs.host_gpu_count)


def _num(text: str) -> float:
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        return math.nan  # "[N/A]", "[Not Supported]"


def parse_smi_sample(text: str, t_s: float, indices: Sequence[int] | None = None) -> list[dict]:
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        idx = int(parts[0])
        if indices is not None and idx not in indices:
            continue
        rows.append({"t_s": t_s, "gpu_idx": idx, "util_pct": _num(parts[1]),
                     "mem_used_mb": _num(parts[2]), "power_w": _num(parts[3])})
    return rows


def visible_gpus(cuda_visible_devices: str | None, host: list[tuple[int, str]], device_order: str | None) -> list[int]:
    """nvidia-smi indices of the GPUs CUDA_VISIBLE_DEVICES makes visible, in its order. Anything ambiguous is refused,
    so the recorded and sampled GPUs are always the ones the engine sees."""
    if cuda_visible_devices is None:
        return [i for i, _ in host]
    if not cuda_visible_devices.strip():
        return []
    out: list[int] = []
    by_index = {i for i, _ in host}
    for token in (t.strip() for t in cuda_visible_devices.split(",")):
        if re.fullmatch(r"\d+", token):
            idx = int(token)
            if idx not in by_index:
                raise ValueError(f"CUDA_VISIBLE_DEVICES={cuda_visible_devices!r}: no GPU with index {idx} on this host")
            if len(host) > 1 and device_order != "PCI_BUS_ID":
                raise ValueError(f"CUDA_VISIBLE_DEVICES={cuda_visible_devices!r} uses indices on a host with "
                                 f"{len(host)} GPUs: set CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA's indices are "
                                 "nvidia-smi's, or use GPU UUIDs")
        elif token.startswith("GPU-"):
            matches = [i for i, uuid in host if uuid.startswith(token)]
            if len(matches) != 1:
                raise ValueError(f"CUDA_VISIBLE_DEVICES={cuda_visible_devices!r}: no GPU with UUID {token!r} "
                                 "(or more than one)")
            idx = matches[0]
        else:
            raise ValueError(f"CUDA_VISIBLE_DEVICES entry {token!r} is not supported (use indices or GPU UUIDs)")
        if idx in out:
            raise ValueError(f"CUDA_VISIBLE_DEVICES={cuda_visible_devices!r} names GPU {idx} twice")
        out.append(idx)
    return out


def parse_smi_info(info_text: str, header_text: str, cuda_visible_devices: str | None = None,
                   use: int | None = None, device_order: str | None = None) -> GpuInfo | None:
    """The GPUs used: the first `use` visible ones (all visible when use is None). None when none is visible."""
    host = []
    for line in (ln.strip() for ln in info_text.strip().splitlines()):
        if line:
            idx, uuid, name, driver = (p.strip() for p in line.split(",", 3))
            host.append((int(idx), uuid, name, driver))
    if not host:
        return None
    visible = visible_gpus(cuda_visible_devices, [(i, u) for i, u, _, _ in host], device_order)
    used = visible[:use] if use is not None else visible
    if not used:
        return None
    rows = {i: (name, driver) for i, _, name, driver in host}
    names = list(dict.fromkeys(rows[i][0] for i in used))
    m = re.search(r"CUDA Version:\s*([\d.]+)", header_text)
    return GpuInfo(name=", ".join(names), count=len(used), driver=rows[used[0]][1],
                   cuda=m.group(1) if m else "unknown", indices=tuple(used), host_count=len(host))


def _smi(args: list[str]) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, check=True, timeout=10).stdout


def detect_gpu(use: int | None = None) -> GpuInfo | None:
    """The GPUs a run uses, honouring CUDA_VISIBLE_DEVICES. Raises ValueError for an unusable CUDA_VISIBLE_DEVICES."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        info, header = _smi(SMI_INFO_ARGS), _smi([])
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_smi_info(info, header, os.environ.get("CUDA_VISIBLE_DEVICES"), use,
                          os.environ.get("CUDA_DEVICE_ORDER"))


def _nvml_reader(indices: Sequence[int] | None = None) -> Reader | None:
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        wanted = list(range(pynvml.nvmlDeviceGetCount())) if indices is None else list(indices)
        handles = [(i, pynvml.nvmlDeviceGetHandleByIndex(i)) for i in wanted]
    except Exception:  # noqa: BLE001 - no NVML library or no driver: fall back
        return None

    def read(t_s: float) -> list[dict]:
        rows = []
        for i, h in handles:
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
            except pynvml.NVMLError:
                power = math.nan
            rows.append({"t_s": t_s, "gpu_idx": i, "util_pct": float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu),
                         "mem_used_mb": pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20, "power_w": power})
        return rows

    return read


def default_reader(indices: Sequence[int] | None = None) -> Reader | None:
    """A reader for the given GPUs (nvidia-smi indices); every GPU when indices is None."""
    nvml = _nvml_reader(indices)
    if nvml is not None:
        return nvml
    if shutil.which("nvidia-smi") is not None:
        return lambda t_s: parse_smi_sample(_smi(SMI_SAMPLE_ARGS), t_s, indices)
    return None


class GpuSampler:
    """Calls the reader every interval_s on a background thread; stop() returns the rows. Row t_s counts from
    t0_perf (time.perf_counter() when start() ran; t0_unix is the same instant on the epoch clock), so samples can be
    matched to a measured window on the same clock. Failed reads are counted and the last error kept."""

    def __init__(self, reader: Reader, interval_s: float = 1.0):
        self.reader, self.interval_s = reader, interval_s
        self.rows: list[dict] = []
        self.last_error = ""
        self.failures = 0
        self.t0_perf = 0.0
        self.t0_unix = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="ibench-gpu", daemon=True)

    def _loop(self) -> None:
        t0 = self.t0_perf
        tick = 0
        while not self._stop.is_set():
            try:
                self.rows.extend(self.reader(time.perf_counter() - t0))
            except Exception as exc:  # noqa: BLE001 - a flaky sampler must not end a benchmark
                self.failures += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
            tick += 1
            self._stop.wait(max(0.0, t0 + tick * self.interval_s - time.perf_counter()))

    def start(self) -> None:
        self.t0_perf, self.t0_unix = time.perf_counter(), time.time()
        self._thread.start()

    def stop(self) -> list[dict]:
        self._stop.set()
        self._thread.join(timeout=10)
        return list(self.rows)
