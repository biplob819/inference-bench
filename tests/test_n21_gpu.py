"""N2.1: GPU detection and the 1 Hz sampler (fixtures stand in for nvidia-smi and NVML on CPU machines)."""
import math
import time

import pandas as pd

from ibench import gpu
from ibench.schema import validate

SMI_SAMPLE = "0, 87, 10240, 65.30\n1, 0, 3, [N/A]\n"
SMI_INFO = "0, GPU-aaaa, Tesla T4, 535.104.05\n1, GPU-bbbb, Tesla T4, 535.104.05\n"
SMI_HEADER = "| NVIDIA-SMI 535.104.05   Driver Version: 535.104.05   CUDA Version: 12.2     |"


def test_parse_smi_sample_reads_every_gpu_and_keeps_missing_power_as_nan():
    rows = gpu.parse_smi_sample(SMI_SAMPLE, t_s=1.5)
    assert [r["gpu_idx"] for r in rows] == [0, 1]
    assert rows[0] == {"t_s": 1.5, "gpu_idx": 0, "util_pct": 87.0, "mem_used_mb": 10240.0, "power_w": 65.3}
    assert math.isnan(rows[1]["power_w"])


def test_parse_smi_info_gives_name_count_driver_and_cuda():
    info = gpu.parse_smi_info(SMI_INFO, SMI_HEADER)
    assert info == gpu.GpuInfo(name="Tesla T4", count=2, driver="535.104.05", cuda="12.2", indices=(0, 1),
                               host_count=2)
    assert gpu.parse_smi_info("", "") is None


def test_sampler_collects_schema_valid_rows_at_its_interval():
    calls = []

    def reader(t_s):
        calls.append(t_s)
        return [{"t_s": t_s, "gpu_idx": 0, "util_pct": 50.0, "mem_used_mb": 100.0, "power_w": 40.0}]

    sampler = gpu.GpuSampler(reader, interval_s=0.05)
    sampler.start()
    time.sleep(0.32)
    rows = sampler.stop()
    assert 5 <= len(rows) <= 8, len(rows)
    ts = [r["t_s"] for r in rows]
    assert ts == sorted(ts) and ts[0] < 0.05
    df = pd.DataFrame([{"run_id": "r", **r} for r in rows])
    validate("gpu_samples", df.astype({"gpu_idx": "int64"}))


def test_sampler_survives_a_failing_reader():
    def reader(t_s):
        raise OSError("nvidia-smi went away")

    sampler = gpu.GpuSampler(reader, interval_s=0.02)
    sampler.start()
    time.sleep(0.1)
    assert sampler.stop() == []
    assert "nvidia-smi went away" in sampler.last_error


def test_no_gpu_means_no_reader_and_no_info(monkeypatch):
    monkeypatch.setattr(gpu, "_nvml_reader", lambda *a: None)
    monkeypatch.setattr(gpu.shutil, "which", lambda name: None)
    assert gpu.default_reader() is None
    assert gpu.detect_gpu() is None


def test_a_missing_gpu_reading_is_stored_as_null_and_builds(tmp_path):
    from ibench.loadgen import RequestRecord
    from ibench.results import build, write_raw

    rows = gpu.parse_smi_sample(SMI_SAMPLE, t_s=0.0)  # gpu 1 reports power "[N/A]"
    rec = RequestRecord("g0", 0, 0.0, 10, 5, 10.0, 1.0, 1.0, 1.0, 20.0, True)
    run = {"run_id": "g0", "project": "p", "started_at": "2026-12-05T00:00:00", "git_sha": "x", "provider": "local",
           "gpu_name": "Tesla T4", "gpu_count": 2, "driver": "d", "cuda": "c", "engine": "mock", "engine_version": "0",
           "model": "m", "precision": "fp16", "tp_size": 1, "prefix_cache": False, "spec_decode": "off",
           "workload_id": "v1", "cell": "short", "mode": "closed", "concurrency": 1, "arrival_rate_rps": None,
           "repeat": 0, "seed": 1, "config_hash": "h", "simulated": True}
    write_raw(tmp_path, run, [rec], [{"run_id": "g0", **r} for r in rows])
    assert "NaN" not in (tmp_path / "raw" / "g0" / "gpu.jsonl").read_text()
    build(tmp_path)
    df = pd.read_parquet(tmp_path / "tidy" / "gpu_samples.parquet")
    assert df["power_w"].isna().sum() == 1
