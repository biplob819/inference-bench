"""N2.1: engine server lifecycle. The mock stands in for vLLM as the engine command."""
import os
import sys

import httpx
import pytest

from ibench.mock_server import MockConfig
from ibench.server import EngineError, EngineServer, EngineSpec, engine_command


def test_vllm_command_carries_model_precision_tp_and_features():
    cmd = engine_command(EngineSpec("vllm", "Qwen/Qwen2.5-0.5B-Instruct", tp_size=2, port=8123, prefix_cache=True))
    s = " ".join(cmd)
    assert "vllm.entrypoints.openai.api_server" in s
    assert "--model Qwen/Qwen2.5-0.5B-Instruct" in s and "--dtype float16" in s
    assert "--tensor-parallel-size 2" in s and "--port 8123" in s and "--enable-prefix-caching" in s
    assert "--host 127.0.0.1" in s
    off = engine_command(EngineSpec("vllm", "m", prefix_cache=False))
    assert "--no-enable-prefix-caching" in off and "--enable-prefix-caching" not in off  # vLLM defaults it on
    awq = " ".join(engine_command(EngineSpec("vllm", "m-AWQ", precision="awq")))
    assert "--quantization awq" in awq
    with pytest.raises(ValueError):
        engine_command(EngineSpec("vllm", "m", precision="fp8"))  # T4 has no FP8


def test_server_starts_waits_for_health_and_stops_its_process_group(tmp_path):
    spec = EngineSpec("mock", "mock-model", port=0)
    server = EngineServer(spec, log_path=tmp_path / "engine.log", health_timeout_s=30,
                          mock_config=MockConfig(ttft_ms=1, itl_ms=1))
    url = server.start()
    try:
        assert httpx.get(f"{url}/v1/models", timeout=5).status_code == 200
        assert server.version
        pid = server.pid
    finally:
        server.stop()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_engine_that_never_gets_healthy_fails_with_the_log_tail(tmp_path):
    cmd = [sys.executable, "-c", "print('loading weights...', flush=True); import time; time.sleep(60)"]
    server = EngineServer(EngineSpec("custom", "m", port=59999), log_path=tmp_path / "e.log", health_timeout_s=1.5,
                          command=cmd)
    with pytest.raises(EngineError) as info:
        server.start()
    assert "loading weights" in str(info.value) and "not healthy" in str(info.value)


def test_engine_that_exits_early_fails_with_its_output(tmp_path):
    cmd = [sys.executable, "-c", "print('CUDA error: no kernel image', flush=True); raise SystemExit(3)"]
    server = EngineServer(EngineSpec("custom", "m", port=59998), log_path=tmp_path / "e.log", health_timeout_s=30,
                          command=cmd)
    with pytest.raises(EngineError) as info:
        server.start()
    assert "exited with code 3" in str(info.value) and "no kernel image" in str(info.value)


def test_an_interrupt_during_start_stops_the_engine(tmp_path, monkeypatch):
    import ibench.server as server_mod

    def boom(engine):
        raise KeyboardInterrupt

    monkeypatch.setattr(server_mod, "engine_version", boom)
    server = EngineServer(EngineSpec("mock", "mock-model", port=0), log_path=tmp_path / "e.log", health_timeout_s=30,
                          mock_config=MockConfig(ttft_ms=1, itl_ms=1))
    with pytest.raises(KeyboardInterrupt):
        server.start()
    with pytest.raises(ProcessLookupError):
        os.kill(server.pid, 0)
