"""N1.1: `ibench run` and `ibench build` end to end; measured runs are refused until prereg is filled."""
import json
from pathlib import Path

import pandas as pd
import pytest

from ibench.cli import _parser, main
from ibench.mock_server import MockConfig, ProcessMockServer
from ibench.prereg import prereg_unfilled

ROOT = Path(__file__).resolve().parents[1]
V1 = "v1"
SECRET = "sk-live-abcdefghijklmnopqrstuvwx"


def test_mock_run_then_build_end_to_end(tmp_path, capsys):
    res = tmp_path / "results"
    main(["run", "--workload", V1, "--cell", "short", "--mock", "--mock-ttft-ms", "5", "--mock-itl-ms", "1",
          "--concurrency", "1,2", "--rates", "50", "--requests", "4", "--warmup", "2", "--repeats", "2",
          "--results", str(res), "--repo-root", str(tmp_path)])
    out = capsys.readouterr().out
    assert out.count("(simulated)") == 6  # (2 closed levels + 1 open rate) x 2 repeats
    main(["build", "--results", str(res)])
    manifest = json.loads((res / "manifest.json").read_text())
    assert len(manifest["runs"]) == 6 and manifest["simulated_runs"] == manifest["runs"]
    runs = pd.read_parquet(res / "tidy" / "runs.parquet")
    assert set(runs["mode"]) == {"closed", "open"} and runs["simulated"].all() and (runs["engine"] == "mock").all()
    assert sorted(runs["repeat"].unique()) == [0, 1]
    reqs = pd.read_parquet(res / "tidy" / "requests.parquet")
    assert len(reqs) == 24 and reqs["ok"].all()
    # the same config hashes the same way across repeats
    assert runs.groupby(["mode", "concurrency"])["config_hash"].nunique().eq(1).all()


def test_measured_run_is_refused_while_prereg_is_unfilled(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text("spread within [X]%")
    with pytest.raises(SystemExit, match="prereg"):
        main(["run", "--workload", V1, "--cell", "short", "--base-url", "http://127.0.0.1:9", "--engine", "vllm",
              "--engine-version", "0", "--results", str(tmp_path / "r"), "--repo-root", str(tmp_path)])
    assert not (tmp_path / "r").exists()
    (tmp_path / "docs" / "prereg.md").unlink()
    assert prereg_unfilled(tmp_path) == ["docs/prereg.md missing"]


def test_measured_run_needs_engine_and_version(tmp_path):
    with pytest.raises(SystemExit, match="engine"):
        main(["run", "--workload", V1, "--cell", "short", "--base-url", "http://127.0.0.1:9",
              "--results", str(tmp_path / "r"), "--repo-root", str(ROOT)])


def test_this_repos_prereg_is_filled():
    assert prereg_unfilled(ROOT) == []


def test_a_mock_reached_by_base_url_is_still_recorded_as_simulated(tmp_path, capsys):
    res = tmp_path / "results"
    with ProcessMockServer(MockConfig(ttft_ms=2, itl_ms=1)) as server:
        main(["run", "--workload", V1, "--cell", "short", "--base-url", server.base_url, "--engine", "vllm",
              "--engine-version", "0.9", "--concurrency", "1", "--requests", "2", "--warmup", "0", "--repeats", "1",
              "--results", str(res), "--repo-root", str(ROOT)])
    assert "is the ibench mock" in capsys.readouterr().out
    main(["build", "--results", str(res)])
    runs = pd.read_parquet(res / "tidy" / "runs.parquet")
    assert runs["simulated"].all() and (runs["engine"] == "mock").all()


def test_api_key_never_reaches_disk_or_output(tmp_path, capsys, monkeypatch):
    res = tmp_path / "results"
    monkeypatch.setenv("IBENCH_API_KEY", f"{SECRET}\r")
    main(["run", "--workload", V1, "--cell", "short", "--base-url", "http://127.0.0.1:9", "--engine", "vllm",
          "--engine-version", "0.9", "--concurrency", "1", "--requests", "2", "--warmup", "0", "--repeats", "1",
          "--timeout-s", "1", "--results", str(res), "--repo-root", str(ROOT)])
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err
    for f in res.rglob("*"):
        if f.is_file():
            assert SECRET not in f.read_text(errors="ignore"), f
    monkeypatch.setenv("IBENCH_API_KEY", "sk bad key")
    with pytest.raises(SystemExit, match="cannot go in an HTTP header"):
        main(["run", "--workload", V1, "--cell", "short", "--base-url", "http://127.0.0.1:9", "--engine", "vllm",
              "--engine-version", "0.9", "--results", str(tmp_path / "r2"), "--repo-root", str(ROOT)])


def test_mock_command_binds_loopback_by_default():
    assert _parser().parse_args(["mock"]).host == "127.0.0.1"
