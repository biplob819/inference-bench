"""N2.1: `ibench bench` end to end, with the mock as the engine and a fake GPU."""
import json

import pandas as pd
import pytest

from ibench import cli, gpu

FAKE_INFO = gpu.GpuInfo(name="Tesla T4", count=1, driver="535.104.05", cuda="12.2")


def _fake_reader(t_s):
    return [{"t_s": t_s, "gpu_idx": 0, "util_pct": 80.0, "mem_used_mb": 9000.0, "power_w": 60.0}]


def test_bench_runs_repeats_with_gpu_samples_and_the_spread_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gpu, "detect_gpu", lambda *a, **k: FAKE_INFO)
    monkeypatch.setattr(gpu, "default_reader", lambda *a, **k: _fake_reader)
    res = tmp_path / "results"
    cli.main(["bench", "--engine", "mock", "--model", "mock-model", "--cell", "short", "--concurrency", "1,2",
              "--requests", "4", "--warmup", "1", "--repeats", "3", "--results", str(res),
              "--repo-root", str(tmp_path), "--gpu-interval-s", "0.05"])
    cli.main(["build", "--results", str(res)])
    cli.main(["spread", "--results", str(res), "--threshold-pct", "5", "--expect-concurrency", "1,2"])
    runs = pd.read_parquet(res / "tidy" / "runs.parquet")
    assert len(runs) == 6 and runs["simulated"].all() and (runs["gpu_name"] == "Tesla T4").all()
    assert sorted(runs["repeat"].unique()) == [0, 1, 2]
    gpus = pd.read_parquet(res / "tidy" / "gpu_samples.parquet")
    assert set(gpus["run_id"]) == set(runs["run_id"])  # every run carries its own GPU samples
    report = json.loads((res / "spread.json").read_text())
    assert len(report["configs"]) == 2 and all(c["repeats"] == 3 for c in report["configs"].values())
    assert report["expected_concurrency"] == [1, 2] and report["min_repeats"] == 3
    assert "spread" in capsys.readouterr().out


def test_bench_against_a_real_engine_is_refused_while_prereg_is_unfilled(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text("spread within [X]%")
    with pytest.raises(SystemExit, match="prereg"):
        cli.main(["bench", "--engine", "vllm", "--model", "m", "--cell", "short", "--results",
                  str(tmp_path / "r"), "--repo-root", str(tmp_path)])
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("text", ["", "Thresholds to be agreed.", "spread within [X]%"])
def test_bench_refuses_an_empty_or_unfilled_prereg(tmp_path, text):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text(text)
    with pytest.raises(SystemExit, match="prereg"):
        cli.main(["bench", "--engine", "vllm", "--model", "m", "--cell", "short", "--results",
                  str(tmp_path / "r"), "--repo-root", str(tmp_path)])


def test_kaggle_notebook_commands_match_the_cli():
    """Every ibench command in the Kaggle notebook parses with the current CLI, and the run uses prereg's 5%."""
    import json
    import shlex
    from pathlib import Path

    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "kaggle" / "n21_first_gpu_run.ipynb")
                    .read_text())
    lines = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    import re
    cmds = [m.group(1) for cell in lines for m in re.finditer(r'/bin/ibench ([^"]+)"', cell)]
    assert {c.split()[0] for c in cmds} == {"bench", "build", "spread"}
    for c in cmds:
        argv = [re.sub(r"\{(\w+)\}", "1", a) for a in shlex.split(c)]
        args = cli._parser().parse_args(argv)
        if args.cmd == "bench":
            assert args.engine == "vllm" and args.precision == "fp16" and args.repeats == 3
        if args.cmd == "spread":
            assert args.threshold_pct == 5.0
