"""N2.1: the first real GPU run is committed with its spread report (fails until the owner's Kaggle run lands)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from ibench.spread import spread_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_first_gpu_run_is_committed_with_its_spread_report():
    """IB-02's contract proof. It skips only while no measured run is committed; proofs-run fails a skipped proof,
    so N2.1 cannot converge until the real run lands (D-4.5)."""
    runs_file = RESULTS / "tidy" / "runs.parquet"
    if not runs_file.is_file() or pd.read_parquet(runs_file)["simulated"].all():
        pytest.skip("waiting for the owner's Kaggle run: no measured runs under results/ yet")
    runs = pd.read_parquet(runs_file)
    real = runs[(~runs["simulated"]) & (runs["engine"] == "vllm") & (runs["precision"] == "fp16")]
    assert len(real) >= 3, "no vLLM FP16 measured runs committed yet"
    assert real["gpu_name"].str.contains("T4").all()
    assert real.groupby("config_hash")["repeat"].nunique().max() >= 3
    committed = json.loads((RESULTS / "spread.json").read_text())
    assert committed["threshold_pct"] == 5.0  # the owner's prereg value
    recomputed = spread_report(RESULTS, threshold_pct=5.0, write=False)
    assert recomputed["configs"] == committed["configs"]
    log = (ROOT / "docs" / "compute-log.md").read_text()
    assert any(rid in log for rid in real["run_id"]), "compute-log.md does not name the run"
