"""N2.1: the first real GPU run is committed with its spread report (fails until the owner's Kaggle run lands)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from ibench.spread import spread_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LEVELS = (1, 4, 16)
REPEATS = 3


def test_first_gpu_run_is_committed_with_its_spread_report():
    """IB-02's contract proof. It skips only while no measured run is committed; proofs-run fails a skipped proof,
    so N2.1 cannot converge until the real run lands (D-4.5). What D-4, D-6 and D-7 say the run records is checked
    in the committed outputs here (L-10, L-13)."""
    runs_file = RESULTS / "tidy" / "runs.parquet"
    if not runs_file.is_file() or pd.read_parquet(runs_file)["simulated"].all():
        pytest.skip("waiting for the owner's Kaggle run: no measured runs under results/ yet")
    runs = pd.read_parquet(runs_file)
    real = runs[(~runs["simulated"]) & (runs["engine"] == "vllm") & (runs["precision"] == "fp16")]
    assert len(real) >= 3, "no vLLM FP16 measured runs committed yet"
    assert real["gpu_name"].str.contains("T4").all()
    assert (real["gpu_count"] == 1).all(), "gpu_count is the GPUs used: one T4 (D-7)"

    # Every level, every repeat: 3 concurrency levels x 3 repeats, one configuration per level.
    cells = set(zip(real["concurrency"].astype(int), real["repeat"].astype(int), strict=True))
    want = {(c, r) for c in LEVELS for r in range(REPEATS)}
    assert want <= cells, f"missing level x repeat: {sorted(want - cells)}"
    assert (real.groupby("concurrency")["config_hash"].nunique() == 1).all()

    # Every measured run carries its GPU samples.
    gpus = pd.read_parquet(RESULTS / "tidy" / "gpu_samples.parquet")
    no_samples = sorted(set(real["run_id"]) - set(gpus["run_id"]))
    assert not no_samples, f"runs with no GPU samples: {no_samples}"

    # The engine's own log shows prefix caching off and the pinned revision (D-4.6, D-7).
    logs = sorted((RESULTS / "logs").glob("*.log"))
    assert logs, "no engine log committed"
    text = "\n".join(p.read_text(errors="replace") for p in logs)
    assert "enable_prefix_caching=False" in text and "enable_prefix_caching=True" not in text
    for rev in real["model_revision"].unique():
        assert f"revision={rev}" in text, f"the engine log does not show revision {rev}"

    # The committed spread report is the one the raw runs give, judged at every level with 3 repeats (D-6).
    committed = json.loads((RESULTS / "spread.json").read_text())
    assert committed["threshold_pct"] == 5.0  # the owner's prereg value
    assert committed["expected_concurrency"] == list(LEVELS) and committed["min_repeats"] == REPEATS
    recomputed = spread_report(RESULTS, threshold_pct=5.0, expect_concurrency=LEVELS, min_repeats=REPEATS,
                               write=False)
    assert recomputed == committed
    log = (ROOT / "docs" / "compute-log.md").read_text()
    assert any(rid in log for rid in real["run_id"]), "compute-log.md does not name the run"
