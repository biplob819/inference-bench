"""N2.1: the measured GPU runs are committed with their spread reports, pass or fail.

The first run (tag v0.2.1, results/) failed the prereg's 5% spread and stays published. The owner chose a rerun with
one untimed warm-up pass per level (D-8, prereg amendment 1); N2.1 closes on that second run (results/n21-run2/),
published pass or fail. Its test is IB-02's contract proof and skips only until the second run lands (D-4.5)."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from ibench.spread import spread_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RERUN = ROOT / "results" / "n21-run2"         # where `ibench land --dest results/n21-run2` puts the second run
LEVELS = (1, 4, 16)
REPEATS = 3


def _pinned_prereg_sha256() -> str | None:
    """The prereg sha256 the Kaggle notebook pins (PREREG_SHA256); the rerun must have run under it."""
    nb = json.loads((ROOT / "notebooks" / "kaggle" / "n21_first_gpu_run.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    m = re.search(r'^PREREG_SHA256 = "([0-9a-f]{64})"', code, re.MULTILINE)
    return m.group(1) if m else None


PINNED_PREREG_SHA256 = _pinned_prereg_sha256()


def _check_committed_run(results: Path) -> pd.DataFrame:
    """What D-4, D-6 and D-7 say a measured run records, checked in its committed outputs (L-10, L-13).
    Returns its measured vLLM runs."""
    runs = pd.read_parquet(results / "tidy" / "runs.parquet")
    real = runs[(~runs["simulated"]) & (runs["engine"] == "vllm") & (runs["precision"] == "fp16")]
    assert len(real) >= 3, "no vLLM FP16 measured runs committed yet"
    assert real["gpu_name"].str.contains("T4").all()
    assert (real["gpu_count"] == 1).all(), "gpu_count is the GPUs used: one T4 (D-7)"

    # Every level, every repeat: 3 concurrency levels x 3 repeats, one configuration per level.
    cells = set(zip(real["concurrency"].astype(int), real["repeat"].astype(int), strict=True))
    want = {(c, r) for c in LEVELS for r in range(REPEATS)}
    assert want <= cells, f"missing level x repeat: {sorted(want - cells)}"
    # Exactly one bench session: 3 x 3 timed runs, all with the same bench stamp (L-15).
    assert len(real) == len(want), f"{len(real)} timed runs, want exactly {len(want)} from one session"
    stamps = {rid.split("-", 1)[0] for rid in real["run_id"]}
    assert len(stamps) == 1, f"timed runs from more than one bench session: {sorted(stamps)}"
    assert (real.groupby("concurrency")["config_hash"].nunique() == 1).all()

    # Every measured run carries its GPU samples.
    gpus = pd.read_parquet(results / "tidy" / "gpu_samples.parquet")
    no_samples = sorted(set(real["run_id"]) - set(gpus["run_id"]))
    assert not no_samples, f"runs with no GPU samples: {no_samples}"

    # The engine's own log shows prefix caching off and the pinned revision (D-4.6, D-7).
    logs = sorted((results / "logs").glob("*.log"))
    assert logs, "no engine log committed"
    text = "\n".join(p.read_text(errors="replace") for p in logs)
    assert "enable_prefix_caching=False" in text and "enable_prefix_caching=True" not in text
    for rev in real["model_revision"].unique():
        assert f"revision={rev}" in text, f"the engine log does not show revision {rev}"

    # The committed spread report is the one the raw runs give, judged at every level with 3 repeats (D-6).
    committed = json.loads((results / "spread.json").read_text())
    assert committed["threshold_pct"] == 5.0  # the owner's prereg value
    assert committed["expected_concurrency"] == list(LEVELS) and committed["min_repeats"] == REPEATS
    recomputed = spread_report(results, threshold_pct=5.0, expect_concurrency=LEVELS, min_repeats=REPEATS,
                               write=False)
    assert recomputed == committed
    log = (ROOT / "docs" / "compute-log.md").read_text()
    assert any(rid in log for rid in real["run_id"]), "compute-log.md does not name the run"
    return real


def _measured(results: Path) -> bool:
    runs_file = results / "tidy" / "runs.parquet"
    return runs_file.is_file() and not pd.read_parquet(runs_file)["simulated"].all()


def test_first_gpu_run_is_committed_with_its_spread_report():
    """The first run (tag v0.2.1) stays published with its spread report, pass or fail (it failed at 5%). It was
    IB-02's contract proof until D-8; it skips only while no measured run is committed under results/."""
    if not _measured(RESULTS):
        pytest.skip("waiting for the owner's Kaggle run: no measured runs under results/ yet")
    _check_committed_run(RESULTS)


def test_the_rerun_with_warmup_is_committed_with_its_spread_report():
    """IB-02's contract proof (D-8): the second run, with one untimed warm-up pass per level, is committed under
    results/n21-run2/ with its spread report, pass or fail, and N2.1 closes on it. It skips, visibly, only while the
    second run is not landed; proofs-run fails a skipped proof, so N2.1 cannot converge green without it (D-4.5)."""
    if not _measured(RERUN):
        pytest.skip("waiting for the owner's second Kaggle run (D-8): no measured runs under results/n21-run2/ yet")
    real = _check_committed_run(RERUN)

    # One warm-up pass per level, landed under warmup/ and counted in the manifest, never scored (D-8).
    folder = RERUN / "warmup"
    warm_ids = sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
    warm = [json.loads((folder / rid / "run.json").read_text()) for rid in warm_ids]
    assert sorted(w["concurrency"] for w in warm) == list(LEVELS), "one warm-up pass per level (D-8)"
    assert all(w["warmup_pass"] is True and w["repeat"] == -1 for w in warm), "warm-up passes are marked as warm-up"
    hashes = real.groupby("concurrency")["config_hash"].first()
    assert all(w["config_hash"] == hashes[w["concurrency"]] for w in warm), "a warm-up pass is its level's config"
    for w in warm:                    # each level's warm-up pass started before that level's r0 (D-8)
        r0_id = real[(real["concurrency"] == w["concurrency"]) & (real["repeat"] == 0)]["run_id"].iloc[0]
        r0 = json.loads((RERUN / "raw" / r0_id / "run.json").read_text())
        assert w["measured_t0_unix"] < r0["measured_t0_unix"], (
            f"warm-up pass {w['run_id']} started at {w['measured_t0_unix']}, not before its level's r0 {r0_id} at "
            f"{r0['measured_t0_unix']} (D-8)")

    # A like-for-like rerun: each level has the first run's configuration (the hash covers neither repeat nor
    # warmup_pass), so the two runs differ only by the warm-up passes.
    first = pd.read_parquet(RESULTS / "tidy" / "runs.parquet")
    first = first[(~first["simulated"]) & (first["engine"] == "vllm")].groupby("concurrency")["config_hash"].first()
    for conc in LEVELS:
        assert hashes[conc] == first[conc], (
            f"c{conc}: the rerun's config_hash {hashes[conc]} differs from the first run's {first[conc]}: the rerun "
            "is not like-for-like with the first run")
    manifest = json.loads((RERUN / "manifest.json").read_text())
    assert manifest["warmup_runs"] == warm_ids, "the manifest counts the warm-up passes"
    tidy_ids = set(pd.read_parquet(RERUN / "tidy" / "runs.parquet")["run_id"])
    assert not tidy_ids & set(warm_ids) and not set(manifest["runs"]) & set(warm_ids), "a warm-up pass was scored"
    spread = json.loads((RERUN / "spread.json").read_text())
    assert not {r for c in spread["configs"].values() for r in c["run_ids"]} & set(warm_ids)

    # It ran under the amended prereg the notebook pins.
    session = json.loads((RERUN / "session.json").read_text())
    assert session["prereg_sha256"] == PINNED_PREREG_SHA256, "the rerun did not run under the pinned prereg"
