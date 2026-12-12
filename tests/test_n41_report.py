"""N4.1: `ibench sweep report --plan n41` on the committed results. Every planned SGLang cell is listed (landed ones
judged under the 5% spread rule, the rest MISSING), and each landed SGLang cell is set against the same vLLM cell
from N3.1 (results/n31-*): tokens/s and TTFT ratios, both verdicts, and a flag that the two ran in different Kaggle
sessions. Every number here is recomputed from the tidy tables alone, independently of ibench.spread and
ibench.sweep_report."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import pandas as pd
import pytest

from ibench import cli, sweep, sweep_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT_DIR = RESULTS / "n41-report"
LIMIT = 5.0


def _landed() -> dict[str, Path]:
    """block id -> its folder in results/n41-<session>/, for every landed N4.1 block (complete or partial)."""
    return {b.name: b for s in sorted(RESULTS.glob("n41-s*")) for b in s.iterdir() if (b / "raw").is_dir()}


def _partial() -> set[str]:
    out = set()
    for marker in RESULTS.glob("n41-s*/partial.json"):
        out |= {b for b, state in json.loads(marker.read_text())["blocks"].items() if state == "partial"}
    return out


def _tables(folder: Path, tmp: Path) -> Path:
    """The block's tidy tables: committed, or built here from its raw runs (a partial block's build never ran)."""
    if (folder / "tidy" / "runs.parquet").is_file():
        return folder
    import shutil

    from ibench.results import build
    dest = tmp / folder.name
    shutil.copytree(folder / "raw", dest / "raw")
    if (folder / "warmup").is_dir():
        shutil.copytree(folder / "warmup", dest / "warmup")
    build(dest)
    return dest


def _cells(folder: Path, engine: str, partial: bool = False) -> dict[int, dict]:
    """Per level: medians over the valid repeats (every request ok, all 64 sent), spreads, and the status: judged
    with 3 valid repeats, else PARTIAL in a partial block."""
    runs = pd.read_parquet(folder / "tidy" / "runs.parquet")
    reqs = pd.read_parquet(folder / "tidy" / "requests.parquet")
    assert not runs["simulated"].any() and (runs["engine"] == engine).all()
    out = {}
    for conc, level in runs.groupby("concurrency"):
        tps, ttft = [], []
        for _, run in level.sort_values("repeat").iterrows():
            r = reqs[reqs["run_id"] == run["run_id"]]
            if len(r) != int(run["requests"]) or not r["ok"].all():
                continue                                   # a run cut short or with a failed request: not valid
            wall = (r["start_s"] + r["e2e_ms"] / 1000).max() - r["start_s"].min()
            tps.append(float(r["output_tokens"].sum()) / wall)
            ttft.append(float(r["ttft_ms"].median()))
        s_tps = (max(tps) - min(tps)) / statistics.median(tps) * 100
        s_ttft = (max(ttft) - min(ttft)) / statistics.median(ttft) * 100
        status = ("PASS" if s_tps <= LIMIT and s_ttft <= LIMIT else "FAIL") if len(tps) >= 3 else \
            ("PARTIAL" if partial else "UNJUDGED")
        out[int(conc)] = {"tps": statistics.median(tps), "ttft": statistics.median(ttft), "s_tps": s_tps,
                          "s_ttft": s_ttft, "status": status, "valid": len(tps)}
    return out


def _n31_folder(block: str) -> Path:
    return next(b for s in sorted(RESULTS.glob("n31-s*")) for b in s.iterdir() if b.name == block)


REPORT = json.loads((REPORT_DIR / "report.json").read_text())


def test_every_planned_sglang_cell_is_listed_landed_or_missing():
    plan = sweep.load_plan("n41")
    _, blocks, _, _ = sweep.plan_sessions(plan, ROOT, proposal=False)
    assert REPORT["planned_cells"] == 60 == len(REPORT["cells"])
    landed = _landed()
    for row in REPORT["cells"]:
        if row["block"] in landed:
            assert row["status"] in ("PASS", "FAIL", "PARTIAL", "UNJUDGED") and row["landed_in"].startswith("n41-s"), row
        else:
            assert (row["status"], row["reason"]) == ("MISSING", "not landed"), row
    assert {r["block"] for r in REPORT["cells"]} == {b.id for b in blocks}
    assert REPORT["sweep_id"] == "n41" and REPORT["counts"]["MISSING"] == 60 - 4 * len(landed)


def test_each_landed_sglang_cell_recomputes_from_its_tidy_tables(tmp_path):
    rows = {(r["block"], r["concurrency"]): r for r in REPORT["cells"]}
    for block, folder in _landed().items():
        for conc, want in _cells(_tables(folder, tmp_path), "sglang", block in _partial()).items():
            got = rows[(block, conc)]
            assert (got["status"], got["valid_repeats"]) == (want["status"], want["valid"]), (block, conc)
            assert got["tokens_per_s_median"] == pytest.approx(want["tps"], rel=1e-3), (block, conc)
            assert got["ttft_ms_median"] == pytest.approx(want["ttft"], rel=1e-3), (block, conc)
            if want["valid"] >= 3:                         # below 3 valid repeats no spread is computed
                assert got["spread_tokens_per_s_pct"] == pytest.approx(want["s_tps"], abs=0.01), (block, conc)
                assert got["spread_ttft_pct"] == pytest.approx(want["s_ttft"], abs=0.01), (block, conc)


def test_each_landed_sglang_cell_is_set_against_the_same_vllm_cell(tmp_path):
    comp = {(c["block"], c["concurrency"]): c for c in REPORT["engine_comparison"]}
    assert len(comp) == 4 * len(_landed())
    for block, folder in _landed().items():
        sg = _cells(_tables(folder, tmp_path), "sglang", block in _partial())
        vl = _cells(_n31_folder(block), "vllm")
        for conc in sg:
            c = comp[(block, conc)]
            assert c["tokens_per_s_ratio"] == pytest.approx(sg[conc]["tps"] / vl[conc]["tps"], rel=1e-3), (block, conc)
            assert c["ttft_ratio"] == pytest.approx(sg[conc]["ttft"] / vl[conc]["ttft"], rel=1e-3), (block, conc)
            assert (c["sglang_status"], c["vllm_status"]) == (sg[conc]["status"], vl[conc]["status"]), (block, conc)
            assert c["same_session"] is False and c["vllm_session"].startswith("n31-s")
            assert c["sglang_session"].startswith("n41-s")


def test_the_markdown_is_the_rendering_of_report_json_with_the_engine_table():
    md = (REPORT_DIR / "report.md").read_text()
    assert sweep_report.markdown(REPORT) == md
    assert md.startswith("# N4.1 sweep report") and "## SGLang against vLLM (same cell)" in md
    assert "D-17" not in md                                             # N3.1's D-9 answer is N3.1's
    assert "16 of the 64" in md                                         # the speculative blocks' cap, stated


def test_the_report_command_writes_the_n41_report_where_its_plan_says(tmp_path, capsys):
    import shutil
    shutil.copytree(RESULTS, tmp_path / "results", ignore=shutil.ignore_patterns("n41-report", "n31-report"))
    assert cli.main(["sweep", "report", "--plan", "n41", "--repo-root", str(tmp_path)]) == 0
    assert (tmp_path / "results" / "n41-report" / "report.json").is_file()
    assert not (tmp_path / "results" / "n31-report").exists()
    assert cli.main(["sweep", "report", "--repo-root", str(tmp_path)]) == 0     # n31 by default, its own folder
    assert (tmp_path / "results" / "n31-report" / "report.json").is_file()
    assert json.loads((tmp_path / "results" / "n41-report" / "report.json").read_text()) == REPORT


def test_the_n31_report_still_has_no_engine_table():
    n31 = json.loads((RESULTS / "n31-report" / "report.json").read_text())
    assert "engine_comparison" not in n31
    assert "## SGLang against vLLM" not in (RESULTS / "n31-report" / "report.md").read_text()


def test_a_partial_block_without_tables_is_reported_partial_from_its_raw_runs_not_missing():
    """Session s2: large-awq-int4-tp1-short reached its bench deadline in c1's third repeat; its build and spread steps
    never ran, so its folder holds raw runs only. The report builds them in a scratch folder (the repo is unchanged)
    and lists each level PARTIAL with its valid repeats, never "not landed"."""
    block = "large-awq-int4-tp1-short"
    folder = RESULTS / "n41-s2" / block
    assert not (folder / "spread.json").exists() and not (folder / "tidy").exists() and block in _partial()
    rows = [r for r in REPORT["cells"] if r["block"] == block]
    assert [r["status"] for r in rows] == ["PARTIAL"] * 4 and all(r["landed_in"] == "n41-s2" for r in rows)
    assert {r["concurrency"]: r["valid_repeats"] for r in rows} == {1: 2, 4: 2, 16: 2, 64: 2}
    assert all("2 valid repeat(s) of 3 planned" in r["reason"] for r in rows)
    assert all(r["spread_tokens_per_s_pct"] is None and r["tokens_per_s_median"] for r in rows)
    comp = [c for c in REPORT["engine_comparison"] if c["block"] == block]
    assert len(comp) == 4 and all(c["sglang_status"] == "PARTIAL" for c in comp)


def test_every_landed_n41_session_has_its_compute_log_row_with_its_hours_and_blocks():
    """Each session `ibench land-sweep --plan n41` landed is logged once, with the session record's hours and every
    one of its blocks, and its row says partial exactly when the session landed partial."""
    log = (ROOT / "docs" / "compute-log.md").read_text().splitlines()
    sessions = sorted(RESULTS.glob("n41-s*/session.json"))
    assert len(sessions) >= 4
    for path in sessions:
        s = json.loads(path.read_text())
        rows = [ln for ln in log if f"N4.1 sweep session {s['session_id']}:" in ln]
        assert len(rows) == 1, s["session_id"]
        cols = rows[0].split(" | ")
        assert cols[3] == f"{s['session_hours']:g}" and cols[4] == "0", s["session_id"]
        assert all(b in rows[0] for b in s["blocks"]), s["session_id"]
        assert ("PARTIAL." in rows[0]) == (path.parent / "partial.json").is_file(), s["session_id"]
