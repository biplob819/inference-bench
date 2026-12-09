"""IB-03's contract proof: the N3.1 sweep is committed, every session under results/n31-<session>/, with every planned
cell in the sweep report, pass or fail. It skips, visibly, only while no session is landed; proofs-run fails a skipped
proof, so N3.1 cannot converge green before the owner's Kaggle sessions land (as D-4.5 did for N2.1)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ibench import sweep, sweep_notebook, sweep_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _landed() -> list[Path]:
    return sorted(p for p in RESULTS.glob("n31-s*") if p.is_dir() and (p / "session.json").is_file())


def test_the_sweep_is_committed_with_every_planned_cell_in_its_report():
    landed = _landed()
    if not landed:
        pytest.skip("waiting for the owner's decisions (OD-1..OD-10) and the N3.1 Kaggle sessions: nothing under "
                    "results/n31-s*/ yet")
    plan = sweep.load_plan("n31")
    plan.decisions(proposal=False)                       # a landed session means the owner filled the plan
    _, blocks, ss, _ = sweep.plan_sessions(plan, ROOT, proposal=False)
    assert sorted(p.name for p in landed) == sorted(f"n31-{s.id}" for s in ss), "every planned session lands"
    for s in ss:
        folder = RESULTS / f"n31-{s.id}"
        manifest = json.loads((folder / "sweep-manifest.json").read_text())
        assert manifest == json.loads(json.dumps(sweep_notebook.manifest_for(plan, s, False)))
        session = json.loads((folder / "session.json").read_text())
        assert session["prereg_sha256"] == plan.raw["prereg_sha256"] and session["tag"] == plan.tag
        partial = json.loads((folder / "partial.json").read_text())["blocks"] if (folder / "partial.json").is_file() \
            else {}
        for b in s.blocks:
            if partial.get(b.id) == "missing":
                assert not (folder / b.id).exists()
                continue
            runs = [json.loads(p.read_text()) for p in sorted((folder / b.id / "raw").glob("*/run.json"))]
            assert runs, b.id
            for r in runs:
                assert (r["model"], r["model_revision"], r["precision"], r["tp_size"], r["prefix_cache"],
                        r["spec_decode"], r.get("speculative_config"), r["cell"], r["simulated"]) == (
                    b.model, b.revision, b.precision, b.tp, b.prefix_cache, b.spec_decode, b.speculative_json,
                    b.cell, False), r["run_id"]
            if partial.get(b.id) != "partial":
                assert len(runs) == b.runs and (folder / b.id / "spread.json").is_file(), b.id
    report = json.loads((RESULTS / "n31-report" / "report.json").read_text())
    assert report == json.loads(json.dumps(sweep_report.report(ROOT, plan), allow_nan=False)), \
        "re-run `ibench sweep report` after landing"
    assert report["planned_cells"] == sum(len(b.concurrency) for b in blocks) == len(report["cells"])
