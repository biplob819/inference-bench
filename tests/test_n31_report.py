"""N3.1: the sweep report. One row per planned cell (block x concurrency), nothing dropped: PASS, FAIL, UNJUDGED,
PARTIAL or MISSING, each with its reason; medians and p95 recomputed here from the landed files; the owner's spread
rule applied as written (one threshold, or a higher TTFT threshold from a concurrency on); lever ratios. The landed
files here are synthetic stand-ins (spread.json and tidy/requests.parquet), written per block."""
from __future__ import annotations

import importlib.util
import json
import statistics
from pathlib import Path

import pandas as pd
import pytest

from ibench import cli, sweep, sweep_report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sup = _load("n31_support", HERE / "n31_support.py")


def _plan(tmp_path, **owner):
    raw = sup.filled_raw(small=False, **owner)
    plan = sup.load(raw, tmp_path)
    _, blocks, ss, _ = sweep.plan_sessions(plan, ROOT, False)
    return plan, blocks, ss


def _config(conc, tps, ttft, valid=None, passed=True, ttft_spread=1.0, tps_spread=1.0):
    valid = valid or [True] * len(tps)
    return {"concurrency": conc, "engine": "vllm", "mode": "closed", "repeats": len(tps), "valid": valid,
            "valid_repeats": sum(valid), "invalid_reasons": [None if v else "engine died" for v in valid],
            "tokens_per_s": tps, "median_ttft_ms": ttft, "run_ids": [f"c{conc}-r{i}" for i in range(len(tps))],
            "spread_tokens_per_s_pct": tps_spread, "spread_ttft_pct": ttft_spread, "pass": passed, "simulated": False}


def _land_block(repo, session, block, configs, ttfts=None):
    d = repo / "results" / f"n31-{session}" / block.id
    (d / "tidy").mkdir(parents=True)
    (d / "spread.json").write_text(json.dumps({"configs": {f"h{c['concurrency']}": c for c in configs}}))
    rows = [{"run_id": rid, "ok": True, "ttft_ms": t} for c in configs for rid in c["run_ids"]
            for t in (ttfts or [10.0, 20.0, 30.0, 40.0])]
    pd.DataFrame(rows).to_parquet(d / "tidy" / "requests.parquet")
    return d


def test_with_nothing_landed_every_planned_cell_is_listed_as_missing(tmp_path):
    plan, blocks, _ = _plan(tmp_path)
    rep = sweep_report.report(tmp_path, plan)
    assert rep["planned_cells"] == sum(len(b.concurrency) for b in blocks) == len(rep["cells"]) == 84
    assert rep["counts"] == {"PASS": 0, "FAIL": 0, "UNJUDGED": 0, "PARTIAL": 0, "MISSING": 84}
    assert {(c["block"], c["concurrency"]) for c in rep["cells"]} == {(b.id, c) for b in blocks for c in b.concurrency}
    assert all(c["reason"] == "not landed" for c in rep["cells"]) and rep["all_pass"] is False


def test_a_landed_cell_carries_medians_and_p95_recomputed_from_its_files(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    b = blocks[0]
    tps, ttft = [100.0, 101.0, 99.0], [40.0, 41.0, 42.0]
    _land_block(tmp_path, ss[0].id, b, [_config(c, tps, ttft) for c in b.concurrency], ttfts=list(range(1, 101)))
    rep = sweep_report.report(tmp_path, plan)
    row = next(r for r in rep["cells"] if r["block"] == b.id and r["concurrency"] == 1)
    assert row["status"] == "PASS" and row["landed_in"] == f"n31-{ss[0].id}"
    assert row["tokens_per_s_median"] == statistics.median(tps) and row["ttft_ms_median"] == statistics.median(ttft)
    assert row["ttft_ms_p95"] == pytest.approx(pd.Series(list(range(1, 101)) * 3, dtype=float).quantile(0.95))
    assert (row["model"], row["precision"], row["tp"]) == (b.model, b.precision, b.tp)


def test_an_invalid_repeat_is_left_out_of_the_medians(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    b = blocks[0]
    _land_block(tmp_path, ss[0].id, b, [_config(c, [100.0, 5.0, 102.0], [40.0, 900.0, 41.0],
                                                valid=[True, False, True], passed=None) for c in b.concurrency])
    row = next(r for r in sweep_report.report(tmp_path, plan)["cells"] if r["block"] == b.id)
    assert row["tokens_per_s_median"] == 101.0 and row["ttft_ms_median"] == 40.5
    assert row["status"] == "UNJUDGED" and row["reason"] == "2 valid repeat(s) of 3: engine died"


N21_C16_TTFT = 15.31     # the N2.1 c16 TTFT spread that failed the 5% rule (results/n21-run2/spread.json)


@pytest.mark.parametrize(("rule", "c16", "c4"), [
    ({"base_pct": 5.0, "ttft_pct_high": None, "high_from_concurrency": None}, "FAIL", "FAIL"),
    ({"base_pct": 5.0, "ttft_pct_high": 20.0, "high_from_concurrency": 16}, "PASS", "FAIL"),
    ({"base_pct": 5.0, "ttft_pct_high": 10.0, "high_from_concurrency": 16}, "FAIL", "FAIL"),
])
def test_the_spread_rule_is_applied_as_the_owner_writes_it(tmp_path, rule, c16, c4):
    """Same landed data, three rules: one threshold for both metrics, a higher TTFT threshold from c16 on, and one
    still too low. A c4 TTFT spread of 15.31% stays a FAIL under every rule (the higher threshold starts at c16)."""
    plan, blocks, ss = _plan(tmp_path, spread_rule=rule)
    b = blocks[0]
    _land_block(tmp_path, ss[0].id, b, [_config(c, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0],
                                                ttft_spread=N21_C16_TTFT if c in (4, 16) else 1.0, passed=False)
                                        for c in b.concurrency])
    rows = {r["concurrency"]: r for r in sweep_report.report(tmp_path, plan)["cells"] if r["block"] == b.id}
    assert (rows[16]["status"], rows[4]["status"], rows[1]["status"]) == (c16, c4, "PASS")
    assert rows[16]["ttft_limit_pct"] == (rule["ttft_pct_high"] or 5.0)
    if c16 == "FAIL":
        assert f"TTFT {N21_C16_TTFT}%" in rows[16]["reason"]


@pytest.mark.parametrize(("tps_spread", "ttft_spread", "want"), [
    (6.0, 1.0, "FAIL"), (1.0, 6.0, "FAIL"), (5.0, 5.0, "PASS"), (None, 1.0, "FAIL"), (1.0, None, "FAIL"),
])
def test_both_spreads_must_be_within_the_rule_and_an_undefined_spread_fails(tmp_path, tps_spread, ttft_spread, want):
    plan, blocks, ss = _plan(tmp_path)
    b = blocks[0]
    _land_block(tmp_path, ss[0].id, b, [_config(c, [1.0] * 3, [1.0] * 3, tps_spread=tps_spread,
                                                ttft_spread=ttft_spread) for c in b.concurrency])
    row = next(r for r in sweep_report.report(tmp_path, plan)["cells"] if r["block"] == b.id)
    assert row["status"] == want


def test_the_p95_ttft_leaves_out_failed_requests(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    b = blocks[0]
    d = _land_block(tmp_path, ss[0].id, b, [_config(c, [1.0] * 3, [1.0] * 3) for c in b.concurrency],
                    ttfts=[10.0] * 20)
    reqs = pd.read_parquet(d / "tidy" / "requests.parquet")
    bad = pd.DataFrame([{"run_id": "c1-r0", "ok": False, "ttft_ms": 99999.0}] * 20)
    pd.concat([reqs, bad]).to_parquet(d / "tidy" / "requests.parquet")
    row = next(r for r in sweep_report.report(tmp_path, plan)["cells"] if r["block"] == b.id and r["concurrency"] == 1)
    assert row["ttft_ms_p95"] == 10.0


def test_a_partial_block_without_runs_at_a_level_is_partial_not_missing(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    b = blocks[0]
    d = _land_block(tmp_path, ss[0].id, b, [_config(1, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])])
    (d.parent / "partial.json").write_text(json.dumps({"partial": True, "blocks": {b.id: "partial"}}))
    rows = {r["concurrency"]: r for r in sweep_report.report(tmp_path, plan)["cells"] if r["block"] == b.id}
    assert rows[1]["status"] == "PASS"
    assert [rows[c]["status"] for c in (4, 16, 64)] == ["PARTIAL"] * 3
    assert rows[4]["reason"] == "no runs at this level"


def test_a_block_landed_twice_is_refused_not_double_counted(tmp_path, capsys):
    plan, blocks, _ss = _plan(tmp_path)
    for sid in ("s1", "s9"):
        _land_block(tmp_path, sid, blocks[0], [_config(1, [1.0] * 3, [1.0] * 3)])
    with pytest.raises(ValueError, match="landed twice"):
        sweep_report.report(tmp_path, plan)


def test_lever_ratios_compare_each_variant_with_its_baseline_and_tp_with_the_ideal(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    tp1 = next(b for b in blocks if b.group == "large-tp" and b.tp == 1)
    tp2 = next(b for b in blocks if b.group == "large-tp" and b.tp == 2)
    where = {b.id: s.id for s in ss for b in s.blocks}
    _land_block(tmp_path, where[tp1.id], tp1, [_config(c, [100.0] * 3, [50.0] * 3) for c in tp1.concurrency])
    _land_block(tmp_path, where[tp2.id], tp2, [_config(c, [150.0] * 3, [40.0] * 3) for c in tp2.concurrency])
    rep = sweep_report.report(tmp_path, plan)
    tp = [c for c in rep["comparisons"] if c["lever"] == "tp"]
    assert len(tp) == 4 and all((c["tokens_per_s_ratio"], c["ttft_ratio"], c["ideal_tokens_per_s_ratio"]) ==
                                (1.5, 0.8, 2.0) and c["both_pass"] for c in tp)
    sd = [c for c in rep["comparisons"] if c["lever"] == "sd"]
    assert {c["variant"].rsplit("-", 1)[1] for c in sd} == {"ngram", "draft"}
    assert all(c["tokens_per_s_ratio"] is None and not c["both_pass"] for c in sd)       # not landed: no ratio
    assert {c["lever"] for c in rep["comparisons"]} == {"tp", "pc", "sd", "precision", "cell"}


def test_the_markdown_lists_every_cell_and_every_failed_or_missing_one(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    b = blocks[0]
    _land_block(tmp_path, ss[0].id, b, [_config(c, [1.0] * 3, [1.0] * 3, ttft_spread=9.0, passed=False)
                                        for c in b.concurrency])
    rep = sweep_report.report(tmp_path, plan)
    md = sweep_report.markdown(rep)
    table_rows = [ln for ln in md.splitlines() if ln.startswith("| ") and not ln.startswith(("| Block", "| Lever"))
                  and "---" not in ln and ln.split(" | ")[0][2:] in {x.id for x in blocks}]
    assert len(table_rows) == rep["planned_cells"]
    listed = md.split("## Failed, unjudged, partial and missing cells")[1]
    assert listed.count("\n- ") == rep["planned_cells"] - rep["counts"]["PASS"]
    assert f"- {b.id} c1: FAIL (spread tokens/s 1.0% (limit 5.0%), TTFT 9.0% (limit 5.0%))" in listed
    assert "| Simulated |" in md


def test_the_cli_writes_the_report_files_for_a_filled_plan_and_refuses_an_open_one(tmp_path, capsys):
    raw = sup.filled_raw(small=False)
    path = sup.write_plan(tmp_path, raw)
    (tmp_path / "results").mkdir()
    out = tmp_path / "out"
    assert cli.main(["sweep", "report", "--plan", str(path), "--repo-root", str(tmp_path), "--out", str(out)]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["counts"]["MISSING"] == rep["planned_cells"] and (out / "report.md").is_file()
    (tmp_path / "open").mkdir()
    open_plan = sup.write_plan(tmp_path / "open", dict(raw, owner={**raw["owner"], "cells": "OWNER TO SET"}))
    with pytest.raises(SystemExit, match="unfilled owner decisions"):
        cli.main(["sweep", "report", "--plan", str(open_plan), "--repo-root", str(tmp_path), "--out", str(tmp_path / "o2")])
    assert cli.main(["sweep", "report", "--proposal", "--repo-root", str(ROOT), "--out", str(tmp_path / "o3")]) == 0
    assert json.loads((tmp_path / "o3" / "report.json").read_text())["source"] == "proposal"


# ---------------------------------------------------------------- precision and cell levers, the FAIL summary (N3.1
# write-up). Each comparison says whether its two blocks ran in the same session: a ratio across sessions compares
# two Kaggle machines as well as the lever.

def _by_id(blocks):
    return {b.id: b for b in blocks}


def _land_all(tmp_path, ss, ids, blocks, tps, ttft, **kw):
    where = {b.id: s.id for s in ss for b in s.blocks}
    b = _by_id(blocks)
    for i in ids:
        _land_block(tmp_path, where[i], b[i], [_config(c, [tps[i]] * 3, [ttft[i]] * 3, **kw) for c in b[i].concurrency])
    return where


def test_the_precision_lever_compares_each_quantised_block_with_fp16_at_the_same_model_cell_and_tp(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    tps = {"small-fp16-tp1-short": 100.0, "small-awq-int4-tp1-short": 150.0, "large-fp16-tp2-short": 20.0,
           "large-awq-int4-tp2-short": 70.0, "large-gptq-int4-tp1-short": 40.0}
    ttft = {"small-fp16-tp1-short": 20.0, "small-awq-int4-tp1-short": 25.0, "large-fp16-tp2-short": 80.0,
            "large-awq-int4-tp2-short": 60.0, "large-gptq-int4-tp1-short": 100.0}
    where = _land_all(tmp_path, ss, tps, blocks, tps, ttft)
    rep = sweep_report.report(tmp_path, plan)
    prec = [c for c in rep["comparisons"] if c["lever"] == "precision"]
    quantised = {b.id for b in blocks if b.precision != "fp16" and not b.prefix_cache and b.spec_decode == "off"}
    assert {c["variant"] for c in prec} == quantised
    assert len(prec) == sum(len(b.concurrency) for b in blocks if b.id in quantised)
    awq = [c for c in prec if c["variant"] == "small-awq-int4-tp1-short"]
    assert all((c["baseline"], c["tokens_per_s_ratio"], c["ttft_ratio"]) == ("small-fp16-tp1-short", 1.5, 1.25)
               for c in awq) and len(awq) == 4
    assert all(c["same_session"] is (where["small-fp16-tp1-short"] == where["small-awq-int4-tp1-short"]) for c in awq)
    tp2 = [c for c in prec if c["variant"] == "large-awq-int4-tp2-short"]
    assert all((c["baseline"], c["tokens_per_s_ratio"], c["ttft_ratio"]) == ("large-fp16-tp2-short", 3.5, 0.75)
               for c in tp2)
    assert all(c["same_session"] is False for c in tp2)          # fp16 7B ran in s3, the TP group in s5
    none = [c for c in prec if c["variant"] == "large-gptq-int4-tp1-short"]
    assert none and all(c["baseline"] is None and c["tokens_per_s_ratio"] is None and c["ttft_ratio"] is None
                        and c["same_session"] is None and not c["both_pass"] for c in none)
    assert all(c["note"] == "no fp16 block of the large model at TP 1 on the short cell" for c in none)


def test_the_cell_lever_compares_the_medium_and_long_cells_with_the_short_cell(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    ids = ["small-fp16-tp1-short", "small-fp16-tp1-medium", "small-fp16-tp1-long", "mid-fp16-tp1-short",
           "mid-fp16-tp1-medium"]
    tps = dict(zip(ids, [200.0, 150.0, 100.0, 40.0, 60.0], strict=True))
    ttft = dict(zip(ids, [20.0, 50.0, 400.0, 50.0, 125.0], strict=True))
    where = _land_all(tmp_path, ss, ids, blocks, tps, ttft)
    cells = [c for c in sweep_report.report(tmp_path, plan)["comparisons"] if c["lever"] == "cell"]
    assert {c["variant"] for c in cells} == {b.id for b in blocks if b.cell in ("medium", "long") and b.group is None}
    got = {(c["variant"], c["concurrency"]): (c["baseline"], c["tokens_per_s_ratio"], c["ttft_ratio"]) for c in cells}
    assert got[("small-fp16-tp1-medium", 1)] == ("small-fp16-tp1-short", 0.75, 2.5)
    assert got[("small-fp16-tp1-long", 64)] == ("small-fp16-tp1-short", 0.5, 20.0)
    assert got[("mid-fp16-tp1-medium", 4)] == ("mid-fp16-tp1-short", 1.5, 2.5)
    assert got[("mid-fp16-tp1-long", 1)] == ("mid-fp16-tp1-short", None, None)          # not landed: no ratio
    same = {c["variant"]: c["same_session"] for c in cells}
    assert same["small-fp16-tp1-medium"] is (where["small-fp16-tp1-short"] == where["small-fp16-tp1-medium"])
    assert same["mid-fp16-tp1-medium"] is (where["mid-fp16-tp1-short"] == where["mid-fp16-tp1-medium"]) is False


def test_the_group_levers_ran_in_one_session_and_tp_carries_its_scaling_efficiency(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    ids = ["large-awq-int4-tp1-short", "large-awq-int4-tp2-short"]
    _land_all(tmp_path, ss, ids, blocks, dict(zip(ids, [100.0, 170.0], strict=True)),
              dict(zip(ids, [50.0, 40.0], strict=True)))
    comps = sweep_report.report(tmp_path, plan)["comparisons"]
    assert all(c["same_session"] is True for c in comps if c["lever"] in ("tp", "pc", "sd"))
    tp = [c for c in comps if c["lever"] == "tp"]
    assert tp and all(c["scaling_efficiency"] == 0.85 for c in tp)
    assert all(c["scaling_efficiency"] is None for c in comps if c["lever"] != "tp")


def test_the_fail_summary_counts_failed_cells_by_metric_level_cell_and_session(tmp_path):
    plan, blocks, ss = _plan(tmp_path)
    where = {b.id: s.id for s in ss for b in s.blocks}
    b = _by_id(blocks)
    spreads = {1: (1.0, 9.0), 4: (6.0, 1.0), 16: (7.0, 8.0), 64: (2.0, 2.0)}         # level -> (tokens/s, TTFT)
    _land_block(tmp_path, where["small-fp16-tp1-short"], b["small-fp16-tp1-short"],
                [_config(c, [1.0] * 3, [1.0] * 3, tps_spread=spreads[c][0], ttft_spread=spreads[c][1], passed=False)
                 for c in b["small-fp16-tp1-short"].concurrency])
    _land_block(tmp_path, where["small-fp16-tp1-long"], b["small-fp16-tp1-long"],
                [_config(c, [1.0] * 3, [1.0] * 3, tps_spread=0.5, ttft_spread=3.0 if c != 16 else 12.0,
                         passed=c != 16) for c in b["small-fp16-tp1-long"].concurrency])
    rep = sweep_report.report(tmp_path, plan)
    fs = rep["fail_summary"]
    assert fs["fail_cells"] == rep["counts"]["FAIL"] == 4
    assert fs["by_metric"] == {"ttft_only": 2, "tokens_per_s_only": 1, "both": 1, "undefined": 0}
    assert fs["by_concurrency"] == {"1": {"judged": 2, "FAIL": 1}, "4": {"judged": 2, "FAIL": 1},
                                    "16": {"judged": 2, "FAIL": 2}, "64": {"judged": 2, "FAIL": 0}}
    assert fs["by_cell"] == {"long": {"judged": 4, "FAIL": 1}, "short": {"judged": 4, "FAIL": 3}}
    s = where["small-fp16-tp1-short"]
    assert fs["by_session"] == {s: {"judged": 8, "FAIL": 4}}
    assert fs["blocks_with_fail"] == ["small-fp16-tp1-short", "small-fp16-tp1-long"]
    assert fs["max_tokens_per_s_spread_pct_in_ttft_only_fails"] == 1.0
    assert fs["ttft_spread_pct_range_in_ttft_only_fails"] == [9.0, 12.0]
    md = sweep_report.markdown(rep)
    assert "## Failed cells by metric, level, cell and session" in md
    assert "| TTFT spread only | 2 |" in md and "| Tokens/s spread only | 1 |" in md
    assert "| Same session |" in md and "| Note |" in md


def test_with_nothing_failed_the_fail_summary_is_empty_not_missing(tmp_path):
    plan, _blocks, _ss = _plan(tmp_path)
    fs = sweep_report.report(tmp_path, plan)["fail_summary"]
    assert fs["fail_cells"] == 0 and fs["blocks_with_fail"] == [] and fs["by_session"] == {}
    assert fs["max_tokens_per_s_spread_pct_in_ttft_only_fails"] is None
    assert fs["ttft_spread_pct_range_in_ttft_only_fails"] is None
