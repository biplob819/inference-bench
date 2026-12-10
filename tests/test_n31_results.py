"""N3.1 on the committed results: every number the sweep report and the write-up quote is recomputed here from the
landed tidy tables (results/n31-<session>/<block>/tidy/), independently of ibench.spread and ibench.sweep_report.

Run tokens/s is the output tokens of the run's ok requests over its wall time (first send of any measured request to
the last finish of an ok one); run TTFT is the median over its ok requests (D-4, D-6). A cell's median and spread are
over its valid repeats; the spread is (max - min) / median; the owner's rule is 5% for both (OD-4b a, D-10). These
tests read only committed files and never skip: the five sessions are landed."""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

import pandas as pd
import pytest

from ibench import sweep

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = json.loads((RESULTS / "n31-report" / "report.json").read_text())
LIMIT = 5.0


def _plan():
    plan = sweep.load_plan("n31")
    _, blocks, ss, _ = sweep.plan_sessions(plan, ROOT, proposal=False)
    return plan, blocks, ss


def _recompute() -> dict[tuple[str, int], dict]:
    """(block, concurrency) -> medians, spreads and status, from the tidy tables alone."""
    _, blocks, ss = _plan()
    where = {b.id: s.id for s in ss for b in s.blocks}
    out = {}
    for b in blocks:
        folder = RESULTS / f"n31-{where[b.id]}" / b.id
        runs = pd.read_parquet(folder / "tidy" / "runs.parquet")
        reqs = pd.read_parquet(folder / "tidy" / "requests.parquet")
        assert not runs["simulated"].any() and (runs["engine"] == "vllm").all()
        for conc in b.concurrency:
            level = runs[runs["concurrency"] == conc].sort_values("repeat")
            assert list(level["repeat"]) == list(range(b.repeats)), (b.id, conc)
            tps, ttft = [], []
            for rid in level["run_id"]:
                r = reqs[reqs["run_id"] == rid]
                assert len(r) == b.requests and r["ok"].all(), (b.id, rid)      # every run valid (D-6)
                wall = (r["start_s"] + r["e2e_ms"] / 1000).max() - r["start_s"].min()
                tps.append(float(r["output_tokens"].sum()) / wall)
                ttft.append(float(r["ttft_ms"].median()))
            s_tps = (max(tps) - min(tps)) / statistics.median(tps) * 100
            s_ttft = (max(ttft) - min(ttft)) / statistics.median(ttft) * 100
            out[(b.id, conc)] = {"tps": statistics.median(tps), "ttft": statistics.median(ttft), "s_tps": s_tps,
                                 "s_ttft": s_ttft, "status": "PASS" if s_tps <= LIMIT and s_ttft <= LIMIT else "FAIL",
                                 "session": where[b.id], "cell": b.cell, "block": b}
    return out


CELLS = _recompute()


def test_every_report_cell_recomputes_from_the_landed_tidy_tables():
    assert REPORT["source"] == "owner decisions" and REPORT["spread_rule"]["base_pct"] == LIMIT
    assert REPORT["spread_rule"].get("ttft_pct_high") is None
    assert len(REPORT["cells"]) == len(CELLS) == REPORT["planned_cells"] == 84
    for row in REPORT["cells"]:
        mine = CELLS[(row["block"], row["concurrency"])]
        assert row["landed_in"] == f"n31-{mine['session']}" and row["valid_repeats"] == 3, row["block"]
        assert row["tokens_per_s_median"] == pytest.approx(mine["tps"], rel=1e-5, abs=1e-3)
        assert row["ttft_ms_median"] == pytest.approx(mine["ttft"], rel=1e-5, abs=1e-3)
        assert row["spread_tokens_per_s_pct"] == pytest.approx(mine["s_tps"], rel=1e-4, abs=1e-5)
        assert row["spread_ttft_pct"] == pytest.approx(mine["s_ttft"], rel=1e-4, abs=1e-5)
        assert row["status"] == mine["status"], (row["block"], row["concurrency"])
    statuses = [c["status"] for c in CELLS.values()]
    assert (statuses.count("PASS"), statuses.count("FAIL")) == (67, 17)
    assert REPORT["counts"] == {"PASS": 67, "FAIL": 17, "UNJUDGED": 0, "PARTIAL": 0, "MISSING": 0}


def _ratio(variant: str, base: str, conc: int) -> tuple[float, float]:
    a, z = CELLS[(base, conc)], CELLS[(variant, conc)]
    return z["tps"] / a["tps"], z["ttft"] / a["ttft"]


@pytest.mark.parametrize(("lever", "base", "variant"), [
    ("tp", "large-awq-int4-tp1-short", "large-awq-int4-tp2-short"),
    ("pc", "mid-fp16-tp1-shared-system-prompt", "mid-fp16-tp1-shared-system-prompt-pc"),
    ("sd", "mid-fp16-tp1-short", "mid-fp16-tp1-short-sd-ngram"),
    ("sd", "mid-fp16-tp1-short", "mid-fp16-tp1-short-sd-draft"),
    ("precision", "small-fp16-tp1-short", "small-awq-int4-tp1-short"),
    ("precision", "small-fp16-tp1-short", "small-gptq-int4-tp1-short"),
    ("precision", "small-fp16-tp1-short", "small-gptq-int8-tp1-short"),
    ("precision", "mid-fp16-tp1-short", "mid-awq-int4-tp1-short"),
    ("precision", "mid-fp16-tp1-short", "mid-gptq-int4-tp1-short"),
    ("precision", "mid-fp16-tp1-short", "mid-gptq-int8-tp1-short"),
    ("precision", "large-fp16-tp2-short", "large-awq-int4-tp2-short"),
    ("cell", "small-fp16-tp1-short", "small-fp16-tp1-medium"),
    ("cell", "small-fp16-tp1-short", "small-fp16-tp1-long"),
    ("cell", "mid-fp16-tp1-short", "mid-fp16-tp1-medium"),
    ("cell", "mid-fp16-tp1-short", "mid-fp16-tp1-long"),
])
def test_each_lever_ratio_recomputes_from_the_landed_tidy_tables(lever, base, variant):
    rows = [c for c in REPORT["comparisons"] if (c["lever"], c["baseline"], c["variant"]) == (lever, base, variant)]
    assert sorted(c["concurrency"] for c in rows) == [1, 4, 16, 64]
    for c in rows:
        tps, ttft = _ratio(variant, base, c["concurrency"])
        # the report divides medians rounded to 3 decimals and rounds the ratio to 4: allow both roundings
        assert c["tokens_per_s_ratio"] == pytest.approx(tps, rel=1e-4, abs=1e-4)
        assert c["ttft_ratio"] == pytest.approx(ttft, rel=1e-4, abs=1e-4)
        assert c["same_session"] is (CELLS[(base, 1)]["session"] == CELLS[(variant, 1)]["session"])
        assert c["both_pass"] is (CELLS[(base, c["concurrency"])]["status"] ==
                                  CELLS[(variant, c["concurrency"])]["status"] == "PASS")
        if lever == "tp":
            assert c["ideal_tokens_per_s_ratio"] == 2.0
            assert c["scaling_efficiency"] == pytest.approx(tps / 2, rel=1e-4, abs=1e-4)


def test_the_7b_quantised_blocks_at_tp_1_have_no_fp16_baseline_and_say_so():
    """Qwen2.5-7B fp16 (15.2 GB) does not fit one T4 and runs at TP 2 only (D-9.5)."""
    for v in ("large-awq-int4-tp1-short", "large-gptq-int4-tp1-short", "large-gptq-int8-tp1-short"):
        rows = [c for c in REPORT["comparisons"] if c["lever"] == "precision" and c["variant"] == v]
        assert len(rows) == 4 and all(c["baseline"] is None and c["tokens_per_s_ratio"] is None for c in rows)
        assert all(c["note"] == "no fp16 block of the large model at TP 1 on the short cell" for c in rows)


def test_the_fail_summary_recomputes_from_the_landed_tidy_tables():
    fails = {k: v for k, v in CELLS.items() if v["status"] == "FAIL"}
    fs = REPORT["fail_summary"]
    ttft_only = [v for v in fails.values() if v["s_ttft"] > LIMIT and v["s_tps"] <= LIMIT]
    tps_only = [v for v in fails.values() if v["s_tps"] > LIMIT and v["s_ttft"] <= LIMIT]
    assert fs["fail_cells"] == len(fails) == 17
    assert fs["by_metric"] == {"ttft_only": len(ttft_only), "tokens_per_s_only": len(tps_only),
                               "both": len(fails) - len(ttft_only) - len(tps_only), "undefined": 0}
    assert (len(ttft_only), len(tps_only)) == (16, 1)
    assert fs["by_concurrency"] == {str(c): {"judged": sum(k[1] == c for k in CELLS),
                                             "FAIL": sum(k[1] == c for k in fails)} for c in (1, 4, 16, 64)}
    assert {c: v["FAIL"] for c, v in fs["by_concurrency"].items()} == {"1": 2, "4": 4, "16": 8, "64": 3}
    assert fs["by_session"] == {s: {"judged": sum(v["session"] == s for v in CELLS.values()),
                                    "FAIL": sum(v["session"] == s for v in fails.values())}
                                for s in ("s1", "s2", "s3", "s4", "s5")}
    assert fs["by_cell"] == {c: {"judged": sum(v["cell"] == c for v in CELLS.values()),
                                 "FAIL": sum(v["cell"] == c for v in fails.values())}
                             for c in sorted({v["cell"] for v in CELLS.values()})}
    assert sorted(fs["blocks_with_fail"]) == sorted({k[0] for k in fails})
    assert fs["max_tokens_per_s_spread_pct_in_ttft_only_fails"] == pytest.approx(
        max(v["s_tps"] for v in ttft_only), abs=1e-5)
    lo, hi = fs["ttft_spread_pct_range_in_ttft_only_fails"]
    assert (lo, hi) == (pytest.approx(min(v["s_ttft"] for v in ttft_only), abs=1e-5),
                        pytest.approx(max(v["s_ttft"] for v in ttft_only), abs=1e-5))


def test_the_session_hours_are_the_five_session_records_and_their_compute_log_rows():
    hours = {s: json.loads((RESULTS / f"n31-{s}" / "session.json").read_text())["session_hours"]
             for s in ("s1", "s2", "s3", "s4", "s5")}
    assert hours == {"s1": 2.374, "s2": 1.891, "s3": 1.836, "s4": 1.236, "s5": 0.82}
    log = (ROOT / "docs" / "compute-log.md").read_text()
    for s, h in hours.items():
        row = next(ln for ln in log.splitlines() if f"N3.1 sweep session {s}:" in ln)
        assert row.split(" | ")[3] == f"{h:g}" and "| 0 |" in row, s
    assert round(sum(hours.values()), 3) == 8.157


def test_the_write_up_quotes_the_counts_and_hours_the_results_give():
    """L-10: the RUN-STATE results section's headline numbers are the committed ones."""
    text = (ROOT / "specs" / "N3.1-full-vllm-sweep" / "RUN-STATE.md").read_text()
    section = text.split("## Results (published as preregistered, pass and fail)")[1].split("\n## ")[0]
    fs = REPORT["fail_summary"]
    assert "84 planned cells: PASS 67, FAIL 17, UNJUDGED 0, PARTIAL 0, MISSING 0" in section
    assert f"{fs['by_metric']['ttft_only']} on TTFT spread only" in section
    assert f"{fs['by_metric']['tokens_per_s_only']} on tokens/s spread only" in section
    assert "8.157 session hours" in section
    by_level = ", ".join(f"c{c} {v['FAIL']} of {v['judged']}"            # report.json sorts keys as text
                         for c, v in sorted(fs["by_concurrency"].items(), key=lambda kv: int(kv[0])))
    assert by_level in section
    for m in re.finditer(r"([a-z0-9-]+-tp\d-[a-z0-9-]+) c(\d+)", section):
        assert (m.group(1), int(m.group(2))) in CELLS, m.group(0)


def test_every_landed_run_used_the_gpus_its_tp_size_says_and_sampled_each_of_them():
    """IB-03's plumbing criterion on the real runs: TP 2 used and sampled both T4s, TP 1 one of the host's two."""
    seen_tp = set()
    for folder in sorted(RESULTS.glob("n31-s*/*/tidy")):
        runs = pd.read_parquet(folder / "runs.parquet")
        gpus = pd.read_parquet(folder / "gpu_samples.parquet")
        for _, r in runs.iterrows():
            tp = int(r["tp_size"])
            seen_tp.add(tp)
            assert (int(r["gpu_count"]), r["gpu_index"], int(r["host_gpu_count"])) == (
                tp, ",".join(str(i) for i in range(tp)), 2), r["run_id"]
            assert r["gpu_name"] == "Tesla T4" and r["prefix_cache_flag"] in (
                "--enable-prefix-caching", "--no-enable-prefix-caching"), r["run_id"]
            assert set(gpus.loc[gpus["run_id"] == r["run_id"], "gpu_idx"].astype(int)) == set(range(tp)), r["run_id"]
    assert seen_tp == {1, 2}


def test_the_one_block_where_the_same_repeat_is_farthest_from_the_ttft_median_at_every_level():
    """The write-up's D-9 observation, from the landed spread files: which blocks have one repeat farthest from the
    level's TTFT median at every concurrency level (D-9's "reopen if" names that shape)."""
    same = {}
    for f in sorted(RESULTS.glob("n31-s*/*/spread.json")):
        configs = json.loads(f.read_text())["configs"].values()
        far = set()
        for c in configs:
            t = c["median_ttft_ms"]
            m = statistics.median(t)
            far.add(max(range(len(t)), key=lambda i: abs(t[i] - m)))
        if len(far) == 1:
            same[f.parent.name] = far.pop()
    assert same == {"small-fp16-tp1-medium": 2}
