"""N5.1: `ibench quality report`, quality next to N3.1's speed, recomputed here from the landed records by hand.

The landed session is a CPU run of the s1 notebook against the stand-ins (tests/n51_session.py), landed with
`ibench quality land`. The contract test checks the real sessions once they land and skips, visibly, until then.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ibench import __version__, n51, n51_land, n51_notebook, n51_report, quality
from ibench.schema import validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import n51_session as ses
import n51_support as sup

Q = 12
REAL_LOAD_CASES = quality.load_cases       # the `landed` fixture swaps in the stand-in set for this whole module


@pytest.fixture(scope="module")
def landed(tmp_path_factory):
    from evalkit.datasets.pubmedqa import parse_pqa_l

    tmp = tmp_path_factory.mktemp("n51rep")

    def before(raw):
        raw["owner"]["questions"]["n"] = Q
        raw["tag"] = f"v{__version__}"

    plan_path, repo = sup.filled_plan(tmp, before=before)
    plan = n51.load_plan(plan_path)
    d = n51.decisions(plan, "owner")
    origin, sha = ses.origin(tmp, repo, plan.tag)
    nb = n51_notebook.render(n51.manifest(plan, d, ROOT, "s1", "owner"))
    zp, _ = ses.run_session(tmp, nb, plan_path, origin, env={"IBENCH_TEST_N51_QUESTIONS": str(Q)})
    cases = parse_pqa_l(sup.synthetic_rows(Q))
    mp = pytest.MonkeyPatch()
    mp.setattr(quality, "load_cases", lambda path=None: cases)
    dest = tmp / "landed"
    (dest / "results" / "n31-report").mkdir(parents=True)
    shutil.copy(ROOT / "results/n31-report/report.json", dest / "results/n31-report/report.json")
    res = n51_land.land(zp, dest, "s1", plan=plan, apply=True, sha=sha)
    assert res.problems == [], res.problems
    yield dest, plan, plan_path, cases
    mp.undo()


def _truth():
    return {f"pqa-{r['pubid']}": r["final_decision"] for r in sup.synthetic_rows(Q)}


def _correct(repo, cid, p=0):
    truth = _truth()
    rows = [json.loads(x) for x in (repo / f"results/n51-s1/{cid}/records-p{p}.jsonl").read_text().splitlines()]
    return {r["case_id"]: (r["error"] is None and r["label"] == truth[r["case_id"]]) for r in rows}


def test_every_report_number_recomputes_from_the_records(landed):
    repo, plan, _, _ = landed
    rep = n51_report.build(repo, plan)
    d = n51.decisions(plan, "owner")
    assert [r["config"] for r in rep["configs"]] == [c.id for c in n51.configs(plan, d)]
    speed = {(c["block"], c["concurrency"]): c for c in json.loads((ROOT / "results/n31-report/report.json").read_text())["cells"]}
    for r in rep["configs"]:
        for lv in (1, 64):
            want = speed[(f"{r['config']}-short", lv)]
            assert r["speed"][f"c{lv}"]["tokens_per_s"] == want["tokens_per_s_median"]
            assert r["speed"][f"c{lv}"]["ttft_ms_p50"] == want["ttft_ms_median"]
        if r["role"] == "large":
            assert r["state"] == "not landed" and r["verdict"] == "not landed" and r["score"] is None
            continue
        ok = _correct(repo, r["config"])
        assert r["score"]["score"] == pytest.approx(100 * sum(ok.values()) / Q)
        if r["precision"] == "fp16":
            assert r["verdict"] == "reference"
            ok2 = _correct(repo, r["config"], 1)
            assert r["noise_floor"]["delta"] == pytest.approx(100 * (sum(ok2.values()) - sum(ok.values())) / Q)
            continue
        ref = _correct(repo, f"{r['role']}-fp16-tp1")
        delta = 100 * (sum(ok.values()) - sum(ref.values())) / Q
        assert r["difference"]["delta"] == pytest.approx(delta)
        assert r["verdict"] == ("acceptable" if delta >= -2.0 else "not acceptable")
        fp16_c64 = speed[(f"{r['role']}-fp16-tp1-short", 64)]["tokens_per_s_median"]
        assert r["speed_ratio_to_fp16"]["c64"] == pytest.approx(
            speed[(f"{r['config']}-short", 64)]["tokens_per_s_median"] / fp16_c64, abs=1e-4)
    assert sum(rep["counts"].values()) == 12 and rep["counts"]["not landed"] == 4


def test_the_quality_table_is_the_shared_schema_and_the_files_are_written(landed):
    repo, plan, plan_path, _ = landed
    rep = n51_report.build(repo, plan)
    df = n51_report.quality_table(rep)
    validate("quality", df)
    assert set(df["metric"]) == {"label_accuracy", "citation_valid"}
    assert len(df) == 2 * 8 and (df["evalkit_version"] == "0.4.1").all()
    args = type("A", (), {"plan": str(plan_path), "repo_root": repo})()
    assert n51_report.command(args) == 0
    out = repo / "results/n51-report"
    assert pd.read_parquet(out / "quality.parquet").shape == df.shape
    md = (out / "report.md").read_text()
    assert all(r["config"] in md for r in rep["configs"])


def _with_owner(plan_path, tmp_path, change):
    raw = yaml.safe_load(plan_path.read_text())
    change(raw["owner"])
    p = tmp_path / "plan.yaml"
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    return n51.load_plan(p)


def test_the_interval_rule_and_unlabelled_int8_follow_the_owner(landed, tmp_path):
    repo, _, plan_path, _ = landed
    rep = n51_report.build(repo, _with_owner(plan_path, tmp_path, lambda o: o.update(rule="interval", int8="unlabelled")))
    for r in rep["configs"]:
        if r["state"] != "landed" or r["precision"] == "fp16":
            continue
        if r["precision"] == "gptq-int8":
            assert r["verdict"] == "not labelled"
        else:
            assert r["verdict"] == ("acceptable" if r["difference"]["ci_low"] >= -2.0 else "not acceptable")


def test_a_schema_error_share_above_the_owners_level_leaves_it_unjudged(landed, tmp_path):
    repo, _, plan_path, _ = landed
    work = tmp_path / "repo"
    shutil.copytree(repo, work)
    path = work / "results/n51-s1/small-awq-int4-tp1/records-p0.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0].update(raw_text="{not json", label=None, citations=None, error="schema")
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    plan = _with_owner(plan_path, tmp_path, lambda o: o["unjudged"].update(schema_error_pct=5))
    r = next(x for x in n51_report.build(work, plan)["configs"] if x["config"] == "small-awq-int4-tp1")
    assert r["verdict"] == "unjudged" and "schema-error share" in r["verdict_reason"]


def test_a_partial_or_missing_configuration_and_its_quantised_rows_are_unjudged(landed, tmp_path):
    repo, plan, _, _ = landed
    work = tmp_path / "repo"
    shutil.copytree(repo, work)
    lj = work / "results/n51-s1/landing.json"
    landing = json.loads(lj.read_text())
    landing["configs"]["mid-fp16-tp1"].update(state="missing", reason="run:mid-fp16-tp1 failed")
    lj.write_text(json.dumps(landing))
    run = work / "results/n51-s1/small-gptq-int4-tp1/run.json"
    rec = json.loads(run.read_text())
    rec["stop_reason"] = "deadline (10 s)"
    run.write_text(json.dumps(rec))
    rep = {r["config"]: r for r in n51_report.build(work, plan)["configs"]}
    assert rep["mid-fp16-tp1"]["verdict"] == "unjudged" and rep["mid-fp16-tp1"]["state"] == "missing"
    for cid in ("mid-awq-int4-tp1", "mid-gptq-int4-tp1", "mid-gptq-int8-tp1"):
        assert rep[cid]["verdict"] == "unjudged", cid
    assert rep["small-gptq-int4-tp1"]["verdict"] == "unjudged" and "stopped" in rep["small-gptq-int4-tp1"]["verdict_reason"]
    assert rep["small-gptq-int4-tp1"]["score"] is None, "a run that stopped early is not scored"


# ---------------------------------------------------------------- the contract: the real sessions, once they land

def test_the_sessions_are_committed_with_the_report_and_compute_log_rows(monkeypatch):
    monkeypatch.setattr(quality, "load_cases", REAL_LOAD_CASES)    # the real PQA-L, whatever ran before
    sessions = sorted(p.name for p in ROOT.glob("results/n51-s*") if p.is_dir())
    if not sessions:
        pytest.skip("no N5.1 session has landed yet (results/n51-s*): the GPU runs wait for the tag v0.6.0 and the quota")
    plan = n51.load_plan()
    d = n51.decisions(plan, "owner")
    order = [f"n51-{s}" for s in d["kaggle"]["order"]]
    # Sessions land in the plan's order, none skipped. While sessions are still to run (2026-12-12: s1 landed, s2
    # not yet run) the landed ones are the first of the order; once IB-05 is green, every planned session must have
    # landed, pass or fail.
    row = next(ln for ln in (ROOT / "docs/graph/catalog.tsv").read_text().splitlines() if ln.startswith("IB-05\t"))
    if row.split("\t")[2] == "green":
        assert sessions == order, "every planned session lands, pass or fail"
    else:
        assert sessions == order[:len(sessions)], "sessions land in the plan's order, none skipped"
    rep = json.loads((ROOT / "results/n51-report/report.json").read_text())
    assert rep == json.loads(json.dumps(n51_report.build(ROOT, plan)))
    log = (ROOT / "docs/compute-log.md").read_text()
    for s in sessions:
        assert sum(f"N5.1 quality session {s[4:]}:" in ln for ln in log.splitlines()) == 1, s



def test_a_failed_request_in_the_fp16_leaves_its_quantised_rows_unjudged(landed, tmp_path):
    repo, plan, _, _ = landed
    work = tmp_path / "repo"
    shutil.copytree(repo, work)
    path = work / "results/n51-s1/small-fp16-tp1/records-p0.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0].update(raw_text="", label=None, citations=None, error="transport", error_detail="stand-in")
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rep = {r["config"]: r for r in n51_report.build(work, plan)["configs"]}
    for cid in ("small-awq-int4-tp1", "small-gptq-int4-tp1", "small-gptq-int8-tp1"):
        assert rep[cid]["verdict"] == "unjudged" and "its fp16" in rep[cid]["verdict_reason"], cid


def test_a_configuration_landed_in_two_sessions_is_refused(landed, tmp_path):
    repo, plan, _, _ = landed
    work = tmp_path / "repo"
    shutil.copytree(repo, work)
    (work / "results/n51-s2").mkdir()
    shutil.copy(work / "results/n51-s1/landing.json", work / "results/n51-s2/landing.json")
    with pytest.raises(SystemExit, match="landed in two sessions"):
        n51_report.build(work, plan)


def test_the_quality_table_refuses_a_row_the_schema_does_not_allow(landed):
    repo, plan, _, _ = landed
    rep = n51_report.build(repo, plan)
    row = next(r for r in rep["configs"] if r["score"])
    row["score"] = {**row["score"], "ci_low": row["score"]["score"] + 1}
    with pytest.raises(Exception, match="ci_low above score"):
        n51_report.quality_table(rep)


def test_a_failed_request_in_the_second_fp16_pass_leaves_the_model_unjudged(landed, tmp_path):
    """Amendment 4: any failed request of a configuration leaves it unjudged, so a failure in the second fp16 pass
    (the noise floor) counts too, and every quantised row of that model with it."""
    repo, plan, _, _ = landed
    work = tmp_path / "repo"
    shutil.copytree(repo, work)
    path = work / "results/n51-s1/mid-fp16-tp1/records-p1.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[3].update(raw_text="", label=None, citations=None, error="transport", error_detail="stand-in")
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rep = {r["config"]: r for r in n51_report.build(work, plan)["configs"]}
    fp16 = rep["mid-fp16-tp1"]
    assert fp16["verdict"] == "unjudged" and fp16["failed_requests_by_pass"] == [0, 1]
    assert "failed request" in fp16["verdict_reason"]
    for cid in ("mid-awq-int4-tp1", "mid-gptq-int4-tp1", "mid-gptq-int8-tp1"):
        assert rep[cid]["verdict"] == "unjudged" and "its fp16" in rep[cid]["verdict_reason"], cid
    assert rep["small-fp16-tp1"]["verdict"] == "reference"


def test_a_second_fp16_pass_that_stopped_early_drops_the_first_pass_score(landed, tmp_path):
    """As amendment 4 words it: a configuration that stopped early is unjudged, so its first-pass score goes too."""
    repo, plan, _, _ = landed
    work = tmp_path / "repo"
    shutil.copytree(repo, work)
    run = work / "results/n51-s1/small-fp16-tp1/run.json"
    rec = json.loads(run.read_text())
    rec["stop_reason"] = "deadline (900 s)"
    rec["pass_records"][1]["stop_reason"] = "deadline (900 s)"
    run.write_text(json.dumps(rec))
    rep = {r["config"]: r for r in n51_report.build(work, plan)["configs"]}
    assert rep["small-fp16-tp1"]["score"] is None and rep["small-fp16-tp1"]["verdict"] == "unjudged"
    assert "stopped early" in rep["small-fp16-tp1"]["verdict_reason"]
    assert rep["small-awq-int4-tp1"]["verdict"] == "unjudged"
