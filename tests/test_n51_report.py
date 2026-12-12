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


def _real_pqa_l(monkeypatch):
    """The real PQA-L through EvalKit's own loader and cache (~/.cache/evalkit, or EVALKIT_CACHE): it downloads on a
    miss and verifies EvalKit's pinned sha256 on every load. The data is never committed (DATA_CARD.md, criteria.md),
    so without it these tests fail, loudly, never skip: a download error raises, and the set must be the 1,000."""
    cases = REAL_LOAD_CASES()
    assert len(cases) == 1000, f"PQA-L through EvalKit's cache has {len(cases)} questions, want 1000"
    monkeypatch.setattr(quality, "load_cases", lambda path=None: cases)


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
    _wrong_pass_and_threshold(repo, plan)


def _flip(rec: dict, truth: dict) -> dict:
    """The record with a wrong label in place of a right one (reply and label both)."""
    wrong = next(x for x in ("yes", "no", "maybe") if x != truth[rec["case_id"]])
    reply = json.loads(rec["raw_text"])
    return {**rec, "label": wrong, "raw_text": json.dumps({**reply, "label": wrong})}


def _wrong_pass_and_threshold(repo, plan):
    """Records made to catch two mistakes the plain stand-in cannot: fp16's two passes differ (so a score taken from
    the second pass is wrong), and a quantised row sits one question (8.3 points) below fp16, between the 2-point limit
    and a looser one (so a shifted threshold flips its verdict)."""
    import tempfile

    truth = _truth()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(repo, work)
        base = work / "results/n51-s1"
        p0 = [json.loads(x) for x in (base / "small-fp16-tp1/records-p0.jsonl").read_text().splitlines()]
        i = next(k for k, r in enumerate(p0) if r["error"] is None and r["label"] == truth[r["case_id"]])
        p1 = [_flip(r, truth) if k == i else r for k, r in enumerate(p0)]
        (base / "small-fp16-tp1/records-p1.jsonl").write_text("\n".join(json.dumps(r) for r in p1) + "\n")
        awq = [_flip(r, truth) if k == i else r for k, r in enumerate(p0)]
        (base / "small-awq-int4-tp1/records-p0.jsonl").write_text("\n".join(json.dumps(r) for r in awq) + "\n")
        rep = {r["config"]: r for r in n51_report.build(work, plan)["configs"]}
    right0 = sum(r["error"] is None and r["label"] == truth[r["case_id"]] for r in p0)
    assert rep["small-fp16-tp1"]["score"]["score"] == pytest.approx(100 * right0 / Q)        # the first pass's
    assert rep["small-fp16-tp1"]["noise_floor"]["delta"] == pytest.approx(-100 / Q)
    assert rep["small-awq-int4-tp1"]["difference"]["delta"] == pytest.approx(-100 / Q)      # -8.3: past -2, not -12
    assert rep["small-awq-int4-tp1"]["verdict"] == "not acceptable"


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
    _real_pqa_l(monkeypatch)                                       # the real PQA-L, whatever ran before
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
        rows = [ln for ln in log.splitlines() if f"N5.1 quality session {s[4:]}:" in ln]
        assert len(rows) == 1, s
        hours = json.loads((ROOT / "results" / s / "session.json").read_text())["session_hours"]
        # n51_land writes the hours as str(float) ("2.0"), so compare the numbers, not the text
        assert float(rows[0].split(" | ")[3]) == pytest.approx(float(hours)) and rows[0].split(" | ")[4] == "0", s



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



# ---------------------------------------------------------------- review of 6bded92: the header states amendment 4's
# rule, a reference that gives one label to most questions is noted in the report, and PQA-L stays out of the repo (the
# contract test loads it through EvalKit's cache).

def _rep(rule="point", **extra):
    base = {"eval_set": "pubmedqa/pqa_l", "evalkit_version": "0.4.1", "questions": 1000, "rule": rule,
            "threshold_points": 2.0, "label_int8": True, "counts": {"reference": 0}, "configs": [], "notes": []}
    return {**base, **extra}


def test_the_header_states_amendment_4s_one_sided_rule():
    md = n51_report.markdown(_rep())
    head = md.splitlines()[2]
    assert ("acceptable when its score is at least its model's fp16 score minus 2 points (amendment 4, on the point "
            "estimate; the paired 95% interval is published beside it)") in head
    assert "within 2 points" not in head and "the base prereg" not in head
    head = n51_report.markdown(_rep(rule="interval")).splitlines()[2]
    assert ("acceptable when the lower end of the paired 95% interval of its difference to fp16 is at least minus 2 "
            "points (amendment 4)") in head


def test_a_reference_that_gives_one_label_to_most_questions_is_noted_once_without_changing_a_verdict(landed,
                                                                                                    tmp_path,
                                                                                                    monkeypatch):
    repo, plan, _, _ = landed
    assert n51_report.build(repo, plan)["notes"] == []                 # the stand-in answers spread over the labels
    work = tmp_path / "repo"
    shutil.copytree(repo, work)
    path = work / "results/n51-s1/small-fp16-tp1/records-p0.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    n = len(rows)
    keep = n - max(1, n // 10)                                         # all but a tenth answer "maybe"
    for r in rows[:keep]:
        reply = json.loads(r["raw_text"]) if r.get("raw_text") else {"answer": "x", "citations": r.get("citations")}
        r.update(label="maybe", raw_text=json.dumps({**reply, "label": "maybe"}))
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rep = n51_report.build(work, plan)
    ref = next(r for r in rep["configs"] if r["config"] == "small-fp16-tp1")
    top = ref["top_label"]
    assert (top["label"], top["of"]) == ("maybe", n) and top["count"] >= keep
    assert rep["notes"] == [{"config": "small-fp16-tp1", "model": ref["model"], "label": "maybe",
                             "count": top["count"], "of": n}]
    md = n51_report.markdown(rep)
    note = (f"Note: small-fp16-tp1, the fp16 reference for {ref['model']}, answers \"maybe\" to {top['count']} of {n} "
            "questions. The differences of that model's quantised rows mostly show which label each checkpoint "
            "answers by default, so they say little about quantisation itself.")
    assert md.count(note) == 1
    assert md.index("| mid-fp16-tp1 |") < md.index(note) < md.index("## Noise floor")
    # The same records with the note switched off give the same verdicts and reasons: the note is a disclosure only.
    monkeypatch.setattr(n51_report, "ONE_LABEL_SHARE", 2.0)
    plain = n51_report.build(work, plan)
    assert plain["notes"] == []
    assert [(r["config"], r["verdict"], r["verdict_reason"]) for r in rep["configs"]] == \
        [(r["config"], r["verdict"], r["verdict_reason"]) for r in plain["configs"]]


def test_the_published_report_notes_the_05b_reference_and_keeps_every_verdict():
    rep = json.loads((ROOT / "results/n51-report/report.json").read_text())
    assert [(n["config"], n["label"], n["count"], n["of"]) for n in rep["notes"]] == [("small-fp16-tp1", "maybe", 990,
                                                                                       1000)]
    recs = [json.loads(x) for x in (ROOT / "results/n51-s1/small-fp16-tp1/records-p0.jsonl").read_text().splitlines()]
    assert sum(r["label"] == "maybe" for r in recs) == 990                # from the landed records, not hard-coded
    verdicts = {r["config"]: r["verdict"] for r in rep["configs"]}
    assert verdicts == {"small-fp16-tp1": "reference", "small-awq-int4-tp1": "acceptable",
                        "small-gptq-int4-tp1": "acceptable", "small-gptq-int8-tp1": "acceptable",
                        "mid-fp16-tp1": "reference", "mid-awq-int4-tp1": "not acceptable",
                        "mid-gptq-int4-tp1": "not acceptable", "mid-gptq-int8-tp1": "acceptable",
                        "large-fp16-tp2": "reference", "large-awq-int4-tp1": "acceptable",       # s2, landed 2026-12-12
                        "large-gptq-int4-tp1": "not acceptable", "large-gptq-int8-tp1": "acceptable"}
    md = (ROOT / "results/n51-report/report.md").read_text()
    assert md.count("answers \"maybe\" to 990 of 1000 questions") == 1


def test_pqa_l_stays_out_of_the_repo_and_ci_stays_w01s_step_list():
    """The data is never committed (criteria.md, spec.md, DATA_CARD.md): the contract test reads it through EvalKit's
    cache. The CI download risk that leaves is a known open item in the N5.1 RUN-STATE, for the owner."""
    assert not (ROOT / "tests" / "fixtures" / "pqa_l").exists()
    assert "never committed" in (ROOT / "DATA_CARD.md").read_text()
    assert "actions/cache" not in (ROOT / ".github/workflows/ci.yml").read_text()
    state = (ROOT / "specs/N5.1-quality-next-to-speed/RUN-STATE.md").read_text()
    assert "Known open item" in state and "CI downloads PQA-L" in state



# ---------------------------------------------------------------- the verifier's minors (N5.1 close)

def _row(config, c1="PASS", c64="PASS", **kw):
    sp = {"c1": {"tokens_per_s": 10.0, "ttft_ms_p50": 50.0, "status": c1, "landed_in": "n31-s1"},
          "c64": {"tokens_per_s": 100.0, "ttft_ms_p50": 500.0, "status": c64, "landed_in": "n31-s1"}}
    base = {"config": config, "role": "small", "model": "m", "precision": "fp16", "tp": 1, "state": "landed",
            "score": None, "difference": None, "verdict": "reference", "verdict_reason": None, "speed": sp,
            "speed_ratio_to_fp16": {"c1": 1.0, "c64": 1.0}, "reference": config, "failed_requests": 0}
    return {**base, **kw}


def test_a_speed_number_from_an_n31_cell_that_did_not_pass_is_marked_and_explained_once():
    rep = _rep(configs=[_row("a-fp16-tp1"), _row("b-fp16-tp1", c1="FAIL"), _row("c-fp16-tp1", c64="FAIL")])
    md = n51_report.markdown(rep)
    rows = {ln.split(" | ")[0][2:]: ln.split(" | ") for ln in md.splitlines() if ln.startswith("| ") and "-tp1" in ln}
    assert rows["a-fp16-tp1"][12:16] == ["10.0", "100.0", "1.000", "50.0 |"]
    assert rows["b-fp16-tp1"][12:16] == ["10.0 *", "100.0", "1.000", "50.0 * |"]
    assert rows["c-fp16-tp1"][12:16] == ["10.0", "100.0 *", "1.000 *", "50.0 |"]
    line = ("A * marks a speed number whose N3.1 cell (for x fp16, either of its two cells) did not pass N3.1's "
            "spread rule (its repeats spread more than 5%); the median is shown as measured, and the quality verdicts "
            "above do not depend on speed.")
    assert md.count(line) == 1
    assert line not in n51_report.markdown(_rep(configs=[_row("a-fp16-tp1")]))   # said only when a cell is marked


def test_the_published_report_marks_the_three_n31_cells_that_failed_their_spread():
    md = (ROOT / "results/n51-report/report.md").read_text()
    rows = {ln.split(" | ")[0][2:]: ln.split(" | ") for ln in md.splitlines()
            if ln.startswith("| ") and "-tp" in ln and len(ln.split(" | ")) == 16}       # the main table only
    assert len(rows) == 12
    speed = {(c["block"], c["concurrency"]): c["status"]
             for c in json.loads((ROOT / "results/n31-report/report.json").read_text())["cells"]}
    marked = []
    for cid, cols in rows.items():
        for col, lv in ((12, 1), (13, 64), (15, 1)):
            if cols[col].rstrip(" |").endswith("*"):
                marked.append((cid, lv))
            assert cols[col].rstrip(" |").endswith("*") == (speed[(f"{cid}-short", lv)] != "PASS"), (cid, lv)
    assert sorted(set(marked)) == [("large-fp16-tp2", 1), ("large-fp16-tp2", 64), ("small-gptq-int8-tp1", 1)]


def test_report_md_is_the_rendering_of_the_landed_records(monkeypatch):
    """A stale report.md fails: it must be exactly what the report builds from the landed records now."""
    _real_pqa_l(monkeypatch)
    plan = n51.load_plan()
    assert (ROOT / "results/n51-report/report.md").read_text() == n51_report.markdown(n51_report.build(ROOT, plan))


def test_each_compute_log_row_names_the_tensor_parallel_sizes_its_session_ran():
    log = (ROOT / "docs/compute-log.md").read_text().splitlines()
    plan = n51.load_plan()
    d = n51.decisions(plan, "owner")
    configs = n51.configs(plan, d)
    for s in d["kaggle"]["order"]:
        row = next(ln for ln in log if f"N5.1 quality session {s}:" in ln)
        roles = set(d["kaggle"]["sessions"][s])
        sizes = sorted({c.tp for c in configs if c.role in roles})
        want = " and ".join(f"TP={t}" for t in sizes)
        assert row.split(" | ")[2] == f"Tesla T4 x2 on the host, {want} configurations", s
