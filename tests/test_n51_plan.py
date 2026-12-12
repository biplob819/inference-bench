"""N5.1: the plan (src/ibench/evals/n51.yaml), its owner slots, the estimate, and the guard on a measured run."""
from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from ibench import n51, prereg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import n51_support as sup

PLAN = n51.load_plan()
KINDS = ["[X]", "[ ]", "<N>", "{value}", "XX%", "X.X%", "____", "(date)", "TBD", "TODO", "OWNER TO SET"]


# ---------------------------------------------------------------- the plan as committed

def test_the_owners_answers_are_every_recommended_option_and_the_plan_pins_the_prereg_through_its_amendment():
    """D-21: "Accept all (Recommended)": the owner's slots are the proposal, and the plan pins docs/prereg.md through
    the N5.1 amendment."""
    assert set(PLAN.raw["owner"]) == set(n51.OD)
    assert n51.unfilled(PLAN) == []
    assert PLAN.raw["owner"] == PLAN.raw["proposal"]
    text = (ROOT / "docs" / "prereg.md").read_text()
    pin = __import__("hashlib").sha256(prereg.prereg_through(text, prereg.N51_AMENDMENT).encode()).hexdigest()
    assert PLAN.raw["prereg_sha256"] == pin == "541a6a31a4bf852debb63839cb54f77844731549e09a995b04c599dffbdf76e3"
    assert PLAN.tag == "v0.6.0"


def test_the_checkpoints_are_n31s_pins():
    n31 = yaml.safe_load((ROOT / "src/ibench/sweeps/n31.yaml").read_text())
    for role, key in n31["owner"]["models"].items():
        m = n31["models"][key]
        assert PLAN.checkpoint(role, "fp16") == (m["id"], m["revision"])
        for prec, v in m["variants"].items():
            assert PLAN.checkpoint(role, prec) == (v["id"], v["revision"]), (role, prec)
    assert n31["owner"]["precisions"] == list(n51.PRECISIONS)


def test_the_proposal_is_od_a_for_every_decision():
    d = n51.decisions(PLAN, "proposal")
    cfgs = n51.configs(PLAN, d)
    assert [c.id for c in cfgs] == [f"{r}-{p}-tp{2 if (r, p) == ('large', 'fp16') else 1}"
                                    for r in ("small", "mid", "large") for p in n51.PRECISIONS]
    assert {c.id: c.passes for c in cfgs if c.precision == "fp16"} == {"small-fp16-tp1": 2, "mid-fp16-tp1": 2,
                                                                       "large-fp16-tp2": 2}
    assert all(c.passes == 1 for c in cfgs if c.precision != "fp16")
    assert d["questions"] == {"n": 1000, "seed": 7} and d["rule"] == "point" and d["int8"] == "labelled"
    assert d["decoding"]["max_tokens"] == 512 and d["decoding"]["concurrency"] == 16
    assert d["decoding"]["structured_output"] is True and d["decoding"]["sampling"]["temperature"] == 0.0


def test_the_two_point_threshold_is_the_owners_base_prereg():
    text = (ROOT / "docs" / "prereg.md").read_text()
    assert ("4-bit is labelled acceptable only if its EvalKit score is within 2 points (0-100 EvalKit score) of "
            "FP16.") in text
    assert PLAN.raw["prereg_threshold_points"] == 2.0


def test_the_amendment_in_the_prereg_is_written_from_the_owners_answers_and_appended_last():
    text = (ROOT / "docs" / "prereg.md").read_text()
    slots = prereg.amendment_slots(text, prereg.N51_AMENDMENT)
    assert slots == n51.prereg_slots(PLAN, n51.decisions(PLAN, "owner"))
    through = prereg.prereg_through(text, prereg.N51_AMENDMENT)
    assert through == sup.base_prereg().rstrip("\n") + "\n\n" + n51.amendment_text(PLAN, n51.decisions(PLAN, "owner"))
    # Anything after amendment 4 is a later amendment appended whole (N5.2's amendment 5), never an edit to it.
    assert text[len(through):] == "" or text[len(through):].startswith("\n## Amendment 5: ")
    assert prereg.n51_prereg_unfilled(ROOT) == []
    assert not (ROOT / prereg.N51_DRAFT).exists(), "the draft goes once the amendment is in (as N3.1's and N4.1's)"


def test_the_amendment_leaves_the_n31_and_n41_pins_as_they_were():
    import hashlib

    text = (ROOT / "docs" / "prereg.md").read_text()
    for plan, n, pin in (("n31", 2, "2b73b88095b7"), ("n41", 3, "83a6412c2007")):
        raw = yaml.safe_load((ROOT / f"src/ibench/sweeps/{plan}.yaml").read_text())
        sha = hashlib.sha256(prereg.prereg_through(text, prereg.AMENDMENTS[n]).encode()).hexdigest()
        assert sha == raw["prereg_sha256"] and sha.startswith(pin), plan


# ---------------------------------------------------------------- decisions that cannot run

def _bad(change):
    raw = json.loads(json.dumps(PLAN.raw))
    change(raw["proposal"])
    with pytest.raises(n51.PlanError):
        n51.decisions(n51.Plan(raw, PLAN.path), "proposal")


@pytest.mark.parametrize("change", [
    lambda p: p.update(task="scifact"), lambda p: p["questions"].update(n=1001), lambda p: p["questions"].update(n=0),
    lambda p: p.update(score={"metric": "headline", "judges": "claude"}),
    lambda p: p["configs"].update(precisions=["awq-int4"]), lambda p: p["configs"].update(roles=["tiny"]),
    lambda p: p["configs"].update(extra_tp2=["large/fp16"]),
    lambda p: p["decoding"]["sampling"].pop("seed"), lambda p: p["decoding"].update(max_tokens=0),
    lambda p: p["decoding"].update(concurrency=True), lambda p: p.update(rule="ci"), lambda p: p.update(int8="maybe"),
    lambda p: p["unjudged"].update(failed_requests=False), lambda p: p["unjudged"].update(schema_error_pct=101),
    lambda p: p["passes"].update(fp16=0), lambda p: p.update(rerun="two"),
    lambda p: p["kaggle"].update(order=["s1"]), lambda p: p["kaggle"]["sessions"].update(s2=["large", "mid"]),
    lambda p: p["kaggle"].update(max_h=0),
])
def test_a_decision_that_cannot_run_is_refused(change):
    _bad(change)


# ---------------------------------------------------------------- the estimate, recomputed here

def _n31_inputs():
    report = json.loads((ROOT / "results/n31-report/report.json").read_text())
    tps = {(c["block"], c["concurrency"]): c["tokens_per_s_median"] for c in report["cells"]}
    steps, start = {}, {}
    for sess in sorted(ROOT.glob("results/n31-s*")):
        steps.update(json.loads((sess / "session.json").read_text())["steps_min"])
        for block in sess.iterdir():
            logs = list((block / "logs").glob("*.json")) if (block / "logs").is_dir() else []
            if not logs:
                continue
            began = datetime.fromisoformat(json.loads(logs[0].read_text())["started_at"]).timestamp()
            first = min(json.loads(p.read_text())["sampler_t0_unix"] for p in block.glob("*/*/run.json"))
            start[block.name] = (first - began) / 60
    return tps, steps, start


def test_the_estimate_recomputes_from_n31s_measurements():
    d = n51.decisions(PLAN, "proposal")
    tps, steps, start = _n31_inputs()
    est, k = PLAN.raw["estimate"], PLAN.raw["kaggle"]
    total_worst = 0.0
    for sid in d["kaggle"]["order"]:
        got = n51.estimate(PLAN, d, ROOT, sid)
        exp_min, worst_min = 3.9 * 1.5, 30 + 5 + 5
        for row in got["configs"]:
            cid = row["config"]
            passes = 2 if "-fp16-" in cid else 1
            t = tps[(f"{cid}-short", 16)]
            fetch = max(v for s, v in steps.items() if re.fullmatch(rf"fetch:{cid}-(short|medium|long)", s))
            ev = 1000 * passes * (150 + 0.1 * 530) / t / 60 * 1.2
            ew = 1000 * passes * (512 + 0.1 * 530) / t / 60 * 1.2
            assert row["tokens_per_s"] == t and row["fetch_min"] == fetch
            assert row["start_min"] == pytest.approx(start[f"{cid}-short"], abs=0.01)
            assert row["eval_expected_min"] == pytest.approx(ev, abs=0.01)
            assert row["eval_worst_min"] == pytest.approx(ew, abs=0.01)
            deadline = math.ceil((15 + ew * 1.5) * 60)
            assert row["deadline_s"] == deadline
            assert row["run_budget_min"] == math.ceil(deadline / 60 + 5)
            assert row["fetch_budget_min"] == pytest.approx(fetch * 10 + 3, abs=0.06)
            exp_min += (fetch + row["start_min"] + ev) * 1.5
            worst_min += row["fetch_budget_min"] + row["run_budget_min"]
        assert got["expected_h"] == pytest.approx(exp_min / 60, abs=0.01)
        assert got["worst_case_h"] == pytest.approx(min(worst_min / 60, 9), abs=0.01)
        assert got["worst_case_h"] < k["session_max_h"]
        total_worst += got["worst_case_h"]
    assert est["output_tokens"] == 150 and est["prompt_tokens"] == 530 and est["structured_factor"] == 1.2
    assert d["kaggle"]["max_h"] == pytest.approx(total_worst, abs=0.01), "OD-11 (a)'s hours are the worst cases summed"


def test_a_configuration_n31_never_timed_is_not_guessed():
    raw = json.loads(json.dumps(PLAN.raw))
    raw["proposal"]["configs"]["extra_tp2"] = ["mid/fp16"]
    plan = n51.Plan(raw, PLAN.path)
    d = n51.decisions(plan, "proposal")
    with pytest.raises(n51.PlanError, match="mid-fp16-tp2"):
        n51.estimate(plan, d, ROOT, "s1")


# ---------------------------------------------------------------- the guard on a measured run

def test_a_filled_plan_under_its_amendment_may_run_every_planned_configuration(tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path)
    plan = n51.load_plan(plan_path)
    d = n51.decisions(plan, "owner")
    for sid in d["kaggle"]["order"]:
        for c in n51.session_configs(plan, d, sid):
            assert n51.refusal(plan, repo, sid, c.id) == [], c.id


OD = {"task": "OD-1", "questions": "OD-2", "score": "OD-3", "configs": "OD-4", "decoding": "OD-5", "rule": "OD-6",
      "int8": "OD-7", "unjudged": "OD-8", "passes": "OD-9", "rerun": "OD-10", "kaggle": "OD-11"}
SLOTS = {"Task and eval set": "OD-1", "Questions": "OD-2", "Score": "OD-3", "Configurations": "OD-4", "Engine": "OD-4",
         "Decoding": "OD-5", "Two-point rule": "OD-6", "8-bit": "OD-7", "Unjudged": "OD-8", "Passes": "OD-9",
         "Re-run rule": "OD-10", "Kaggle hours": "OD-11"}


def test_the_owner_slots_and_amendment_slots_are_the_ones_listed_here():
    assert n51.OD == OD and prereg.N51_SLOTS == SLOTS     # listed here, so a key dropped there keeps its case


@pytest.mark.parametrize("key", sorted(OD))
def test_each_open_owner_slot_refuses_a_measured_run(key, tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path, change=lambda raw: raw["owner"].__setitem__(key, "OWNER TO SET"))
    assert any(key in p for p in n51.refusal(n51.load_plan(plan_path), repo, "s1", "small-fp16-tp1"))


@pytest.mark.parametrize("kind", KINDS)
def test_each_placeholder_kind_in_an_owner_slot_refuses_a_measured_run(kind, tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path, change=lambda raw: raw["owner"].__setitem__("rerun", kind))
    assert any("rerun (OD-10)" in p for p in n51.refusal(n51.load_plan(plan_path), repo, "s1", "small-fp16-tp1"))


def test_no_amendment_refuses_a_measured_run(tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path)
    (repo / "docs" / "prereg.md").write_text(sup.base_prereg())
    assert any("has no 'Amendment 4" in p for p in n51.refusal(n51.load_plan(plan_path), repo, "s1", "small-fp16-tp1"))


@pytest.mark.parametrize("label", sorted(SLOTS))
def test_each_missing_amendment_slot_refuses_a_measured_run(label, tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path)
    p = repo / "docs" / "prereg.md"
    p.write_text("\n".join(ln for ln in p.read_text().splitlines() if not ln.startswith(f"- **{label}**:")) + "\n")
    assert any(f"no '{label}' slot" in x for x in prereg.n51_prereg_unfilled(repo))
    assert n51.refusal(n51.load_plan(plan_path), repo, "s1", "small-fp16-tp1")


@pytest.mark.parametrize("label", sorted(SLOTS))
def test_each_empty_amendment_slot_refuses_a_measured_run(label, tmp_path):
    _plan_path, repo = sup.filled_plan(tmp_path)
    p = repo / "docs" / "prereg.md"
    p.write_text(re.sub(rf"^- \*\*{re.escape(label)}\*\*: .*$", f"- **{label}**: ", p.read_text(), flags=re.MULTILINE))
    assert any(f"'{label}'" in x and "empty" in x for x in prereg.n51_prereg_unfilled(repo))


@pytest.mark.parametrize("kind", KINDS)
def test_each_placeholder_kind_in_the_amendment_refuses_a_measured_run(kind, tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path)
    p = repo / "docs" / "prereg.md"
    p.write_text(p.read_text().replace("- **Questions**: all 1000", f"- **Questions**: {kind} all 1000"))
    assert n51.refusal(n51.load_plan(plan_path), repo, "s1", "small-fp16-tp1")


@pytest.mark.parametrize("label", sorted(SLOTS))
def test_an_amendment_slot_that_is_not_the_plans_refuses_a_measured_run(label, tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path)
    plan = n51.load_plan(plan_path)
    p = repo / "docs" / "prereg.md"
    p.write_text(re.sub(rf"^(- \*\*{re.escape(label)}\*\*: .*)$", r"\1 (changed)", p.read_text(), flags=re.MULTILINE))
    text = p.read_text()
    raw = yaml.safe_load(plan_path.read_text())
    raw["prereg_sha256"] = __import__("hashlib").sha256(
        prereg.prereg_through(text, prereg.N51_AMENDMENT).encode()).hexdigest()
    plan_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    out = n51.refusal(n51.load_plan(plan_path), repo, "s1", "small-fp16-tp1")
    assert out == [f"amendment slot '{label}' is not the plan's"], out
    assert plan


def test_a_prereg_that_is_not_the_pinned_one_refuses_a_measured_run(tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path)
    p = repo / "docs" / "prereg.md"
    p.write_text(p.read_text().replace("Pre-registration", "Pre-registration (edited)", 1))
    assert any("hashes to" in x for x in n51.refusal(n51.load_plan(plan_path), repo, "s1", "small-fp16-tp1"))


def test_an_amendment_added_later_does_not_change_the_n51_pin(tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path)
    p = repo / "docs" / "prereg.md"
    p.write_text(p.read_text() + "\n## Amendment 5: something later\n\n- **Later**: 1\n")
    assert n51.refusal(n51.load_plan(plan_path), repo, "s1", "small-fp16-tp1") == []


def test_a_plan_without_a_pin_refuses_a_measured_run(tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path)
    raw = yaml.safe_load(plan_path.read_text())
    raw["prereg_sha256"] = None
    plan_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    assert any("no prereg_sha256" in x for x in n51.refusal(n51.load_plan(plan_path), repo, "s1", "small-fp16-tp1"))


@pytest.mark.parametrize("sid,cid", [("s1", "large-fp16-tp2"), ("s2", "small-fp16-tp1"), ("s1", "small-fp16-tp2"),
                                     ("s3", "small-fp16-tp1")])
def test_a_configuration_outside_its_session_refuses_a_measured_run(sid, cid, tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path)
    assert n51.refusal(n51.load_plan(plan_path), repo, sid, cid)


def test_the_committed_plan_allows_every_planned_configuration_under_the_committed_prereg():
    d = n51.decisions(PLAN, "owner")
    for sid in d["kaggle"]["order"]:
        for c in n51.session_configs(PLAN, d, sid):
            assert n51.refusal(PLAN, ROOT, sid, c.id) == [], c.id


def test_a_filled_plan_is_refused_while_the_n51_prereg_is_unfilled(tmp_path):
    """IB-05's safety proof: the committed plan, under a prereg without the N5.1 amendment, with it but a slot left
    OWNER TO SET, or with the base threshold unfilled, refuses every configuration."""
    d = n51.decisions(PLAN, "owner")
    full = (ROOT / "docs" / "prereg.md").read_text()
    for name, text in (("no amendment", sup.base_prereg()),
                       ("open slot", full.replace("- **Passes**: 2 pass(es)", "- **Passes**: OWNER TO SET")),
                       ("base unfilled", full.replace("within 5%.", "within X%.", 1))):
        repo = tmp_path / name.replace(" ", "-")
        (repo / "docs").mkdir(parents=True)
        (repo / "docs" / "prereg.md").write_text(text)
        assert text != full, name
        for sid in d["kaggle"]["order"]:
            for c in n51.session_configs(PLAN, d, sid):
                assert n51.refusal(PLAN, repo, sid, c.id), (name, c.id)


# ---------------------------------------------------------------- restored after 23e3a6c dropped them (the review)

def test_a_base_prereg_placeholder_refuses_a_measured_run_even_with_the_amendment_filled(tmp_path):
    _plan_path, repo = sup.filled_plan(tmp_path)
    p = repo / "docs" / "prereg.md"
    p.write_text(p.read_text().replace("within 2 points (0-100 EvalKit score)", "within [X] points (0-100 EvalKit score)"))
    out = prereg.n51_prereg_unfilled(repo)
    assert out and set(out) == {"[X]"}


@pytest.mark.parametrize("where", ["dict", "list", "key"])
def test_a_placeholder_nested_in_an_owner_slot_refuses_a_measured_run(where, tmp_path):
    def change(raw):
        if where == "dict":
            raw["owner"]["decoding"]["sampling"]["seed"] = "TBD"
        elif where == "list":
            raw["owner"]["configs"]["precisions"].append("TODO")
        else:
            raw["owner"]["unjudged"]["OWNER TO SET"] = 1
    plan_path, _repo = sup.filled_plan(tmp_path, change=change)
    assert n51.unfilled(n51.load_plan(plan_path)), where


def test_an_unknown_role_is_refused_even_when_a_session_places_it():
    def change(p):
        p["configs"]["roles"] = ["tiny"]
        p["kaggle"]["sessions"] = {"s1": ["tiny"]}
        p["kaggle"]["order"] = ["s1"]
    _bad(change)


def test_a_session_id_that_is_not_sN_is_refused():
    def change(p):
        p["kaggle"]["sessions"] = {"x1": ["small", "mid", "large"]}
        p["kaggle"]["order"] = ["x1"]
    _bad(change)


def test_a_session_worst_case_is_capped_at_kaggles_limit():
    raw = json.loads(json.dumps(PLAN.raw))
    raw["proposal"]["kaggle"].update(sessions={"s1": ["small", "mid", "large"]}, order=["s1"])
    plan = n51.Plan(raw, PLAN.path)
    e = n51.estimate(plan, n51.decisions(plan, "proposal"), ROOT, "s1")
    assert e["worst_case_uncapped_h"] > 9 and e["worst_case_h"] == 9


def test_a_block_n31_has_no_speed_for_is_not_guessed(tmp_path):
    report = json.loads((ROOT / "results/n31-report/report.json").read_text())
    report["cells"] = [c for c in report["cells"] if c["block"] != "small-awq-int4-tp1-short"]
    (tmp_path / "report.json").write_text(json.dumps(report))
    raw = json.loads(json.dumps(PLAN.raw))
    raw["estimate"]["source"] = str(tmp_path / "report.json")
    plan = n51.Plan(raw, PLAN.path)
    with pytest.raises(n51.PlanError, match="no tokens/s for small-awq-int4-tp1-short"):
        n51.estimate(plan, n51.decisions(plan, "proposal"), ROOT, "s1")
