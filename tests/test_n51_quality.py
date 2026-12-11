"""N5.1: the EvalKit wrapper (ibench.quality): the pin, the eval set, explicit sampling, records, scores and verdicts.

Scores are checked against numbers worked out by hand on small fixtures, not against ibench's own output.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import math
import tomllib
from pathlib import Path

import pytest
from evalkit.schemas import Case

from ibench import quality

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- the pin

def test_evalkit_is_pinned_to_one_release_in_the_extra_and_dev_group_only():
    py = tomllib.loads((ROOT / "pyproject.toml").read_text())
    want = "evalkit-harness[openai]==0.4.1"
    assert py["project"]["optional-dependencies"]["quality"] == [want]
    assert want in py["dependency-groups"]["dev"]
    assert not any("evalkit" in d for d in py["project"]["dependencies"]), "never a core dependency of ibench"
    assert quality.EVALKIT_VERSION == "0.4.1"
    assert quality.EVALKIT_SPEC == want
    assert importlib.metadata.version("evalkit-harness") == quality.EVALKIT_VERSION
    lock = (ROOT / "uv.lock").read_text()
    block = lock[lock.index('name = "evalkit-harness"'):]
    assert 'version = "0.4.1"' in block.split("[[package]]")[0]


@pytest.mark.parametrize("name", sorted(quality.EVALKIT_NAMES))
def test_every_evalkit_name_ibench_uses_imports(name):
    module, attr = name.rsplit(".", 1)
    assert hasattr(importlib.import_module(module), attr), name


def test_a_different_evalkit_version_is_refused(monkeypatch):
    monkeypatch.setattr(quality.importlib.metadata, "version", lambda dist: "0.4.2")
    with pytest.raises(quality.QualityError, match="0.4.2.*0.4.1"):
        quality.check_evalkit()


def test_the_dataset_and_template_pins_are_evalkits():
    from evalkit.datasets import pubmedqa
    from evalkit.tasks import builtin_task

    assert quality.DATASET_SHA256 == pubmedqa.EXPECTED_SHA256
    assert quality.DATASET_ROWS == pubmedqa.EXPECTED_ROWS == 1000
    template = builtin_task("pubmedqa").prompt_template
    assert quality.template_sha256() == hashlib.sha256(template.encode("utf-8")).hexdigest() == quality.TEMPLATE_SHA256


def test_a_changed_dataset_copy_is_refused(tmp_path):
    bad = tmp_path / "pqa.json"
    bad.write_text(json.dumps([{"pubid": 1, "question": "q?", "contexts": ["a."], "final_decision": "yes"}]))
    with pytest.raises(quality.QualityError, match="checksum"):
        quality.load_cases(bad)


# ---------------------------------------------------------------- the eval set

def _cases(labels: str) -> list[Case]:
    lab = {"y": "yes", "n": "no", "m": "maybe"}
    return [Case(id=f"pqa-{i:03d}", question=f"Question {i}?", context=(f"Sentence one of {i}.", "Sentence two."),
                 reference_label=lab[c], source="pubmedqa/pqa_l") for i, c in enumerate(labels)]


def test_all_questions_keep_their_order_and_a_smaller_n_is_evalkits_stratified_sample():
    cases = _cases("yyyyynnnmm")
    assert [c.id for c in quality.select(cases, 10)] == [c.id for c in cases]
    picked = quality.select(cases, 5, seed=7)
    assert [c.id for c in picked] == [c.id for c in quality.select(cases, 5, seed=7)]
    from collections import Counter

    # largest remainder: 2.5 / 1.5 / 1.0 -> 2 / 1 / 1, the spare one to "no" (ties go alphabetically)
    assert Counter(c.reference_label for c in picked) == Counter({"yes": 2, "no": 2, "maybe": 1})
    with pytest.raises(quality.QualityError):
        quality.select(cases, 11)
    assert quality.case_ids_sha256(cases) == hashlib.sha256("\n".join(c.id for c in cases).encode()).hexdigest()


# ---------------------------------------------------------------- requests

SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
            "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": 0}


def _settings(**kw):
    base = {"sampling": SAMPLING, "max_tokens": 512, "structured_output": True, "concurrency": 4}
    base.update(kw)
    return quality.Settings(**base)


@pytest.mark.parametrize("field", sorted(SAMPLING))
def test_every_sampling_field_is_sent_in_every_request(field):
    params = quality.request_params(_cases("y")[0], "m", _settings())
    sent = {**{k: v for k, v in params.items() if k != "extra_body"}, **params.get("extra_body", {})}
    assert sent[field] == SAMPLING[field]


def test_a_missing_sampling_field_is_refused():
    for field in SAMPLING:
        with pytest.raises(quality.QualityError, match=field):
            _settings(sampling={k: v for k, v in SAMPLING.items() if k != field})


def test_the_request_is_evalkits_prompt_schema_and_cap():
    from evalkit.pipeline.answer import answer_schema
    from evalkit.tasks import builtin_task, render_prompt

    case = _cases("y")[0]
    params = quality.request_params(case, "served-model", _settings())
    assert params["model"] == "served-model"
    assert params["messages"] == [{"role": "user", "content": render_prompt(builtin_task("pubmedqa"), case)}]
    assert params["max_completion_tokens"] == 512
    fmt = params["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"] == answer_schema(("yes", "no", "maybe"))
    assert "response_format" not in quality.request_params(case, "m", _settings(structured_output=False))


class FakeCompletions:
    """Stands in for openai.AsyncOpenAI().chat.completions: a reply per prompt, counting calls and concurrency."""

    def __init__(self, reply):
        self.reply, self.calls, self.inflight, self.max_inflight = reply, [], 0, 0

    async def create(self, **params):
        self.calls.append(params)
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            await asyncio.sleep(0.001)
            out = self.reply(params)
            if isinstance(out, Exception):
                raise out
            return {"id": "r", "model": params["model"], "choices": [{"message": {"content": out},
                                                                       "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
        finally:
            self.inflight -= 1


class FakeClient:
    def __init__(self, reply):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(reply)


def _answer(label, cites=(1,)):
    return json.dumps({"label": label, "answer": "Because.", "citations": list(cites)})


def _question_no(params) -> int:
    content = params["messages"][0]["content"]
    return int(content.split("Question: Question ")[1].split("?")[0])


def test_evaluate_writes_one_record_per_question_in_order_keeping_failures():
    cases = _cases("yynm")

    def reply(params):
        i = _question_no(params)
        return {0: _answer("yes"), 1: "not json", 2: ConnectionError("boom"), 3: _answer("maybe", (9,))}[i]

    client = FakeClient(reply)
    records = asyncio.run(quality.evaluate(cases, "http://127.0.0.1:9/v1", "m", _settings(), client=client))
    assert [r["case_id"] for r in records] == [c.id for c in cases]
    assert [r["error"] for r in records] == [None, "schema", "transport", None]
    assert records[0]["label"] == "yes" and records[3]["label"] == "maybe" and records[3]["citations"] == [9]
    assert records[2]["raw_text"] == "" and "boom" in records[2]["error_detail"]
    assert records[0]["tokens_in"] == 100 and records[0]["tokens_out"] == 20 and records[0]["finish_reason"] == "stop"
    assert len(client.chat.completions.calls) == 4, "one attempt per question: a failure is never retried (D-6.6)"


def test_evaluate_keeps_to_the_concurrency_it_is_given():
    cases = _cases("y" * 12)
    client = FakeClient(lambda p: _answer("yes"))
    asyncio.run(quality.evaluate(cases, "http://127.0.0.1:9/v1", "m", _settings(concurrency=3), client=client))
    assert client.chat.completions.max_inflight == 3


def test_a_timeout_is_a_transport_record():
    cases = _cases("y")
    client = FakeClient(lambda p: TimeoutError())
    records = asyncio.run(quality.evaluate(cases, "http://127.0.0.1:9/v1", "m", _settings(), client=client))
    assert records[0]["error"] == "transport"


# ---------------------------------------------------------------- scores

def _rec(case, label=None, error=None, cites=(1,)):
    return {"case_id": case.id, "pass": 0, "raw_text": "" if label is None else _answer(label, cites), "label": label,
            "citations": list(cites) if label else None, "error": error, "error_detail": None, "tokens_in": 1,
            "tokens_out": 1, "latency_ms": 1, "finish_reason": "stop"}


def test_accuracy_is_label_correct_times_100_errors_counting_wrong():
    cases = _cases("yyyynnnnmm")
    recs = ([_rec(cases[i], "yes") for i in range(4)] + [_rec(cases[4], "no"), _rec(cases[5], "yes")]
            + [_rec(cases[6], error="schema"), _rec(cases[7], error="transport")]
            + [_rec(cases[8], "maybe", cites=(5,)), _rec(cases[9], "no")])
    s = quality.score(recs, cases)
    assert s["n"] == 10 and s["correct"] == 6 and s["score"] == pytest.approx(60.0)
    assert s["schema_errors"] == 1 and s["failed_requests"] == 1
    assert s["ci_low"] <= 60.0 <= s["ci_high"] and s["ci_high"] - s["ci_low"] > 10
    # citation validity: 8 answers; case 8 cites sentence 5 of 2 (0.0), the rest cite 1 (1.0); errors score 0
    assert s["citation_valid"] == pytest.approx(100 * 7 / 10)
    from evalkit.stats import Resamples, interval

    want = interval([1.0] * 4 + [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], Resamples(10, 10_000, seed=7))
    assert (s["ci_low"], s["ci_high"]) == (pytest.approx(100 * want.lo), pytest.approx(100 * want.hi))


def test_scores_need_exactly_the_selected_questions():
    cases = _cases("yyn")
    with pytest.raises(quality.QualityError, match="missing"):
        quality.score([_rec(cases[0], "yes"), _rec(cases[1], "yes")], cases)
    with pytest.raises(quality.QualityError, match="twice"):
        quality.score([_rec(cases[0], "yes")] * 2 + [_rec(cases[1], "yes"), _rec(cases[2], "no")], cases)
    extra = Case(id="pqa-999", question="q?", context=("a.",), reference_label="yes", source="pubmedqa/pqa_l")
    with pytest.raises(quality.QualityError, match="not selected"):
        quality.score([_rec(c, "yes") for c in cases] + [_rec(extra, "yes")], cases)


def test_paired_difference_is_on_the_same_questions():
    cases = _cases("yyyyyyyyyy")
    ref = [_rec(c, "yes") for c in cases]                                   # 100
    other = [_rec(c, "yes") for c in cases[:7]] + [_rec(c, "no") for c in cases[7:]]   # 70
    d = quality.paired_difference(other, ref, cases)
    assert d["delta"] == pytest.approx(-30.0)
    assert d["ci_low"] <= -30.0 <= d["ci_high"]
    assert d["disagree"] == 3
    with pytest.raises(quality.QualityError):
        quality.paired_difference(other[:9], ref, cases)


# ---------------------------------------------------------------- verdicts (the owner's rules, OD-6 to OD-8)

def _diff(delta, lo, hi):
    return {"delta": delta, "ci_low": lo, "ci_high": hi}


@pytest.mark.parametrize("rule,delta,lo,want", [
    ("point", -1.9, -4.0, "acceptable"), ("point", -2.0, -4.0, "acceptable"), ("point", -2.1, -0.5, "not acceptable"),
    ("interval", -0.1, -2.0, "acceptable"), ("interval", 1.0, -2.1, "not acceptable"),
])
def test_the_two_point_rule_as_the_owner_sets_it(rule, delta, lo, want):
    v = quality.verdict("awq-int4", {"failed_requests": 0, "stopped": None}, _diff(delta, lo, delta + 2),
                        rule=rule, threshold_points=2.0, label_int8=True)
    assert v["verdict"] == want


def test_fp16_is_the_reference_and_int8_follows_od7():
    ok = {"failed_requests": 0, "stopped": None}
    assert quality.verdict("fp16", ok, None, rule="point", threshold_points=2.0, label_int8=True)["verdict"] == "reference"
    assert quality.verdict("gptq-int8", ok, _diff(-1, -3, 1), rule="point", threshold_points=2.0,
                           label_int8=True)["verdict"] == "acceptable"
    assert quality.verdict("gptq-int8", ok, _diff(-1, -3, 1), rule="point", threshold_points=2.0,
                           label_int8=False)["verdict"] == "not labelled"


@pytest.mark.parametrize("who,state,ref_state", [
    ("self", {"failed_requests": 1, "stopped": None}, {"failed_requests": 0, "stopped": None}),
    ("self", {"failed_requests": 0, "stopped": "deadline"}, {"failed_requests": 0, "stopped": None}),
    ("fp16", {"failed_requests": 0, "stopped": None}, {"failed_requests": 2, "stopped": None}),
    ("fp16", {"failed_requests": 0, "stopped": None}, {"failed_requests": 0, "stopped": "deadline"}),
])
def test_a_failed_request_or_early_stop_leaves_it_unjudged(who, state, ref_state):
    v = quality.verdict("awq-int4", state, _diff(0, -1, 1), rule="point", threshold_points=2.0, label_int8=True,
                        reference=ref_state)
    assert v["verdict"] == "unjudged" and v["reason"]


def test_a_missing_reference_leaves_it_unjudged():
    v = quality.verdict("awq-int4", {"failed_requests": 0, "stopped": None}, None, rule="point", threshold_points=2.0,
                        label_int8=True)
    assert v["verdict"] == "unjudged" and "fp16" in v["reason"]


def test_an_unknown_rule_is_refused():
    with pytest.raises(quality.QualityError):
        quality.verdict("awq-int4", {"failed_requests": 0, "stopped": None}, _diff(0, -1, 1), rule="OWNER TO SET",
                        threshold_points=2.0, label_int8=True)
    assert math.isfinite(2.0)


# ---------------------------------------------------------------- over HTTP, with the real OpenAI client

def test_over_http_every_sampling_field_reaches_the_server_and_replies_are_scored():
    import sys

    from aiohttp import web

    sys.path.insert(0, str(Path(__file__).parent))
    import n51_support as sup
    from evalkit.datasets.pubmedqa import parse_pqa_l

    cases = parse_pqa_l(sup.synthetic_rows(12))
    seen: list[dict] = []

    async def go():
        runner = web.AppRunner(sup.app("served", bad_json_every=5, seen=seen))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            return await quality.evaluate(cases, f"http://127.0.0.1:{port}/v1", "served", _settings(concurrency=2))
        finally:
            await runner.cleanup()

    records = asyncio.run(go())
    assert len(seen) == 12 and len(records) == 12
    for body in seen:
        assert {k: body[k] for k in SAMPLING} == SAMPLING, "every field at the top of the JSON body vLLM reads"
        assert body["max_completion_tokens"] == 512 and body["response_format"]["type"] == "json_schema"
        assert "stream" not in body or body["stream"] is False
    assert sum(r["error"] == "schema" for r in records) == 2           # requests 5 and 10
    s = quality.score(records, cases)
    assert s["n"] == 12 and s["schema_errors"] == 2 and s["failed_requests"] == 0



def test_evalkits_dataset_pin_must_be_the_one_ibench_records(monkeypatch):
    from evalkit.datasets import pubmedqa

    monkeypatch.setattr(pubmedqa, "EXPECTED_SHA256", "0" * 64)
    with pytest.raises(quality.QualityError, match="checksum is not the one"):
        quality.load_cases()


@pytest.mark.parametrize("value", ["0", None, True, [0]])
def test_a_sampling_value_that_is_not_a_number_is_refused(value):
    with pytest.raises(quality.QualityError, match="must be a number"):
        _settings(sampling={**SAMPLING, "top_p": value})


def test_a_record_whose_citations_are_not_its_replys_is_refused():
    cases = _cases("y")
    rec = _rec(cases[0], "yes", cites=(1,))
    rec["citations"] = [2]
    with pytest.raises(quality.QualityError, match="citations"):
        quality.score([rec], cases)


def test_the_bootstrap_is_evalkits_with_seed_7_and_10000_resamples(monkeypatch):
    import evalkit.stats as st

    seen = []
    real = st.Resamples

    def spy(n, n_resamples=10_000, seed=0):
        seen.append((n, n_resamples, seed))
        return real(n, n_resamples, seed=seed)

    monkeypatch.setattr(st, "Resamples", spy)
    cases = _cases("yyn")
    recs = [_rec(c, "yes") for c in cases]
    quality.score(recs, cases)
    quality.paired_difference(recs, recs, cases)
    assert seen == [(3, 10_000, 7), (3, 10_000, 7)]


def test_a_configuration_with_no_state_is_unjudged():
    v = quality.verdict("awq-int4", None, _diff(0, -1, 1), rule="point", threshold_points=2.0, label_int8=True)
    assert v == {"verdict": "unjudged", "reason": "this configuration has no score"}
