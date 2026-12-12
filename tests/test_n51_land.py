"""N5.1: `ibench quality land` on a session zip made by a CPU run of the notebook (tests/n51_session.py).

One break per key of every set the landing guard loops over (L-11): run-record fields, session fields, engine
command flags, engine-log facts, record fields.
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

from ibench import __version__, n51, n51_land, n51_notebook, quality

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import n51_session as ses
import n51_support as sup

Q = 12
SESSION = "s1"
TOP = f"results/n51-{SESSION}"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("n51land")

    def before(raw):
        raw["owner"]["questions"]["n"] = Q
        raw["tag"] = f"v{__version__}"

    plan_path, repo = sup.filled_plan(tmp, before=before)
    plan = n51.load_plan(plan_path)
    d = n51.decisions(plan, "owner")
    origin, sha = ses.origin(tmp, repo, plan.tag)
    nb = n51_notebook.render(n51.manifest(plan, d, ROOT, SESSION, "owner"))
    zp, _ = ses.run_session(tmp, nb, plan_path, origin, env={"IBENCH_TEST_N51_QUESTIONS": str(Q)})
    return zp, plan, sha


@pytest.fixture
def ctx(made, tmp_path, monkeypatch):
    from evalkit.datasets.pubmedqa import parse_pqa_l

    zp, plan, sha = made
    cases = parse_pqa_l(sup.synthetic_rows(Q))
    monkeypatch.setattr(quality, "load_cases", lambda path=None: cases)
    repo = tmp_path / "repo"
    repo.mkdir()
    return zp, plan, sha, repo


def _land(ctx, zp=None, apply=False, sha=None):
    z, plan, good_sha, repo = ctx
    return n51_land.land(zp or z, repo, SESSION, plan=plan, apply=apply, sha=sha or good_sha)


def _edit(ctx, tmp_path, member, change, *, drop=None, add=None):
    """A copy of the zip with one member changed (change(text) -> text), dropped, or one added."""
    src = ctx[0]
    out = tmp_path / "edited.zip"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zo:
        for info in zin.infolist():
            if drop and (info.filename == drop or info.filename.startswith(drop + "/")):
                continue
            data = zin.read(info)
            if info.filename == member:
                data = change(data.decode()).encode()
            zo.writestr(info, data)
        for name, data in (add or {}).items():
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o100644 << 16      # a regular file, so only its path can be what is refused
            zo.writestr(info, data)
    return out


def _json_edit(fn):
    def change(text):
        obj = json.loads(text)
        fn(obj)
        return json.dumps(obj)
    return change


def test_a_good_session_lands_every_configuration_and_drafts_the_row(ctx):
    res = _land(ctx, apply=True)
    assert res.problems == [], res.problems
    assert res.applied and all(s["state"] == "landed" for s in res.states.values())
    dest = ctx[3] / TOP
    landing = json.loads((dest / "landing.json").read_text())
    assert set(landing["configs"]) == {c.id for c in n51.session_configs(ctx[1], n51.decisions(ctx[1]), SESSION)}
    assert res.row.startswith("| ") and "N5.1 quality session s1" in res.row and "| 0 |" in res.row
    assert res.row.split(" | ")[2] == "Tesla T4 x2 on the host, TP=1 configurations"     # s1 runs only TP 1
    again = _land(ctx, apply=True)
    assert any("never landed over" in p for p in again.problems)


def test_check_only_copies_nothing(ctx):
    assert _land(ctx).problems == []
    assert not (ctx[3] / "results").exists()


def test_a_wrong_commit_is_refused(ctx):
    res = _land(ctx, sha="0" * 40)
    assert any("commit" in p for p in res.problems)


RUN_FIELDS = ["eval_id", "session_id", "config_id", "role", "model", "model_revision", "precision", "tp", "passes",
              "engine", "generation_config", "prefix_cache_flag", "max_model_len", "gpu_memory_utilization",
              "gpu_name", "gpu_count", "task", "eval_set", "dataset_sha256", "evalkit_version", "template_sha256",
              "questions", "seed", "case_ids_sha256", "sampling", "max_tokens", "structured_output", "concurrency",
              "prereg_sha256", "git_sha", "ibench_version", "simulated", "engine_version"]


@pytest.mark.parametrize("key", RUN_FIELDS)
def test_each_run_record_field_that_is_not_the_plans_is_refused(key, ctx, tmp_path):
    def bad(r):
        v = r[key]
        r[key] = (not v) if isinstance(v, bool) else (v + 1 if isinstance(v, (int, float)) else
                                                       ({**v, "temperature": 0.5} if isinstance(v, dict) else
                                                        str(v) + "x"))
    z = _edit(ctx, tmp_path, f"{TOP}/small-awq-int4-tp1/run.json", _json_edit(bad))
    res = _land(ctx, z)
    assert any("small-awq-int4-tp1" in p and key in p for p in res.problems), res.problems


def test_a_run_record_with_an_extra_or_missing_field_is_refused(ctx, tmp_path):
    for fn in (lambda r: r.update(extra=1), lambda r: r.pop("started_at")):
        z = _edit(ctx, tmp_path, f"{TOP}/small-fp16-tp1/run.json", _json_edit(fn))
        assert any("keys differ" in p for p in _land(ctx, z).problems)


SESSION_WANT = {"provider": "colab", "eval_id": "n99", "session_id": "s2", "source": "proposal", "tag": "v9.9.9",
                "commit": "1" * 40, "vllm_spec": "vllm==0.33.0", "evalkit_spec": "evalkit-harness==0.4.0",
                "prereg_sha256": "f" * 64, "cuda_device_order": "FASTEST_FIRST"}


@pytest.mark.parametrize("key", sorted(SESSION_WANT))
def test_each_session_field_that_is_not_the_plans_is_refused(key, ctx, tmp_path):
    z = _edit(ctx, tmp_path, f"{TOP}/session.json", _json_edit(lambda s: s.__setitem__(key, SESSION_WANT[key])))
    assert any(f"session.json {key}" in p for p in _land(ctx, z).problems)


# The landing contract's keys, listed here (not read from ibench), so a key dropped there still has its case (L-11).
SESSION_KEYS = ("provider", "eval_id", "session_id", "source", "tag", "commit", "vllm_spec", "evalkit_spec",
                "prereg_sha256", "gpus", "cuda_device_order", "kernel_python", "steps_min", "step_exit", "failed_step",
                "error", "error_tail", "score_error", "libcuda", "configs", "started_at", "session_hours",
                "diagnostics", "finished_at")
RECORD_KEYS = ("case_id", "pass", "raw_text", "label", "citations", "error", "error_detail", "tokens_in", "tokens_out",
               "latency_ms", "finish_reason")


def test_the_contract_keys_are_the_ones_listed_here():
    assert n51_land.SESSION_KEYS == SESSION_KEYS and n51_land.RECORD_KEYS == RECORD_KEYS


@pytest.mark.parametrize("key", SESSION_KEYS)
def test_each_missing_session_field_is_refused(key, ctx, tmp_path):
    z = _edit(ctx, tmp_path, f"{TOP}/session.json", _json_edit(lambda s: s.pop(key)))
    assert any("session.json has no" in p and key in p for p in _land(ctx, z).problems)


def test_session_hours_must_be_hours(ctx, tmp_path):
    for v in (None, -1, "2", True):
        z = _edit(ctx, tmp_path, f"{TOP}/session.json", _json_edit(lambda s, v=v: s.__setitem__("session_hours", v)))
        assert any("session_hours" in p for p in _land(ctx, z).problems), v


@pytest.mark.parametrize("flag,new", [("--model", "Qwen/Other"), ("--revision", "0" * 40),
                                      ("--tensor-parallel-size", "2"), ("--generation-config", "auto"),
                                      ("--max-model-len", "8192"), ("--gpu-memory-utilization", "0.9"),
                                      ("--quantization", "gptq"), ("--dtype", "bfloat16"),
                                      ("--no-enable-prefix-caching", "--enable-prefix-caching")])
def test_each_engine_command_flag_that_is_not_the_plans_is_refused(flag, new, ctx, tmp_path):
    def bad(r):
        cmd = r["engine_command"]
        i = cmd.index(flag)
        if flag.startswith("--no-"):
            cmd[i] = new
        else:
            cmd.append(cmd[i + 1])        # the right value still somewhere on the line: the flag's own value counts
            cmd[i + 1] = new
    z = _edit(ctx, tmp_path, f"{TOP}/small-awq-int4-tp1/run.json", _json_edit(bad))
    assert any("engine_command" in p for p in _land(ctx, z).problems)


@pytest.mark.parametrize("old,new", [("enable_prefix_caching=False", "enable_prefix_caching=True"),
                                     ("revision=db09cd27", "revision=00000000"),
                                     ("tensor_parallel_size=1", "tensor_parallel_size=2"),
                                     ("quantization=awq_marlin", "quantization=fp8")])
def test_each_engine_log_fact_is_checked(old, new, ctx, tmp_path):
    z = _edit(ctx, tmp_path, f"{TOP}/small-awq-int4-tp1/engine.log", lambda t: t.replace(old, new))
    assert any("engine log" in p for p in _land(ctx, z).problems)


def test_an_engine_not_marked_stopped_is_refused(ctx, tmp_path):
    z = _edit(ctx, tmp_path, f"{TOP}/small-fp16-tp1/logs/engine.json",
              _json_edit(lambda r: r.__setitem__("engine_stopped", False)))
    assert any("not stopped" in p for p in _land(ctx, z).problems)


def _records_edit(fn):
    def change(text):
        rows = [json.loads(x) for x in text.splitlines() if x.strip()]
        fn(rows)
        return "\n".join(json.dumps(r) for r in rows) + "\n"
    return change


def test_a_record_whose_label_is_not_its_reply_is_refused(ctx, tmp_path):
    def bad(rows):
        r = next(r for r in rows if r["label"])
        r["label"] = {"yes": "no", "no": "maybe", "maybe": "yes"}[r["label"]]
    z = _edit(ctx, tmp_path, f"{TOP}/small-fp16-tp1/records-p0.jsonl", _records_edit(bad))
    assert any("parses as" in p for p in _land(ctx, z).problems)


def test_records_that_do_not_score_as_the_zip_says_are_refused(ctx, tmp_path):
    truth = {f"pqa-{r['pubid']}": r["final_decision"] for r in sup.synthetic_rows(Q)}

    def bad(rows):                    # a right answer made wrong, consistently: the score must move
        r = next(r for r in rows if r["label"] and r["label"] == truth[r["case_id"]])
        new = {"yes": "no", "no": "maybe", "maybe": "yes"}[r["label"]]
        r["raw_text"] = r["raw_text"].replace(f'"label": "{r["label"]}"', f'"label": "{new}"')
        r["label"] = new
    z = _edit(ctx, tmp_path, f"{TOP}/small-fp16-tp1/records-p0.jsonl", _records_edit(bad))
    assert any("scores.json is not what its records score" in p for p in _land(ctx, z).problems)


@pytest.mark.parametrize("key", RECORD_KEYS)
def test_a_record_without_each_field_is_refused(key, ctx, tmp_path):
    z = _edit(ctx, tmp_path, f"{TOP}/small-fp16-tp1/records-p0.jsonl", _records_edit(lambda rows: rows[0].pop(key)))
    assert any("record fields" in p for p in _land(ctx, z).problems)


def test_a_missing_or_duplicated_question_is_refused(ctx, tmp_path):
    z = _edit(ctx, tmp_path, f"{TOP}/small-fp16-tp1/records-p0.jsonl", _records_edit(lambda rows: rows.pop()))
    assert _land(ctx, z).problems
    z = _edit(ctx, tmp_path, f"{TOP}/small-fp16-tp1/records-p0.jsonl",
              _records_edit(lambda rows: rows.append(dict(rows[0]))))
    assert _land(ctx, z).problems


def test_a_missing_pass_is_refused(ctx, tmp_path):
    z = _edit(ctx, tmp_path, "", lambda t: t, drop=f"{TOP}/small-fp16-tp1/records-p1.jsonl")
    assert any("records-p1" in p for p in _land(ctx, z).problems)


def test_a_configuration_that_failed_lands_as_missing_one_unexplained_is_refused(ctx, tmp_path):
    def failed(s):
        s["configs"]["mid-awq-int4-tp1"]["failed_step"] = "run:mid-awq-int4-tp1"
    z = _edit(ctx, tmp_path, f"{TOP}/session.json", _json_edit(failed), drop=f"{TOP}/mid-awq-int4-tp1")
    res = _land(ctx, z)
    assert res.problems == [] and res.states["mid-awq-int4-tp1"]["state"] == "missing"
    z = _edit(ctx, tmp_path, "", lambda t: t, drop=f"{TOP}/mid-awq-int4-tp1")
    assert any("records no failed or skipped step" in p for p in _land(ctx, z).problems)


def test_a_configuration_that_stopped_early_lands_as_partial(ctx, tmp_path):
    z = _edit(ctx, tmp_path, f"{TOP}/small-gptq-int8-tp1/run.json",
              _json_edit(lambda r: r.update(stop_reason="deadline (10 s)")))
    res = _land(ctx, z)
    assert res.problems == [] and res.states["small-gptq-int8-tp1"]["state"] == "partial"


def test_a_session_without_scores_is_scored_at_landing(ctx, tmp_path):
    z = _edit(ctx, tmp_path, "", lambda t: t, drop=f"{TOP}/scores.json")
    res = _land(ctx, z)
    assert res.problems == [] and any("no scores.json" in w for w in res.warnings)


@pytest.mark.parametrize("name", ["results/n51-s1/notes.txt", "results/n51-s2/session.json", "results/../x",
                                  "/abs", "results/n51-s1/small-fp16-tp1/records-p0.jsonl.bak"])
def test_members_outside_the_layout_are_refused(name, ctx, tmp_path):
    z = _edit(ctx, tmp_path, "", lambda t: t, add={name: "x"})
    assert _land(ctx, z).problems


def test_an_unfilled_plan_lands_nothing(ctx):
    raw = json.loads(json.dumps(ctx[1].raw))
    raw["owner"]["rerun"] = "OWNER TO SET"
    plan = n51.Plan(raw, ctx[1].path)
    res = n51_land.land(ctx[0], ctx[3], SESSION, plan=plan, apply=False, sha=ctx[2])
    assert any("unfilled owner decisions" in p for p in res.problems)
    assert not res.states and shutil.which("git")


def test_a_run_record_that_lists_fewer_passes_than_planned_is_refused(ctx, tmp_path):
    z = _edit(ctx, tmp_path, f"{TOP}/small-fp16-tp1/run.json", _json_edit(lambda r: r["pass_records"].pop()))
    assert any("pass records, want 2" in p for p in _land(ctx, z).problems)


def test_a_record_of_another_pass_is_refused(ctx, tmp_path):
    z = _edit(ctx, tmp_path, f"{TOP}/small-fp16-tp1/records-p0.jsonl",
              _records_edit(lambda rows: rows[0].__setitem__("pass", 1)))
    assert any("record fields of pass 0" in p for p in _land(ctx, z).problems)


@pytest.mark.parametrize("sha", ["not-a-sha", "ABC", "1" * 39])
def test_a_commit_that_is_not_40_hex_is_refused(sha, ctx):
    assert any("40 hex" in p for p in _land(ctx, sha=sha).problems)
