"""N4.1: the SGLang sweep plan (src/ibench/sweeps/n41.yaml), prereg amendment 3 written from it, the SGLang bench path
of a planned block, the session notebooks and the quota check. The plan is N3.1's machinery with `engine: sglang`:
D-16's answers (OD-1 to OD-12, every recommended option) and the start check's result for OD-6 (D-19); estimates
from N3.1's measured block minutes at the 2.0x engine factor OD-11 (a) names."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
from pathlib import Path

import pytest

from ibench import cli, n41, server, sweep, sweep_notebook
from ibench.prereg import N31_AMENDMENT, N41_AMENDMENT, N41_SLOTS, amendment_slots, prereg_through

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREREG = (ROOT / "docs" / "prereg.md").read_text()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ses = _load("n31_session", HERE / "n31_session.py")


@pytest.fixture(autouse=True)
def _keep_env(monkeypatch):
    import os
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HF_HOME", "LIBRARY_PATH", "FLASHINFER_EXTRA_LDFLAGS"):
        monkeypatch.setenv(key, os.environ.get(key, "unset-by-test"))


def _plan():
    plan = sweep.load_plan("n41")
    dec, blocks, ss, base = sweep.plan_sessions(plan, ROOT, proposal=False)
    return plan, dec, blocks, ss, base


# ---------------------------------------------------------------- the plan: D-16's answers, OD-6 from the check

def test_the_plan_is_d16s_answers_with_od6_from_the_start_check():
    plan = sweep.load_plan("n41")
    dec = plan.decisions(proposal=False)
    assert (plan.engine, plan.sweep_id, plan.tag) == ("sglang", "n41", "v0.5.1")      # s7 and s8's tag (D-19.9)
    assert dec["hardware"] == "kaggle-2xT4" and dec["engine_version"] == "sglang==1.0.0"          # OD-1 a, OD-3 a
    assert dec["attention_backend"] == "triton" == server.SGLANG_ATTENTION_BACKEND               # OD-5 a
    assert dec["precisions"] == ["fp16", "awq-int4"]                                              # OD-4 a
    assert [m["method"] for m in dec["spec_decode"]["methods"]] == ["NGRAM", "STANDALONE"]       # OD-6 a (D-19)
    assert dec["spread_rule"] == {"base_pct": 5.0, "ttft_pct_high": None, "high_from_concurrency": None}   # OD-7 a
    assert dec["rerun_failed"] == "none"                                                          # OD-8 a
    assert dec["kaggle_hours"] == {"max_h": 20.07}             # OD-11 a; no start date: as the quota allows (D-19)
    n31 = sweep.load_plan("n31").decisions(proposal=False)
    for key in ("models", "concurrency", "repeats", "cells", "tp_comparison", "prefix_cache"):   # as N3.1 (OD-9, 10)
        assert dec[key] == n31[key], key
    assert plan.unfilled() == []
    assert dec == plan.raw["proposal"]                    # every answer is the recommendation ("Accept all")


def test_the_grid_is_od4a_n31s_blocks_without_gptq_15_blocks_60_cells():
    _, _, blocks, _, _ = _plan()
    assert [b.id for b in blocks] == n41.grid(ROOT, "t4")
    assert len(blocks) == 15 and sum(len(b.concurrency) for b in blocks) == 60
    assert all(b.engine == "sglang" for b in blocks)
    assert {b.precision for b in blocks} == {"fp16", "awq-int4"}


def test_a_gptq_precision_on_the_t4_is_refused():
    plan = sweep.load_plan("n41")
    raw = json.loads(json.dumps(plan.raw))
    raw["owner"]["precisions"] = ["fp16", "gptq-int4"]
    bad = sweep.Plan(raw, "x", plan.models)
    with pytest.raises(sweep.PlanError, match="no GPTQ path below sm80"):
        sweep.expand(bad, raw["owner"])


def test_an_attention_backend_other_than_the_commands_is_refused():
    plan = sweep.load_plan("n41")
    raw = json.loads(json.dumps(plan.raw))
    raw["owner"]["attention_backend"] = "flashinfer"
    with pytest.raises(sweep.PlanError, match="attention backend"):
        sweep.expand(sweep.Plan(raw, "x", plan.models), raw["owner"])


# Written out, not read from ibench.sweep, so dropping a key there fails its case here (L-11).
N41_OWNER = {"hardware": "OD-1", "engine_version": "OD-3", "models": "OD-4", "precisions": "OD-4",
             "attention_backend": "OD-5", "spec_decode": "OD-6", "spread_rule": "OD-7", "rerun_failed": "OD-8",
             "concurrency": "OD-9", "repeats": "OD-9", "cells": "OD-9", "tp_comparison": "OD-10",
             "prefix_cache": "OD-10", "kaggle_hours": "OD-11"}


def test_the_written_out_owner_keys_are_the_modules():
    assert sweep.N41_OWNER_KEYS == N41_OWNER


@pytest.mark.parametrize("key", list(N41_OWNER))
def test_each_n41_owner_decision_left_open_refuses_the_plan(key):
    plan = sweep.load_plan("n41")
    raw = json.loads(json.dumps(plan.raw))
    raw["owner"][key] = "OWNER TO SET"
    with pytest.raises(sweep.PlanError, match=f"{N41_OWNER[key]} {key}"):
        sweep.Plan(raw, "x", plan.models).decisions(proposal=False)


def test_a_block_n31_never_measured_is_refused_not_guessed():
    plan = sweep.load_plan("n41")
    raw = json.loads(json.dumps(plan.raw))
    raw["owner"]["tp_comparison"] = {"model": "mid", "precision": "awq-int4"}        # mid AWQ at TP 2: not in N3.1
    raw["kaggle"].pop("sessions")                                                    # let the planner pack it
    bad = sweep.Plan(raw, plan.path, plan.models)
    with pytest.raises(sweep.PlanError, match="mid-awq-int4-tp2-short: no measured minutes"):
        sweep.plan_sessions(bad, ROOT, proposal=False)


def test_the_speculative_blocks_carry_sglangs_config_and_keep_n31s_block_ids():
    _, _, blocks, _, _ = _plan()
    sd = {b.id: b for b in blocks if b.spec_decode != "off"}
    assert set(sd) == {"mid-fp16-tp1-short-sd-ngram", "mid-fp16-tp1-short-sd-draft"}
    small = sweep.load_plan("n41").models["qwen2.5-0.5b"]
    assert sd["mid-fp16-tp1-short-sd-ngram"].speculative_config == {"method": "NGRAM"}
    assert sd["mid-fp16-tp1-short-sd-draft"].speculative_config == {"method": "STANDALONE", "model": small.id,
                                                                     "revision": small.revision}


def test_a_vllm_speculative_method_is_refused_on_the_sglang_plan_and_the_reverse():
    plan = sweep.load_plan("n41")
    raw = json.loads(json.dumps(plan.raw))
    raw["owner"]["spec_decode"]["methods"] = [{"method": "ngram", "num_speculative_tokens": 4,
                                               "prompt_lookup_max": 4, "prompt_lookup_min": 2}]
    with pytest.raises(sweep.PlanError, match="not a speculative method of sglang"):
        sweep.expand(sweep.Plan(raw, "x", plan.models), raw["owner"])
    p31 = sweep.load_plan("n31")
    raw = json.loads(json.dumps(p31.raw))
    raw["owner"]["spec_decode"]["methods"] = [{"method": "NGRAM"}]
    with pytest.raises(sweep.PlanError, match="not a speculative method of vllm"):
        sweep.expand(sweep.Plan(raw, "x", p31.models), raw["owner"])


# ---------------------------------------------------------------- estimates and sessions

def test_each_block_estimate_is_its_n31_measured_minutes_at_the_od11_engine_factor_with_safety():
    plan, _, blocks, ss, base = _plan()
    minutes = n41.measured_block_minutes(ROOT)
    est = plan.raw["estimate"]
    assert (est["engine_factor"], est["safety_factor"], est["setup_min"]) == (2.0, 1.5, 15)
    factor = {b.id: est.get("block_factor", {}).get(b.id, 2.0) for b in blocks}
    assert est["block_factor"] == {"small-awq-int4-tp1-short": 5.0, "mid-awq-int4-tp1-short": 5.0}   # D-19.9
    for s in ss:
        for b in s.blocks:
            assert s.estimates[b.id].total_s == pytest.approx(minutes[b.id] * 60 * factor[b.id] * 1.5, abs=0.1), b.id
    blocks_h = sum(e.total_s for s in ss for e in s.estimates.values()) / 3600
    assert blocks_h == pytest.approx(sum(minutes[b.id] * factor[b.id] for b in blocks) * 1.5 / 60, abs=0.01)
    assert base.setup_s == 15 * 60


def test_the_sessions_fit_the_cap_and_their_worst_case_fits_kaggles_9_hours():
    plan, _, blocks, ss, _ = _plan()
    assert sweep.over_cap(plan, ss) == []
    assert sorted(b.id for s in ss for b in s.blocks) == sorted(b.id for b in blocks)
    assert [s.estimate_h for s in ss[:6]] == sorted(s.estimate_h for s in ss[:6])  # s1-s6 smallest first (D-19)
    assert [s.id for s in ss] == [f"s{i}" for i in range(1, len(ss) + 1)]
    for s in ss:
        assert s.estimate_h <= float(plan.raw["kaggle"]["session_cap_h"]), s.id
        assert sweep_notebook.worst_case_h(plan, s) < float(plan.raw["kaggle"]["session_max_h"]), s.id
    groups = {}
    for s in ss:
        for b in s.blocks:
            if b.group:
                groups.setdefault(b.group, set()).add(s.id)
    assert all(len(v) == 1 for v in groups.values())          # a comparison never splits across sessions


def test_the_session_list_is_what_the_run_state_quotes():
    plan, _, _, ss, _ = _plan()
    text = (ROOT / "specs" / "N4.1-sglang-comparison" / "RUN-STATE.md").read_text()
    for s in ss:
        worst = sweep_notebook.worst_case_h(plan, s)
        assert f"| {s.id} | {len(s.blocks)} | {s.estimate_h:.2f} | {worst:.2f} |" in text, s.id


def _repo_without_n41(tmp_path) -> Path:
    """A results tree as before any N4.1 session landed (N3.1's sessions, the start check), for the budget's arithmetic."""
    import shutil
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "results", repo / "results", ignore=shutil.ignore_patterns("n41-s[0-9]*", "n41-report"))
    return repo


def test_the_budget_check_counts_landed_n41_hours_against_od11(tmp_path, capsys):
    _, _, _, ss, _ = _plan()
    clean = _repo_without_n41(tmp_path)
    assert cli.main(["sweep", "budget", "--plan", "n41", "--session", ss[0].id, "--repo-root", str(clean)]) == 0
    out = capsys.readouterr().out
    assert "0.00 h landed (none)" in out and "of 20.07 h (OD-11)" in out and "kaggle quota" in out
    assert f"estimate {ss[0].estimate_h:.2f} h (safety included), expected {ss[0].estimate_h / 1.5:.2f} h" in out
    assert "expected 2.35 h" not in out                     # the with-safety estimate is never called expected
    (tmp_path / "results" / f"n41-{ss[0].id}").mkdir(parents=True)
    (tmp_path / "results" / f"n41-{ss[0].id}" / "session.json").write_text(json.dumps({"session_hours": 19.9}))
    import shutil
    shutil.copytree(ROOT / "results", tmp_path / "results", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("n41-*"))
    assert cli.main(["sweep", "budget", "--plan", "n41", "--session", ss[1].id, "--repo-root", str(tmp_path)]) == 1
    assert "STOP: ask the owner" in capsys.readouterr().out


def test_the_landed_s1_counts_its_hours_and_cannot_run_again(capsys):
    hours = json.loads((ROOT / "results" / "n41-s1" / "session.json").read_text())["session_hours"]
    assert cli.main(["sweep", "budget", "--plan", "n41", "--session", "s1", "--repo-root", str(ROOT)]) == 1
    out = capsys.readouterr().out
    landed = sorted(p.parent.name[4:] for p in (ROOT / "results").glob("n41-s*/session.json"))
    total = sum(json.loads((ROOT / "results" / f"n41-{s}" / "session.json").read_text())["session_hours"] for s in landed)
    assert "s1" in landed and hours > 0
    assert f"{total:.2f} h landed ({', '.join(landed)})" in out and "s1 has already landed" in out
    assert cli.main(["sweep", "budget", "--plan", "n41", "--session", "s3", "--running", "s1",
                     "--repo-root", str(ROOT)]) == 1
    assert "--running s1 has already landed" in capsys.readouterr().out


def test_a_session_started_while_another_runs_counts_the_others_worst_case(tmp_path, capsys):
    """Two sessions at once: the 20.07 h check adds each running, unlanded session's worst case (review minor)."""
    plan, _, _, ss, _ = _plan()
    worst = {s.id: sweep_notebook.worst_case_h(plan, s) for s in ss}
    ROOT_ = _repo_without_n41(tmp_path)
    assert cli.main(["sweep", "budget", "--plan", "n41", "--session", ss[1].id, "--running", ss[0].id,
                     "--repo-root", str(ROOT_)]) == 0
    out = capsys.readouterr().out
    assert f"running {ss[0].id} worst case {worst[ss[0].id]:.2f} h" in out
    assert f"total {worst[ss[0].id] + worst[ss[1].id]:.2f} h of 20.07 h" in out
    many = [s.id for s in ss[1:5]]
    assert cli.main(["sweep", "budget", "--plan", "n41", "--session", ss[0].id, "--running", ",".join(many),
                     "--repo-root", str(ROOT_)]) == 1        # four running worst cases pass 20.07 h with s1's
    assert "STOP: ask the owner" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="is not one of"):
        cli.main(["sweep", "budget", "--plan", "n41", "--session", ss[0].id, "--running", "s99",
                  "--repo-root", str(ROOT_)])


# ---------------------------------------------------------------- prereg amendment 3

def test_amendment_3_is_in_the_prereg_and_says_exactly_what_the_plan_says():
    plan = sweep.load_plan("n41")
    slots = amendment_slots(PREREG, N41_AMENDMENT)
    assert slots == sweep.prereg_slots(plan, plan.decisions(proposal=False))
    assert list(slots) == list(N41_SLOTS) and "OWNER TO SET" not in PREREG
    assert not (ROOT / "docs" / "prereg-n41-draft.md").exists()          # the draft is gone, as N3.1's was
    assert sweep.prereg_drift(plan, slots) == []


def test_the_n41_plan_pins_the_prereg_through_amendment_3_and_the_n31_plan_through_amendment_2():
    # Each plan pins the prereg through its own amendment (D-19.3): an amendment appended later (N5.1's amendment 4)
    # changes neither pin.
    whole = (ROOT / "docs" / "prereg.md").read_bytes()
    full = prereg_through(PREREG, N41_AMENDMENT).encode()
    assert sweep.load_plan("n41").raw["prereg_sha256"] == hashlib.sha256(full).hexdigest()
    two = prereg_through(PREREG, N31_AMENDMENT).encode()
    assert sweep.load_plan("n31").raw["prereg_sha256"] == hashlib.sha256(two).hexdigest()
    assert full.startswith(two) and full[len(two):].startswith(b"\n" + N41_AMENDMENT.encode())
    assert whole.startswith(full) and (whole == full or whole[len(full):].startswith(b"\n## Amendment "))


def test_prereg_through_cuts_at_the_next_amendment_only():
    text = "# P\n\n## Amendment 2: a\n\n- **x**: 1\n\n## Amendment 3: b\n\n- **y**: 2\n"
    assert prereg_through(text, "## Amendment 2: a") == "# P\n\n## Amendment 2: a\n\n- **x**: 1\n"
    assert prereg_through(text, "## Amendment 3: b") == text
    with pytest.raises(ValueError, match="no '## Amendment 9"):
        prereg_through(text, "## Amendment 9: z")


def test_the_prereg_command_prints_amendment_3_for_the_n41_plan(capsys):
    assert cli.main(["sweep", "prereg", "--plan", "n41"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(N41_AMENDMENT + "\n") and amendment_slots(out, N41_AMENDMENT) == amendment_slots(
        PREREG, N41_AMENDMENT)


def test_the_speculative_slot_records_what_the_start_check_resolved():
    slot = amendment_slots(PREREG, N41_AMENDMENT)["Speculative decoding"]
    assert "NGRAM" in slot and "STANDALONE" in slot and "start check" in slot
    s2 = ROOT / "results" / "n41-start-check" / "s2"
    for sid, want in (("mid-fp16-tp1-ngram", ("'speculative_num_steps': 1", "'speculative_eagle_topk': 10",
                                              "'speculative_num_draft_tokens': 12")),
                      ("mid-fp16-tp1-standalone", ("'speculative_num_steps': 3", "'speculative_eagle_topk': 1",
                                                   "'speculative_num_draft_tokens': 4"))):
        log = (s2 / sid / "engine.log").read_text(errors="replace")
        assert all(w in log for w in want), sid
    assert "12 draft tokens" in slot and "4 draft tokens" in slot


S2 = ROOT / "results" / "n41-start-check" / "s2"


def _s2_log(sid: str) -> str:
    return (S2 / sid / "engine.log").read_text(errors="replace")


def test_the_resolved_speculative_settings_are_what_the_start_check_logged():
    """server.SGLANG_SPEC_RESOLVED (what landing enforces and amendment 3 states) is what s2's engines resolved."""
    for method, sid in (("NGRAM", "mid-fp16-tp1-ngram"), ("STANDALONE", "mid-fp16-tp1-standalone")):
        log = _s2_log(sid)
        for key, value in server.SGLANG_SPEC_RESOLVED[method].items():
            assert f"'{key}': {value!r}" in log, (sid, key)
    assert server.SGLANG_SPEC_RESOLVED == {
        "NGRAM": {"speculative_num_steps": 1, "speculative_eagle_topk": 10, "speculative_num_draft_tokens": 12,
                  "max_running_requests": 48},
        "STANDALONE": {"speculative_num_steps": 3, "speculative_eagle_topk": 1, "speculative_num_draft_tokens": 4,
                       "max_running_requests": 48}}


def test_amendment_3_states_the_48_request_cap_of_the_speculative_blocks_and_its_effect_at_c64():
    """B1 of the v0.5.0 review: SGLang resets max running requests to 48 for speculative decoding; the other blocks
    resolve to 4096, and vLLM ran all 64. Amendment 3 says so, and what it does at concurrency 64."""
    for sid in ("mid-fp16-tp1-ngram", "mid-fp16-tp1-standalone"):
        assert "Max running requests is reset to 48 for speculative decoding" in _s2_log(sid), sid
    for sid in ("small-fp16-tp1", "small-awq-int4-tp1", "small-fp16-tp2", "small-fp16-tp1-radix-on"):
        assert "max_running_requests=4096" in _s2_log(sid), sid
    slot = amendment_slots(PREREG, N41_AMENDMENT)["Speculative decoding"]
    assert "at most 48 requests at once" in slot and "16 of the 64" in slot and "4096" in slot
    assert "vLLM 0.34 ran all 64" in slot


def test_amendment_3_states_the_engine_differences_the_comparison_carries():
    """S2 of the review: decode CUDA graphs (SGLang 1-8 on the T4, vLLM up to 512), AWQ kernels (dequantize against
    Marlin), and STANDALONE's 3 drafted tokens per step against vLLM's 4, each from the logs or the plans."""
    for sid in ("small-fp16-tp1", "small-awq-int4-tp1", "small-fp16-tp2", "small-fp16-tp1-radix-on"):
        assert "'decode': {'backend': 'full', 'max_bs': 8, 'bs': [1, 2, 4, 8]" in _s2_log(sid), sid
    for sid in ("mid-fp16-tp1-ngram", "mid-fp16-tp1-standalone"):
        assert "'decode': {'backend': 'full', 'max_bs': 8, 'bs': [1, 2, 3, 4, 5, 6, 7, 8]" in _s2_log(sid), sid
    n31_awq = "\n".join(p.read_text(errors="replace") for p in (ROOT / "results" / "n31-s1").glob(
        "small-awq-int4-tp1-short/logs/*.log"))
    assert "'max_cudagraph_capture_size': 512" in n31_awq and "Using MarlinLinearKernel" in n31_awq
    n31_draft = next(m for m in sweep.load_plan("n31").decisions()["spec_decode"]["methods"]
                     if m["method"] == "draft_model")
    assert n31_draft["num_speculative_tokens"] == 4
    slots = amendment_slots(PREREG, N41_AMENDMENT)
    assert "decode CUDA graphs only for batch sizes 1 to 8" in slots["Engine version"]
    assert "up to 512" in slots["Engine version"] and "c16 and c64" in slots["Engine version"]
    assert "Marlin" in slots["Precisions"] and "results/n31-s1" in slots["Precisions"]
    assert "3 drafted tokens per step against vLLM's 4" in slots["Speculative decoding"]


# ---------------------------------------------------------------- the SGLang bench path of a planned block

def test_the_sglang_command_runs_ngram_and_standalone_as_the_check_did():
    small = sweep.load_plan("n41").models["qwen2.5-0.5b"]
    ng = server.engine_command(server.EngineSpec("sglang", "m", revision="a" * 40,
                                                 speculative_config={"method": "NGRAM"}))
    assert ng[ng.index("--speculative-algorithm") + 1] == "NGRAM" and "--speculative-draft-model-path" not in ng
    sa = server.engine_command(server.EngineSpec("sglang", "m", revision="a" * 40, speculative_config={
        "method": "STANDALONE", "model": small.id, "revision": small.revision}))
    assert sa[sa.index("--speculative-algorithm") + 1] == "STANDALONE"
    assert sa[sa.index("--speculative-draft-model-path") + 1] == small.id
    assert sa[sa.index("--speculative-draft-model-revision") + 1] == small.revision
    with pytest.raises(ValueError, match="not an SGLang speculative method"):
        server.engine_command(server.EngineSpec("sglang", "m", revision="a" * 40,
                                                speculative_config={"method": "ngram"}))


def _bench(block: sweep.Block, plan, tmp_path, *extra):
    s = next(s for s in _plan()[3] if block.id in s.estimates)
    argv = block.bench_argv(sweep=plan.sweep_id, deadline_s=sweep.block_deadline_s(plan, s.estimates[block.id]),
                            results=str(tmp_path / "r"))
    return cli.main(["bench", *argv, "--repo-root", str(ROOT), *extra])


class _Started(Exception):
    pass


def test_a_planned_sglang_block_passes_every_refusal_and_reaches_the_engine(tmp_path, monkeypatch):
    """Every guard passes for the committed plan, prereg and a block's exact argv; the stand-in stops at the engine."""
    plan, _, blocks, _, _ = _plan()

    def stop(self):
        raise _Started(self.command)

    monkeypatch.setattr(cli.EngineServer, "start", stop)
    for b in (blocks[0], next(x for x in blocks if x.spec_decode == "draft"), next(x for x in blocks if x.tp == 2)):
        with pytest.raises(_Started) as got:
            _bench(b, plan, tmp_path / b.id)
        cmd = got.value.args[0]
        assert cmd[1:3] == ["-m", "sglang.launch_server"] and cmd[cmd.index("--tp-size") + 1] == str(b.tp)


def test_a_bench_that_differs_from_its_sglang_block_is_refused(tmp_path):
    plan, _, blocks, _, _ = _plan()
    b = blocks[0]
    with pytest.raises(SystemExit, match="--requests is 5, block .* plans 64"):
        _bench(b, plan, tmp_path, "--requests", "5")
    argv = b.bench_argv(sweep="n41", deadline_s=60, results=str(tmp_path / "r"))
    argv[argv.index("--engine") + 1] = "vllm"
    with pytest.raises(SystemExit, match="plan n41 runs engine sglang"):
        cli.main(["bench", *argv, "--repo-root", str(ROOT)])
    assert not (tmp_path / "r").exists()


def test_a_measured_sglang_run_outside_a_planned_block_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="runs only as a planned block of the N4.1 sweep"):
        cli.main(["bench", "--engine", "sglang", "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--revision", "a" * 40,
                  "--cell", "short", "--results", str(tmp_path / "r"), "--repo-root", str(ROOT)])


def test_the_n31_plan_still_accepts_its_own_blocks_under_the_amended_prereg(tmp_path, monkeypatch):
    plan = sweep.load_plan("n31")
    _, blocks, ss, _ = sweep.plan_sessions(plan, ROOT, False)
    monkeypatch.setattr(cli.EngineServer, "start", lambda self: (_ for _ in ()).throw(_Started()))
    b, s = blocks[0], ss[0]
    argv = b.bench_argv(sweep="n31", deadline_s=sweep.block_deadline_s(plan, s.estimates[b.id]),
                        results=str(tmp_path / "r"))
    with pytest.raises(_Started):
        cli.main(["bench", *argv, "--repo-root", str(ROOT)])


@pytest.mark.parametrize("cfg, want", [
    ('{"method":"NGRAM","num_speculative_tokens":4}', "keys \\['num_speculative_tokens'\\] are not allowed for NGRAM"),
    ('{"method":"STANDALONE","model":"m"}', "pins the draft model"),
    ('{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}',
     "not a speculative method of sglang"),
])
def test_an_sglang_speculative_config_outside_the_plans_shape_is_refused(cfg, want, tmp_path):
    spec = "draft" if "STANDALONE" in cfg else "ngram"
    with pytest.raises(SystemExit, match=want):
        cli.main(["bench", "--engine", "sglang", "--model", "m", "--revision", "a" * 40, "--cell", "short",
                  "--spec-decode", spec, "--speculative-config", cfg, "--results", str(tmp_path / "r"),
                  "--repo-root", str(ROOT)])


# ---------------------------------------------------------------- the session notebooks

def test_the_committed_n41_notebooks_are_exactly_what_the_plan_renders(capsys):
    plan = sweep.load_plan("n41")
    files = sweep_notebook.render_all(plan, ROOT, False)
    folder = ROOT / sweep_notebook.notebook_dir(plan)
    assert folder == ROOT / "notebooks" / "kaggle" / "n41"
    for rel, text in files.items():
        assert (ROOT / rel).read_text() == text, rel
    import re
    assert sorted(p.name for p in folder.iterdir() if re.match(r"n41_s\d", p.name)) == sorted(p.name for p in files)
    assert cli.main(["sweep", "notebooks", "--plan", "n41", "--check", "--repo-root", str(ROOT)]) == 0
    assert cli.main(["sweep", "notebooks", "--plan", "n31", "--check", "--repo-root", str(ROOT)]) == 0
    assert "notebooks match the plan" in capsys.readouterr().out


def test_the_n41_check_ignores_the_start_check_notebook_and_flags_a_stray_session(tmp_path, capsys):
    import shutil
    shutil.copytree(ROOT / "notebooks", tmp_path / "notebooks")
    shutil.copytree(ROOT / "docs", tmp_path / "docs")
    shutil.copytree(ROOT / "results", tmp_path / "results")
    (tmp_path / "notebooks" / "kaggle" / "n41" / "n41_s99.ipynb").write_text("{}")
    assert cli.main(["sweep", "notebooks", "--plan", "n41", "--check", "--repo-root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "n41_s99.ipynb is not a session of the plan" in out and "n41_start_check" not in out


def _cells(sid):
    plan = sweep.load_plan("n41")
    return ses.cells((ROOT / sweep_notebook.notebook_path(sid, plan)).read_text())


def test_each_n41_notebook_installs_sglang_links_libcuda_and_pins_tag_and_prereg():
    _, _, _, ss, _ = _plan()
    full = hashlib.sha256(prereg_through(PREREG, N41_AMENDMENT).encode()).hexdigest()    # through amendment 3 (D-19.3)
    for s in ss:
        cs = _cells(s.id)
        ns: dict = {}
        exec(cs[0], ns)                                               # noqa: S102 - our own rendered notebook
        tag = sweep.session_tag(sweep.load_plan("n41"), s.id)
        assert (ns["TAG"], ns["PREREG_SHA256"], ns["ENGINE_SPEC"]) == (tag, full, "sglang==1.0.0")
        assert ns["LIBCUDA_DIR"].startswith("/tmp/")
        setup = ses.cell(cs, "git clone")
        assert "docs/prereg.md" in setup and "{PREREG_SHA256}" in setup
        assert '"{ENGINE_SPEC}" -e {REPO}' in setup and "--link-libcuda {LIBCUDA_DIR}" in setup
        assert "assert ibench.__version__ == '{IBENCH_VERSION}'" in setup and ns["IBENCH_VERSION"] == tag[1:]
        assert setup.index("uv pip install") < setup.index("--link-libcuda") < setup.index("os.environ.update(")
        assert "vllm" not in "\n".join(cs).lower().replace("vllm 0.34", "")
        assert not any("wheels.vllm.ai" in c or "VLLM_SPEC" in c for c in cs)   # no vLLM wheel picker
        assert any("CUDA Version" in c and "ENGINE_SPEC" in c for c in cs)     # the driver probe, for session.json


def test_each_n41_block_runs_its_planned_sglang_bench_command():
    plan, _, _, ss, _ = _plan()
    for s in ss:
        cs = _cells(s.id)
        ns: dict = {}
        exec(cs[0], ns)                                               # noqa: S102
        steps: list[tuple[str, str]] = []

        def run(step, cmd, cwd=None, steps=steps):
            steps.append((step, cmd))
        ns.update(run=run, REPO="/nonexistent", HF_HOME="/nonexistent")
        exec(ses.cell(cs, 'for i, b in enumerate(MANIFEST["blocks"])'), ns)  # noqa: S102
        benches = [c for st, c in steps if st.startswith("bench:")]
        assert len(benches) == len(s.blocks)
        for b, c in zip(s.blocks, benches, strict=True):
            words = shlex.split(c)
            assert words[0] == f"CUDA_VISIBLE_DEVICES={b.cuda_visible_devices}"
            argv = words[words.index("bench") + 1:]
            assert argv == b.bench_argv(sweep="n41", deadline_s=sweep.block_deadline_s(plan, s.estimates[b.id]),
                                        results=f"results/{b.id}")
            assert argv[argv.index("--engine") + 1] == "sglang"


def test_the_n41_session_record_names_sglang_and_the_libcuda_link():
    cs = _cells(_plan()[3][0].id)
    record = ses.cell(cs, '"provider": "kaggle"')
    assert '"sglang_spec": ENGINE_SPEC' in record and '"sglang": versions.get("sglang")' in record
    assert '"libcuda": LIBCUDA' in record
    assert 'f"{WORK}/n41_{SESSION}_results.zip"' in ses.cell(cs, 'run("package"')



# ---------------------------------------------------------------- the reopen after session s2 (D-19.9): s7 resized

PINNED_V050 = {"s1": ["mid-fp16-tp1-medium"], "s2": ["large-awq-int4-tp1-short", "large-awq-int4-tp2-short"],
               "s3": ["mid-fp16-tp1-short", "mid-fp16-tp1-short-sd-ngram", "mid-fp16-tp1-short-sd-draft"],
               "s4": ["mid-fp16-tp1-shared-system-prompt", "mid-fp16-tp1-shared-system-prompt-pc"],
               "s5": ["large-fp16-tp2-short"], "s6": ["mid-fp16-tp1-long"]}


def test_sessions_s1_to_s6_stay_as_tagged_in_v050_and_s7_is_split():
    _, _, _, ss, _ = _plan()
    got = {s.id: [b.id for b in s.blocks] for s in ss}
    assert {k: got[k] for k in PINNED_V050} == PINNED_V050
    assert got["s7"] == ["small-fp16-tp1-short", "small-fp16-tp1-medium", "small-fp16-tp1-long"]
    assert got["s8"] == ["small-awq-int4-tp1-short", "mid-awq-int4-tp1-short"]
    assert len(ss) == 8


# sha256 of each s1-s6 notebook and manifest as committed at tag v0.5.0 (14a43a9, `git show 14a43a9:<path>`), written
# out so the check needs no git history.
V050_SHA256 = {
    "notebooks/kaggle/n41/n41_s1.ipynb": "587da61200884c2a86403c2c0ad07e681c1fe7b5a5b0384a22f90e3e3891bd5e",
    "notebooks/kaggle/n41/n41_s1.manifest.json": "9b0284973b2fac17d72378acd183fa2ce897b1607ec53600da0459247dd376e6",
    "notebooks/kaggle/n41/n41_s2.ipynb": "bc9e45971aaae98e6120e2f6f312eddd58e07cd52ee99197333879c8478e5c36",
    "notebooks/kaggle/n41/n41_s2.manifest.json": "2ec56b82ca72c46261b5e8a5d401f47bb852cdd5e7911e34a963e879b4bcb18a",
    "notebooks/kaggle/n41/n41_s3.ipynb": "c63f3d5b71f530627a0c975d00acca1e09d17e65abb2c8aa2c466ccda769a46b",
    "notebooks/kaggle/n41/n41_s3.manifest.json": "1dc0cf31f84c3c2d647abd7c23e3bcb87dfaa8b9045e3c822431a0e46aa8dbb1",
    "notebooks/kaggle/n41/n41_s4.ipynb": "4f84ed7ed5e4aaacc26009bc8e1cee51825a8baf62074bcc7ea98b7dbea4cc4b",
    "notebooks/kaggle/n41/n41_s4.manifest.json": "9f9ddde627fcffd1250daa9f0fca94ea8ef6a6c1291d5c89726a4853df797554",
    "notebooks/kaggle/n41/n41_s5.ipynb": "71181bd7f4b932425b45e07ddfdc9d164c93c129144aa1a350327b6858712f16",
    "notebooks/kaggle/n41/n41_s5.manifest.json": "86dcfab34a15798309682d2797d2c5d4b9c4649016eb6a58ae667be4d149b273",
    "notebooks/kaggle/n41/n41_s6.ipynb": "54f870bb8768e596da84f4fd8354712d730ffcde03574c929482ac1c096c6183",
    "notebooks/kaggle/n41/n41_s6.manifest.json": "d930b5272c8e7b93b6c259f0bf5e3408e34471727b3341730abc1a05042066a5",
}


def test_the_v050_session_notebooks_render_byte_for_byte_as_committed_at_the_tag():
    """s1-s6 ran or run from tag v0.5.0 (14a43a9): resizing s7 must not change one byte of them, or landing s3-s6 would
    see another plan."""
    plan = sweep.load_plan("n41")
    files = sweep_notebook.render_all(plan, ROOT, False)
    for sid in PINNED_V050:
        for rel in (sweep_notebook.notebook_path(sid, plan), sweep_notebook.manifest_path(sid, plan)):
            assert hashlib.sha256(files[rel].encode()).hexdigest() == V050_SHA256[str(rel)], rel


# sha256 of the s7 and s8 notebooks and manifests as committed at tag v0.5.1 (02434cb, `git show v0.5.1:<path>`), written
# out so the check needs no git history (the v0.5.1 review): s7 and s8 run from that tag.
V051_SHA256 = {
    "notebooks/kaggle/n41/n41_s7.ipynb": "731cb931ecb600bf2fedf65392e9439bc3ba36d5d0b49c652c62d964fe41d277",
    "notebooks/kaggle/n41/n41_s7.manifest.json": "c03ecf7575e83d1900f1cccec75701601e10d5517667bd2dc7fef1c820d04979",
    "notebooks/kaggle/n41/n41_s8.ipynb": "9f1fa67d8c658bbdb91f37156efb029ef1bb436c050af81fa48c7327e189b629",
    "notebooks/kaggle/n41/n41_s8.manifest.json": "0ce6cbd2bf86c14c1cb20a3dd29f002c210da2e36c510d752b1c1044bd9d3dab",
}


def test_the_v051_session_notebooks_render_byte_for_byte_as_committed_at_the_tag():
    """s7 and s8 run from tag v0.5.1 (02434cb): no later commit may change one byte of what they render or of the
    committed copies, or landing them would see another plan."""
    plan = sweep.load_plan("n41")
    files = sweep_notebook.render_all(plan, ROOT, False)
    for sid in ("s7", "s8"):
        for rel in (sweep_notebook.notebook_path(sid, plan), sweep_notebook.manifest_path(sid, plan)):
            assert hashlib.sha256(files[rel].encode()).hexdigest() == V051_SHA256[str(rel)], rel
            assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == V051_SHA256[str(rel)], rel


def test_each_session_clones_its_own_tag_and_ibench_version():
    plan, _, _, ss, _ = _plan()
    for s in ss:
        want = "v0.5.0" if s.id in PINNED_V050 else "v0.5.1"
        assert sweep.session_tag(plan, s.id) == want
        man = sweep_notebook.manifest_for(plan, s, False)
        assert man["tag"] == want
        cs = _cells(s.id)
        ns: dict = {}
        exec(cs[0], ns)                                               # noqa: S102
        assert (ns["TAG"], ns["IBENCH_VERSION"]) == (want, want[1:]), s.id


def test_the_awq_factor_is_derived_from_session_s2():
    """The stopped 7B AWQ TP 1 block: engine start, four warm-up passes and two repeats took until r2's c1 started;
    one more repeat (r1's length) completes it, about 5.0x N3.1's vLLM minutes. TP 2 completed at 4.5x."""
    import datetime as dt
    tp1 = ROOT / "results" / "n41-s2" / "large-awq-int4-tp1-short"
    rec = json.loads(next((tp1 / "logs").glob("*.json")).read_text())
    runs = {(r["concurrency"], r["repeat"]): dt.datetime.fromisoformat(r["started_at"])
            for r in (json.loads(p.read_text()) for p in tp1.glob("raw/*/run.json"))}
    start = dt.datetime.fromisoformat(rec["started_at"])
    cycle = (runs[(1, 2)] - runs[(1, 1)]).total_seconds() / 60
    projected = (runs[(1, 2)] - start).total_seconds() / 60 + cycle
    vllm = n41.measured_block_minutes(ROOT)
    assert projected / vllm["large-awq-int4-tp1-short"] == pytest.approx(5.0, abs=0.05)
    tp2 = json.loads((ROOT / "results" / "n41-s2" / "session.json").read_text())["blocks"]["large-awq-int4-tp2-short"]
    assert sum(tp2["minutes"].values()) / vllm["large-awq-int4-tp2-short"] == pytest.approx(4.5, abs=0.05)


def test_a_pinned_session_list_must_hold_every_block_once():
    plan = sweep.load_plan("n41")
    raw = json.loads(json.dumps(plan.raw))
    raw["kaggle"]["sessions"][-1]["blocks"].pop()
    with pytest.raises(sweep.PlanError, match="pinned sessions miss"):
        sweep.plan_sessions(sweep.Plan(raw, plan.path, plan.models), ROOT, proposal=False)
    raw = json.loads(json.dumps(plan.raw))
    raw["kaggle"]["sessions"][-1]["blocks"].append("mid-fp16-tp1-medium")
    with pytest.raises(sweep.PlanError, match="more than once"):
        sweep.plan_sessions(sweep.Plan(raw, plan.path, plan.models), ROOT, proposal=False)


def test_landing_checks_each_session_against_its_own_tag():
    from ibench import sweep_land
    plan = sweep.load_plan("n41")
    assert sweep_land._expected_manifest(plan, ROOT, "s3")["tag"] == "v0.5.0"
    assert sweep_land._expected_manifest(plan, ROOT, "s8")["tag"] == "v0.5.1"
