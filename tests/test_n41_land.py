"""N4.1: `ibench land-sweep --plan n41` lands one SGLang session's zip into results/n41-<session>/ under N3.1's landing
rules, with SGLang's contract: its launch command, `sglang:sampling-defaults=openai`, the radix-cache flag, and the
`server_args=` line SGLang prints at start. The zip is made by the session notebook itself, run on the CPU against
the stand-ins (tests/n41_session.py); a refusal case edits one thing in a good zip. Every number is a stand-in."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import stat
import zipfile
from pathlib import Path

import pytest
import yaml

from ibench import cli, land, server, sweep, sweep_land, sweep_notebook
from ibench.prereg import N31_AMENDMENT, N41_AMENDMENT, N41_SLOTS, prereg_through

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sup = _load("n31_support", HERE / "n31_support.py")
ses = _load("n41_session", HERE / "n41_session.py")
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HF_HOME", "PATH", "IBENCH_TEST_PLAN",
            "IBENCH_TEST_FAIL_BLOCK", "LIBRARY_PATH", "FLASHINFER_EXTRA_LDFLAGS")


def _raw() -> dict:
    """The n41 plan with a small run shape and one session of lever blocks: TP 1 vs 2 (mid AWQ), radix cache off vs
    on, NGRAM and STANDALONE against speculative off. Estimates from N2.1's baseline (these blocks were not all
    measured in N3.1); everything else is the committed plan's."""
    raw = yaml.safe_load((ROOT / "src" / "ibench" / "sweeps" / "n41.yaml").read_text())
    dec = copy.deepcopy(raw["owner"])
    dec.update(concurrency=[1], repeats=1, precisions=[], tp_comparison={"model": "mid", "precision": "awq-int4"},
               cells={"grid": ["short"], "extra": [], "extra_precision": "fp16", "extra_roles": []})
    raw["owner"] = dec
    raw["run_shape"].update(requests=2, warmup=1)
    for key in ("measured_from", "engine_factor", "setup_min", "block_factor"):
        raw["estimate"].pop(key, None)
    raw["kaggle"].pop("sessions", None)                 # the committed plan's pinned sessions name its own blocks
    raw["estimate"]["baseline"] = str(ROOT / raw["estimate"]["baseline"])
    raw["kaggle"]["session_cap_h"] = 9.0
    return raw


def _prereg(raw: dict, tmp: Path) -> bytes:
    path = tmp / "slots-plan.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    plan = sweep.load_plan(path)
    slots = sweep.prereg_slots(plan, raw["owner"])
    text = prereg_through((ROOT / "docs" / "prereg.md").read_text(), N31_AMENDMENT)
    return (text + "\n" + "\n".join([N41_AMENDMENT, ""] + [f"- **{k}**: {slots[k]}" for k in N41_SLOTS]) + "\n").encode()


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("n41good")
    mp = pytest.MonkeyPatch()
    for name in ENV_KEYS:
        mp.setenv(name, os.environ.get(name, "unset-by-test"))
    try:
        raw = _raw()
        prereg = _prereg(raw, tmp)
        raw["prereg_sha256"] = hashlib.sha256(prereg).hexdigest()
        path = tmp / "plan.yaml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False))
        plan = sweep.load_plan(path)
        _, _, ss, _ = sweep.plan_sessions(plan, ROOT, False)
        assert len(ss) == 1
        origin, sha = ses.origin(tmp, prereg, plan.tag)
        nb, man = sweep_notebook.render(plan, ss[0], False)
        z, ns = ses.run_session(tmp, nb, path, origin)
        with zipfile.ZipFile(z) as zf:
            entries = {i.filename: zf.read(i) for i in zf.infolist() if not i.is_dir()}
    finally:
        mp.undo()
    return {"zip": z, "entries": entries, "plan": plan, "session": ss[0], "origin": origin, "sha": sha,
            "manifest": json.loads(man), "ns": ns}


def _write_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            zf.writestr(info, data, zipfile.ZIP_DEFLATED)
    return path


def _land(good, tmp: Path, edit=None, **kw):
    entries = dict(good["entries"])
    if edit:
        edit(entries)
    z = _write_zip(tmp / "edited.zip", entries)
    repo = tmp / "land-repo"
    ses.base.subprocess.run(["git", "clone", "-q", str(good["origin"]), str(repo)], check=True)
    return sweep_land.land_sweep(z, repo, good["session"].id, plan=good["plan"], **kw), repo


def _json_edit(entries, name, fn):
    obj = json.loads(entries[name])
    fn(obj)
    entries[name] = json.dumps(obj, indent=2).encode()


def _by(good, pred) -> str:
    return next(b["id"] for b in good["manifest"]["blocks"] if pred(b))


def _log(entries, block):
    return next(n for n in entries if n.startswith(f"results/{block}/logs/") and n.endswith(".log"))


def _record(entries, block):
    return next(n for n in entries if n.startswith(f"results/{block}/logs/") and n.endswith(".json"))


def _runs(entries, block):
    return [n for n in entries if n.startswith(f"results/{block}/raw/") and n.endswith("/run.json")]


# ---------------------------------------------------------------- a good session lands

def test_a_good_sglang_session_lands_every_block_into_its_n41_session_folder(good, tmp_path):
    res, repo = _land(good, tmp_path)
    assert res.problems == [] and res.landed and not res.partial, sweep_land.render(res)
    dest = repo / "results" / f"n41-{good['session'].id}"
    assert res.dest == f"results/n41-{good['session'].id}" and dest.is_dir()
    assert set(res.blocks) == {b.id for b in good["session"].blocks} and set(res.blocks.values()) == {"landed"}
    assert "N4.1 sweep session" in res.log_row and "sglang 1.0.0-standin" in res.log_row
    assert "N4.1: session" in sweep_land.render(res)
    run = json.loads(next((dest / good["session"].blocks[0].id / "raw").glob("*/run.json")).read_text())
    assert (run["engine"], run["generation_config"]) == ("sglang", "sglang:sampling-defaults=openai")


def test_the_good_session_has_every_lever_and_its_session_record_names_sglang(good):
    blocks = {b["id"]: b for b in good["manifest"]["blocks"]}
    assert {b["tp"] for b in blocks.values()} == {1, 2} and any(b["prefix_cache"] for b in blocks.values())
    assert {b["spec_decode"] for b in blocks.values()} == {"off", "ngram", "draft"}
    s = json.loads(good["entries"]["results/session.json"])
    assert s["sglang"] == "1.0.0-standin" and s["sglang_spec"] == "sglang==1.0.0" and "vllm" not in s
    assert s["libcuda"]["found"].endswith("libcuda.so.1")


def test_the_cli_lands_an_n41_session(good, tmp_path, capsys):
    repo = tmp_path / "cli-repo"
    ses.base.subprocess.run(["git", "clone", "-q", str(good["origin"]), str(repo)], check=True)
    assert cli.main(["land-sweep", str(good["zip"]), "--session", good["session"].id, "--plan",
                     str(good["plan"].path), "--repo-root", str(repo)]) == 0
    assert (repo / "results" / f"n41-{good['session'].id}").is_dir()


# ---------------------------------------------------------------- SGLang's contract, one edit at a time

@pytest.mark.parametrize("old, new, want", [
    ("'disable_radix_cache': True", "'disable_radix_cache': False", "the engine log shows disable_radix_cache=False"),
    ("'attention_backend': 'triton'", "'attention_backend': 'flashinfer'", "never shows attention_backend 'triton'"),
    ("'sampling_defaults': 'openai'", "'sampling_defaults': 'model'", "never shows sampling_defaults 'openai'"),
    ("'tp_size': 1", "'tp_size': 3", "never shows tp_size 1"),
    ("'dtype': 'float16'", "'dtype': 'bfloat16'", "never shows dtype 'float16'"),
    ("'speculative_algorithm': None", "'speculative_algorithm': 'NGRAM'", "never shows speculative_algorithm None"),
    ("'context_length': 4096", "'context_length': 2048", "never shows context_length 4096"),
    ("'mem_fraction_static': 0.85", "'mem_fraction_static': 0.9", "never shows mem_fraction_static 0.85"),
    ("'revision': '", "'revision': 'main', 'x': '", "never shows revision"),
    ("server_args={", "server_args_moved={", "the engine log has no SGLang server_args line"),
    ("'disable_radix_cache': True, ", "", "never shows disable_radix_cache True"),
])
def test_the_sglang_engine_log_must_show_the_blocks_config(good, tmp_path, old, new, want):
    bid = _by(good, lambda b: b["tp"] == 1 and not b["prefix_cache"] and b["spec_decode"] == "off"
              and b["precision"] == "fp16")

    def edit(e):
        name = _log(e, bid)
        assert old.encode() in e[name]
        e[name] = e[name].replace(old.encode(), new.encode())
    res, _ = _land(good, tmp_path, edit)
    assert any(want in p for p in res.problems), res.problems


def test_the_awq_block_must_log_sglangs_awq_and_the_draft_block_its_draft(good, tmp_path):
    awq = _by(good, lambda b: b["precision"] == "awq-int4" and b["tp"] == 1)
    res, _ = _land(good, tmp_path, lambda e: e.update({_log(e, awq): e[_log(e, awq)].replace(
        b"'quantization': 'awq'", b"'quantization': None")}))
    assert any("never shows quantization 'awq'" in p for p in res.problems), res.problems
    sd = _by(good, lambda b: b["spec_decode"] == "draft")
    (tmp_path / "2").mkdir()
    res2, _ = _land(good, tmp_path / "2", lambda e: e.update({_log(e, sd): e[_log(e, sd)].replace(
        b"'speculative_algorithm': 'STANDALONE'", b"'speculative_algorithm': 'NGRAM'")}))
    assert any("never shows speculative_algorithm 'STANDALONE'" in p for p in res2.problems), res2.problems


@pytest.mark.parametrize("drop, want", [
    ("--attention-backend", "lacks --attention-backend triton"),
    ("--sampling-defaults", "lacks --sampling-defaults openai"),
    ("--disable-radix-cache", "lacks --disable-radix-cache"),
    ("--context-length", "lacks --context-length"),
])
def test_the_bench_record_must_carry_the_sglang_blocks_flags(good, tmp_path, drop, want):
    bid = _by(good, lambda b: b["tp"] == 1 and not b["prefix_cache"] and b["spec_decode"] == "off"
              and b["precision"] == "fp16")

    def edit(e):
        def fn(rec):
            i = rec["engine_command"].index(drop)
            del rec["engine_command"][i:i + (1 if drop == "--disable-radix-cache" else 2)]
        _json_edit(e, _record(e, bid), fn)
    res, _ = _land(good, tmp_path, edit)
    assert any(want in p for p in res.problems), res.problems


def test_a_radix_on_block_that_disables_the_cache_is_refused(good, tmp_path):
    bid = _by(good, lambda b: b["prefix_cache"])
    res, _ = _land(good, tmp_path, lambda e: _json_edit(e, _record(e, bid), lambda r: r["engine_command"].append(
        "--disable-radix-cache")))
    assert any("turns the radix cache off" in p for p in res.problems), res.problems


@pytest.mark.parametrize("key, value, want", [
    ("generation_config", "vllm", "'sglang:sampling-defaults=openai'"),
    ("prefix_cache_flag", "--no-enable-prefix-caching", "'--disable-radix-cache'"),
    ("engine", "vllm", "engine"),
])
def test_each_sglang_run_field_is_checked(good, tmp_path, key, value, want):
    bid = _by(good, lambda b: not b["prefix_cache"] and b["spec_decode"] == "off" and b["tp"] == 1
              and b["precision"] == "fp16")

    def edit(e):
        for n in _runs(e, bid):
            _json_edit(e, n, lambda r: r.update({key: value}))
    res, _ = _land(good, tmp_path, edit)
    assert any(key in p and want in p for p in res.problems), res.problems


@pytest.mark.parametrize("key", ["sglang_spec", "sglang"])
def test_a_missing_sglang_session_field_is_refused(good, tmp_path, key):
    res, _ = _land(good, tmp_path, lambda e: _json_edit(e, "results/session.json", lambda s: s.pop(key)))
    assert any(f"session.json: field {key} is missing" in p for p in res.problems), res.problems


def test_the_sglang_contract_pairs_and_quantisation_names():
    plan = sweep.load_plan("n41")
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, False)
    awq = next(b for s in ss for b in sweep_notebook.manifest_for(plan, s, False)["blocks"]
               if b["precision"] == "awq-int4")
    c = sweep_land.contract_for(awq, plan.tag, "0" * 40, 5.0, plan)
    assert c.engine == "sglang" and c.quantization == "awq" and c.label.startswith("N4.1 ")
    pairs = c.command_pairs()
    assert ("--attention-backend", "triton") in pairs and ("--sampling-defaults", "openai") in pairs
    assert ("--quantization", "awq") in pairs and ("--tp-size", str(awq["tp"])) in pairs
    assert land.Contract().engine == "vllm" and ("--generation-config", "vllm") in land.Contract().command_pairs()
    assert server.SGLANG_PRECISION_ARGS["awq-int4"][1] == c.quantization


# ---------------------------------------------------------------- after the v0.5.0 review: the speculative settings
# amendment 3 states are enforced at landing (S1), one edit each; the saved folder holds only the zip.

@pytest.mark.parametrize("method, old, new, want", [
    ("ngram", "'speculative_num_steps': 1", "'speculative_num_steps': 2", "never shows speculative_num_steps 1"),
    ("ngram", "'speculative_eagle_topk': 10", "'speculative_eagle_topk': 8", "never shows speculative_eagle_topk 10"),
    ("ngram", "'speculative_num_draft_tokens': 12", "'speculative_num_draft_tokens': 8",
     "never shows speculative_num_draft_tokens 12"),
    ("ngram", "'max_running_requests': 48", "'max_running_requests': 64", "never shows max_running_requests 48"),
    ("draft", "'speculative_num_steps': 3", "'speculative_num_steps': 4", "never shows speculative_num_steps 3"),
    ("draft", "'speculative_eagle_topk': 1", "'speculative_eagle_topk': 2", "never shows speculative_eagle_topk 1"),
    ("draft", "'speculative_num_draft_tokens': 4", "'speculative_num_draft_tokens': 5",
     "never shows speculative_num_draft_tokens 4"),
    ("draft", "'max_running_requests': 48", "'max_running_requests': None", "never shows max_running_requests 48"),
    ("off", "'max_running_requests': None", "'max_running_requests': 48", "never shows max_running_requests None"),
])
def test_the_speculative_settings_amendment_3_states_are_enforced_at_landing(good, tmp_path, method, old, new, want):
    bid = _by(good, lambda b: b["spec_decode"] == method and b["cell"] == "short" and b["precision"] == "fp16"
              and b["tp"] == 1)

    def edit(e):
        name = _log(e, bid)
        assert old.encode() in e[name], (bid, old)
        e[name] = e[name].replace(old.encode(), new.encode())
    res, _ = _land(good, tmp_path, edit)
    assert any(want in p for p in res.problems), res.problems


def test_an_n41_session_leaves_only_its_zip_in_the_saved_folder(good):
    assert ses.saved_output(good["ns"]) == [f"n41_{good['session'].id}_results.zip"]


def test_the_draft_block_must_log_its_draft_model_and_revision(good, tmp_path):
    sd = _by(good, lambda b: b["spec_decode"] == "draft")
    res, _ = _land(good, tmp_path, lambda e: e.update({_log(e, sd): e[_log(e, sd)].replace(
        b"'speculative_draft_model_path': 'Qwen/Qwen2.5-0.5B-Instruct'", b"'speculative_draft_model_path': None")}))
    assert any("never shows speculative_draft_model_path" in p for p in res.problems), res.problems
    (tmp_path / "2").mkdir()
    res2, _ = _land(good, tmp_path / "2", lambda e: e.update({_log(e, sd): e[_log(e, sd)].replace(
        b"'speculative_draft_model_revision': '", b"'speculative_draft_model_revision': 'main', 'y': '")}))
    assert any("never shows speculative_draft_model_revision" in p for p in res2.problems), res2.problems


@pytest.mark.parametrize("add, want", [
    (["--speculative-algorithm", "NGRAM"], "turns speculative decoding on"),
    (["--quantization", "awq"], "sets --quantization for an FP16 run"),
])
def test_an_sglang_command_with_a_flag_the_block_does_not_plan_is_refused(good, tmp_path, add, want):
    bid = _by(good, lambda b: b["tp"] == 1 and not b["prefix_cache"] and b["spec_decode"] == "off"
              and b["precision"] == "fp16")
    res, _ = _land(good, tmp_path, lambda e: _json_edit(e, _record(e, bid), lambda r: r["engine_command"].extend(add)))
    assert any(want in p for p in res.problems), res.problems


def test_a_pinned_session_lands_against_its_own_tag_not_the_plans(good, tmp_path):
    """D-19.9: s1-s6 run from v0.5.0 while the plan's tag moves on; landing resolves each session's own tag."""
    raw = json.loads(json.dumps(good["plan"].raw))
    raw["kaggle"]["sessions"] = [{"id": good["session"].id, "tag": raw["tag"],
                                  "blocks": [b.id for b in good["session"].blocks]}]
    raw["tag"] = "v9.9.9"                                         # the plan's newer tag; not in the origin repo
    path = tmp_path / "pinned.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    plan = sweep.load_plan(path)
    assert sweep.session_tag(plan, good["session"].id) == good["plan"].tag != plan.tag
    repo = tmp_path / "land-repo"
    ses.base.subprocess.run(["git", "clone", "-q", str(good["origin"]), str(repo)], check=True)
    res = sweep_land.land_sweep(good["zip"], repo, good["session"].id, plan=plan)
    assert res.problems == [] and res.landed, sweep_land.render(res)
