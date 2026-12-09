"""N3.1: `ibench land-sweep` lands one session's zip into results/n31-<session>/, block by block, under `ibench land`'s
rules, or says every reason it cannot. The zips are made by the session notebook itself, run on the CPU against the
stand-ins (tests/n31_session.py); a refusal case edits one thing in a good zip. Every number in them is a stand-in."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import zipfile
from pathlib import Path

import pytest

from ibench import cli, sweep, sweep_land, sweep_notebook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sup = _load("n31_support", HERE / "n31_support.py")
ses = _load("n31_session", HERE / "n31_session.py")
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HF_HOME", "PATH", "IBENCH_TEST_PLAN",
            "IBENCH_TEST_FAIL_BLOCK", "IBENCH_TEST_STOP_BLOCK")


def _session_run(tmp: Path, env: dict[str, str] | None = None, key: str = "good"):
    """A filled plan whose one session holds only the lever blocks (TP 1 vs 2 on a quantised model, prefix cache on
    vs off, speculative ngram and draft), run by its notebook. Returns what the tests need.

    harness/mutate_n31.py sets IBENCH_N31_SESSION_CACHE for breaks of the landing and report code only: the session
    is then run once and reused, since the code that makes the zip is not the code under test."""
    cache = os.environ.get("IBENCH_N31_SESSION_CACHE")
    if cache:
        tmp = Path(cache) / key
        if (tmp / "done").is_file():
            return _loaded(tmp)
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
    mp = pytest.MonkeyPatch()
    for name in ENV_KEYS:
        mp.setenv(name, os.environ.get(name, "unset-by-test"))
    try:
        raw = sup.filled_raw(precisions=[], tp_comparison={"model": "mid", "precision": "awq-int4"},
                             cells={"grid": ["short"], "extra": [], "extra_precision": "fp16", "extra_roles": []})
        prereg = sup.prereg_text(raw).encode()
        raw["prereg_sha256"] = hashlib.sha256(prereg).hexdigest()
        raw["kaggle"]["session_cap_h"] = 9.0
        path = sup.write_plan(tmp, raw)
        plan = sweep.load_plan(path)
        _, _, ss, _ = sweep.plan_sessions(plan, ROOT, False)
        assert len(ss) == 1
        origin, _ = ses.origin(tmp, prereg, plan.tag)
        nb, man = sweep_notebook.render(plan, ss[0], False)
        (tmp / "manifest.json").write_text(man)
        z, _ = ses.run_session(tmp, nb, path, origin, env=env)
    finally:
        mp.undo()
    (tmp / "done").write_text(str(z))
    return _loaded(tmp)


def _loaded(tmp: Path) -> dict:
    z = Path((tmp / "done").read_text())
    plan = sweep.load_plan(tmp / "plan.yaml")
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, False)
    with zipfile.ZipFile(z) as zf:
        entries = {i.filename: zf.read(i) for i in zf.infolist() if not i.is_dir()}
    origin = tmp / "origin"
    return {"zip": z, "entries": entries, "plan": plan, "raw": plan.raw, "session": ss[0], "origin": origin,
            "sha": ses.git(origin, "rev-parse", "HEAD").strip(), "manifest": json.loads((tmp / "manifest.json").read_text()),
            "path": tmp / "plan.yaml"}


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return _session_run(tmp_path_factory.mktemp("good"))


def _by(good, pred) -> str:
    return next(b["id"] for b in good["manifest"]["blocks"] if pred(b))


def _write_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.external_attr = (stat.S_IFREG | 0o644) << 16       # a regular file, as zip -r writes one
            zf.writestr(info, data, zipfile.ZIP_DEFLATED)
    return path


def _clone_origin(good, tmp: Path) -> Path:
    """A fresh checkout to land into: the tag and the prereg, nothing landed yet."""
    dest = tmp / "land-repo"
    ses.subprocess.run(["git", "clone", "-q", str(good["origin"]), str(dest)], check=True)
    return dest


def _land(good, tmp: Path, edit=None, repo: Path | None = None, session_id: str | None = None, **kw):
    entries = dict(good["entries"])
    if edit:
        edit(entries)
    z = _write_zip(tmp / "edited.zip", entries)
    repo = repo or _clone_origin(good, tmp)
    return sweep_land.land_sweep(z, repo, session_id or good["session"].id, plan=good["plan"], **kw), repo


def _json_edit(entries, name, fn):
    obj = json.loads(entries[name])
    fn(obj)
    entries[name] = json.dumps(obj, indent=2).encode()


def _run_jsons(entries, block):
    return [n for n in entries if n.startswith(f"results/{block}/raw/") and n.endswith("/run.json")]


# ---------------------------------------------------------------- a good session lands, labelled, and only once

def test_a_good_session_lands_every_block_into_its_own_session_folder(good, tmp_path):
    res, repo = _land(good, tmp_path)
    assert res.problems == [] and res.landed and not res.partial, sweep_land.render(res)
    assert res.warnings == []
    dest = repo / "results" / f"n31-{good['session'].id}"
    assert set(res.blocks.values()) == {"landed"} and list(res.blocks) == [b.id for b in good["session"].blocks]
    for name, data in good["entries"].items():
        assert (dest / name[len("results/"):]).read_bytes() == data, name
    assert not (dest / "partial.json").exists()
    planned = sum(b.runs for b in good["session"].blocks)
    assert len(res.run_ids) == planned and len(res.warmup_run_ids) == sum(b.warmup_runs for b in good["session"].blocks)
    out = sweep_land.render(res)
    assert out.startswith(f"PASS: session {good['session'].id}") and "this tool does not edit the log" in out
    assert re.search(r"\| Kaggle \(free tier\) \| Tesla T4 x2 on the host, TP=1 and TP=2 blocks \|", res.log_row)


def test_the_good_session_covers_every_lever_the_land_rules_check(good):
    blocks = good["manifest"]["blocks"]
    assert {b["tp"] for b in blocks} == {1, 2}
    assert {b["prefix_cache"] for b in blocks} == {True, False}
    assert {b["spec_decode"] for b in blocks} == {"off", "ngram", "draft"}
    assert {b["precision"] for b in blocks} == {"fp16", "awq-int4"}


def test_check_only_copies_nothing(good, tmp_path):
    res, repo = _land(good, tmp_path, apply=False)
    assert res.problems == [] and res.checked_only and not res.landed
    assert not (repo / "results").exists()
    assert "would land" in sweep_land.render(res)


def test_a_session_already_landed_is_never_overwritten(good, tmp_path):
    res, repo = _land(good, tmp_path)
    assert res.landed
    again = sweep_land.land_sweep(tmp_path / "edited.zip", repo, good["session"].id, plan=good["plan"])
    assert not again.landed
    assert any("already exists" in p for p in again.problems)
    assert any("is not empty" in p for p in again.problems)


def test_the_cli_lands_and_returns_nonzero_on_a_refusal(good, tmp_path, capsys, monkeypatch):
    repo = _clone_origin(good, tmp_path)
    args = ["land-sweep", str(good["zip"]), "--session", good["session"].id, "--plan", str(good["path"]),
            "--repo-root", str(repo), "--check-only"]
    assert cli.main(args) == 0
    assert "would land" in capsys.readouterr().out
    assert cli.main([*args[:3], "s99", *args[4:]]) == 1
    assert "'s99' is not in plan" in capsys.readouterr().out


# ---------------------------------------------------------------- refusals: the plan and the session

def test_a_plan_with_open_owner_decisions_cannot_land(good, tmp_path):
    raw = sweep.load_plan("n31").raw
    (tmp_path / "p").mkdir()
    open_plan = sweep.load_plan(sup.write_plan(tmp_path / "p", dict(raw, owner={**raw["owner"], "models": "OWNER TO SET"})))
    res = sweep_land.land_sweep(good["zip"], _clone_origin(good, tmp_path), good["session"].id, plan=open_plan)
    assert len(res.problems) == 1 and res.problems[0].startswith("the plan cannot land a session: ")
    assert "OD-1 models" in res.problems[0]


def test_a_tag_that_moved_is_refused(good, tmp_path):
    res, _ = _land(good, tmp_path, sha="0" * 40)
    assert any("the tag moved" in p for p in res.problems)


@pytest.mark.parametrize(("key", "value", "want"), [
    ("tag", "v0.2.2", "session.json: tag is 'v0.2.2'"),
    ("commit", "0" * 40, "session.json: commit is"),
    ("prereg_sha256", "0" * 64, "session.json: prereg_sha256 is"),
    ("cuda_device_order", "FASTEST_FIRST", "session.json: cuda_device_order is 'FASTEST_FIRST'"),
    ("sweep_id", "n99", "session.json: sweep_id is 'n99'"),
    ("session_id", "s99", "session.json: session_id is 's99'"),
    ("provider", "colab", "session.json: provider is 'colab'"),
    ("started_at", "yesterday", "is not YYYY-MM-DDTHH:MM:SSZ"),
    ("session_hours", -1, "session_hours must be a finite number >= 0"),
    ("gpus", ["Tesla T4, x, 15360 MiB"], "fewer than two T4s"),
])
def test_each_session_record_field_is_checked(good, tmp_path, key, value, want):
    res, _ = _land(good, tmp_path, lambda e: _json_edit(e, "results/session.json", lambda s: s.update({key: value})))
    assert any(want in p for p in res.problems), res.problems


# Written out, not read from sweep_land, so dropping a key there fails its case here (L-11).
SESSION_KEYS = ["provider", "sweep_id", "session_id", "tag", "commit", "vllm_spec", "kernel_python", "vllm", "torch",
                "torch_cuda", "venv_python", "prereg_sha256", "cuda_device_order", "started_at", "finished_at",
                "driver_cuda", "session_hours", "failed_step", "error", "error_tail"]
BLOCK_KEYS = ["failed_step", "error", "error_tail", "skipped", "engine_command", "bench_stop_reason", "minutes", "exit"]


def test_the_written_out_key_lists_are_the_modules():
    assert sorted(SESSION_KEYS) == sorted([*sweep_land.SESSION_STR_KEYS, *sweep_land.SESSION_NUM_KEYS,
                                           *sweep_land.SESSION_NULLABLE_KEYS])
    assert sorted(BLOCK_KEYS) == sorted(sweep_land.BLOCK_KEYS)


@pytest.mark.parametrize("key", SESSION_KEYS)
def test_a_missing_session_record_field_is_refused(good, tmp_path, key):
    res, _ = _land(good, tmp_path, lambda e: _json_edit(e, "results/session.json", lambda s: s.pop(key)))
    assert any(f"session.json: field {key} is missing" in p for p in res.problems), res.problems


def test_session_blocks_must_be_exactly_this_sessions_blocks(good, tmp_path):
    first = good["session"].blocks[0].id
    res, _ = _land(good, tmp_path, lambda e: _json_edit(e, "results/session.json", lambda s: s["blocks"].pop(first)))
    assert any("blocks must name exactly this session's blocks" in p for p in res.problems)
    (tmp_path / "2").mkdir()
    res2, _ = _land(good, tmp_path / "2", lambda e: _json_edit(
        e, "results/session.json", lambda s: s["blocks"][first].pop("skipped")))
    assert any(f"blocks.{first} must have" in p for p in res2.problems)
    (tmp_path / "3").mkdir()
    res3, _ = _land(good, tmp_path / "3", lambda e: _json_edit(
        e, "results/session.json", lambda s: s["blocks"].__setitem__("other-block", s["blocks"][first])))
    assert any("blocks must name exactly this session's blocks" in p for p in res3.problems), res3.problems


@pytest.mark.parametrize("key", BLOCK_KEYS)
def test_each_block_record_key_is_required(good, tmp_path, key):
    first = good["session"].blocks[0].id
    res, _ = _land(good, tmp_path, lambda e: _json_edit(e, "results/session.json",
                                                        lambda s: s["blocks"][first].pop(key)))
    assert any(f"blocks.{first} must have" in p for p in res.problems), res.problems


@pytest.mark.parametrize("gpus", ["Tesla T4, Tesla T4", [1, 2]])
def test_the_gpu_list_must_be_what_nvidia_smi_gave(good, tmp_path, gpus):
    res, _ = _land(good, tmp_path, lambda e: _json_edit(e, "results/session.json", lambda s: s.update(gpus=gpus)))
    assert any("gpus must be the list nvidia-smi gave" in p for p in res.problems), res.problems


def test_a_missing_sweep_manifest_is_refused(good, tmp_path):
    res, _ = _land(good, tmp_path, lambda e: e.pop("results/sweep-manifest.json"))
    assert "sweep-manifest.json is missing" in res.problems


def test_a_block_without_its_engine_log_is_refused(good, tmp_path):
    bid = good["session"].blocks[0].id

    def edit(entries):
        for name in [n for n in entries if n.startswith(f"results/{bid}/logs/") and n.endswith(".log")]:
            del entries[name]

    res, _ = _land(good, tmp_path, edit)
    assert f"{bid}: logs/ has no engine log (*.log)" in res.problems


def test_a_manifest_from_another_plan_is_refused(good, tmp_path):
    res, _ = _land(good, tmp_path, lambda e: _json_edit(
        e, "results/sweep-manifest.json", lambda m: m["blocks"][0].update(repeats=9)))
    assert any("sweep-manifest.json differs from the plan's manifest" in p for p in res.problems)


def test_a_zip_for_another_session_is_refused(good, tmp_path):
    other = sweep.Session("s2", [], {}, 0.0)
    assert other.id != good["session"].id
    res, _ = _land(good, tmp_path, session_id="s2")
    assert res.problems == ["session 's2' is not in plan n31"]


# ---------------------------------------------------------------- refusals: one block's contract, one key at a time

RUN_KEYS = [
    ("tp_size", lambda b: b["tp"] == 2, 1, "tp_size"),
    ("gpu_count", lambda b: b["tp"] == 2, 1, "gpu_count"),
    ("gpu_index", lambda b: b["tp"] == 2, "0", "gpu_index"),
    ("prefix_cache", lambda b: b["prefix_cache"], False, "prefix_cache"),
    ("prefix_cache_flag", lambda b: b["prefix_cache"], "--no-enable-prefix-caching", "prefix_cache_flag"),
    ("spec_decode", lambda b: b["spec_decode"] == "ngram", "off", "spec_decode"),
    ("speculative_config", lambda b: b["spec_decode"] == "draft", None, "speculative_config"),
    ("speculative_config", lambda b: b["spec_decode"] == "off", '{"method":"ngram"}', "speculative_config"),
    ("precision", lambda b: b["precision"] == "awq-int4", "fp16", "precision"),
    ("model_revision", lambda b: True, "main", "model_revision"),
    ("model", lambda b: True, "Qwen/Qwen2.5-0.5B-Instruct", "model"),
    ("cell", lambda b: b["cell"] != "short", "short", "cell"),
    ("requests", lambda b: True, 64, "requests"),
    ("git_sha", lambda b: True, "0" * 40, "git_sha"),
    ("gpu_memory_utilization", lambda b: True, 0.9, "gpu_memory_utilization"),
]


@pytest.mark.parametrize(("key", "pick", "value", "named"), RUN_KEYS, ids=[f"{k[0]}-{i}" for i, k in enumerate(RUN_KEYS)])
def test_each_run_field_a_block_fixes_is_checked_against_that_block(good, tmp_path, key, pick, value, named):
    bid = _by(good, pick)

    def edit(entries):
        for name in _run_jsons(entries, bid):
            _json_edit(entries, name, lambda r: r.update({key: value}))

    res, _ = _land(good, tmp_path, edit)
    assert not res.landed
    assert any(p.startswith(f"{bid}: ") and named in p for p in res.problems), res.problems


@pytest.mark.parametrize(("pick", "old", "new", "want"), [
    (lambda b: b["tp"] == 2, "tensor_parallel_size=2", "tensor_parallel_size=1", "tensor_parallel_size=2"),
    (lambda b: b["precision"] == "awq-int4", "quantization=awq_marlin", "quantization=None", "quantization=awq"),
    (lambda b: b["precision"] == "fp16", "quantization=None", "quantization=awq_marlin", "quantization=None"),
    (lambda b: b["prefix_cache"], "enable_prefix_caching=True", "enable_prefix_caching=False",
     "enable_prefix_caching=False"),
    (lambda b: b["spec_decode"] == "off", "speculative_config=None", "speculative_config=X", "speculative_config=None"),
    (lambda b: b["spec_decode"] == "ngram", "speculative_config=SpeculativeConfig", "speculative_config=None",
     "speculative_config=None"),
    (lambda b: True, "revision=", "revision=main ", "revision="),
])
def test_the_engine_log_must_show_the_blocks_config(good, tmp_path, pick, old, new, want):
    bid = _by(good, pick)

    def edit(entries):
        name = next(n for n in entries if n.startswith(f"results/{bid}/logs/") and n.endswith(".log"))
        assert old.encode() in entries[name]
        entries[name] = entries[name].replace(old.encode(), new.encode())

    res, _ = _land(good, tmp_path, edit)
    assert any(p.startswith(f"{bid}: ") and want in p for p in res.problems), res.problems


def test_a_sweep_run_without_the_speculative_config_field_is_refused(good, tmp_path):
    bid = _by(good, lambda b: b["spec_decode"] == "off")

    def edit(entries):
        for name in _run_jsons(entries, bid):
            _json_edit(entries, name, lambda r: r.pop("speculative_config"))

    res, _ = _land(good, tmp_path, edit)
    assert any(p.startswith(f"{bid}: run.json speculative_config is missing") for p in res.problems), res.problems


@pytest.mark.parametrize(("pick", "add", "want"), [
    (lambda b: b["prefix_cache"], ["--no-enable-prefix-caching"], "turns prefix caching off"),
    (lambda b: not b["prefix_cache"], ["--enable-prefix-caching"], "turns prefix caching on"),
    (lambda b: b["precision"] == "fp16", ["--quantization", "awq"], "sets --quantization for an FP16 run"),
    (lambda b: b["spec_decode"] == "off", ["--speculative-config", "{}"], "turns speculative decoding on"),
])
def test_an_engine_command_with_a_flag_the_block_does_not_plan_is_refused(good, tmp_path, pick, add, want):
    bid = _by(good, pick)

    def edit(entries):
        name = next(n for n in entries if n.startswith(f"results/{bid}/logs/") and n.endswith(".json"))
        _json_edit(entries, name, lambda r: r["engine_command"].extend(add))
        _json_edit(entries, "results/session.json", lambda s: s["blocks"][bid]["engine_command"].extend(add))

    res, _ = _land(good, tmp_path, edit)
    assert f"{bid}: bench record engine_command {want}" in res.problems, res.problems


def test_an_engine_log_without_the_prefix_cache_setting_is_refused(good, tmp_path):
    bid = _by(good, lambda b: b["prefix_cache"])

    def edit(entries):
        log = next(n for n in entries if n.startswith(f"results/{bid}/logs/") and n.endswith(".log"))
        entries[log] = entries[log].replace(b"enable_prefix_caching=True, ", b"")

    res, _ = _land(good, tmp_path, edit)
    assert f"{bid}: the engine log never shows enable_prefix_caching=True" in res.problems, res.problems


@pytest.mark.parametrize(("quant", "logged", "ok"), [
    ("gptq", "gptq", True), ("gptq", "gptq_marlin", True), ("gptq", "auto_gptq", True),
    ("awq", "awq", True), ("awq", "awq_marlin", True), ("awq", "auto_awq", True),
    ("gptq", "awq_marlin", False), ("awq", "gptq", False), ("gptq", "gptq_marlin_24", False), ("awq", "None", False),
])
def test_each_kernel_name_vllm_logs_for_a_quantisation_is_accepted_and_no_other(tmp_path, quant, logged, ok):
    from ibench.land import Contract, LandResult, _check_engine_log

    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "x.log").write_text(
        f"config: speculative_config=None, revision=r, tensor_parallel_size=1, quantization={logged}, "
        "enable_prefix_caching=False\n")
    res = LandResult()
    _check_engine_log(tmp_path, Contract(revision="r", quantization=quant, require_v03=True), res)
    assert (res.problems == []) is ok, res.problems


@pytest.mark.parametrize("name", ["awq", "auto_awq"])
def test_the_engine_log_may_show_any_name_vllm_gives_the_awq_kernel(good, tmp_path, name):
    bid = _by(good, lambda b: b["precision"] == "awq-int4")

    def edit(entries):
        log = next(n for n in entries if n.startswith(f"results/{bid}/logs/") and n.endswith(".log"))
        entries[log] = entries[log].replace(b"quantization=awq_marlin", f"quantization={name}".encode())

    res, _ = _land(good, tmp_path, edit, apply=False)
    assert res.problems == [], res.problems


@pytest.mark.parametrize(("pick", "drop", "want"), [
    (lambda b: b["spec_decode"] == "ngram", "--speculative-config", "lacks --speculative-config"),
    (lambda b: b["tp"] == 2, "--tensor-parallel-size", "lacks --tensor-parallel-size 2"),
    (lambda b: b["precision"] == "awq-int4", "--quantization", "lacks --quantization awq"),
    (lambda b: b["prefix_cache"], "--enable-prefix-caching", "lacks --enable-prefix-caching"),
])
def test_the_bench_record_engine_command_must_carry_the_blocks_flags(good, tmp_path, pick, drop, want):
    bid = _by(good, pick)

    def edit(entries):
        name = next(n for n in entries if n.startswith(f"results/{bid}/logs/") and n.endswith(".json"))

        def cut(rec):
            cmd = rec["engine_command"]
            i = cmd.index(drop)
            del cmd[i:i + (1 if drop.startswith("--enable") else 2)]
        _json_edit(entries, name, cut)
        _json_edit(entries, "results/session.json", lambda s: cut(s["blocks"][bid]))

    res, _ = _land(good, tmp_path, edit)
    assert any(p.startswith(f"{bid}: ") and want in p for p in res.problems), res.problems


def test_a_bench_record_from_another_block_is_refused(good, tmp_path):
    bid = good["session"].blocks[0].id

    def edit(entries):
        name = next(n for n in entries if n.startswith(f"results/{bid}/logs/") and n.endswith(".json"))
        _json_edit(entries, name, lambda r: r.update(block="another-block"))

    res, _ = _land(good, tmp_path, edit)
    assert any(f"bench record block is 'another-block', want '{bid}'" in p for p in res.problems)


# ---------------------------------------------------------------- refusals: only this session's runs land (L-15)

def test_a_run_folder_the_blocks_bench_record_does_not_list_is_refused(good, tmp_path):
    bid = good["session"].blocks[0].id

    def edit(entries):
        for name in [n for n in entries if n.startswith(f"results/{bid}/raw/")]:
            parts = name.split("/")
            parts[3] = "20000101T000000Z-vllm-short-c1-r0-00000000"
            entries["/".join(parts)] = entries[name]

    res, _ = _land(good, tmp_path, edit)
    assert any("raw/20000101T000000Z-vllm-short-c1-r0-00000000 is not a run of this block's bench record" in p
               for p in res.problems), res.problems


def test_a_committed_entry_carried_in_the_zip_is_set_aside_and_anything_else_refused(good, tmp_path):
    repo = _clone_origin(good, tmp_path)
    (repo / "results" / "n21-run2").mkdir(parents=True)
    (repo / "results" / "n21-run2" / "NOTE.md").write_text("committed\n")

    def carried(entries):
        entries["results/n21-run2/NOTE.md"] = b"committed\n"

    res, _ = _land(good, tmp_path, carried, repo=repo, apply=False)
    assert res.problems == [] and res.carried == ["n21-run2"]

    def stray(entries):
        entries["results/n21-run2/NOTE.md"] = b"changed\n"

    res2, _ = _land(good, tmp_path, stray, repo=repo, apply=False)
    assert any("results/n21-run2 in the zip is not a block of this session" in p for p in res2.problems)


@pytest.mark.parametrize(("name", "want"), [
    ("results/../escape.json", "results/../escape.json"),
    ("/etc/passwd", "/etc/passwd"),
    ("results/a-block/raw/x/payload.sh", "results/a-block/raw/x/payload.sh"),
    ("other/session.json", "other/session.json"),
])
def test_an_unsafe_or_unexpected_path_is_refused_before_anything_is_extracted(good, tmp_path, name, want):
    res, _ = _land(good, tmp_path, lambda e: e.update({name: b"x"}))
    assert res.problems and any(want in p for p in res.problems), res.problems
    assert not res.run_ids


# ---------------------------------------------------------------- partial sessions: published, labelled, never invented

def test_a_failed_block_lands_as_missing_and_the_session_as_partial(good, tmp_path):
    bid = _by(good, lambda b: b["spec_decode"] == "ngram")

    def edit(entries):
        for name in [n for n in entries if n.startswith(f"results/{bid}/")]:
            del entries[name]
        _json_edit(entries, "results/session.json", lambda s: s["blocks"][bid].update(
            failed_step=f"bench:{bid}", error="step failed (exit 3)", error_tail=["engine would not start"]))

    res, repo = _land(good, tmp_path, edit)
    assert res.problems == [] and res.partial and res.blocks[bid] == "missing", res.problems
    assert any(f"{bid}: not run (bench:{bid}); published as missing" in w for w in res.warnings)
    marker = json.loads((repo / "results" / f"n31-{good['session'].id}" / "partial.json").read_text())
    assert marker["partial"] is True and marker["blocks"][bid] == "missing"
    assert res.log_row.split(" | ")[5].startswith("PARTIAL. ")


def test_a_block_with_no_folder_and_no_recorded_failure_is_refused(good, tmp_path):
    bid = good["session"].blocks[-1].id

    def edit(entries):
        for name in [n for n in entries if n.startswith(f"results/{bid}/")]:
            del entries[name]

    res, _ = _land(good, tmp_path, edit)
    assert any(f"{bid}: no results/{bid}/ folder, and session.json says nothing failed or skipped" in p
               for p in res.problems)


@pytest.fixture(scope="module")
def stopped(tmp_path_factory):
    """The same plan's session with its TP=2 block stopped by its deadline and its draft block failing to start."""
    tmp = tmp_path_factory.mktemp("stopped")
    return _session_run(tmp, env={"IBENCH_TEST_STOP_BLOCK": "mid-awq-int4-tp2-short",
                                  "IBENCH_TEST_FAIL_BLOCK": "mid-fp16-tp1-short-sd-draft"}, key="stopped")


def test_a_block_stopped_early_lands_as_partial_and_a_failed_one_as_missing(stopped, tmp_path):
    res, repo = _land(stopped, tmp_path)
    assert res.problems == [] and res.partial and res.landed, sweep_land.render(res)
    assert res.blocks["mid-awq-int4-tp2-short"] == "partial"
    assert res.blocks["mid-fp16-tp1-short-sd-draft"] == "missing"
    assert {s for b, s in res.blocks.items() if b not in ("mid-awq-int4-tp2-short", "mid-fp16-tp1-short-sd-draft")} \
        == {"landed"}
    marker = json.loads((repo / "results" / f"n31-{stopped['session'].id}" / "partial.json").read_text())
    assert marker["blocks"] == res.blocks


def test_a_block_whose_bench_record_says_stopped_is_partial_even_if_session_json_says_it_did_not_fail(
        stopped, tmp_path):
    bid = "mid-awq-int4-tp2-short"
    res, _ = _land(stopped, tmp_path, lambda e: _json_edit(e, "results/session.json", lambda s: s["blocks"][bid].update(
        failed_step=None, error=None, exit={"bench": 0, "build": 0, "spread": 0})))
    assert res.blocks[bid] == "partial", sweep_land.render(res)


def test_a_session_with_no_block_results_has_nothing_to_land(good, tmp_path):
    def edit(entries):
        for name in [n for n in entries if n.count("/") >= 2]:
            del entries[name]
        _json_edit(entries, "results/session.json", lambda s: [
            info.update(skipped="not enough session time left (0 min) for its budget") for info in s["blocks"].values()])

    res, _ = _land(good, tmp_path, edit)
    assert any("no block of this session has results: nothing to land" in p for p in res.problems)


def test_the_prereg_at_the_runs_commit_must_be_the_plans(good, tmp_path):
    raw = json.loads(json.dumps(good["raw"]))
    raw["prereg_sha256"] = "1" * 64
    plan = sweep.load_plan(sup.write_plan(tmp_path, raw))
    repo = _clone_origin(good, tmp_path)
    res = sweep_land.land_sweep(good["zip"], repo, good["session"].id, plan=plan, apply=False)
    assert any("is not the plan's prereg_sha256" in p for p in res.problems), res.problems
