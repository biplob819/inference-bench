"""N2.1 rerun with warm-up (D-8, prereg amendment 1): before each concurrency level's 3 timed repeats, one untimed
warm-up pass with the same request count and prompt set. Warm-up passes are recorded as warm-up (results/warmup/,
run.json warmup_pass true, repeat -1), never scored, never part of the spread, and still landed and counted.
Written before the code (RUN-STATE, 2026-12-09)."""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import re
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from ibench import cli, gpu
from ibench.land import N21, land, render
from ibench.results import ResultsError, build
from ibench.spread import spread_report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NB = ROOT / "notebooks" / "kaggle" / "n21_first_gpu_run.ipynb"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


maker = _load("make_land_fixtures_w", HERE / "fixtures" / "make_land_fixtures.py")
first_run = _load("n21_first_run_contract_w", HERE / "test_n21_first_run.py")
LOG_HEADER = (ROOT / "docs" / "compute-log.md").read_text()


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(gpu, "detect_gpu", lambda *a, **k: None)
    monkeypatch.setattr(gpu, "default_reader", lambda *a, **k: None)


def _bench(tmp_path, *extra, levels="1,2", repeats="3"):
    res = tmp_path / "results"
    cli.main(["bench", "--engine", "mock", "--model", "m", "--cell", "short", "--concurrency", levels,
              "--requests", "3", "--warmup", "1", "--repeats", repeats, "--results", str(res),
              "--repo-root", str(tmp_path), "--mock-ttft-ms", "1", "--mock-itl-ms", "0.2", *extra])
    return res


def _runs(folder: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*/run.json"))]


def _record(res: Path) -> dict:
    files = sorted((res / "logs").glob("*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text())


# ---------------------------------------------------------------- ibench bench --warmup-pass

def test_bench_writes_one_warmup_pass_per_level_under_warmup_never_under_raw(tmp_path, no_gpu):
    res = _bench(tmp_path, "--warmup-pass")
    scored, warm = _runs(res / "raw"), _runs(res / "warmup")
    assert len(scored) == 6 and len(warm) == 2
    assert sorted(w["concurrency"] for w in warm) == [1, 2]
    for w in warm:
        assert w["warmup_pass"] is True and w["repeat"] == -1
        assert "-warmup-" in w["run_id"] and f"-c{w['concurrency']}-warmup-" in w["run_id"]
    assert not any("warmup_pass" in r for r in scored)          # scored runs keep the shared schema unchanged
    assert not any("-warmup-" in r["run_id"] for r in scored)


def test_a_warmup_pass_is_the_same_configuration_request_count_and_prompt_set_as_its_level(tmp_path, no_gpu):
    res = _bench(tmp_path, "--warmup-pass")
    scored = {(r["concurrency"], r["repeat"]): r for r in _runs(res / "raw")}
    for w in _runs(res / "warmup"):
        r0 = scored[(w["concurrency"], 0)]
        assert w["config_hash"] == r0["config_hash"]
        for key in cli.HASHED_FIELDS:
            assert w[key] == r0[key], key
        assert (w["requests"], w["warmup_requests"]) == (3, 1)
        rows = [json.loads(ln) for ln in (res / "warmup" / w["run_id"] / "requests.jsonl").read_text().splitlines()]
        rows0 = [json.loads(ln) for ln in (res / "raw" / r0["run_id"] / "requests.jsonl").read_text().splitlines()]
        assert len(rows) == len(rows0) == 3
        assert [r["prompt_tokens"] for r in rows] == [r["prompt_tokens"] for r in rows0]   # the same prompts


def test_each_warmup_pass_runs_immediately_before_its_levels_first_timed_repeat(tmp_path, no_gpu):
    """Order: w c1, r0 c1, w c2, r0 c2, r1 c1, r1 c2, r2 c1, r2 c2. The timed order is the first run's."""
    res = _bench(tmp_path, "--warmup-pass")
    every = _runs(res / "raw") + _runs(res / "warmup")
    order = [(r["concurrency"], r["repeat"]) for r in sorted(every, key=lambda r: r["measured_t0_unix"])]
    assert order == [(1, -1), (1, 0), (2, -1), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2)]
    record = _record(res)
    assert record["planned_runs"] == 6 and record["planned_warmup_runs"] == 2
    assert record["run_ids"] == [r["run_id"] for r in sorted(_runs(res / "raw"), key=lambda r: r["measured_t0_unix"])]
    assert sorted(record["warmup_run_ids"]) == sorted(w["run_id"] for w in _runs(res / "warmup"))
    assert record["stop_reason"] == "completed"


def test_without_the_flag_bench_runs_no_warmup_pass(tmp_path, no_gpu):
    res = _bench(tmp_path)
    assert not (res / "warmup").exists() and len(_runs(res / "raw")) == 6
    record = _record(res)
    assert record["planned_warmup_runs"] == 0 and record["warmup_run_ids"] == []


def test_a_warmup_pass_carries_its_own_gpu_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "detect_gpu", lambda *a, **k: gpu.GpuInfo(name="Tesla T4", count=1, driver="1", cuda="1"))
    monkeypatch.setattr(gpu, "default_reader", lambda *a, **k: (
        lambda t: [{"t_s": t, "gpu_idx": 0, "util_pct": 1.0, "mem_used_mb": 1.0, "power_w": 1.0}]))
    res = _bench(tmp_path, "--warmup-pass", "--gpu-interval-s", "0.02", levels="1", repeats="1")
    w = _runs(res / "warmup")[0]
    rows = (res / "warmup" / w["run_id"] / "gpu.jsonl").read_text().splitlines()
    assert rows and all(json.loads(r)["run_id"] == w["run_id"] for r in rows)


# ---------------------------------------------------------------- build and spread never score a warm-up pass

def test_build_keeps_warmup_passes_out_of_the_tidy_tables_and_lists_them_in_the_manifest(tmp_path, no_gpu):
    res = _bench(tmp_path, "--warmup-pass")
    manifest = build(res)
    warm = sorted(w["run_id"] for w in _runs(res / "warmup"))
    assert manifest["warmup_runs"] == warm
    assert not set(manifest["runs"]) & set(warm) and len(manifest["runs"]) == 6
    for table in ("runs", "requests", "gpu_samples"):
        ids = set(pd.read_parquet(res / "tidy" / f"{table}.parquet")["run_id"])
        assert not ids & set(warm), table
    assert json.loads((res / "manifest.json").read_text())["warmup_runs"] == warm


def test_a_build_without_warmup_passes_lists_none(tmp_path, no_gpu):
    assert build(_bench(tmp_path))["warmup_runs"] == []


def test_the_spread_never_includes_a_warmup_pass_even_a_failed_one(tmp_path, no_gpu):
    res = _bench(tmp_path, "--warmup-pass")
    w = _runs(res / "warmup")[0]
    path = res / "warmup" / w["run_id"] / "requests.jsonl"
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    rows[0].update(ok=False, error="ReadTimeout: x", ttft_ms=None, itl_ms_mean=None, itl_ms_p95=None, tpot_ms=None,
                   e2e_ms=None, output_tokens=0)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    build(res)
    report = spread_report(res, threshold_pct=1000.0, expect_concurrency=(1, 2), min_repeats=3)
    warm = {x["run_id"] for x in _runs(res / "warmup")}
    for c in report["configs"].values():
        assert c["repeats"] == 3 and c["valid_repeats"] == 3 and not set(c["run_ids"]) & warm
    assert report["all_pass"] is True                         # a failed warm-up request never voids a level


def test_build_refuses_a_warmup_pass_under_raw(tmp_path, no_gpu):
    res = _bench(tmp_path, "--warmup-pass")
    w = _runs(res / "warmup")[0]["run_id"]
    shutil.move(res / "warmup" / w, res / "raw" / w)
    with pytest.raises(ResultsError, match="warm-up"):
        build(res)


@pytest.mark.parametrize("field, value", [("warmup_pass", False), ("repeat", 0), ("warmup_pass", None)])
def test_build_refuses_a_run_under_warmup_that_is_not_marked_as_one(field, value, tmp_path, no_gpu):
    res = _bench(tmp_path, "--warmup-pass")
    w = _runs(res / "warmup")[0]
    if value is None:
        del w[field]
    else:
        w[field] = value
    (res / "warmup" / w["run_id"] / "run.json").write_text(json.dumps(w))
    with pytest.raises(ResultsError):
        build(res)


def test_build_refuses_a_warmup_pass_whose_rows_belong_to_another_run(tmp_path, no_gpu):
    res = _bench(tmp_path, "--warmup-pass")
    w = _runs(res / "warmup")[0]["run_id"]
    path = res / "warmup" / w / "requests.jsonl"
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    rows[0]["run_id"] = "someone-else"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ResultsError, match="someone-else"):
        build(res)


# ---------------------------------------------------------------- ibench land accepts the new shape

@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "docs").mkdir(parents=True)
    (r / "docs" / "compute-log.md").write_text(LOG_HEADER)
    (r / "docs" / "prereg.md").write_bytes(maker.n21_prereg())         # the prereg N2.1 ran under
    return r


@pytest.fixture
def scratch(tmp_path):
    p = tmp_path / "scratch"
    p.mkdir()
    return p


def _land(zip_path, repo, scratch, **kw):
    if "contract" not in kw:
        kw.setdefault("tag", maker.TAG)
        kw.setdefault("sha", maker.SHA)
    return land(zip_path, repo, tmp_parent=scratch, **kw)


def _zip(tmp_path, entries, name="in.zip"):
    return maker.write_zip(tmp_path / name, entries)


def _warm_names(entries, conc=None):
    return sorted(k for k in entries if k.startswith("results/warmup/") and k.endswith("/run.json")
                  and (conc is None or f"-c{conc}-warmup-" in k))


def _edit(entries, name, fn):
    out = dict(entries)
    doc = json.loads(out[name])
    fn(doc)
    out[name] = json.dumps(doc, indent=2, sort_keys=True).encode()
    return out


def test_the_valid_zip_has_one_warmup_pass_per_level_and_lands_them_counted_not_scored(repo, scratch):
    entries = maker.build_entries()
    assert len(_warm_names(entries)) == 3
    res = _land(maker.OUT / "n21_valid.zip", repo, scratch)
    assert res.problems == [] and res.landed
    assert len(res.run_ids) == 9 and len(res.warmup_run_ids) == 3
    assert not set(res.run_ids) & set(res.warmup_run_ids)
    landed = repo / "results"
    assert sorted(p.name for p in (landed / "warmup").iterdir()) == sorted(res.warmup_run_ids)
    assert sorted(p.name for p in (landed / "raw").iterdir()) == sorted(res.run_ids)
    assert json.loads((landed / "manifest.json").read_text())["warmup_runs"] == sorted(res.warmup_run_ids)
    text = render(res)
    assert "9 run(s) landed" in text and "3 warm-up pass(es)" in text and "never scored" in text
    assert "3 untimed warm-up pass(es)" in res.log_row and "never scored" in res.log_row
    for rid in res.warmup_run_ids:
        assert rid in res.log_row


def test_the_contract_is_the_rerun_shape_with_one_warmup_pass_per_level():
    assert N21.warmup_passes == 1 and N21.repeats == 3 and N21.concurrency == (1, 4, 16)
    assert N21.threshold_pct == 5.0 and N21.requests == 64 and N21.warmup == 20
    assert "warm-up" in N21.label and N21.expected_warmup_runs == 3


def test_a_zip_without_warmup_passes_is_refused_by_the_rerun_contract(repo, scratch, tmp_path):
    e = {k: v for k, v in maker.build_entries().items() if not k.startswith("results/warmup/")}
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any("warm-up pass" in p and "per level" in p for p in res.problems), res.problems


def test_the_first_runs_shape_still_lands_under_a_contract_with_no_warmup_pass(repo, scratch, tmp_path):
    e = maker.build_entries(warmups=False)
    contract = dataclasses.replace(N21, warmup_passes=0, tag=maker.TAG, git_sha=maker.SHA)
    res = _land(_zip(tmp_path, e), repo, scratch, contract=contract, apply=False)
    assert res.problems == [] and res.warmup_run_ids == []


@pytest.mark.parametrize("conc", [1, 4, 16])
def test_a_level_missing_its_warmup_pass_is_refused(conc, repo, scratch, tmp_path):
    e = maker.build_entries()
    rid = maker.warmup_id_for(conc)
    e = {k: v for k, v in e.items() if f"results/warmup/{rid}/" not in k}
    e = _edit(e, f"results/logs/{maker.STAMP}-vllm.json", lambda d: d["warmup_run_ids"].remove(rid))
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any(f"concurrency {conc}" in p and "warm-up" in p for p in res.problems), res.problems


def test_two_warmup_passes_at_one_level_are_refused(repo, scratch, tmp_path):
    e = maker.build_entries()
    src = maker.warmup_id_for(4)
    dup = src.replace("-warmup-", "-warmup2-")
    for name in [k for k in e if f"results/warmup/{src}/" in k]:
        e[name.replace(src, dup)] = e[name].replace(src.encode(), dup.encode())
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any("concurrency 4" in p and "warm-up" in p for p in res.problems), res.problems


@pytest.mark.parametrize("field, value, needle", [
    ("git_sha", "e" * 40, "run.json git_sha"),
    ("model", "other/model", "run.json model is"),
    ("engine_version", "9.9.9", "run.json engine_version"),
    ("config_hash", "f" * 64, "run.json config_hash"),
    ("concurrency", 8, "run.json concurrency"),
    ("warmup_pass", False, "run.json warmup_pass"),
    ("repeat", 0, "run.json repeat"),
    ("requests", 32, "run.json requests"),
    ("simulated", True, "run.json simulated"),
])
def test_a_warmup_pass_is_checked_for_provenance_like_a_scored_run(field, value, needle, repo, scratch, tmp_path):
    e = _edit(maker.build_entries(), _warm_names(maker.build_entries(), 4)[0], lambda d: d.__setitem__(field, value))
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any(needle in p for p in res.problems), res.problems


def test_a_warmup_pass_under_raw_is_refused(repo, scratch, tmp_path):
    e = maker.build_entries()
    rid = maker.warmup_id_for(1)
    for name in [k for k in e if f"results/warmup/{rid}/" in k]:
        e[name.replace("results/warmup/", "results/raw/")] = e.pop(name)
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert res.problems and any("warmup_pass" in p or "warm-up" in p for p in res.problems), res.problems


def test_a_failed_or_short_warmup_pass_is_a_warning_never_a_problem(repo, scratch, tmp_path):
    e = maker.build_entries()
    rid = maker.warmup_id_for(16)
    name = f"results/warmup/{rid}/requests.jsonl"
    rows = [json.loads(ln) for ln in e[name].decode().splitlines()][:60]
    rows[0].update(ok=False, error="ReadTimeout: x", ttft_ms=None, itl_ms_mean=None, itl_ms_p95=None, tpot_ms=None,
                   e2e_ms=None, output_tokens=0)
    e[name] = "".join(json.dumps(r) + "\n" for r in rows).encode()
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert res.problems == [], res.problems
    assert any(rid in w and "warm-up" in w for w in res.warnings), res.warnings


def test_the_manifest_must_list_the_warmup_passes(repo, scratch, tmp_path):
    e = _edit(maker.build_entries(), "results/manifest.json", lambda d: d.__setitem__("warmup_runs", []))
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any("manifest.json warmup_runs" in p for p in res.problems), res.problems


@pytest.mark.parametrize("key, value", [("warmup_run_ids", []), ("planned_warmup_runs", 0)])
def test_the_bench_record_must_name_the_warmup_passes(key, value, repo, scratch, tmp_path):
    e = _edit(maker.build_entries(), f"results/logs/{maker.STAMP}-vllm.json", lambda d: d.__setitem__(key, value))
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any(key in p for p in res.problems), res.problems


def test_a_partial_session_may_lack_warmup_passes_for_levels_it_never_reached(repo, scratch, tmp_path):
    e = maker.build_entries([(1, 0)], failed_step="bench")
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert res.problems == [] and res.partial and len(res.warmup_run_ids) == 1


# ---------------------------------------------------------------- run order and run ids (pre-run review 3)

def _rebuilt(entries):
    """Re-derive the tidy tables, manifest and spread from edited raw files, as the notebook would have, so a test's
    one edit is the only thing wrong with the zip."""
    import tempfile

    out = dict(entries)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "results"
        for k, v in entries.items():
            if k.startswith(("results/raw/", "results/warmup/")):
                (root / k[len("results/"):]).parent.mkdir(parents=True, exist_ok=True)
                (root / k[len("results/"):]).write_bytes(v)
        manifest = build(root)
        spread_report(root, threshold_pct=5.0, expect_concurrency=(1, 4, 16), min_repeats=3)
        out["results/manifest.json"] = (root / "manifest.json").read_bytes()
        out["results/spread.json"] = (root / "spread.json").read_bytes()
        for t in manifest["tables"].values():
            out[f"results/{t['path']}"] = (root / t["path"]).read_bytes()
    return out


def _run_json(conc, rep):
    folder = "warmup" if rep == maker.WARMUP else "raw"
    return f"results/{folder}/{maker.run_id_for(conc, rep)}/run.json"


def _set_t0(entries, conc, rep, t0):
    return _edit(entries, _run_json(conc, rep), lambda d: d.update(measured_t0_unix=t0, sampler_t0_unix=t0 - 2.0))


def _rename(entries, old, new):
    """Give one run another id everywhere bench writes it: its folder, its rows and the bench record."""
    out = {}
    for k, v in entries.items():
        if k.startswith(("results/raw/", "results/warmup/", "results/logs/")) and not k.endswith(".log"):
            v = v.replace(old.encode(), new.encode())
        out[k.replace(f"/{old}/", f"/{new}/")] = v
    return _rebuilt(out)


def test_the_valid_zip_runs_in_bench_order_and_names_each_run_by_its_level_pass_and_hash():
    e = maker.build_entries()
    runs = [json.loads(v) for k, v in e.items() if k.endswith("/run.json")]
    record = json.loads(e[f"results/logs/{maker.STAMP}-vllm.json"])
    t0 = {r["run_id"]: r["measured_t0_unix"] for r in runs}
    assert [t0[rid] for rid in record["run_ids"]] == sorted(t0[rid] for rid in record["run_ids"])
    for r in runs:
        label = "warmup" if r.get("warmup_pass") else f"r{r['repeat']}"
        assert r["run_id"].endswith(f"-c{r['concurrency']}-{label}-{r['config_hash'][:8]}")


@pytest.mark.parametrize("conc", [1, 4, 16])
def test_a_warmup_pass_after_its_levels_timed_runs_is_refused(conc, repo, scratch, tmp_path):
    e = _set_t0(maker.build_entries(), conc, maker.WARMUP, maker.t0_for(conc, 2) + 30)
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    want = f"level c{conc}: warm-up pass {maker.warmup_id_for(conc)} started"
    assert any(want in p and f"not before its r0 {maker.run_id_for(conc, 0)}" in p for p in res.problems), \
        res.problems
    assert not res.landed


def test_r0_swapped_with_its_warmup_pass_is_refused(repo, scratch, tmp_path):
    e = maker.build_entries()
    e = _set_t0(e, 4, maker.WARMUP, maker.t0_for(4, 0))
    e = _rebuilt(_set_t0(e, 4, 0, maker.t0_for(4, maker.WARMUP)))
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any(f"level c4: warm-up pass {maker.warmup_id_for(4)} started" in p for p in res.problems), res.problems


def test_a_warmup_pass_started_together_with_its_r0_is_refused(repo, scratch, tmp_path):
    e = _set_t0(maker.build_entries(), 1, maker.WARMUP, maker.t0_for(1, 0))
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any(f"level c1: warm-up pass {maker.warmup_id_for(1)} started" in p for p in res.problems), res.problems


def test_the_bench_record_listing_runs_out_of_start_order_is_refused(repo, scratch, tmp_path):
    def swap(d):
        ids = d["run_ids"]
        ids[1], ids[2] = ids[2], ids[1]
    e = _edit(maker.build_entries(), f"results/logs/{maker.STAMP}-vllm.json", swap)
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any("bench record run_ids are not in start-time order" in p for p in res.problems), res.problems


def test_runs_whose_start_times_contradict_the_bench_records_order_are_refused(repo, scratch, tmp_path):
    e = _set_t0(maker.build_entries(), 1, 1, maker.t0_for(16, 1) + 30)      # c1-r1 now starts after c4-r1, c16-r1
    res = _land(_zip(tmp_path, _rebuilt(e)), repo, scratch, apply=False)
    assert any("bench record run_ids are not in start-time order" in p and maker.run_id_for(1, 1) in p
               for p in res.problems), res.problems


@pytest.mark.parametrize("old, new, want", [
    ("-c1-r0-", "-c1-r0x-", "-c1-r0-00000001"),               # mislabelled pass
    ("-c4-r1-", "-c4-r2x-", "-c4-r1-00000004"),               # another repeat's label
    ("-c4-r1-", "-c16-r1-", "-c4-r1-00000004"),               # another level's label
    ("-c1-r2-00000001", "-c1-r2-deadbeef", "-c1-r2-00000001"),  # another configuration's hash
    ("-c4-warmup-", "-c4-warm-up-", "-c4-warmup-00000004"),    # a warm-up pass mislabelled
    ("-c16-warmup-", "-c16-r0x-", "-c16-warmup-00000010"),    # a warm-up pass labelled as a timed run
])
def test_a_run_id_that_does_not_name_its_level_pass_and_hash_is_refused(old, new, want, repo, scratch, tmp_path):
    e = maker.build_entries()
    rid = next(k.split("/")[2] for k in e if k.endswith("/run.json") and old in k)
    bad = rid.replace(old, new)
    res = _land(_zip(tmp_path, _rename(e, rid, bad)), repo, scratch, apply=False)
    assert any(f"run id {bad} does not end in '{want}'" in p for p in res.problems), res.problems
    assert not res.landed


@pytest.mark.parametrize("failures", [3, 10])          # 7% and 20% of 43 / 50 reads: over the 5% limit
def test_a_warmup_pass_over_the_failed_gpu_read_limit_is_a_warning_never_a_problem(failures, repo, scratch,
                                                                                    tmp_path):
    rid = maker.warmup_id_for(4)
    e = _edit(maker.build_entries(), _run_json(4, maker.WARMUP),
              lambda d: d.update(gpu_sampler_failures=failures, gpu_sampler_error="NVMLError: Unknown Error"))
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert res.problems == [], res.problems
    assert any(rid in w and "of its GPU reads failed" in w and "never scored (D-8.4)" in w for w in res.warnings), \
        res.warnings


def test_a_timed_run_over_the_failed_gpu_read_limit_is_still_a_problem(repo, scratch, tmp_path):
    e = _rebuilt(_edit(maker.build_entries(), _run_json(4, 1),
                       lambda d: d.update(gpu_sampler_failures=3, gpu_sampler_error="NVMLError: Unknown Error")))
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert any(maker.run_id_for(4, 1) in p and "of its GPU reads failed" in p for p in res.problems), res.problems


# ---------------------------------------------------------------- landing the second run next to the first

def _first_run_in(repo, scratch, tmp_path):
    """results/ already holds a landed session, as the real repo holds the first run."""
    e = maker.build_entries(warmups=False)
    contract = dataclasses.replace(N21, warmup_passes=0, tag=maker.TAG, git_sha=maker.SHA)
    res = _land(_zip(tmp_path, e, "first.zip"), repo, scratch, contract=contract)
    assert res.landed, res.problems
    return {p.relative_to(repo): p.read_bytes() for p in (repo / "results").rglob("*") if p.is_file()}


def _second_zip(tmp_path):
    """A second session: same shape, its own stamp (so its own run ids)."""
    return _zip(tmp_path, maker.build_entries(stamp="20000103T000000Z"), "second.zip")


def test_the_second_run_lands_in_its_own_folder_and_leaves_the_first_untouched(repo, scratch, tmp_path):
    before = _first_run_in(repo, scratch, tmp_path)
    res = _land(_second_zip(tmp_path), repo, scratch, dest="results/n21-run2")
    assert res.problems == [] and res.landed
    run2 = repo / "results" / "n21-run2"
    assert len(list((run2 / "raw").iterdir())) == 9 and len(list((run2 / "warmup").iterdir())) == 3
    after = {p.relative_to(repo): p.read_bytes() for p in (repo / "results").rglob("*")
             if p.is_file() and run2 not in p.parents}
    assert after == before                                    # the first run's files: not one byte changed
    assert "results/n21-run2/" in render(res)


def test_the_default_destination_still_refuses_a_non_empty_results_and_names_dest(repo, scratch, tmp_path):
    _first_run_in(repo, scratch, tmp_path)
    res = _land(_second_zip(tmp_path), repo, scratch, apply=False)
    assert any("--dest" in p for p in res.problems), res.problems


def test_a_run_id_already_landed_anywhere_under_results_is_refused(repo, scratch, tmp_path):
    _first_run_in(repo, scratch, tmp_path)
    res = _land(maker.OUT / "n21_valid.zip", repo, scratch, dest="results/n21-run2", apply=False)   # same ids
    assert any("already exists" in p for p in res.problems), res.problems


def test_the_same_zip_landed_into_a_second_folder_is_refused(repo, scratch, tmp_path):
    first = _land(maker.OUT / "n21_valid.zip", repo, scratch, dest="results/n21-run2")
    assert first.landed, first.problems
    res = _land(maker.OUT / "n21_valid.zip", repo, scratch, dest="results/n21-run3")
    assert not res.landed and not (repo / "results" / "n21-run3").exists()
    text = "\n".join(res.problems)
    for rid in first.run_ids:
        assert f"run_id {rid} already exists in results/n21-run2/raw" in text, res.problems
    for rid in first.warmup_run_ids:
        assert f"run_id {rid} already exists in results/n21-run2/warmup" in text, res.problems


def test_a_non_empty_destination_is_refused(repo, scratch, tmp_path):
    (repo / "results" / "n21-run2").mkdir(parents=True)
    (repo / "results" / "n21-run2" / "x").write_text("x")
    res = _land(_second_zip(tmp_path), repo, scratch, dest="results/n21-run2", apply=False)
    assert any("results/n21-run2" in p and "not empty" in p for p in res.problems), res.problems


@pytest.mark.parametrize("dest", ["results/raw", "results/tidy", "results/logs", "results/warmup", "results/a/b",
                                  "../results", "other", "results/../x", "/tmp/x", "results/.hidden", "",
                                  # macOS folds case: results/Warmup is results/warmup
                                  "results/Warmup", "results/WARMUP", "results/Raw", "results/TIDY", "results/Logs"])
def test_a_destination_outside_a_new_folder_under_results_is_refused(dest, repo, scratch, tmp_path):
    res = _land(_second_zip(tmp_path), repo, scratch, dest=dest, apply=False)
    assert any("--dest" in p for p in res.problems), (dest, res.problems)
    assert not res.landed


def test_ibench_land_takes_the_destination_on_the_command_line(repo, tmp_path, capsys):
    rc = cli.main(["land", str(_second_zip(tmp_path)), "--repo-root", str(repo), "--tag", maker.TAG, "--sha",
                   maker.SHA, "--dest", "results/n21-run2"])
    assert rc == 0, capsys.readouterr().out
    assert (repo / "results" / "n21-run2" / "warmup").is_dir()


# ---------------------------------------------------------------- a zip that carries the committed first session

ARCHIVED = "kaggle-spread-mixed-sessions.json"
MIXED = maker.OUT / "n21_mixed_sessions.zip"


def _second_ids():
    e = maker.build_entries(stamp=maker.SECOND)
    return (sorted(k.split("/")[2] for k in e if k.startswith("results/raw/") and k.endswith("/run.json")),
            sorted(k.split("/")[2] for k in e if k.startswith("results/warmup/") and k.endswith("/run.json")))


def test_the_mixed_fixture_is_what_the_v022_notebook_zipped():
    e = maker.mixed_entries()
    raw = {k.split("/")[2] for k in e if k.startswith("results/raw/")}
    assert len(raw) == 18 and len({r for r in raw if r.startswith(maker.STAMP)}) == 9
    assert len(json.loads(e["results/manifest.json"])["runs"]) == 18          # built over both sessions
    assert len([k for k in e if k.startswith("results/logs/") and k.endswith(".json")]) == 2       # two records
    with zipfile.ZipFile(MIXED) as z:
        assert sorted(z.namelist()) == sorted(e)
        assert all(z.read(k) == v for k, v in e.items() if not k.endswith(".parquet"))


def test_a_zip_carrying_the_committed_first_session_lands_only_this_sessions_runs(repo, scratch, tmp_path):
    before = _first_run_in(repo, scratch, tmp_path)
    res = _land(MIXED, repo, scratch, dest="results/n21-run2")
    assert res.problems == [] and res.landed
    runs, warm = _second_ids()
    assert res.run_ids == runs and res.warmup_run_ids == warm
    first = sorted(p.name for p in (repo / "results" / "raw").iterdir())
    assert res.carried == sorted([f"raw/{rid}" for rid in first]
                                 + [f"logs/{maker.STAMP}-vllm.json", f"logs/{maker.STAMP}-vllm.log"])
    run2 = repo / "results" / "n21-run2"
    assert sorted(p.name for p in (run2 / "raw").iterdir()) == runs
    assert sorted(p.name for p in (run2 / "logs").iterdir()) == [f"{maker.SECOND}-vllm.json", f"{maker.SECOND}-vllm.log"]
    after = {p.relative_to(repo): p.read_bytes() for p in (repo / "results").rglob("*")
             if p.is_file() and run2 not in p.parents}
    assert after == before                                    # the first run's files: not one byte changed


def test_the_landed_spread_tables_and_manifest_are_this_sessions_alone(repo, scratch, tmp_path):
    _first_run_in(repo, scratch, tmp_path)
    res = _land(MIXED, repo, scratch, dest="results/n21-run2")
    assert res.landed, res.problems
    run2 = repo / "results" / "n21-run2"
    alone = maker.build_entries(stamp=maker.SECOND)        # the same session zipped from a clean results/
    assert json.loads((run2 / "spread.json").read_text()) == json.loads(alone["results/spread.json"])
    assert spread_report(run2, threshold_pct=5.0, expect_concurrency=(1, 4, 16), min_repeats=3, write=False) == \
        json.loads((run2 / "spread.json").read_text())
    manifest = json.loads((run2 / "manifest.json").read_text())
    runs, warm = _second_ids()
    assert manifest["runs"] == runs and manifest["warmup_runs"] == warm
    assert sorted(pd.read_parquet(run2 / "tidy" / "runs.parquet")["run_id"]) == runs
    assert set(pd.read_parquet(run2 / "tidy" / "requests.parquet")["run_id"]) == set(runs)
    with zipfile.ZipFile(MIXED) as z:                     # the zip's own spread: archived, named for what it is
        assert (run2 / ARCHIVED).read_bytes() == z.read("results/spread.json")
    text = render(res)
    assert f"results/n21-run2/{ARCHIVED}" in text and "never the result" in text
    assert "9 run folder(s) and 2 log file(s) from the checkout" in text and "byte-identical" in text
    assert "rebuilt from this session's runs alone" in text
    assert spread_line_of(alone) in text


def spread_line_of(entries) -> str:
    from ibench.land import _spread_line
    return _spread_line(json.loads(entries["results/spread.json"]))


def test_a_zip_of_this_session_alone_lands_its_own_spread_and_archives_nothing(repo, scratch, tmp_path):
    _first_run_in(repo, scratch, tmp_path)
    res = _land(_second_zip(tmp_path), repo, scratch, dest="results/n21-run2")
    assert res.landed and res.carried == []
    assert not (repo / "results" / "n21-run2" / ARCHIVED).exists()
    assert "from the checkout" not in render(res)


@pytest.mark.parametrize("member", ["requests.jsonl", "run.json", "gpu.jsonl"])
def test_a_carried_run_folder_that_differs_from_the_committed_one_is_refused(member, repo, scratch, tmp_path):
    _first_run_in(repo, scratch, tmp_path)
    rid = maker.run_id_for(4, 1)
    e = maker.mixed_entries()
    e[f"results/raw/{rid}/{member}"] = e[f"results/raw/{rid}/{member}"].replace(b"{", b"{ ", 1)
    res = _land(_zip(tmp_path, e), repo, scratch, dest="results/n21-run2", apply=False)
    assert f"raw/{rid} in the zip differs from the committed results/raw/{rid}" in "\n".join(res.problems), \
        res.problems


def test_a_carried_run_folder_missing_a_file_is_refused(repo, scratch, tmp_path):
    _first_run_in(repo, scratch, tmp_path)
    rid = maker.run_id_for(1, 0)
    e = maker.mixed_entries()
    e.pop(f"results/raw/{rid}/gpu.jsonl")
    res = _land(_zip(tmp_path, e), repo, scratch, dest="results/n21-run2", apply=False)
    assert f"raw/{rid} in the zip differs from the committed results/raw/{rid}" in "\n".join(res.problems), \
        res.problems


def test_a_carried_log_that_differs_from_the_committed_one_is_refused(repo, scratch, tmp_path):
    _first_run_in(repo, scratch, tmp_path)
    name = f"logs/{maker.STAMP}-vllm.log"
    e = maker.mixed_entries()
    e[f"results/{name}"] += b"edited\n"
    res = _land(_zip(tmp_path, e), repo, scratch, dest="results/n21-run2", apply=False)
    assert f"{name} in the zip differs from the committed results/{name}" in "\n".join(res.problems), res.problems


def test_run_folders_that_are_neither_committed_nor_this_sessions_are_refused(repo, scratch, tmp_path):
    res = _land(MIXED, repo, scratch, dest="results/n21-run2", apply=False)       # nothing committed: all unknown
    text = "\n".join(res.problems)
    for rid in (maker.run_id_for(c, r) for c in (1, 4, 16) for r in range(3)):
        assert f"raw/{rid} is neither this session's (bench record logs/{maker.SECOND}-vllm.json) nor a " \
               "committed run under results/" in text, res.problems
    assert not res.landed


def test_an_unknown_warmup_folder_is_refused(repo, scratch, tmp_path):
    _first_run_in(repo, scratch, tmp_path)
    e = maker.mixed_entries()
    src, other = maker.warmup_id_for(4, maker.SECOND), maker.warmup_id_for(4, "20000104T000000Z")
    for name in [k for k in e if f"results/warmup/{src}/" in k]:
        e[name.replace(src, other)] = e[name].replace(src.encode(), other.encode())
    res = _land(_zip(tmp_path, e), repo, scratch, dest="results/n21-run2", apply=False)
    assert f"warmup/{other} is neither this session's" in "\n".join(res.problems), res.problems


def test_a_partial_session_with_an_unknown_run_folder_is_refused(repo, scratch, tmp_path):
    e = maker.build_entries([(1, 0)], failed_step="bench")
    extra = maker.build_entries(stamp="20000104T000000Z")
    rid = maker.run_id_for(4, 0, "20000104T000000Z")
    e.update({k: v for k, v in extra.items() if f"results/raw/{rid}/" in k})
    res = _land(_zip(tmp_path, e), repo, scratch, apply=False)
    assert f"raw/{rid} is neither this session's" in "\n".join(res.problems), res.problems


# ---------------------------------------------------------------- the rerun's contract test (IB-02's proof, D-8)

def _point(monkeypatch, repo):
    monkeypatch.setattr(first_run, "ROOT", repo)
    monkeypatch.setattr(first_run, "RESULTS", repo / "results")
    monkeypatch.setattr(first_run, "RERUN", repo / "results" / "n21-run2")


def test_the_rerun_contract_test_skips_until_the_second_run_lands(repo, monkeypatch):
    _point(monkeypatch, repo)
    with pytest.raises(pytest.skip.Exception, match="second"):
        first_run.test_the_rerun_with_warmup_is_committed_with_its_spread_report()


def _landed_rerun(repo, scratch, tmp_path, monkeypatch):
    _first_run_in(repo, scratch, tmp_path)
    res = _land(_second_zip(tmp_path), repo, scratch, dest="results/n21-run2")
    assert res.landed, res.problems
    _point(monkeypatch, repo)
    monkeypatch.setattr(first_run, "PINNED_PREREG_SHA256", hashlib.sha256((repo / "docs" / "prereg.md").read_bytes())
                        .hexdigest())
    with pytest.raises(AssertionError, match="compute-log"):
        first_run.test_the_rerun_with_warmup_is_committed_with_its_spread_report()
    log = repo / "docs" / "compute-log.md"
    log.write_text(log.read_text().rstrip("\n") + "\n" + res.log_row + "\n")
    first_run.test_the_rerun_with_warmup_is_committed_with_its_spread_report()
    return repo / "results" / "n21-run2"


def test_the_landed_rerun_satisfies_its_contract_test_pass_or_fail(repo, scratch, tmp_path, monkeypatch):
    _landed_rerun(repo, scratch, tmp_path, monkeypatch)


def test_the_rerun_contract_test_fails_without_a_warmup_pass_per_level(repo, scratch, tmp_path, monkeypatch):
    run2 = _landed_rerun(repo, scratch, tmp_path, monkeypatch)
    shutil.rmtree(next((run2 / "warmup").iterdir()))
    build(run2)
    with pytest.raises(AssertionError, match="warm-up"):
        first_run.test_the_rerun_with_warmup_is_committed_with_its_spread_report()


def test_the_rerun_contract_test_fails_a_warmup_pass_that_started_after_its_r0(repo, scratch, tmp_path, monkeypatch):
    run2 = _landed_rerun(repo, scratch, tmp_path, monkeypatch)
    name = run2 / "warmup" / maker.warmup_id_for(16, "20000103T000000Z") / "run.json"
    doc = json.loads(name.read_text())
    doc["measured_t0_unix"] = maker.t0_for(16, 0) + 1
    name.write_text(json.dumps(doc))
    with pytest.raises(AssertionError, match="not before its level's r0"):
        first_run.test_the_rerun_with_warmup_is_committed_with_its_spread_report()


def test_the_rerun_contract_test_fails_a_level_configured_unlike_the_first_run(repo, scratch, tmp_path, monkeypatch):
    _landed_rerun(repo, scratch, tmp_path, monkeypatch)
    tidy = repo / "results" / "tidy" / "runs.parquet"
    runs = pd.read_parquet(tidy)
    runs.loc[runs["concurrency"] == 4, "config_hash"] = "ab" * 32
    runs.to_parquet(tidy)
    with pytest.raises(AssertionError, match="like-for-like") as exc:
        first_run.test_the_rerun_with_warmup_is_committed_with_its_spread_report()
    assert f"config_hash {maker.hash_for(4)} differs from the first run's {'ab' * 32}" in str(exc.value)


def test_the_rerun_contract_test_fails_a_session_on_another_prereg(repo, scratch, tmp_path, monkeypatch):
    _landed_rerun(repo, scratch, tmp_path, monkeypatch)
    monkeypatch.setattr(first_run, "PINNED_PREREG_SHA256", "0" * 64)
    with pytest.raises(AssertionError, match="prereg"):
        first_run.test_the_rerun_with_warmup_is_committed_with_its_spread_report()


# ---------------------------------------------------------------- the notebook: the new tag, the pinned prereg

def _code() -> str:
    nb = json.loads(NB.read_text())
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_the_notebook_pins_the_sha256_of_this_prereg():
    m = re.search(r'^PREREG_SHA256 = "([0-9a-f]{64})"', _code(), re.MULTILINE)
    assert m, "the notebook pins the prereg it runs under"
    assert m.group(1) == hashlib.sha256(maker.n21_prereg()).hexdigest()
    assert m.group(1) == first_run.PINNED_PREREG_SHA256
    # N3.1 only appended amendment 2: every byte the N2.1 notebook pinned is still the head of docs/prereg.md
    now = (ROOT / "docs" / "prereg.md").read_bytes()
    assert now.startswith(maker.n21_prereg()) and b"## Amendment 2: the N3.1 sweep" in now[len(maker.n21_prereg()):]


def test_the_notebook_runs_the_warmup_pass_and_otherwise_the_first_runs_shape():
    cmds = [m.group(1) for m in re.finditer(r'/bin/ibench ([^"]+)"', _code())]
    import shlex
    bench = next(cli._parser().parse_args([re.sub(r"\{(\w+)\}", "1", a) for a in shlex.split(c)])
                 for c in cmds if c.startswith("bench"))
    assert bench.warmup_pass is True
    assert (bench.requests, bench.warmup, bench.repeats, bench.concurrency) == (64, 20, 3, [1, 4, 16])
    assert (bench.precision, bench.tp, bench.cell, bench.provider) == ("fp16", 1, "short", "kaggle")


def _setup_ns(tmp_path, prereg: bytes):
    ns: dict = {}
    nb = json.loads(NB.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    exec(cells[0], ns)                                         # noqa: S102 - our own notebook
    ns["WORK"] = str(tmp_path / "working")
    ns["REPO"] = str(tmp_path / "working" / "inference-bench")
    (Path(ns["REPO"]) / "docs").mkdir(parents=True)
    (Path(ns["REPO"]) / "docs" / "prereg.md").write_bytes(prereg)
    line = next(ln for ln in cells[3].splitlines() if "PREREG_SHA256" in ln and ln.startswith("measured("))
    return ns, line


@pytest.fixture
def _keep_env(monkeypatch):
    import os
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        monkeypatch.setenv(key, os.environ.get(key, "unset-by-test"))


def test_the_setup_step_passes_on_the_pinned_prereg(tmp_path, _keep_env):
    ns, line = _setup_ns(tmp_path, maker.n21_prereg())
    exec(line, ns)                                             # noqa: S102
    assert ns["FAILED"] is None and ns["EXIT"]["setup"] == 0


def test_the_setup_step_fails_and_records_it_on_any_other_prereg(tmp_path, _keep_env):
    ns, line = _setup_ns(tmp_path, maker.n21_prereg() + b"\nedited after the pin\n")
    exec(line, ns)                                             # noqa: S102
    assert ns["FAILED"]["step"] == "setup" and "prereg" in " ".join(ns["FAILED"]["tail"])


# ---------------------------------------------------------------- the records: D-8, the prereg note, closing N2.1

OWNER_WORDS = ("Record a decision and a prereg note first: one untimed warm-up pass per level, then the same 3 timed "
               "repeats at the same 5%. One more free Kaggle run, about 10 min. Both runs are published, and N2.1 "
               "closes on the second.")


def test_d8_records_the_owners_decision_verbatim_dated_and_cited():
    text = (ROOT / "docs" / "decisions.md").read_text()
    d8 = text.split("## D-8:", 1)[1].split("\n## ", 1)[0]
    assert OWNER_WORDS in d8 and "Rerun with warm-up (Recommended)" in d8
    assert "2026-12-09" in d8 and "question widget" in d8 and "owner" in d8


def test_the_prereg_amendment_comes_with_the_same_5_percent_and_the_warmup_pass():
    from ibench.prereg import prereg_unfilled
    text = (ROOT / "docs" / "prereg.md").read_text()
    head, amendment = text.split("## Amendment 1", 1)
    assert "within 5%" in head and "within 5%" in amendment
    assert "warm-up pass" in amendment and "never scored" in amendment and "D-8" in amendment
    assert "2026-12-09" in amendment
    assert prereg_unfilled(ROOT) == []


def _closing_texts() -> dict[str, str]:
    spec = (ROOT / "Inference Bench Tech Spec.md").read_text()
    graph = (ROOT / "docs" / "graph" / "graph.md").read_text()
    catalog = (ROOT / "docs" / "graph" / "catalog.tsv").read_text()
    criteria = (ROOT / "specs" / "N2.1-first-gpu-run" / "criteria.md").read_text()
    return {
        "criteria.md": next(ln for ln in criteria.splitlines() if "real run" in ln or "second run" in ln),
        "Tech Spec M2": next(ln for ln in spec.splitlines() if ln.startswith("- **M2 ")),
        "graph.md": next(ln for ln in graph.splitlines() if ln.startswith("| **N2.1**")),
        "catalog IB-02": next(ln for ln in catalog.splitlines() if ln.startswith("IB-02\t")).split("\t")[4],
    }


@pytest.mark.parametrize("where", ["criteria.md", "Tech Spec M2", "graph.md", "catalog IB-02"])
def test_each_text_says_n21_closes_on_the_second_run_published_pass_or_fail(where):
    line = _closing_texts()[where]
    assert "closes on the second run" in line and "pass or fail" in line, line
    assert "within the spread threshold" not in line and "within the prereg spread" not in line, line


def test_the_catalog_points_ib02s_contract_proof_at_the_rerun():
    row = next(ln for ln in (ROOT / "docs" / "graph" / "catalog.tsv").read_text().splitlines()
               if ln.startswith("IB-02\t")).split("\t")
    assert row[2] == "green"                                   # flipped after the rerun's verifier PASS (D-8.6)
    assert 'contract=tests/test_n21_first_run.py›"test_the_rerun_with_warmup_is_committed_with_its_spread_report"' \
        in row[3]


TOUCHED = ["docs/decisions.md", "docs/prereg.md", "Inference Bench Tech Spec.md", "docs/graph/graph.md",
           "docs/graph/catalog.tsv", "specs/N2.1-first-gpu-run/criteria.md", "specs/N2.1-first-gpu-run/spec.md",
           "specs/N2.1-first-gpu-run/tasks.md", "specs/N2.1-first-gpu-run/RUN-STATE.md", "changelog.md",
           "notebooks/kaggle/n21_first_gpu_run.ipynb"]


@pytest.mark.parametrize("rel", TOUCHED)
def test_the_owner_is_the_owner_not_he_him_or_his(rel):
    text = (ROOT / rel).read_text()
    hits = re.findall(r"\b(?:he|him|his|himself)\b", text, re.IGNORECASE)
    assert not hits, f"{rel}: {hits}"
