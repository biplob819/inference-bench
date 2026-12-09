"""N2.1: `ibench land` takes the owner's Kaggle zip into results/, or says every reason it cannot.

The zip is untrusted input. Fixtures are synthetic (tests/fixtures/make_land_fixtures.py); nothing here is a real
result. Each guard has a test that fails when the guard is removed (L-2); the counts are in RUN-STATE."""
from __future__ import annotations

import importlib.util
import json
import stat
import subprocess
import zipfile
from pathlib import Path

import pytest

from ibench import cli
from ibench import land as land_mod
from ibench.land import N21, Limits, land, render

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures" / "land"
ROOT = HERE.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


maker = _load("make_land_fixtures", HERE / "fixtures" / "make_land_fixtures.py")
first_run = _load("n21_first_run_contract", HERE / "test_n21_first_run.py")

LOG_HEADER = (ROOT / "docs" / "compute-log.md").read_text()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "docs").mkdir(parents=True)
    (r / "docs" / "compute-log.md").write_text(LOG_HEADER)
    (r / "docs" / "prereg.md").write_bytes(maker.n21_prereg())         # the prereg N2.1 ran under
    return r


@pytest.fixture
def tmp_parent(tmp_path):
    p = tmp_path / "scratch"
    p.mkdir()
    return p


@pytest.fixture(scope="module")
def good():
    return maker.build_entries()


def _zip(tmp_path, entries, name="in.zip", **kw):
    return maker.write_zip(tmp_path / name, entries, **kw)


def _edit_json(entries, name, fn):
    out = dict(entries)
    doc = json.loads(out[name])
    fn(doc)
    out[name] = json.dumps(doc, indent=2).encode()
    return out


def _all_run_jsons(entries):
    return [k for k in entries if k.endswith("/run.json")]


def _run(zip_path, repo, tmp_parent, **kw):
    if "contract" not in kw:
        kw.setdefault("tag", maker.TAG)
        kw.setdefault("sha", maker.SHA)
    return land(zip_path, repo, tmp_parent=tmp_parent, **kw)


def _mentions(result, text):
    return any(text in p for p in result.problems)


# ---------------------------------------------------------------- the committed fixtures

def test_committed_fixture_zips_match_the_generator(good):
    """The zips in tests/fixtures/land are what the generator makes (parquet bytes vary by library version, so
    they are compared by member names and by every non-parquet member)."""
    with zipfile.ZipFile(FIX / "n21_valid.zip") as z:
        assert sorted(z.namelist()) == sorted(good)
        for name in good:
            if not name.endswith(".parquet"):
                assert z.read(name) == good[name], name
    with zipfile.ZipFile(FIX / "n21_failed_step.zip") as z:
        session = json.loads(z.read("results/session.json"))
    assert session["failed_step"]
    assert (FIX / "n21_oversize.zip").stat().st_size < 1_000_000  # a bomb that is cheap to keep


# ---------------------------------------------------------------- unsafe archives

@pytest.mark.parametrize("fixture, needle", [
    ("n21_traversal.zip", ".."),
    ("n21_absolute.zip", "absolute"),
    ("n21_symlink.zip", "symlink"),
    ("n21_oversize.zip", "size"),
])
def test_unsafe_archives_are_refused_and_nothing_is_extracted(fixture, needle, repo, tmp_parent, tmp_path):
    res = _run(FIX / fixture, repo, tmp_parent)
    assert not res.landed and res.problems
    assert _mentions(res, needle), res.problems
    assert not (repo / "results").exists()
    assert list(tmp_parent.iterdir()) == []              # the temp folder is removed, not left behind
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "evil2.txt").exists()
    assert not Path("/tmp/ibench-evil.txt").exists()


def test_a_zip_with_several_unsafe_entries_lists_every_one(good, repo, tmp_parent, tmp_path):
    z = _zip(tmp_path, good, extra=[(maker.raw_info("../a.txt"), b"x"), (maker.raw_info("/b.txt"), b"x"),
                                    (maker.raw_info("results/c", stat.S_IFLNK | 0o777), b"/etc/passwd")])
    res = _run(z, repo, tmp_parent)
    for needle in ("a.txt", "b.txt", "results/c"):
        assert _mentions(res, needle), res.problems


@pytest.mark.parametrize("name", ["results\\..\\x.txt", "C:/x.txt", "results/raw/../../x.txt", "./results/x"])
def test_other_path_tricks_are_refused(name, good, repo, tmp_parent, tmp_path):
    res = _run(_zip(tmp_path, good, extra=[(maker.raw_info(name), b"x")]), repo, tmp_parent)
    assert _mentions(res, name), res.problems


def test_special_files_are_refused(good, repo, tmp_parent, tmp_path):
    z = _zip(tmp_path, good, extra=[(maker.raw_info("results/dev", stat.S_IFCHR | 0o644), b"")])
    res = _run(z, repo, tmp_parent)
    assert _mentions(res, "results/dev") and _mentions(res, "not a regular file")


def test_encrypted_members_are_refused(good, repo, tmp_parent, tmp_path):
    z = _zip(tmp_path, good, extra=[(maker.raw_info("results/logs/secret.log"), b"x")])
    maker.mark_encrypted(z, "results/logs/secret.log")
    assert _mentions(_run(z, repo, tmp_parent), "encrypted member")


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_duplicate_members_are_refused(good, repo, tmp_parent, tmp_path):
    z = _zip(tmp_path, good, extra=[(maker.raw_info("results/session.json"), b"{}")])
    assert _mentions(_run(z, repo, tmp_parent), "duplicate member")


def test_only_the_expected_layout_is_accepted(good, repo, tmp_parent, tmp_path):
    z = _zip(tmp_path, good, extra=[(maker.raw_info("evil/run.sh"), b"x"), (maker.raw_info("results/json.py"), b"x"),
                                    (maker.raw_info("results/raw/x y/run.json"), b"{}"),
                                    (maker.raw_info("results/raw/ok/other.json"), b"{}")])
    res = _run(z, repo, tmp_parent)
    for needle in ("evil/run.sh", "results/json.py", "x y", "other.json"):
        assert _mentions(res, needle), (needle, res.problems)
    assert _mentions(res, "layout")


@pytest.mark.parametrize("name", ["results/logs/run.sh", "results/logs/sub/x.log", "results/tidy/evil.py",
                                  "results/tidy/runs.parquet.bak", "results/evil.json", "results/raw/x/y/run.json",
                                  "results/other/", "results/raw/bad name/", "results/raw/x/sub/", "results/logs/.log"])
def test_every_name_outside_the_layout_is_refused(name, good, repo, tmp_parent, tmp_path):
    res = _run(_zip(tmp_path, good, extra=[(maker.raw_info(name), b"" if name.endswith("/") else b"x")]), repo, tmp_parent)
    assert _mentions(res, "outside the expected layout") and _mentions(res, name), res.problems


@pytest.mark.parametrize("limits, needle", [
    (Limits(max_entries=3), "entries"),
    (Limits(max_file_bytes=100), "size"),
    (Limits(max_total_bytes=1000), "total"),
    (Limits(max_zip_bytes=100), "zip is"),
    (Limits(max_name_len=10), "name"),
])
def test_each_size_limit_is_enforced(limits, needle, good, repo, tmp_parent, tmp_path):
    res = _run(_zip(tmp_path, good), repo, tmp_parent, limits=limits)
    assert _mentions(res, needle), res.problems
    assert not (repo / "results").exists()


def test_a_high_compression_ratio_is_refused(repo, tmp_parent, tmp_path, good):
    z = _zip(tmp_path, {**good, "results/logs/zeros.log": b"\0" * (4 * 1024 * 1024)})
    res = _run(z, repo, tmp_parent, limits=Limits(max_ratio=50))
    assert _mentions(res, "ratio"), res.problems


def test_a_member_that_inflates_past_its_cap_while_reading_is_refused(good, repo, tmp_parent, tmp_path, monkeypatch):
    """A header can lie about the size; extraction counts the bytes it really writes."""
    import ibench.land as L
    monkeypatch.setattr(L, "_header_problems", lambda *a, **k: [])        # pretend the header check passed
    res = _run(_zip(tmp_path, good), repo, tmp_parent, limits=Limits(max_file_bytes=100))
    assert _mentions(res, "while extracting"), res.problems
    assert not (repo / "results").exists() and list(tmp_parent.iterdir()) == []


def test_extraction_never_writes_outside_its_folder_even_if_the_header_scan_is_skipped(repo, tmp_parent, tmp_path,
                                                                                       monkeypatch):
    """Defence in depth: the extraction loop checks every target path itself (an absolute name is joined under the
    folder, so it cannot escape either)."""
    import ibench.land as L
    monkeypatch.setattr(L, "_header_problems", lambda *a, **k: [])
    res = _run(FIX / "n21_traversal.zip", repo, tmp_parent)
    assert _mentions(res, "outside the extraction folder"), res.problems
    _run(FIX / "n21_absolute.zip", repo, tmp_parent)
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "evil2.txt").exists()
    assert not Path("/tmp/ibench-evil.txt").exists()


def test_the_total_byte_cap_is_also_counted_while_extracting(good, repo, tmp_parent, tmp_path, monkeypatch):
    import ibench.land as L
    monkeypatch.setattr(L, "_header_problems", lambda *a, **k: [])
    res = _run(_zip(tmp_path, good), repo, tmp_parent, limits=Limits(max_total_bytes=2000))
    assert _mentions(res, "while extracting"), res.problems


@pytest.mark.parametrize("content", [b"not a zip at all", b""])
def test_a_broken_zip_is_one_clear_problem(content, repo, tmp_parent, tmp_path):
    p = tmp_path / "bad.zip"
    p.write_bytes(content)
    res = _run(p, repo, tmp_parent)
    assert res.problems and _mentions(res, "not a readable zip")


def test_a_missing_file_is_one_clear_problem(repo, tmp_parent, tmp_path):
    assert _mentions(_run(tmp_path / "nope.zip", repo, tmp_parent), "no such file")


# ---------------------------------------------------------------- the valid zip lands

def test_the_valid_zip_passes_and_lands_where_the_contract_test_looks(repo, tmp_parent):
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent)
    assert res.problems == [] and res.landed and not res.partial
    assert len(res.run_ids) == 9
    results = repo / "results"
    for rel in ("tidy/runs.parquet", "tidy/requests.parquet", "tidy/gpu_samples.parquet", "manifest.json",
                "spread.json", "session.json", "pip-freeze.txt"):
        assert (results / rel).is_file(), rel
    assert sorted(p.name for p in (results / "raw").iterdir()) == sorted(res.run_ids)
    assert not (results / "partial.json").exists()
    assert list(tmp_parent.iterdir()) == []
    assert sorted(p.name for p in repo.iterdir()) == ["docs", "results"]    # no staging folder left in the checkout
    assert not [p for p in results.rglob("*") if p.is_file() and p.stat().st_mode & 0o111]  # nothing executable


def test_landed_results_and_the_drafted_row_satisfy_the_contract_test(repo, tmp_parent, monkeypatch):
    """IB-02's real contract test, pointed at the landed tree, passes once the drafted row is in compute-log.md."""
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent)
    monkeypatch.setattr(first_run, "ROOT", repo)
    monkeypatch.setattr(first_run, "RESULTS", repo / "results")
    with pytest.raises(AssertionError, match="compute-log"):           # without the row the test refuses
        first_run.test_first_gpu_run_is_committed_with_its_spread_report()
    log = repo / "docs" / "compute-log.md"
    log.write_text(log.read_text().rstrip("\n") + "\n" + res.log_row + "\n")
    first_run.test_first_gpu_run_is_committed_with_its_spread_report()


def test_the_drafted_row_has_date_platform_hours_cost_and_every_run_id(repo, tmp_parent):
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent)
    cells = [c.strip() for c in res.log_row.strip().strip("|").split("|")]
    assert len(cells) == 7                                           # the table's seven columns
    assert cells[0] == "2000-01-02" and cells[1] == "Kaggle"
    assert "T4" in cells[2] and "1 used of 2 on the host" in cells[2]      # GPUs used, then the host's
    assert cells[3] == "0.5" and cells[4] == "0"
    assert "PARTIAL" not in res.log_row
    for rid in res.run_ids:
        assert rid in cells[6]


def test_the_tool_never_edits_the_log_the_catalog_or_git(repo, tmp_parent):
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "base"],
                   cwd=repo, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False).stdout
    before = (repo / "docs" / "compute-log.md").read_text()
    assert _run(FIX / "n21_valid.zip", repo, tmp_parent).landed
    assert (repo / "docs" / "compute-log.md").read_text() == before
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False).stdout
    assert [ln[3:] for ln in status.splitlines()] == ["results/"]    # untracked results only; nothing staged
    assert subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False).stdout == head


def test_check_only_copies_nothing(repo, tmp_parent):
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent, apply=False)
    assert res.problems == [] and not res.landed and res.log_row
    assert not (repo / "results").exists()


def test_a_run_id_that_already_exists_is_never_overwritten(repo, tmp_parent):
    assert _run(FIX / "n21_valid.zip", repo, tmp_parent).landed
    marker = repo / "results" / "raw" / maker.run_id_for(1, 0) / "run.json"
    before = marker.read_bytes()
    marker.write_bytes(before + b" ")                                 # a later edit that a second landing would undo
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent)
    assert not res.landed and _mentions(res, maker.run_id_for(1, 0)) and _mentions(res, "already exists")
    assert marker.read_bytes() == before + b" "


def test_a_non_empty_results_folder_is_refused(repo, tmp_parent):
    (repo / "results").mkdir()
    (repo / "results" / "spread.json").write_text("{}")
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent)
    assert not res.landed and _mentions(res, "results/ is not empty")
    assert (repo / "results" / "spread.json").read_text() == "{}"


def test_a_run_id_already_in_the_compute_log_is_refused(repo, tmp_parent):
    log = repo / "docs" / "compute-log.md"
    log.write_text(log.read_text() + f"| x | y | z | 1 | 0 | w | {maker.run_id_for(4, 1)} |\n")
    assert _mentions(_run(FIX / "n21_valid.zip", repo, tmp_parent), "compute-log")


def test_results_that_is_a_file_or_a_symlink_is_refused(repo, tmp_parent, tmp_path):
    (repo / "results").write_text("x")
    assert _mentions(_run(FIX / "n21_valid.zip", repo, tmp_parent), "not a plain folder")
    (repo / "results").unlink()
    (tmp_path / "elsewhere").mkdir()
    (repo / "results").symlink_to(tmp_path / "elsewhere")
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent)
    assert _mentions(res, "not a plain folder") and list((tmp_path / "elsewhere").iterdir()) == []


def test_an_empty_results_folder_is_fine(repo, tmp_parent):
    (repo / "results").mkdir()
    assert _run(FIX / "n21_valid.zip", repo, tmp_parent).landed


# ---------------------------------------------------------------- the contract: every problem is listed

def _nan_requests(e):
    name = next(k for k in e if k.endswith("requests.jsonl"))
    out = dict(e)
    out[name] = e[name].replace(b'"ttft_ms": 40.0', b'"ttft_ms": NaN', 1)
    return out


def _drop(*names):
    return lambda e: {k: v for k, v in e.items() if k not in names}


def _each_run(field, value):
    def go(e):
        out = dict(e)
        for name in _all_run_jsons(e):
            out = _edit_json(out, name, lambda d: d.__setitem__(field, value))
        return out
    return go


def _edit_runs(entries, edits):
    """edits: run-id substring -> (field, value), applied to the matching runs' run.json."""
    out = dict(entries)
    for key in _all_run_jsons(entries):
        for part, (field_, value) in edits.items():
            if part in key:
                out = _edit_json(out, key, lambda d, f=field_, v=value: d.__setitem__(f, v))
    return out


def _one_run(field, value):
    return lambda e: _edit_json(e, _all_run_jsons(e)[0], lambda d: d.__setitem__(field, value))


def _session(field, value):
    return lambda e: _edit_json(e, "results/session.json", lambda d: d.__setitem__(field, value))


def _del_session(field):
    return lambda e: _edit_json(e, "results/session.json", lambda d: d.pop(field))


def _without_gpu(e):
    return {k: v for k, v in e.items() if not (k.endswith("gpu.jsonl") and "-c4-r1-" in k)}


def _spread(fn):
    return lambda e: _edit_json(e, "results/spread.json", fn)


def _short_requests(e):
    name = next(k for k in e if k.endswith("requests.jsonl"))
    return {**e, name: b"".join(e[name].splitlines(keepends=True)[:-1])}


BREAKS = [
    ("git_sha is another commit", _each_run("git_sha", "f" * 40), "git_sha"),
    ("git_sha is abbreviated", _each_run("git_sha", maker.SHA[:7]), "git_sha"),
    ("git_sha is unknown", _each_run("git_sha", "unknown"), "git_sha"),
    ("one run has another git_sha", _one_run("git_sha", "a" * 40), "git_sha"),
    ("engine is the mock", _each_run("engine", "mock"), "engine"),
    ("engine is another engine", _each_run("engine", "sglang"), "engine"),
    ("simulated", _each_run("simulated", True), "simulated"),
    ("wrong precision", _each_run("precision", "awq"), "precision"),
    ("wrong model", _each_run("model", "other/model"), "model"),
    ("wrong provider", _each_run("provider", "local"), "provider"),
    ("prefix cache on", _each_run("prefix_cache", True), "prefix_cache"),
    ("every run decoded speculatively", _each_run("speculative_config", '{"method":"ngram"}'), "speculative_config"),
    ("one run decoded speculatively", _one_run("speculative_config", '{"method":"ngram"}'), "speculative_config"),
    ("no engine version", _each_run("engine_version", ""), "engine_version"),
    ("engine version unknown", _each_run("engine_version", "unknown"), "engine_version"),
    ("no gpu", _each_run("gpu_name", "none"), "gpu_name"),
    ("not a T4", _each_run("gpu_name", "A100"), "T4"),
    ("no driver", _each_run("driver", "n/a"), "driver"),
    ("driver not in session", _each_run("driver", "999.99"), "driver"),
    ("run.json field missing", lambda e: _edit_json(e, _all_run_jsons(e)[0], lambda d: d.pop("seed")), "seed"),
    ("run.json type wrong", _one_run("repeat", "0"), "repeat"),
    ("NaN in requests", _nan_requests, "NaN"),
    ("NaN in session hours", lambda e: {**e, "results/session.json":
                                        e["results/session.json"].replace(b'"session_hours": 0.5', b'"session_hours": NaN')}, "NaN"),
    ("NaN in spread.json", lambda e: {**e, "results/spread.json": e["results/spread.json"].replace(b'"all_pass"', b'"x": NaN, "all_pass"')},
     "NaN"),
    ("request count off", _short_requests, "rows, want"),
    ("no gpu samples", _without_gpu, "gpu.jsonl"),
    ("run missing", lambda e: {k: v for k, v in e.items() if "-c16-r2-" not in k}, "9 runs"),
    ("session.json missing", _drop("results/session.json"), "session.json"),
    ("session tag wrong", _session("tag", "v0.1.0"), "tag"),
    ("session without a T4", _session("gpus", ["A100, 1.0, 40 GiB"]), "T4"),
    ("session without gpus", _session("gpus", []), "gpus must be"),
    ("session hours negative", _session("session_hours", -1), "session_hours"),
    ("session vllm differs from runs", _session("vllm", "9.9.9"), "vllm"),
    ("session field missing", _del_session("vllm"), "vllm"),
    ("failed_step has a wrong type", _session("failed_step", 7), "failed_step"),
    ("prereg_sha256 is wrong", _session("prereg_sha256", "0" * 64), "prereg_sha256"),
    ("spread threshold is not the prereg's", _spread(lambda d: d.__setitem__("threshold_pct", 10.0)), "threshold"),
    ("spread.json disagrees with the raw runs", _spread(lambda d: d["configs"][next(iter(d["configs"]))].__setitem__("repeats", 99)),
     "spread.json"),
    ("manifest names another run", lambda e: _edit_json(e, "results/manifest.json", lambda d: d["runs"].pop()), "manifest"),
    ("tidy table tampered", lambda e: {**e, "results/tidy/runs.parquet": e["results/tidy/runs.parquet"] + b"x"}, "sha256"),
    ("tidy table missing", _drop("results/tidy/requests.parquet"), "requests.parquet"),
    ("spread.json missing", _drop("results/spread.json"), "spread.json"),
    ("manifest missing", _drop("results/manifest.json"), "manifest.json"),
    ("no engine log", lambda e: {k: v for k, v in e.items() if "/logs/" not in k}, "log"),
    ("raw folder name differs from run_id", lambda e: {(k.replace(maker.run_id_for(1, 0), "renamed-run") if "-c1-r0-" in k else k): v
                                                       for k, v in e.items()}, "raw/renamed-run/run.json: run_id"),
]


def _precise(needle: str, name: str) -> str:
    """A bare field name also appears in other messages (session.json, layout); name the run.json message."""
    fields = {"git_sha", "engine", "simulated", "precision", "model", "provider", "prefix_cache", "engine_version",
              "gpu_name", "driver", "cuda", "cell", "mode", "tp_size", "spec_decode", "gpu_count", "concurrency", "repeat",
              *RUN_PROVENANCE}
    if needle == "T4":
        return "run.json gpu_name is" if "session" not in name else needle
    skip = ("session", "differs", "not in session", "type wrong", "manifest", "bench record")
    if needle in fields and not any(k in name for k in skip):
        return f"run.json {needle} is"
    return needle


@pytest.mark.parametrize("name, mutate, needle", BREAKS, ids=[b[0] for b in BREAKS])
def test_each_contract_break_is_reported(name, mutate, needle, repo, tmp_parent, tmp_path):
    needle = _precise(needle, name)
    res = _run(_zip(tmp_path, mutate(maker.build_entries())), repo, tmp_parent)
    assert not res.landed and _mentions(res, needle), (name, res.problems)
    assert not (repo / "results").exists()


def test_a_zip_with_several_breaks_lists_all_of_them(repo, tmp_parent, tmp_path):
    e = maker.build_entries()
    e = _each_run("git_sha", "f" * 40)(e)
    e = _session("tag", "v0.1.0")(e)
    e = _drop("results/spread.json")(e)
    e = _each_run("driver", "n/a")(e)
    res = _run(_zip(tmp_path, e), repo, tmp_parent)
    for needle in ("git_sha", "tag", "spread.json", "driver"):
        assert _mentions(res, needle), (needle, res.problems)
    assert len(res.problems) >= 4


def test_a_good_prereg_sha256_in_the_session_is_accepted(good, repo, tmp_parent, tmp_path):
    import hashlib
    sha = hashlib.sha256((repo / "docs" / "prereg.md").read_bytes()).hexdigest()
    res = _run(_zip(tmp_path, _session("prereg_sha256", sha)(good)), repo, tmp_parent, apply=False)
    assert res.problems == [], res.problems


def _git_repo_with_prereg(repo):
    for cmd in (["init", "-q"], ["add", "."], ["commit", "-qm", "prereg"]):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *cmd], cwd=repo, check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def test_the_prereg_sha_comes_from_the_commit_the_run_used_not_the_working_tree(repo, tmp_parent, tmp_path, monkeypatch):
    import dataclasses
    import hashlib
    sha = _git_repo_with_prereg(repo)
    committed = hashlib.sha256((repo / "docs" / "prereg.md").read_bytes()).hexdigest()
    (repo / "docs" / "prereg.md").write_text("changed after the run")
    contract = dataclasses.replace(N21, git_sha=sha, tag=maker.TAG)
    monkeypatch.setattr(maker, "SHA", sha)
    # uncached: carries this sha
    entries = maker._build_entries.__wrapped__(tuple(maker.FULL), None, True, 0.5, True, maker.STAMP)
    entries = _session("prereg_sha256", committed)(entries)
    res = _run(_zip(tmp_path, entries), repo, tmp_parent, contract=contract, apply=False)
    assert res.problems == [], res.problems
    assert f"prereg sha256 {committed[:12]}" in res.log_row                    # the committed file, not the edited one
    assert any("differs from the version at commit" in w for w in res.warnings)
    working = hashlib.sha256((repo / "docs" / "prereg.md").read_bytes()).hexdigest()
    bad = _run(_zip(tmp_path, _session("prereg_sha256", working)(entries), name="c.zip"), repo, tmp_parent,
               contract=contract, apply=False)
    assert _mentions(bad, "prereg_sha256")


def test_a_missing_prereg_sha256_is_a_problem_and_only_a_warning_when_partial(repo, tmp_parent, tmp_path, good):
    res = _run(_zip(tmp_path, _session("prereg_sha256", None)(good)), repo, tmp_parent, apply=False)
    assert _mentions(res, "prereg_sha256")
    partial = _session("prereg_sha256", None)(maker.build_entries(maker.PARTIAL, failed_step="bench"))
    res = _run(_zip(tmp_path, partial, name="p.zip"), repo, tmp_parent, apply=False)
    assert res.problems == [] and any("prereg_sha256" in w for w in res.warnings)


def test_a_spread_that_fails_the_threshold_still_lands(repo, tmp_parent, tmp_path):
    """Results are published pass or fail: a failing spread is reported, never a reason to refuse."""
    res = _run(_zip(tmp_path, maker.build_entries(ttft_step=10.0)), repo, tmp_parent)
    assert res.problems == [] and res.landed
    assert json.loads((repo / "results" / "spread.json").read_text())["all_pass"] is False
    assert "spread FAIL" in res.log_row and "spread FAIL" in render(res)


def test_failed_requests_are_a_warning_not_a_refusal(repo, tmp_parent, tmp_path):
    e = maker.build_entries()
    name = next(k for k in e if k.endswith("requests.jsonl"))
    lines = e[name].splitlines()
    bad = json.loads(lines[0])
    bad.update(ok=False, error="timeout", ttft_ms=None, e2e_ms=None, itl_ms_mean=None, itl_ms_p95=None, tpot_ms=None)
    lines[0] = json.dumps(bad).encode()
    e[name] = b"\n".join(lines) + b"\n"
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert any("failed request" in w for w in res.warnings)


# ---------------------------------------------------------------- a failed run lands, labelled partial

def test_a_failed_step_zip_lands_marked_partial(repo, tmp_parent):
    res = _run(FIX / "n21_failed_step.zip", repo, tmp_parent)
    assert res.problems == [] and res.landed and res.partial
    assert len(res.run_ids) == 4
    marker = json.loads((repo / "results" / "partial.json").read_text())
    assert marker["partial"] is True and "concurrency 4" in marker["failed_step"]
    assert sorted(marker["run_ids"]) == sorted(res.run_ids)
    assert "PARTIAL" in res.log_row and "concurrency 4" in res.log_row
    for rid in res.run_ids:
        assert rid in res.log_row


def test_a_partial_landing_cannot_satisfy_the_contract_test(repo, tmp_parent, monkeypatch):
    res = _run(FIX / "n21_failed_step.zip", repo, tmp_parent)
    monkeypatch.setattr(first_run, "ROOT", repo)
    monkeypatch.setattr(first_run, "RESULTS", repo / "results")
    log = repo / "docs" / "compute-log.md"
    log.write_text(log.read_text() + res.log_row + "\n")
    with pytest.raises(AssertionError):
        first_run.test_first_gpu_run_is_committed_with_its_spread_report()


def test_a_partial_run_with_no_tables_still_lands(repo, tmp_parent, tmp_path):
    e = maker.build_entries([], failed_step="engine never became healthy", tidy=False)
    res = _run(_zip(tmp_path, e), repo, tmp_parent)
    assert res.problems == [] and res.landed and res.partial and res.run_ids == []
    assert (repo / "results" / "partial.json").is_file()


def test_the_failed_step_can_be_given_on_the_command_line(repo, tmp_parent, tmp_path):
    """A notebook that stopped before its session cell recorded no failure; the owner names the step."""
    e = maker.build_entries(maker.PARTIAL)
    res = _run(_zip(tmp_path, e), repo, tmp_parent, failed_step="bench cell died at repeat 1")
    assert res.problems == [] and res.partial and "bench cell died" in res.log_row


def test_a_short_run_without_a_failed_step_is_refused_and_says_how_to_land_it(repo, tmp_parent, tmp_path):
    res = _run(_zip(tmp_path, maker.build_entries(maker.PARTIAL)), repo, tmp_parent)
    assert _mentions(res, "9 runs") and _mentions(res, "--failed-step")


def test_a_partial_zip_without_session_json_lands_when_the_step_is_named(repo, tmp_parent, tmp_path):
    e = {k: v for k, v in maker.build_entries(maker.PARTIAL).items() if k != "results/session.json"}
    res = _run(_zip(tmp_path, e), repo, tmp_parent, failed_step="notebook stopped before cell 7")
    assert res.problems == [] and res.partial and any("session.json is missing" in w for w in res.warnings)
    assert "| ? |" in res.log_row                                  # hours unknown, said so


def test_a_failed_step_with_all_nine_runs_lands_partial_with_a_warning(repo, tmp_parent, tmp_path):
    res = _run(_zip(tmp_path, maker.build_entries(failed_step="cell 6")), repo, tmp_parent)
    assert res.problems == [] and res.partial and any("all runs are present" in w for w in res.warnings)


def test_a_partial_zip_is_still_checked_for_provenance(repo, tmp_parent, tmp_path):
    e = _each_run("git_sha", "f" * 40)(maker.build_entries(maker.PARTIAL, failed_step="bench"))
    assert _mentions(_run(_zip(tmp_path, e), repo, tmp_parent), "git_sha")


# ---------------------------------------------------------------- report and command line

def test_the_report_says_pass_and_prints_the_row_and_the_exact_next_commands(repo, tmp_parent):
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent)
    text = render(res)
    gates = {ln.split("\t")[0]: ln.split("\t")[2] for ln in (ROOT / "harness" / "gates.tsv").read_text().splitlines()
             if ln and not ln.startswith(("#", "name"))}
    assert text.splitlines()[0].startswith("PASS")
    assert res.log_row in text
    assert gates["tests"] + " tests/test_n21_first_run.py -rs" in text
    assert "python3 harness/node_converge.py N2.1" in text
    assert "git add results docs/compute-log.md" in text and "git commit" in text
    assert "git push" not in text
    assert "--no-verify" not in text


def test_the_report_lists_every_problem_when_refused(repo, tmp_parent, tmp_path):
    e = _session("tag", "v0.1.0")(_each_run("git_sha", "f" * 40)(maker.build_entries()))
    text = render(_run(_zip(tmp_path, e), repo, tmp_parent))
    assert text.splitlines()[0].startswith("REFUSED")
    assert "git_sha" in text and "tag" in text and "PASS" not in text.splitlines()[0]
    assert "compute-log" not in text                         # no row and no next steps for a refused zip


def test_the_partial_report_says_partial(repo, tmp_parent):
    text = render(_run(FIX / "n21_failed_step.zip", repo, tmp_parent))
    assert text.splitlines()[0].startswith("PASS (PARTIAL")


def test_ibench_land_exit_codes_and_output(repo, tmp_path, capsys):
    assert cli.main(["land", str(FIX / "n21_valid.zip"), "--repo-root", str(repo), *PIN]) == 0
    out = capsys.readouterr().out
    assert out.startswith("PASS") and "node_converge.py N2.1" in out
    assert (repo / "results" / "spread.json").is_file()
    assert cli.main(["land", str(FIX / "n21_traversal.zip"), "--repo-root", str(repo), *PIN]) == 1
    assert capsys.readouterr().out.startswith("REFUSED")


def test_ibench_land_check_only_and_failed_step_flags(repo, capsys, tmp_path):
    assert cli.main(["land", str(FIX / "n21_valid.zip"), "--repo-root", str(repo), "--check-only", *PIN]) == 0
    assert not (repo / "results").exists()
    capsys.readouterr()
    short = maker.write_zip(tmp_path / "short.zip", maker.build_entries(maker.PARTIAL))
    assert cli.main(["land", str(short), "--repo-root", str(repo), *PIN]) == 1           # short, no failed step
    assert cli.main(["land", str(short), "--repo-root", str(repo), "--failed-step", "x y", *PIN]) == 0
    assert json.loads((repo / "results" / "partial.json").read_text())["failed_step"] == "x y"


def test_a_local_tag_that_moved_is_refused(repo, tmp_parent):
    _git(repo, ["init", "-q"], ["add", "."], ["commit", "-qm", "x"], ["tag", maker.TAG])
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent)
    assert not res.landed and _mentions(res, f"local tag {maker.TAG}") and _mentions(res, "the tag moved")


def test_the_contract_defaults_are_the_n21_run():
    """The expected commit is not baked in: it comes from the notebook's tag (or --tag / --sha) at landing time."""
    assert N21.git_sha is None and N21.tag is None
    assert N21.threshold_pct == 5.0 and N21.concurrency == (1, 4, 16) and N21.repeats == 3
    assert N21.revision == "7ae557604adf67be50417f59c2c2f167def9a775" and N21.gpus_used == 1
    assert json.loads(N21.sampling) == json.loads(maker.SAMPLING)
    assert land_mod.notebook_tag(ROOT) == maker.TAG
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    assert "within 5%" in prereg                              # the threshold the tool checks is the prereg's


# ---------------------------------------------------------------- which commit the run must report

PIN = ["--tag", maker.TAG, "--sha", maker.SHA]


def _git(repo, *cmds):
    for cmd in cmds:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *cmd], cwd=repo, check=True,
                       capture_output=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def _tagged_repo(repo, monkeypatch, tag=maker.TAG, notebook_tag=maker.TAG):
    """A checkout holding the notebook (its TAG constant set to notebook_tag), committed and tagged `tag`, and a
    fixture zip whose runs report that commit."""
    nb = json.loads((ROOT / "notebooks" / "kaggle" / "n21_first_gpu_run.ipynb").read_text())
    for cell in nb["cells"]:
        cell["source"] = [ln.replace(f'TAG = "{maker.TAG}"', f'TAG = "{notebook_tag}"') for ln in cell["source"]]
    (repo / "notebooks" / "kaggle").mkdir(parents=True)
    (repo / "notebooks" / "kaggle" / "n21_first_gpu_run.ipynb").write_text(json.dumps(nb))
    sha = _git(repo, ["init", "-q"], ["add", "."], ["commit", "-qm", "x"], ["tag", tag])
    monkeypatch.setattr(maker, "SHA", sha)
    entries = maker._build_entries.__wrapped__(tuple(maker.FULL), None, True, 0.5, True, maker.STAMP)
    return sha, _edit_json(entries, "results/session.json", lambda d: d.__setitem__("tag", notebook_tag))


def test_the_expected_commit_is_the_notebooks_tag_in_this_checkout(repo, tmp_parent, tmp_path, monkeypatch):
    sha, entries = _tagged_repo(repo, monkeypatch)
    res = land(_zip(tmp_path, entries), repo, tmp_parent=tmp_parent, apply=False)
    assert res.problems == [], res.problems
    assert f"git {sha[:7]} (tag {maker.TAG})" in res.log_row


def test_the_tag_can_be_named_on_the_command_line(repo, tmp_parent, tmp_path, monkeypatch, capsys):
    _, entries = _tagged_repo(repo, monkeypatch, tag="v9.9.9-test", notebook_tag="v9.9.9-test")
    z = _zip(tmp_path, entries)
    assert cli.main(["land", str(z), "--repo-root", str(repo), "--check-only", "--tag", "v9.9.9-test"]) == 0
    assert "tag v9.9.9-test" in capsys.readouterr().out


def test_a_tag_missing_from_the_checkout_is_refused_and_says_how_to_fix_it(repo, tmp_parent, tmp_path, monkeypatch):
    _, entries = _tagged_repo(repo, monkeypatch, tag="other-tag")
    res = land(_zip(tmp_path, entries), repo, tmp_parent=tmp_parent, apply=False)
    assert _mentions(res, f"tag {maker.TAG} is not in this checkout") and _mentions(res, "--sha")


def test_no_notebook_and_no_tag_is_refused(repo, tmp_parent):
    res = land(FIX / "n21_valid.zip", repo, tmp_parent=tmp_parent, apply=False)
    assert _mentions(res, "no TAG") and not res.landed


@pytest.mark.parametrize("sha", ["0b5b9cd", "g" * 40, "F" * 40 + "0"])
def test_a_sha_that_is_not_40_hex_characters_is_refused(sha, repo, tmp_parent):
    res = land(FIX / "n21_valid.zip", repo, tmp_parent=tmp_parent, tag=maker.TAG, sha=sha, apply=False)
    assert _mentions(res, "40 lowercase hex")


def test_a_session_commit_that_is_not_the_expected_one_is_refused(good, repo, tmp_parent, tmp_path):
    res = _run(_zip(tmp_path, _session("commit", "e" * 40)(good)), repo, tmp_parent, apply=False)
    assert _mentions(res, "session.json: commit")


# ---------------------------------------------------------------- the contract test refuses what it promises (L-10)

def _landed(repo, tmp_parent, monkeypatch):
    res = _run(FIX / "n21_valid.zip", repo, tmp_parent)
    assert res.landed, res.problems
    log = repo / "docs" / "compute-log.md"
    log.write_text(log.read_text().rstrip("\n") + "\n" + res.log_row + "\n")
    monkeypatch.setattr(first_run, "ROOT", repo)
    monkeypatch.setattr(first_run, "RESULTS", repo / "results")
    first_run.test_first_gpu_run_is_committed_with_its_spread_report()      # the intact tree passes
    return repo / "results"


def _rebuild(results):
    from ibench.results import build
    from ibench.spread import spread_report
    build(results)
    spread_report(results, threshold_pct=5.0, expect_concurrency=(1, 4, 16), min_repeats=3)


def test_the_contract_test_fails_a_run_without_gpu_samples(repo, tmp_parent, monkeypatch):
    results = _landed(repo, tmp_parent, monkeypatch)
    (results / "raw" / maker.run_id_for(4, 1) / "gpu.jsonl").unlink()
    _rebuild(results)
    with pytest.raises(AssertionError, match="no GPU samples"):
        first_run.test_first_gpu_run_is_committed_with_its_spread_report()


@pytest.mark.parametrize("old, new", [(b"enable_prefix_caching=False", b"enable_prefix_caching=True"),
                                      (b"enable_prefix_caching=False", b""),
                                      (b"revision=7ae5", b"revision=main-")])
def test_the_contract_test_fails_an_engine_log_that_does_not_show_the_settings(old, new, repo, tmp_parent, monkeypatch):
    results = _landed(repo, tmp_parent, monkeypatch)
    log = next((results / "logs").glob("*.log"))
    log.write_bytes(log.read_bytes().replace(old, new))
    with pytest.raises(AssertionError):
        first_run.test_first_gpu_run_is_committed_with_its_spread_report()


@pytest.mark.parametrize("conc, rep_", [(1, 2), (4, 0), (16, 1)])
def test_the_contract_test_fails_when_any_level_x_repeat_is_missing(conc, rep_, repo, tmp_parent, monkeypatch):
    import shutil
    results = _landed(repo, tmp_parent, monkeypatch)
    shutil.rmtree(results / "raw" / maker.run_id_for(conc, rep_))
    _rebuild(results)
    with pytest.raises(AssertionError, match="missing level x repeat"):
        first_run.test_first_gpu_run_is_committed_with_its_spread_report()


def test_the_contract_test_fails_a_spread_report_judged_on_fewer_levels(repo, tmp_parent, monkeypatch):
    from ibench.spread import spread_report
    results = _landed(repo, tmp_parent, monkeypatch)
    spread_report(results, threshold_pct=5.0, expect_concurrency=(1, 4), min_repeats=3)
    with pytest.raises(AssertionError):
        first_run.test_first_gpu_run_is_committed_with_its_spread_report()


# ---------------------------------------------------------------- one case per key of every set a guard loops over (L-14)

def _requests_edit(fn):
    def go(e):
        name = next(k for k in sorted(e) if k.endswith("requests.jsonl"))
        rows = [json.loads(ln) for ln in e[name].decode().splitlines()]
        fn(rows)
        return {**e, name: "".join(json.dumps(r) + "\n" for r in rows).encode()}
    return go


def _gpu_edit(fn):
    def go(e):
        name = next(k for k in sorted(e) if k.endswith("gpu.jsonl"))
        rows = [json.loads(ln) for ln in e[name].decode().splitlines()]
        fn(rows)
        return {**e, name: "".join(json.dumps(r) + "\n" for r in rows).encode()}
    return go


def _gpu_name_s(e):
    return _edit_json(e, "results/session.json", lambda d: d.__setitem__("gpus", ["Tesla T4, 000.00-fixture", "T4"]))


RUN_PROVENANCE = ("model_revision", "max_model_len", "gpu_memory_utilization", "generation_config", "prefix_cache_flag",
                  "engine_extra_args", "api", "sampling", "warmup_requests", "requests", "workload_version", "gpu_index",
                  "host_gpu_count", "warmup_failed", "stop_reason", "measured_t0_unix", "sampler_t0_unix",
                  "measured_offset_s", "gpu_sampler_error", "gpu_sampler_failures")
RUN_PROVENANCE_BREAKS = (
    ("model_revision", "main"), ("max_model_len", 2048), ("gpu_memory_utilization", 0.9), ("generation_config", "auto"),
    ("prefix_cache_flag", "--enable-prefix-caching"), ("engine_extra_args", '["--seed=1"]'), ("api", "chat"),
    ("sampling", maker.SAMPLING.replace('"repetition_penalty": 1.0', '"repetition_penalty": 1.1')),
    ("warmup_requests", 0), ("requests", 63), ("workload_version", 2), ("gpu_index", "1"), ("host_gpu_count", 0),
    ("stop_reason", "deadline reached"), ("measured_t0_unix", None), ("sampler_t0_unix", None),
    ("measured_offset_s", None), ("warmup_failed", None))
SESSION_STR = ("provider", "tag", "commit", "model", "model_revision", "vllm_spec", "kernel_python", "vllm", "torch",
               "torch_cuda", "venv_python", "prereg_sha256", "cuda_visible_devices", "started_at", "finished_at",
               "bench_stop_reason")
SESSION_NUM = ("driver_cuda", "session_hours", "deadline_s")
COMMAND_PAIRS = (("--generation-config", "vllm"), ("--revision", maker.REVISION), ("--no-enable-prefix-caching",),
                 ("--dtype", "float16"), ("--tensor-parallel-size", "1"), ("--max-model-len", "4096"),
                 ("--gpu-memory-utilization", "0.85"))


def _del_each_run(field):
    def go(e):
        out = dict(e)
        for name in _all_run_jsons(e):
            out = _edit_json(out, name, lambda d: d.pop(field))
        return out
    return go


def _bench_record_name(e):
    return next(k for k in e if k.endswith("-vllm.json"))


def _record(fn):
    return lambda e: _edit_json(e, _bench_record_name(e), fn)


def _both_commands(e, fn):
    return _record(lambda d: d.__setitem__("engine_command", fn(d["engine_command"])))(
        _edit_json(e, "results/session.json", lambda d: d.__setitem__("engine_command", fn(d["engine_command"]))))


def _command_without(pair):
    def drop(cmd):
        i = cmd.index(pair[0])
        return cmd[:i] + cmd[i + len(pair):]
    return lambda e: _both_commands(e, drop)


def _command_plus(arg):
    return lambda e: _both_commands(e, lambda cmd: [*cmd, arg])


def _log(old, new):
    def go(e):
        name = next(k for k in e if k.endswith(".log"))
        assert old in e[name]
        return {**e, name: e[name].replace(old, new)}
    return go


FIELD_BREAKS = (
    [(f"engine_version={v!r}", _each_run("engine_version", v), "engine_version") for v in ("", "unknown", "n/a", "  ")]
    + [(f"driver={v!r}", _each_run("driver", v), "driver") for v in ("", "unknown", "n/a")]
    + [(f"cuda={v!r}", _each_run("cuda", v), "cuda") for v in ("", "unknown", "n/a")]
    + [("cell", _each_run("cell", "long"), "cell"), ("mode", _each_run("mode", "open"), "mode"),
       ("tp_size", _each_run("tp_size", 2), "tp_size"), ("spec_decode", _each_run("spec_decode", "ngram"), "spec_decode"),
       ("gpu_count", _each_run("gpu_count", 0), "gpu_count"),
       ("gpu_count is the host's two", _each_run("gpu_count", 2), "gpu_count"),
       ("concurrency not in the grid", _each_run("concurrency", 2), "concurrency"),
       ("repeat out of range", _one_run("repeat", 3), "repeat"),
       ("run.json not JSON", lambda e: {**e, _all_run_jsons(e)[0]: b"{"}, "run.json"),
       ("engine_version differs between runs", _one_run("engine_version", "1.1.1"), "differs between runs"),
       ("driver differs between runs", _one_run("driver", "111.11"), "differs between runs"),
       ("cuda differs between runs", _one_run("cuda", "9.9"), "differs between runs"),
       ("gpu_name differs between runs", _one_run("gpu_name", "Tesla T4 16GB"), "differs between runs"),
       ("config_hash differs inside a level", lambda e: _edit_json(e, _all_run_jsons(e)[0],
                                                                    lambda d: d.__setitem__("config_hash", "ab" * 32)),
        "config_hash"),
       ("config_hash split inside a level but total count matches", lambda e: _edit_runs(e, {
           "-c1-r0-": ("config_hash", "aa" * 32), "-c4-r0-": ("config_hash", maker.hash_for(1)),
           "-c4-r1-": ("config_hash", maker.hash_for(1)), "-c4-r2-": ("config_hash", maker.hash_for(1))}), "config_hash"),
       ("config_hash shared across levels", _each_run("config_hash", "cd" * 32), "config_hash"),
       ("run_id repeated in a folder's rows", _requests_edit(lambda r: r[1].__setitem__("req_id", r[0]["req_id"])), "duplicate req_id"),
       ("a request row of another run", _requests_edit(lambda r: r[3].__setitem__("run_id", "other")), "belongs to run"),
       ("requests row missing a field", _requests_edit(lambda r: r[0].pop("ok")), "requests.jsonl:1"),
       ("ok request without ttft", _requests_edit(lambda r: r[2].__setitem__("ttft_ms", None)), "ttft_ms or e2e_ms"),
       ("ok request without e2e", _requests_edit(lambda r: r[2].__setitem__("e2e_ms", None)), "ttft_ms or e2e_ms"),
       ("start_s null", _requests_edit(lambda r: r[2].__setitem__("start_s", None)), "requests.jsonl"),
       ("output_tokens a float string", _requests_edit(lambda r: r[2].__setitem__("output_tokens", "128")), "requests.jsonl"),
       ("gpu row missing a field", _gpu_edit(lambda r: r[1].pop("t_s")), "gpu.jsonl"),
       ("gpu row of another run", _gpu_edit(lambda r: r[1].__setitem__("run_id", "other")), "belongs to run"),
       ("gpu file empty", _gpu_edit(lambda r: r.clear()), "gpu.jsonl"),
       ("requests.jsonl missing", lambda e: {k: v for k, v in e.items() if not (k.endswith("requests.jsonl") and "-c1-r0-" in k)},
        "requests.jsonl is missing"),
       ("run.json missing", lambda e: {k: v for k, v in e.items() if not (k.endswith("/run.json") and "-c1-r0-" in k)},
        "run.json is missing"),
       ("run listed twice", lambda e: _edit_json({**e, "results/raw/dup-run/run.json": e[_all_run_jsons(e)[0]],
                                                  "results/raw/dup-run/requests.jsonl": e[_all_run_jsons(e)[0].replace("run.json", "requests.jsonl")],
                                                  "results/raw/dup-run/gpu.jsonl": e[_all_run_jsons(e)[0].replace("run.json", "gpu.jsonl")]},
                                                 "results/raw/dup-run/run.json", lambda d: d.__setitem__("run_id", "dup-run")),
        "more than once"),
       ("manifest schema_version", lambda e: _edit_json(e, "results/manifest.json", lambda d: d.__setitem__("schema_version", "2")),
        "schema_version"),
       ("manifest lists a simulated run", lambda e: _edit_json(e, "results/manifest.json", lambda d: d.__setitem__("simulated_runs", ["x"])),
        "simulated"),
       ("manifest is not an object", lambda e: {**e, "results/manifest.json": b"[]"}, "manifest.json"),
       ("spread.json is not an object", lambda e: {**e, "results/spread.json": b"[]"}, "spread.json"),
       ("spread all_pass flipped", _spread(lambda d: d.__setitem__("all_pass", not d["all_pass"])), "spread.json"),
       ("spread.json not JSON", lambda e: {**e, "results/spread.json": b"{"}, "spread.json"),
       ("tidy runs.parquet is not parquet", lambda e: _fake_parquet(e, "runs"), "runs.parquet"),
       ("tidy table valid but from other data", lambda e: _swap_tidy(e), "does not match"),
       ("a gpu list entry malformed", _gpu_name_s, "gpus entry"),
       ("a gpu list entry with an empty driver", _session("gpus", ["Tesla T4, , 15360 MiB"]), "gpus entry"),
       ("gpus is a string", _session("gpus", "Tesla T4"), "gpus must be"),
       ("gpus holds a number", _session("gpus", [7]), "gpus must be"),
       ("failed_step empty string", _session("failed_step", "  "), "failed_step"),
       ("finished_at not a time", _session("finished_at", "yesterday"), "finished_at"),
       ("session is not an object", lambda e: {**e, "results/session.json": b"[]"}, "session.json"),
       ("session not JSON", lambda e: {**e, "results/session.json": b"{"}, "session.json"),
       ("session provider", _session("provider", "colab"), "provider"),
       ("session model", _session("model", "x/y"), "model"),
       ("session driver_cuda a string", _session("driver_cuda", "12.6"), "driver_cuda"),
       ("session_hours a bool", _session("session_hours", True), "session_hours")]
    + [(f"session key {k} missing", _del_session(k), k)
       for k in (*SESSION_STR, *SESSION_NUM, "gpus", "engine_command", "failed_step", "error", "error_tail")]
    + [(f"session key {k} is a number", _session(k, 7), "must be a non-empty string") for k in SESSION_STR]
    + [(f"session key {k} empty", _session(k, " "), k) for k in SESSION_STR]
    + [(f"session key {k} is null", _session(k, None), k) for k in (*SESSION_STR, *SESSION_NUM)]
    + [(f"run.json {k} missing", _del_each_run(k), k) for k in RUN_PROVENANCE]
    + [(f"run.json {k} wrong", _each_run(k, v), k) for k, v in RUN_PROVENANCE_BREAKS]
    + [(f"engine_command without {' '.join(pair)}", _command_without(pair), "engine_command") for pair in COMMAND_PAIRS]
    + [("engine_command turns prefix caching on", _command_plus("--enable-prefix-caching"), "engine_command"),
       ("session engine_command is not a list", _session("engine_command", "python -m vllm"), "engine_command"),
       ("session engine_command differs from the bench record", _record(lambda d: d["engine_command"].append("--seed=1")),
        "differs from the bench record"),
       ("bench record has no stop reason", _record(lambda d: d.__setitem__("stop_reason", None)),
        "bench record stop_reason"),
       ("bench record is not an object", lambda e: {**e, _bench_record_name(e): b"[]"}, "not an object with an engine_command"),
       ("bench record command lacks a flag (no session command)", lambda e: _del_session("engine_command")(
           _record(lambda d: d["engine_command"].remove("--no-enable-prefix-caching"))(e)), "bench record engine_command lacks"),
       ("engine log shows prefix caching on as well", _log(b"fixture engine log", b"enable_prefix_caching=True"),
        "shows enable_prefix_caching=True"),
       ("bench record names other runs", _record(lambda d: d["run_ids"].pop()), "run_ids"),
       ("bench record planned other runs", _record(lambda d: d.__setitem__("planned_runs", 8)), "planned_runs"),
       ("bench record missing", lambda e: {k: v for k, v in e.items() if not k.endswith("-vllm.json")}, "bench record"),
       ("bench record not JSON", lambda e: {**e, next(k for k in e if k.endswith("-vllm.json")): b"{"}, "bench record"),
       ("two bench records", lambda e: {**e, "results/logs/x-vllm.json": e[next(k for k in e if k.endswith("-vllm.json"))]},
        "one bench record"),
       ("session bench_stop_reason differs", _session("bench_stop_reason", "deadline reached"), "bench_stop_reason"),
       ("session commit wrong", _session("commit", "e" * 40), "session.json: commit"),
       ("session model_revision wrong", _session("model_revision", "main"), "model_revision"),
       ("session cuda_visible_devices two gpus", _session("cuda_visible_devices", "0,1"), "cuda_visible_devices"),
       ("engine log shows prefix caching on", _log(b"enable_prefix_caching=False", b"enable_prefix_caching=True"),
        "enable_prefix_caching"),
       ("engine log never says prefix caching", _log(b"enable_prefix_caching=False", b""), "enable_prefix_caching"),
       ("engine log shows another revision", _log(b"revision=7ae5", b"revision=main-"), "revision="),
       ("gpu sampler failed in a run", lambda e: _one_run("gpu_sampler_failures", 3)(
           _one_run("gpu_sampler_error", "OSError: nvidia-smi went away")(e)), "nvidia-smi went away"),
       ("gpu sampler failed more than 5% of its reads", _one_run("gpu_sampler_failures", 3), "of its GPU reads failed")]
    + [("no layout results/ at all", lambda e: {k.replace("results/", "res/", 1): v for k, v in e.items()}, "layout")]
)


def _fake_parquet(e, table):
    import hashlib
    out = {**e, f"results/tidy/{table}.parquet": b"not parquet"}
    return _edit_json(out, "results/manifest.json",
                      lambda d: d["tables"][table].__setitem__("sha256", hashlib.sha256(b"not parquet").hexdigest()))


def _swap_tidy(e):
    """A parquet that is valid and matches its manifest sha, but is another table's data."""
    import hashlib
    out = {**e, "results/tidy/runs.parquet": e["results/tidy/gpu_samples.parquet"]}
    return _edit_json(out, "results/manifest.json", lambda d: d["tables"]["runs"].__setitem__(
        "sha256", hashlib.sha256(e["results/tidy/gpu_samples.parquet"]).hexdigest()))


@pytest.mark.parametrize("name, mutate, needle", FIELD_BREAKS, ids=[b[0] for b in FIELD_BREAKS])
def test_each_field_break_is_reported(name, mutate, needle, repo, tmp_parent, tmp_path):
    needle = _precise(needle, name)
    res = _run(_zip(tmp_path, mutate(maker.build_entries())), repo, tmp_parent)
    assert not res.landed and _mentions(res, needle), (name, res.problems)
    assert not (repo / "results").exists()


@pytest.mark.parametrize("name", ["results/ok/../x", "results//x", "results/./x", "/results/x", "D:results/x",
                                  "results/x\\y"])
def test_each_path_rule_is_a_problem_on_its_own(name, good, repo, tmp_parent, tmp_path):
    res = _run(_zip(tmp_path, good, extra=[(maker.raw_info(name), b"x")]), repo, tmp_parent)
    assert any(p.startswith("unsafe path") for p in res.problems), res.problems


def test_a_zip_without_a_results_folder_is_refused(repo, tmp_parent, tmp_path):
    res = _run(_zip(tmp_path, {}, extra=[(maker.raw_info("results/"), b"")]), repo, tmp_parent)
    assert res.problems


# ---------------------------------------------------------------- a partial session: missing facts are warnings

def test_a_partial_session_with_unknown_versions_lands_with_warnings(repo, tmp_parent, tmp_path):
    e = maker.build_entries(maker.PARTIAL, failed_step="setup")
    for key in ("vllm", "torch", "torch_cuda", "venv_python", "prereg_sha256", "driver_cuda", "engine_command"):
        e = _session(key, None)(e)
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert res.problems == [], res.problems
    assert any("vllm" in w for w in res.warnings) and any("engine_command" in w for w in res.warnings)


def test_a_partial_run_without_gpu_samples_lands_with_the_stored_sampler_error_as_a_warning(repo, tmp_parent, tmp_path):
    e = maker.build_entries(maker.PARTIAL, failed_step="bench")
    e = _one_run("gpu_sampler_error", "OSError: nvidia-smi went away")(e)
    e = {k: v for k, v in e.items() if not (k.endswith("gpu.jsonl") and "-c1-r0-" in k)}
    e = {k: v for k, v in e.items() if not k.startswith("results/tidy/") and k not in ("results/manifest.json",
                                                                                          "results/spread.json")}
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert res.problems == [], res.problems
    assert any("the run stored the sampler error: OSError: nvidia-smi went away" in w for w in res.warnings)


def test_a_full_run_without_gpu_samples_names_the_stored_sampler_error(repo, tmp_parent, tmp_path, good):
    e = _edit_runs(good, {"-c1-r0-": ("gpu_sampler_error", "OSError: nvidia-smi went away")})
    e = {k: v for k, v in e.items() if not (k.endswith("gpu.jsonl") and "-c1-r0-" in k)}
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert _mentions(res, "the run stored the sampler error: OSError: nvidia-smi went away")
    assert _mentions(res, "--failed-step")


def test_a_partial_session_command_without_a_bench_record_is_still_checked(repo, tmp_parent, tmp_path):
    e = maker.build_entries(maker.PARTIAL, failed_step="bench")
    e = {k: v for k, v in e.items() if not k.endswith("-vllm.json")}
    e = _edit_json(e, "results/session.json", lambda d: d["engine_command"].remove("--no-enable-prefix-caching"))
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert _mentions(res, "session.json: engine_command lacks --no-enable-prefix-caching")
    assert any("no bench record" in w for w in res.warnings)


def test_warmup_failures_are_published_as_a_warning(repo, tmp_parent, tmp_path, good):
    res = _run(_zip(tmp_path, _rebuilt_tables(_one_run("warmup_failed", 3)(good))), repo, tmp_parent, apply=False)
    assert res.problems == [] and any("warm-up" in w and "3" in w for w in res.warnings)


def test_a_failed_request_lands_but_makes_its_level_unjudged(repo, tmp_parent, tmp_path):
    e = maker.build_entries()
    name = next(k for k in sorted(e) if k.endswith("requests.jsonl"))
    rows = [json.loads(ln) for ln in e[name].decode().splitlines()]
    rows[0].update(ok=False, error="ReadTimeout: timed out", ttft_ms=None, e2e_ms=None, itl_ms_mean=None,
                   itl_ms_p95=None, tpot_ms=None, output_tokens=0)
    e[name] = "".join(json.dumps(r) + "\n" for r in rows).encode()
    e = _rebuilt_tables(e)
    res = _run(_zip(tmp_path, e), repo, tmp_parent)
    assert res.problems == [] and res.landed, res.problems
    spread = json.loads((repo / "results" / "spread.json").read_text())
    assert spread["all_pass"] is False and spread["unjudged"] == 1
    assert "spread FAIL" in res.log_row and "1 unjudged" in res.log_row


def _rebuilt_tables(e):
    """Re-derive the tidy tables, manifest and spread from edited raw files, as the notebook would have."""
    import tempfile

    from ibench.results import build
    from ibench.spread import spread_report
    out = dict(e)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "results"
        for k, v in e.items():
            if k.startswith(("results/raw/", "results/warmup/")):       # warm-up passes too (D-8)
                (root / k[len("results/"):]).parent.mkdir(parents=True, exist_ok=True)
                (root / k[len("results/"):]).write_bytes(v)
        manifest = build(root)
        spread_report(root, threshold_pct=5.0, expect_concurrency=(1, 4, 16), min_repeats=3)
        out["results/manifest.json"] = (root / "manifest.json").read_bytes()
        out["results/spread.json"] = (root / "spread.json").read_bytes()
        for t in manifest["tables"].values():
            out[f"results/{t['path']}"] = (root / t["path"]).read_bytes()
    return out


# ---------------------------------------------------------------- a bench cut short lands as partial (re-review 1)

CUT_RID = maker.run_id_for(*maker.CUT_RUNS[-1])


def test_the_committed_cut_short_fixtures_match_the_generator():
    for kind in maker.CUT:
        with zipfile.ZipFile(FIX / f"n21_cut_{kind}.zip") as z:
            want = maker.cut_short_entries(kind)
            assert sorted(z.namelist()) == sorted(want)
            assert all(z.read(n) == want[n] for n in want), kind


@pytest.mark.parametrize("kind", sorted(maker.CUT))
def test_a_run_cut_short_each_way_lands_as_partial_with_warnings(kind, repo, tmp_parent):
    """Deadline, 3 failures in a row, or the engine dying: the cut-short run is published, labelled."""
    res = _run(FIX / f"n21_cut_{kind}.zip", repo, tmp_parent)
    assert res.problems == [] and res.landed and res.partial, res.problems
    cut = [w for w in res.warnings if CUT_RID in w and "cut short" in w]
    assert cut and maker.CUT[kind]["stop"] in cut[0]
    assert any(f"{maker.CUT[kind]['keep']} rows of 64" in w for w in res.warnings)
    assert "PARTIAL" in res.log_row and (repo / "results" / "partial.json").is_file()


def test_a_bench_record_that_stopped_early_makes_the_session_partial_without_a_failed_step(repo, tmp_parent, tmp_path):
    e = _session("failed_step", None)(maker.cut_short_entries("deadline"))
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert res.problems == [] and res.partial, res.problems
    assert "deadline reached" in res.failed_step and "PARTIAL" in res.log_row


def test_only_the_last_run_of_the_bench_record_may_be_cut_short(repo, tmp_parent, tmp_path):
    e = maker.cut_short_entries("deadline")
    early = maker.run_id_for(1, 1)
    name = f"results/raw/{early}/requests.jsonl"
    e[name] = b"".join(e[name].splitlines(keepends=True)[:40])
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert _mentions(res, f"raw/{early}/requests.jsonl has 40 rows, want 64")


def test_a_cut_short_run_must_carry_the_bench_records_stop_reason(repo, tmp_parent, tmp_path):
    e = _edit_json(maker.cut_short_entries("deadline"), f"results/raw/{CUT_RID}/run.json",
                   lambda d: d.__setitem__("stop_reason", "3 consecutive failed requests"))
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert _mentions(res, "run.json stop_reason is '3 consecutive failed requests'")


def test_a_cut_short_run_must_be_in_the_bench_record(repo, tmp_parent, tmp_path):
    e = _record(lambda d: d["run_ids"].remove(CUT_RID))(maker.cut_short_entries("deadline"))
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert _mentions(res, "run.json stop_reason is 'deadline reached'") and _mentions(res, "rows, want 64")


def test_a_session_stopped_between_runs_lands_partial_with_no_run_cut_short(repo, tmp_parent, tmp_path):
    """The deadline (or a dead engine) seen before the next run: every run that exists is complete."""
    e = maker.build_entries(maker.CUT_RUNS, failed_step="bench", tidy=False)
    e = _session("bench_stop_reason", "deadline reached")(_record(lambda d: d.__setitem__("stop_reason",
                                                                                          "deadline reached"))(e))
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert res.problems == [] and res.partial, res.problems
    assert not any("cut short" in w for w in res.warnings)


def test_a_complete_session_still_refuses_a_short_run(repo, tmp_parent, tmp_path, good):
    name = f"results/raw/{maker.run_id_for(16, 2)}/requests.jsonl"
    e = {**good, name: b"".join(good[name].splitlines(keepends=True)[:40])}
    e = _edit_json(e, f"results/raw/{maker.run_id_for(16, 2)}/run.json",
                   lambda d: d.__setitem__("stop_reason", "deadline reached"))
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert _mentions(res, "has 40 rows, want 64") and _mentions(res, "run.json stop_reason is 'deadline reached'")


# ---------------------------------------------------------------- a few failed GPU reads (re-review 5)

@pytest.mark.parametrize("failures, problem", [(1, False), (2, False), (3, True), (40, True)])
def test_failed_gpu_reads_are_a_warning_up_to_five_percent_of_reads(failures, problem, repo, tmp_parent, tmp_path,
                                                                     good):
    """40 samples per fixture run: 2 failed reads are 4.8% (a warning), 3 are 7.0% (a problem)."""
    e = _rebuilt_tables(_one_run("gpu_sampler_error", "NVMLError: Unknown Error")(
        _one_run("gpu_sampler_failures", failures)(good)))
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert _mentions(res, "of its GPU reads failed") is problem, res.problems
    assert res.problems == [] or problem
    if not problem:
        assert any("NVMLError: Unknown Error" in w and "failed GPU read" in w for w in res.warnings)


def test_a_failed_gpu_read_count_without_samples_is_a_problem(repo, tmp_parent, tmp_path, good):
    e = _edit_runs(good, {"-c1-r0-": ("gpu_sampler_failures", 1)})
    e = {k: v for k, v in e.items() if not (k.endswith("gpu.jsonl") and "-c1-r0-" in k)}
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert _mentions(res, "gpu.jsonl is missing or empty") and not _mentions(res, "of its GPU reads failed")


def test_many_failed_gpu_reads_in_a_partial_session_are_a_warning(repo, tmp_parent, tmp_path):
    e = _one_run("gpu_sampler_failures", 10)(maker.build_entries(maker.PARTIAL, failed_step="bench", tidy=False))
    res = _run(_zip(tmp_path, e), repo, tmp_parent, apply=False)
    assert res.problems == [] and any("of its GPU reads failed" in w for w in res.warnings), res.problems


def test_a_negative_failed_read_count_is_refused(repo, tmp_parent, tmp_path, good):
    res = _run(_zip(tmp_path, _one_run("gpu_sampler_failures", -1)(good)), repo, tmp_parent, apply=False)
    assert _mentions(res, "gpu_sampler_failures -1 is not a count")
