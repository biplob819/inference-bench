"""N3.1: one Kaggle notebook per session, rendered from the plan and committed. The committed notebooks must be what
the plan renders; each one is checked for what it runs, in what order, and what it does when a block fails, runs out
of session time, or the setup fails. CPU only: the notebook's cells run against stand-ins (tests/n31_session.py)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shlex
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ibench import cli, sweep, sweep_notebook
from ibench.prereg import N31_AMENDMENT, prereg_through

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sup = _load("n31_support", HERE / "n31_support.py")
ses = _load("n31_session", HERE / "n31_session.py")
NB_DIR = ROOT / sweep_notebook.NOTEBOOK_DIR


@pytest.fixture(autouse=True)
def _keep_env(monkeypatch):
    """The first cell sets CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER and HF_HOME; the session run sets PATH and the
    stand-in switches. Undo all of it after each test."""
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HF_HOME", "PATH", "IBENCH_TEST_PLAN",
                "IBENCH_TEST_FAIL_BLOCK", "IBENCH_TEST_STOP_BLOCK"):
        monkeypatch.setenv(key, os.environ.get(key, "unset-by-test"))


def _owner():
    """The built-in plan under the owner's decisions (D-10): the plan the committed notebooks are rendered from."""
    plan = sweep.load_plan("n31")
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, proposal=False)
    return plan, ss


# The prereg N3.1 ran under: docs/prereg.md through amendment 2 (amendment 3, N4.1, was appended after it).
PREREG_SHA = hashlib.sha256(prereg_through((ROOT / "docs" / "prereg.md").read_text(), N31_AMENDMENT).encode()).hexdigest()


def _committed(sid: str) -> list[str]:
    return ses.cells((ROOT / sweep_notebook.notebook_path(sid)).read_text())


# ---------------------------------------------------------------- the committed notebooks are the plan's

def test_the_committed_notebooks_are_exactly_what_the_plan_renders_and_nothing_else():
    plan, ss = _owner()
    files = sweep_notebook.render_all(plan, ROOT, proposal=False)
    assert len(files) == 2 * len(ss)
    for rel, text in files.items():
        assert (ROOT / rel).read_text(encoding="utf-8") == text, f"{rel}: re-render with `ibench sweep notebooks`"
    assert sorted(p.relative_to(ROOT) for p in NB_DIR.iterdir()) == sorted(files)


def test_the_check_command_fails_on_a_drifted_or_stray_notebook(tmp_path, capsys):
    plan, ss = _owner()
    for rel, text in sweep_notebook.render_all(plan, ROOT, proposal=False).items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    (tmp_path / "results").symlink_to(ROOT / "results")         # the estimate's baseline
    args = ["sweep", "notebooks", "--check", "--repo-root", str(tmp_path)]
    assert cli.main(args) == 0
    first = tmp_path / sweep_notebook.notebook_path(ss[0].id)
    first.write_text(first.read_text().replace("PCI_BUS_ID", "FASTEST_FIRST"))
    (tmp_path / sweep_notebook.NOTEBOOK_DIR / "n31_s99.ipynb").write_text("{}")
    capsys.readouterr()
    assert cli.main(args) == 1
    out = capsys.readouterr().out
    assert f"{sweep_notebook.notebook_path(ss[0].id)} differs from the plan" in out
    assert "n31_s99.ipynb is not a session of the plan" in out


def test_each_notebook_embeds_its_own_session_manifest_and_the_committed_manifest_file_matches():
    plan, ss = _owner()
    for s in ss:
        ns: dict = {}
        exec(_committed(s.id)[0], ns)                           # noqa: S102 - our own notebook
        want = json.loads((ROOT / sweep_notebook.manifest_path(s.id)).read_text())
        assert ns["MANIFEST"] == want == json.loads(json.dumps(sweep_notebook.manifest_for(plan, s, False)))
        assert ns["SESSION"] == s.id and [b["id"] for b in want["blocks"]] == [b.id for b in s.blocks]


# ---------------------------------------------------------------- what each notebook pins

def test_each_notebook_pins_tag_v030_and_the_committed_prereg_and_is_no_draft():
    plan, ss = _owner()
    assert plan.tag == "v0.3.0" and plan.raw["prereg_sha256"] == PREREG_SHA
    for s in ss:
        nb = json.loads((ROOT / sweep_notebook.notebook_path(s.id)).read_text())
        assert nb["metadata"]["kaggle"] == {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}
        ns: dict = {}
        exec(_committed(s.id)[0], ns)                           # noqa: S102
        assert (ns["TAG"], ns["PREREG_SHA256"]) == ("v0.3.0", PREREG_SHA)
        assert ns["MANIFEST"]["source"] == "owner decisions"
        intro = "".join(nb["cells"][0]["source"])
        assert "DRAFT" not in intro and "GPU T4 x2" in intro and f"n31_{s.id}_results.zip" in intro


def test_a_proposal_render_is_still_a_draft_that_says_it_cannot_run():
    plan = sweep.load_plan("n31")
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, proposal=True)
    nb, _ = sweep_notebook.render(plan, ss[0], proposal=True)
    ns: dict = {}
    exec(ses.cells(nb)[0], ns)                                  # noqa: S102
    intro = "".join(json.loads(nb)["cells"][0]["source"])
    assert ns["PREREG_SHA256"] == "OWNER TO SET" and "**DRAFT" in intro and "cannot run" in intro


def test_a_filled_plan_renders_its_prereg_sha_and_no_draft_banner(tmp_path):
    repo = sup.prereg_repo(tmp_path)
    plan = sup.load(sup.filled_raw(repo, small=False), tmp_path)
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, proposal=False)
    nb, man = sweep_notebook.render(plan, ss[0], proposal=False)
    ns: dict = {}
    exec(ses.cells(nb)[0], ns)                                  # noqa: S102
    assert ns["PREREG_SHA256"] == hashlib.sha256((repo / "docs" / "prereg.md").read_bytes()).hexdigest()
    assert "DRAFT" not in "".join(json.loads(nb)["cells"][0]["source"])
    assert json.loads(man)["source"] == "owner decisions"


def test_the_gpus_are_both_t4s_in_pci_order_and_each_bench_narrows_to_its_blocks_tp(tmp_path):
    for s in _owner()[1]:
        cs = _committed(s.id)
        ns = ses.namespace(cs, tmp_path / s.id)
        assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"
        assert os.environ["HF_HOME"] == "/tmp/hf"                 # outside /kaggle/working: never saved as output
        seen = _block_calls(ns, cs)
        for b in ns["MANIFEST"]["blocks"]:
            bench = next(cmd for step, cmd in seen if step == f"bench:{b['id']}")
            assert bench.startswith(f"CUDA_VISIBLE_DEVICES={b['cuda_visible_devices']} ")
            assert b["cuda_visible_devices"] == ",".join(map(str, range(b["tp"])))


def test_setup_clones_the_tag_checks_the_prereg_then_empties_results_before_any_bench(tmp_path):
    cs = _committed("s1")
    ns = ses.namespace(cs, tmp_path)
    calls = []
    ns["measured"] = lambda step, cmd, cwd=None: calls.append((step, cmd, cwd)) or True
    ns.update(EXTRA="", VLLM_SPEC="vllm==0.34.0")
    exec(ses.cell(cs, "git clone"), ns)                        # noqa: S102
    cmds = [c for _, c, _ in calls]
    clone = next(i for i, c in enumerate(cmds) if "git clone" in c and "--branch v0.3.0" in c)
    pin = next(i for i, c in enumerate(cmds) if "docs/prereg.md" in c and PREREG_SHA in c)
    wipe = [i for i, c in enumerate(cmds) if c == "rm -rf results && mkdir results"]
    assert clone < pin < wipe[0] and len(wipe) == 1 and calls[wipe[0]][2] is None      # in the checkout
    probe = next(c for c in cmds if "device_count()" in c)
    assert ">= 2" in probe
    assert cs.index(ses.cell(cs, "git clone")) < cs.index(ses.cell(cs, 'for i, b in enumerate(MANIFEST["blocks"])'))
    assert json.loads((Path(ns["REPO"]) / "results" / "sweep-manifest.json").read_text()) == ns["MANIFEST"]


def test_the_prereg_pin_refuses_any_other_prereg(tmp_path):
    cs = _committed("s1")
    ns = ses.namespace(cs, tmp_path)
    calls = []
    ns["measured"] = lambda step, cmd, cwd=None: calls.append(cmd) or True
    ns.update(EXTRA="", VLLM_SPEC="vllm==0.34.0")
    exec(ses.cell(cs, "git clone"), ns)                        # noqa: S102
    check = next(c for c in calls if "docs/prereg.md" in c)
    repo = Path(ns["REPO"])
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "prereg.md").write_text("some other prereg\n")
    with pytest.raises(RuntimeError, match="failed"):
        ns["run"]("setup", check)
    assert f"is not the pinned {PREREG_SHA}" in "\n".join(ns["TAIL"])


def _block_calls(ns: dict, cs: list[str], fail: str | None = None) -> list[tuple[str, str]]:
    """Run the blocks cell with each step recorded (and the named step failing) instead of run."""
    seen: list[tuple[str, str]] = []

    def run(step, cmd, cwd=None):
        seen.append((step, cmd))
        if step == fail:
            raise RuntimeError(f"step {step} failed (exit 1)")

    ns["run"] = run
    exec(ses.cell(cs, 'for i, b in enumerate(MANIFEST["blocks"])'), ns)  # noqa: S102
    return seen


def test_every_block_runs_its_manifest_bench_command_then_build_then_spread(tmp_path):
    _plan, ss = _owner()
    for s in ss:
        cs = _committed(s.id)
        ns = ses.namespace(cs, tmp_path / s.id)
        seen = _block_calls(ns, cs)
        first = _first_use(ns["MANIFEST"]["blocks"])
        assert [st for st, _ in seen] == [f"{k}:{b.id}" for b in s.blocks
                                          for k in (("fetch",) if first[b.id] else ()) + ("bench", "build", "spread")]
        for b in ns["MANIFEST"]["blocks"]:
            steps = {st.split(":")[0]: cmd for st, cmd in seen if st.endswith(":" + b["id"])}
            assert ses.shlex_bench(steps["bench"]) == b["bench_argv"]
            args = cli._parser().parse_args(["bench", *b["bench_argv"]])
            assert args.results == Path("results") / b["id"] and args.sweep == "n31" and args.block == b["id"]
            assert args.deadline_s == b["deadline_s"] and args.provider == "kaggle"
            build = cli._parser().parse_args(shlex.split(steps["build"])[1:])
            assert build.results == Path("results") / b["id"]
            spread = cli._parser().parse_args(shlex.split(steps["spread"])[1:])
            assert (spread.results, spread.threshold_pct, spread.expect_concurrency, spread.min_repeats) == (
                Path("results") / b["id"], 5.0, b["concurrency"], b["repeats"])


def test_each_bench_command_is_exactly_its_block_once_the_owner_fills_the_proposal(tmp_path):
    """The proposal filled in as the owner's decisions: every committed bench command passes the drift check."""
    plan = sup.load(sup.filled_raw(small=False), tmp_path)
    for s in _owner()[1]:
        for b in json.loads((ROOT / sweep_notebook.manifest_path(s.id)).read_text())["blocks"]:
            args = cli._parser().parse_args(["bench", *b["bench_argv"]])
            assert sweep.check_bench_against_block(args, plan, b["id"]) == [], b["id"]


def test_step_budgets_cover_each_block_deadline_and_the_session_fits_kaggles_limit():
    plan, ss = _owner()
    k = plan.raw["kaggle"]
    for s in ss:
        ns: dict = {}
        exec(_committed(s.id)[0], ns)                           # noqa: S102
        assert ns["SESSION_MAX_S"] == k["session_max_h"] * 3600 == 9 * 3600
        total = ns["BUDGET_MIN"]["setup"] + ns["BUDGET_MIN"]["package"]
        for b in ns["MANIFEST"]["blocks"]:
            assert ns["BUDGET_MIN"][f"bench:{b['id']}"] * 60 > b["deadline_s"]          # bench stops itself first
            total += sum(ns["BUDGET_MIN"][f"{st}:{b['id']}"] for st in ("bench", "build", "spread"))
        assert total * 60 <= ns["SESSION_MAX_S"], s.id


def test_a_failed_block_is_recorded_and_the_next_block_still_runs(tmp_path):
    cs = _committed("s1")
    ns = ses.namespace(cs, tmp_path)
    first, second = (b["id"] for b in ns["MANIFEST"]["blocks"][:2])
    seen = _block_calls(ns, cs, fail=f"bench:{first}")
    steps = [st for st, _ in seen]
    assert f"build:{first}" not in steps and f"spread:{first}" not in steps
    assert [st for st in steps if st.endswith(":" + second) and not st.startswith("fetch:")] == [
        f"bench:{second}", f"build:{second}", f"spread:{second}"]
    assert ns["BLOCKS"][first]["failed_step"] == f"bench:{first}" and "exit 1" in ns["BLOCKS"][first]["error"]
    assert ns["BLOCKS"][second]["failed_step"] is None


def test_a_failed_build_skips_that_blocks_spread(tmp_path):
    cs = _committed("s1")
    ns = ses.namespace(cs, tmp_path)
    first, second = (b["id"] for b in ns["MANIFEST"]["blocks"][:2])
    steps = [st for st, _ in _block_calls(ns, cs, fail=f"build:{first}") if not st.startswith("fetch:")]
    assert steps[:3] == [f"bench:{first}", f"build:{first}", f"bench:{second}"]
    assert ns["BLOCKS"][first]["failed_step"] == f"build:{first}"


def test_a_block_that_cannot_finish_inside_the_session_limit_is_skipped_and_recorded(tmp_path):
    cs = _committed("s1")
    ns = ses.namespace(cs, tmp_path)
    blocks = ns["MANIFEST"]["blocks"]
    budget = ns["BUDGET_MIN"]
    clock = [1e9]                                    # each recorded step takes its whole budget
    ns["time"] = SimpleNamespace(time=lambda: clock[0])
    first = _first_use(blocks)
    need = (sum(budget[f"{st}:{b['id']}"] for b in blocks[:-1] for st in ("bench", "build", "spread"))
            + sum(budget[f"fetch:{b['id']}"] for b in blocks[:-1] if first[b["id"]])) * 60
    ns["T0"] = clock[0] - (ns["SESSION_MAX_S"] - ns["PACKAGE_RESERVE_S"] - need - 60)   # room for all but the last
    seen: list[str] = []

    def run(step, cmd, cwd=None):
        seen.append(step)
        clock[0] += budget[step] * 60

    ns["run"] = run
    exec(ses.cell(cs, 'for i, b in enumerate(MANIFEST["blocks"])'), ns)  # noqa: S102
    assert f"bench:{blocks[-1]['id']}" not in seen and f"spread:{blocks[-2]['id']}" in seen
    assert "not enough session time left" in ns["BLOCKS"][blocks[-1]["id"]]["skipped"]
    assert all(ns["BLOCKS"][b["id"]]["skipped"] is None for b in blocks[:-1])


def test_a_failed_setup_skips_every_block_and_says_why(tmp_path):
    cs = _committed("s1")
    ns = ses.namespace(cs, tmp_path)
    ns["FAILED"] = {"step": "setup", "error": "step setup failed (exit 1)", "tail": []}
    assert _block_calls(ns, cs) == []
    assert all(i["skipped"] == "session step setup failed" for i in ns["BLOCKS"].values())


def test_model_weights_are_deleted_after_their_last_block_and_kept_until_then(tmp_path):
    _plan, ss = _owner()
    s = next(x for x in ss if any(b.spec_decode == "draft" for b in x.blocks))      # a draft model shares the cache
    cs = _committed(s.id)
    ns = ses.namespace(cs, tmp_path)
    blocks = ns["MANIFEST"]["blocks"]
    used = {r for b in blocks for r in [b["model"], b["draft_model"]] if r}
    cache = Path(ns["HF_HOME"]) / "hub"
    for repo_id in used:
        (cache / f"models--{repo_id.replace('/', '--')}").mkdir(parents=True)
    present: dict[str, set[str]] = {}

    def run(step, cmd, cwd=None):
        if step.startswith("bench:"):
            present[step[6:]] = {p.name for p in cache.iterdir()}

    ns["run"] = run
    exec(ses.cell(cs, 'for i, b in enumerate(MANIFEST["blocks"])'), ns)  # noqa: S102
    for i, b in enumerate(blocks):
        for later in blocks[i:]:
            for repo_id in [later["model"], later["draft_model"]]:
                if repo_id:
                    assert f"models--{repo_id.replace('/', '--')}" in present[b["id"]], (b["id"], repo_id)
    assert list(cache.iterdir()) == []


# ---------------------------------------------------------------- the whole notebook on the CPU

@pytest.fixture(scope="module")
def cpu_session(tmp_path_factory):
    """A filled two-block plan's session, run cell by cell against the stand-ins: one block fails at bench."""
    tmp = tmp_path_factory.mktemp("nbrun")
    mp = pytest.MonkeyPatch()
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HF_HOME", "PATH", "IBENCH_TEST_PLAN",
                "IBENCH_TEST_FAIL_BLOCK", "IBENCH_TEST_STOP_BLOCK"):
        mp.setenv(key, os.environ.get(key, "unset-by-test"))
    raw = sup.filled_raw(precisions=["awq-int4"], cells={"grid": ["short"], "extra": [], "extra_precision": "fp16",
                                                         "extra_roles": []})
    prereg = sup.prereg_text(raw).encode()
    raw["prereg_sha256"] = hashlib.sha256(prereg).hexdigest()
    path = sup.write_plan(tmp, raw)
    plan = sweep.load_plan(path)
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, False)
    session = next(s for s in ss if any(b.tp == 2 for b in s.blocks))
    origin, sha = ses.origin(tmp, prereg, plan.tag)
    nb, _ = sweep_notebook.render(plan, session, False)
    failing = session.blocks[0].id
    z, ns = ses.run_session(tmp, nb, path, origin, env={"IBENCH_TEST_FAIL_BLOCK": failing})
    yield {"zip": z, "ns": ns, "plan": plan, "session": session, "failing": failing, "origin": origin, "sha": sha}
    mp.undo()


def test_the_session_record_has_every_key_landing_reads_and_records_the_failed_block(cpu_session):
    with zipfile.ZipFile(cpu_session["zip"]) as z:
        session = json.loads(z.read("results/session.json"))
        names = z.namelist()
    for key in ("provider", "sweep_id", "session_id", "tag", "commit", "vllm_spec", "kernel_python", "vllm", "torch",
                "torch_cuda", "venv_python", "prereg_sha256", "cuda_device_order", "started_at", "finished_at",
                "driver_cuda", "session_hours", "failed_step", "error", "error_tail", "gpus", "steps_min",
                "step_exit", "blocks"):                 # written out: what sweep_land reads (L-11)
        assert key in session, key
    assert session["commit"] == cpu_session["sha"] and session["tag"] == "v0.3.0"
    assert session["cuda_device_order"] == "PCI_BUS_ID" and session["failed_step"] is None
    bad = session["blocks"][cpu_session["failing"]]
    assert bad["failed_step"] == f"bench:{cpu_session['failing']}" and bad["exit"] == {"fetch": 0, "bench": 3}
    assert "would not start" in "\n".join(bad["error_tail"])
    for bid, info in session["blocks"].items():
        assert {"failed_step", "error", "error_tail", "skipped", "engine_command", "bench_stop_reason", "minutes",
                "exit"} <= set(info), bid
        if bid != cpu_session["failing"]:
            assert info["failed_step"] is None and info["bench_stop_reason"] == "completed"
            assert info["engine_command"][:3][-1] == "vllm.entrypoints.openai.api_server"
            assert set(info["exit"]) - {"fetch"} == {"bench", "build", "spread"} and set(info["exit"].values()) == {0}
    assert "results/sweep-manifest.json" in names and "results/pip-freeze.txt" in names
    assert not any(n.startswith(f"results/{cpu_session['failing']}/raw/") for n in names)


def test_a_session_with_a_failed_block_still_zips_and_prints_the_banner(cpu_session):
    ns = cpu_session["ns"]
    assert cpu_session["zip"].is_file() and ns["PACKAGE_ERROR"] is None
    assert list(ns["bad"]) == [cpu_session["failing"]]


def test_the_zip_holds_only_this_sessions_blocks(cpu_session):
    ids = {b.id for b in cpu_session["session"].blocks}
    with zipfile.ZipFile(cpu_session["zip"]) as z:
        tops = {n.split("/")[1] for n in z.namelist() if n.count("/") >= 2}
    assert tops <= ids, tops - ids


def test_a_failed_setup_still_writes_the_session_record_and_the_zip(tmp_path, capsys):
    cs = _committed("s1")
    ns = ses.namespace(cs, tmp_path)
    (Path(ns["REPO"])).mkdir(parents=True)
    ns.update(cuda=None, VLLM_SPEC=None, EXTRA="",
              FAILED={"step": "detect-gpu", "error": "FileNotFoundError: nvidia-smi", "tail": []})
    exec(ses.cell(cs, 'for i, b in enumerate(MANIFEST["blocks"])'), ns)  # noqa: S102
    exec(ses.cell(cs, '"provider": "kaggle"'), ns)                       # noqa: S102
    capsys.readouterr()
    exec(ses.cell(cs, 'run("package"'), ns)                              # noqa: S102
    out = capsys.readouterr().out
    assert "!! FAILED step detect-gpu" in out
    with zipfile.ZipFile(Path(ns["WORK"]) / "n31_s1_results.zip") as z:
        session = json.loads(z.read("results/session.json"))
    assert session["failed_step"] == "detect-gpu"
    assert all(i["skipped"] == "session step detect-gpu failed" for i in session["blocks"].values())


# ---------------------------------------------------------------- what Kaggle saves (pre-run review of v0.3.0, L-16)

def test_the_clone_venv_and_weights_live_outside_the_folder_kaggle_saves():
    """Kaggle saves everything in /kaggle/working as the session's output. A clone there puts its .git and an
    unlanded results/ into the output, which may cap the number of items it keeps (voice-rag-reference L-18)."""
    for s in _owner()[1]:
        ns: dict = {}
        exec(_committed(s.id)[0], ns)                           # noqa: S102
        assert ns["WORK"] == "/kaggle/working"
        for key in ("REPO", "VENV", "HF_HOME"):
            assert os.path.commonpath([ns["WORK"], ns[key]]) != ns["WORK"], (s.id, key, ns[key])


def test_a_session_leaves_only_its_zip_in_the_saved_folder(cpu_session):
    ns = cpu_session["ns"]
    assert ses.saved_output(ns) == [f"n31_{cpu_session['session'].id}_results.zip"]
    assert (Path(ns["REPO"]) / ".git").is_dir() and (Path(ns["REPO"]) / "results" / "session.json").is_file()


def test_a_failed_setup_also_leaves_only_its_zip_in_the_saved_folder(tmp_path, capsys):
    cs = _committed("s1")
    ns = ses.namespace(cs, tmp_path)
    Path(ns["REPO"]).mkdir(parents=True)
    ns.update(cuda=None, VLLM_SPEC=None, EXTRA="", FAILED={"step": "setup", "error": "clone failed", "tail": []})
    for needle in ('for i, b in enumerate(MANIFEST["blocks"])', '"provider": "kaggle"', 'run("package"'):
        exec(ses.cell(cs, needle), ns)                          # noqa: S102
    assert ses.saved_output(ns) == ["n31_s1_results.zip"]


# ---------------------------------------------------------------- weights fetched before the bench (review minor 1)

def _first_use(blocks: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """Written out from the manifest: per block, the checkpoints (repo, revision) no earlier block of the session used."""
    seen: set = set()
    out: dict[str, list[tuple[str, str]]] = {}
    for b in blocks:
        want = [(b["model"], b["revision"])] + ([(b["draft_model"], b["draft_revision"])] if b["draft_model"] else [])
        out[b["id"]] = [w for w in want if w not in seen]
        seen.update(want)
    return out


def test_each_checkpoint_is_fetched_once_before_its_first_bench_so_the_engine_start_only_loads(tmp_path):
    for s in _owner()[1]:
        cs = _committed(s.id)
        ns = ses.namespace(cs, tmp_path / s.id)
        seen = _block_calls(ns, cs)
        steps = [st for st, _ in seen]
        for b in ns["MANIFEST"]["blocks"]:
            need = _first_use(ns["MANIFEST"]["blocks"])[b["id"]]
            if not need:
                assert f"fetch:{b['id']}" not in steps
                continue
            fetch = next(cmd for st, cmd in seen if st == f"fetch:{b['id']}")
            assert steps.index(f"fetch:{b['id']}") + 1 == steps.index(f"bench:{b['id']}")
            assert "snapshot_download" in fetch and fetch.startswith(f"{ns['VENV']}/bin/python ")
            assert shlex.split(fetch)[3:] == [x for pair in need for x in pair], b["id"]
    s3 = next(s for s in _owner()[1] if any(b.spec_decode == "draft" for b in s.blocks))
    draft = next(b for b in json.loads((ROOT / sweep_notebook.manifest_path(s3.id)).read_text())["blocks"]
                 if b["draft_model"])
    assert draft["draft_revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"


def test_a_failed_fetch_fails_its_block_and_skips_its_bench(tmp_path):
    cs = _committed("s1")
    ns = ses.namespace(cs, tmp_path)
    first = ns["MANIFEST"]["blocks"][0]["id"]
    steps = [st for st, _ in _block_calls(ns, cs, fail=f"fetch:{first}")]
    assert f"bench:{first}" not in steps and ns["BLOCKS"][first]["failed_step"] == f"fetch:{first}"
    assert f"bench:{ns['MANIFEST']['blocks'][1]['id']}" in steps


def test_the_fetch_budget_counts_in_the_session_clock_and_the_session_limit():
    plan, ss = _owner()
    for s in ss:
        ns: dict = {}
        exec(_committed(s.id)[0], ns)                           # noqa: S102
        blocks = ns["MANIFEST"]["blocks"]
        need = _first_use(blocks)
        for b in blocks:                                        # the download at the measured rate, 10x slower, + 3 min
            gb = sum(b["weights_gb"] if repo == b["model"] else b["draft_weights_gb"] for repo, _ in need[b["id"]])
            want = math.ceil(gb / 0.151 * 10 / 60) + 3 if need[b["id"]] else 0
            assert ns["BUDGET_MIN"][f"fetch:{b['id']}"] == b["fetch_budget_min"] == want, b["id"]
        total = ns["BUDGET_MIN"]["setup"] + ns["BUDGET_MIN"]["package"] + sum(
            ns["BUDGET_MIN"][f"{st}:{b['id']}"] for b in blocks for st in ("bench", "build", "spread")) + sum(
            ns["BUDGET_MIN"][f"fetch:{b['id']}"] for b in blocks if need[b["id"]])
        assert total * 60 <= ns["SESSION_MAX_S"], s.id
        assert sweep_notebook.worst_case_h(plan, s) == pytest.approx(total / 60)


# ---------------------------------------------------------------- diagnostics and wording (review minors 2, 3)

def test_the_session_record_carries_the_gpu_topology_and_shm_size_as_diagnostics(cpu_session):
    with zipfile.ZipFile(cpu_session["zip"]) as z:
        session = json.loads(z.read("results/session.json"))
    assert isinstance(session["diagnostics"], dict)
    assert set(session["diagnostics"]) == {"nvidia_smi_topo", "dev_shm"}


def test_the_notebook_wording_is_neutral_about_the_tag():
    for s in _owner()[1]:
        text = (ROOT / sweep_notebook.notebook_path(s.id)).read_text()
        assert "owner's go" not in text and "not created" not in text, s.id


def test_the_session_clock_counts_a_blocks_fetch_budget_before_starting_it(tmp_path):
    """Room for every earlier block and for the last block's bench, build and spread, but not its fetch: skipped."""
    for s in _owner()[1]:
        cs = _committed(s.id)
        ns = ses.namespace(cs, tmp_path / s.id)
        blocks, budget = ns["MANIFEST"]["blocks"], ns["BUDGET_MIN"]
        first = _first_use(blocks)
        if not first[blocks[-1]["id"]]:
            continue
        clock = [1e9]
        ns["time"] = SimpleNamespace(time=lambda c=clock: c[0])
        earlier = (sum(budget[f"{st}:{b['id']}"] for b in blocks[:-1] for st in ("bench", "build", "spread"))
                   + sum(budget[f"fetch:{b['id']}"] for b in blocks[:-1] if first[b["id"]])) * 60
        last = sum(budget[f"{st}:{blocks[-1]['id']}"] for st in ("bench", "build", "spread")) * 60
        ns["T0"] = clock[0] - (ns["SESSION_MAX_S"] - ns["PACKAGE_RESERVE_S"] - earlier - last - 30)
        seen: list[str] = []

        def run(step, cmd, cwd=None, c=clock, seen=seen, budget=budget):
            seen.append(step)
            c[0] += budget[step] * 60

        ns["run"] = run
        exec(ses.cell(cs, 'for i, b in enumerate(MANIFEST["blocks"])'), ns)  # noqa: S102
        assert f"fetch:{blocks[-1]['id']}" not in seen and "not enough session time" in ns["BLOCKS"][blocks[-1]["id"]]["skipped"]
        return
    pytest.fail("no session's last block fetches a checkpoint")
