"""N5.1: the session notebooks, rendered from the plan and run on the CPU against stand-ins (tests/n51_session.py)."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

from ibench import __version__, n51, n51_notebook, quality_cli

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import n51_session as ses
import n51_support as sup

PLAN = n51.load_plan()


def test_the_committed_notebooks_are_exactly_what_the_plan_renders_from_the_owners_answers():
    assert quality_cli.main(["notebooks", "--check", "--repo-root", str(ROOT)]) == 0
    d = n51.decisions(PLAN, "owner")
    for sid in d["kaggle"]["order"]:
        man = json.loads((ROOT / n51_notebook.NOTEBOOK_DIR / f"n51_{sid}.manifest.json").read_text())
        assert man == n51.manifest(PLAN, d, ROOT, sid, "owner")
        assert man["source"] == "owner" and man["label"] == "owner's decisions"
        assert man["tag"] == f"v{__version__}" == "v0.6.0"
        assert man["prereg_sha256"] == PLAN.raw["prereg_sha256"]
        nb = (ROOT / n51_notebook.NOTEBOOK_DIR / f"n51_{sid}.ipynb").read_text()
        assert "DRAFT" not in nb


def _consts(nb_text: str) -> dict:
    ns: dict = {}
    exec(ses.cells(nb_text)[0], ns)       # noqa: S102 - our own rendered notebook
    return ns


def test_the_clone_venv_weights_and_data_live_outside_the_folder_kaggle_saves():
    nb = (ROOT / n51_notebook.NOTEBOOK_DIR / "n51_s1.ipynb").read_text()
    ns = _consts(nb)
    assert ns["WORK"] == "/kaggle/working"
    for key in ("REPO", "VENV", "HF_HOME", "EVALKIT_CACHE", "LIBCUDA_DIR"):
        assert ns[key].startswith("/tmp/"), key
    assert ns["TAG"] == PLAN.tag and ns["SESSION"] == "s1" and ns["OUT"] == "results/n51-s1"
    assert ns["IBENCH_VERSION"] == PLAN.tag.removeprefix("v"), "from the tag, not this checkout's version (D-20.8)"
    assert ns["VLLM_SPEC"] == "vllm==0.34.0" and ns["EVALKIT_SPEC"] == "evalkit-harness[openai]==0.4.1"
    setup = ses.cell(ses.cells(nb), "git clone")
    clone, wipe = setup.index("git clone -q --depth 1 --branch {TAG}"), setup.index('"rm -rf results && mkdir results"')
    assert clone < wipe, "results/ is emptied right after the clone (L-15)"
    assert '-e "{REPO}[quality]"' in setup and "--link-libcuda {LIBCUDA_DIR}" in setup
    assert "quality.load_cases()" in setup
    loop = ses.cell(ses.cells(nb), 'for c in MANIFEST["configs"]')
    assert "{VENV}/bin/ibench quality run" in loop and "CUDA_VISIBLE_DEVICES={c['cuda_visible_devices']}" in loop
    assert ns["os"].environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_an_owner_notebook_needs_the_plans_tag_to_be_this_ibench():
    d = n51.decisions(PLAN, "owner")
    man = n51.manifest(PLAN, d, ROOT, "s1", "owner")
    assert man["tag"] == f"v{__version__}" and n51_notebook.render(man)
    for other in ("v9.9.9", "v0.5.1", f"v{__version__}.1"):
        with pytest.raises(ValueError, match="bump the version"):
            n51_notebook.render({**man, "tag": other})
    draft = {**man, "source": "proposal", "tag": "v9.9.9"}
    assert 'TAG = "v9.9.9"' in ses.cells(n51_notebook.render(draft))[0], "a draft may name another tag: it cannot run"


# ---------------------------------------------------------------- a session on the CPU

def _setup(tmp: Path, questions: int = 30):
    def before(raw):
        raw["owner"]["questions"]["n"] = questions
        raw["tag"] = f"v{__version__}"

    plan_path, repo = sup.filled_plan(tmp, before=before)
    plan = n51.load_plan(plan_path)
    d = n51.decisions(plan, "owner")
    origin, sha = ses.origin(tmp, repo, plan.tag)
    return plan_path, plan, d, origin, sha


def _render(plan, d, sid="s1"):
    return n51_notebook.render(n51.manifest(plan, d, ROOT, sid, "owner"))


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("n51s1")
    plan_path, plan, d, origin, sha = _setup(tmp)
    zp, ns = ses.run_session(tmp, _render(plan, d), plan_path, origin)
    return zp, ns, plan, d, sha


def test_a_session_leaves_only_its_zip_in_the_saved_folder(session):
    zp, ns, *_ = session
    assert ses.saved_output(ns) == [zp.name]


def test_a_session_runs_and_scores_every_configuration_and_records_itself(session):
    zp, _ns, plan, d, sha = session
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        assert all(n.startswith("results/n51-s1/") or n in ("results/",) for n in names), names
        assert "results/carried.txt" not in names, "the checkout's committed results are not carried (L-15)"
        sess = json.loads(zf.read("results/n51-s1/session.json"))
        scores = json.loads(zf.read("results/n51-s1/scores.json"))
        for c in n51.session_configs(plan, d, "s1"):
            rec = json.loads(zf.read(f"results/n51-s1/{c.id}/run.json"))
            assert rec["stop_reason"] == "completed", c.id
            assert len(rec["pass_records"]) == c.passes
            assert scores["configs"][c.id]["passes"][0]["score"]["n"] == 30
            assert sess["configs"][c.id]["failed_step"] is None and sess["configs"][c.id]["skipped"] is None
    assert sess["commit"] == sha and sess["tag"] == plan.tag and sess["failed_step"] is None
    assert sess["source"] == "owner" and sess["eval_id"] == "n51" and sess["session_id"] == "s1"
    assert sess["prereg_sha256"] == plan.raw["prereg_sha256"]
    assert sess["vllm"] == "0.34.0-standin" and sess["evalkit"] == "0.4.1"
    assert sess["libcuda"] is not None and "found" in sess["libcuda"]
    assert set(sess["diagnostics"]) >= {"nvcc", "cuda_home", "ldconfig_libcuda"}
    assert isinstance(sess["session_hours"], float)


def test_a_failed_configuration_is_recorded_and_the_next_one_still_runs(tmp_path, capsys):
    plan_path, plan, d, origin, _ = _setup(tmp_path, questions=12)
    zp, ns = ses.run_session(tmp_path, _render(plan, d), plan_path, origin,
                             env={"IBENCH_TEST_FAIL_CONFIG": "small-awq-int4-tp1", "IBENCH_TEST_N51_QUESTIONS": "12"})
    assert ses.saved_output(ns) == [zp.name]
    with zipfile.ZipFile(zp) as zf:
        sess = json.loads(zf.read("results/n51-s1/session.json"))
        assert json.loads(zf.read("results/n51-s1/small-gptq-int4-tp1/run.json"))["stop_reason"] == "completed"
    assert sess["configs"]["small-awq-int4-tp1"]["failed_step"] == "run:small-awq-int4-tp1"
    assert sess["configs"]["small-gptq-int4-tp1"]["failed_step"] is None
    assert "!! FAILED 1 configuration(s)" in capsys.readouterr().out


def test_a_failed_fetch_skips_that_configurations_run(tmp_path):
    plan_path, plan, d, origin, _ = _setup(tmp_path, questions=12)
    zp, _ns = ses.run_session(tmp_path, _render(plan, d), plan_path, origin,
                              env={"IBENCH_TEST_FAIL_FETCH": "Qwen2.5-1.5B-Instruct-AWQ",
                                   "IBENCH_TEST_N51_QUESTIONS": "12"})
    with zipfile.ZipFile(zp) as zf:
        sess = json.loads(zf.read("results/n51-s1/session.json"))
        assert "results/n51-s1/mid-awq-int4-tp1/run.json" not in zf.namelist()
    assert sess["configs"]["mid-awq-int4-tp1"]["failed_step"] == "fetch:mid-awq-int4-tp1"
    assert "run" not in sess["configs"]["mid-awq-int4-tp1"]["exit"]


def test_a_failed_setup_still_leaves_the_record_and_only_the_zip(tmp_path):
    plan_path, plan, d, origin, _ = _setup(tmp_path, questions=12)
    zp, ns = ses.run_session(tmp_path, _render(plan, d), plan_path, origin, setup_fails=True)
    assert ses.saved_output(ns) == [zp.name]
    with zipfile.ZipFile(zp) as zf:
        sess = json.loads(zf.read("results/n51-s1/session.json"))
    assert sess["failed_step"] == "setup"
    assert all(c["skipped"] for c in sess["configs"].values())


def test_the_session_clock_skips_a_configuration_it_cannot_finish(tmp_path):
    plan_path, plan, d, origin, _ = _setup(tmp_path, questions=12)
    zp, _ns = ses.run_session(tmp_path, _render(plan, d), plan_path, origin, env={"IBENCH_TEST_N51_QUESTIONS": "12"},
                              overrides={"SESSION_MAX_S": 900 + 20 * 60})   # 20 min left; each needs about 25
    with zipfile.ZipFile(zp) as zf:
        sess = json.loads(zf.read("results/n51-s1/session.json"))
        assert not [n for n in zf.namelist() if n.endswith("/run.json")]
    assert all("not enough session time" in (c["skipped"] or "") for c in sess["configs"].values())
    assert all(not c["exit"] for c in sess["configs"].values()), "a skipped configuration runs no step"



def test_a_configuration_with_a_failed_step_runs_no_later_step(tmp_path):
    ns = _consts((ROOT / n51_notebook.NOTEBOOK_DIR / "n51_s1.ipynb").read_text())
    ns["REPO"] = str(tmp_path)            # a folder that exists, so the step would really run if it were let through
    ns["CONFIGS"]["x"] = {"failed_step": "fetch:x", "error": "e", "error_tail": [], "skipped": None}
    ns["BUDGET_MIN"]["run:x"] = 1
    assert ns["config_step"]("x", "run:x", "true") is False
    assert "run:x" not in ns["EXIT"]


def test_the_libcuda_link_reaches_every_run(tmp_path):
    plan_path, plan, d, origin, _ = _setup(tmp_path, questions=12)
    log = tmp_path / "env.log"
    ses.run_session(tmp_path, _render(plan, d), plan_path, origin,
                    env={"IBENCH_TEST_N51_QUESTIONS": "12", "IBENCH_TEST_LIBCUDA_PATH": "/standin/iblibcuda",
                         "IBENCH_TEST_ENV_LOG": str(log)})
    lines = log.read_text().splitlines()
    assert len(lines) == 8 and set(lines) == {"/standin/iblibcuda"}


def _prereg_check(nb_text: str) -> str:
    """The setup cell's prereg check, as the command it runs."""
    cs = ses.cells(nb_text)
    ns = _consts(nb_text)
    seen = []
    ns["measured"] = lambda step, cmd, cwd=None: seen.append(cmd) or True
    ns["subprocess"] = type("S", (), {"run": staticmethod(lambda *a, **k: None)})
    ns["open"] = lambda *a, **k: (_ for _ in ()).throw(OSError())
    import contextlib

    with contextlib.suppress(Exception):          # only the commands it hands to measured() matter
        exec(ses.cell(cs, "git clone"), ns)       # noqa: S102
    return next(c for c in seen if "docs/prereg.md" in c)


@pytest.mark.parametrize("change,ok", [(None, True), (lambda t: t.replace("within 5%.", "within 6%.", 1), False),
                                       (lambda t: t.replace("- **Questions**: all 1000", "- **Questions**: all 999"), False),
                                       (lambda t: t[:t.index("\n## Amendment 4")] + "\n", False),
                                       (lambda t: t + "\n## Amendment 5: later\n\n- **Later**: 1\n", True)])
def test_setup_refuses_a_prereg_that_is_not_the_one_the_plan_pins_through_amendment_4(change, ok, tmp_path):
    import subprocess

    cmd = _prereg_check((ROOT / n51_notebook.NOTEBOOK_DIR / "n51_s1.ipynb").read_text())
    text = (ROOT / "docs" / "prereg.md").read_text()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text(change(text) if change else text)
    out = subprocess.run(cmd, shell=True, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert (out.returncode == 0) is ok, out.stderr
    if not ok:
        assert "not the pinned 541a6a31" in out.stderr


def test_a_session_whose_clone_has_another_prereg_stops_at_setup(tmp_path):
    plan_path, repo = sup.filled_plan(tmp_path, before=lambda raw: (raw["owner"]["questions"].update(n=12),
                                                                     raw.update(tag=f"v{__version__}")))
    plan = n51.load_plan(plan_path)
    d = n51.decisions(plan, "owner")
    origin, _ = ses.origin(tmp_path, repo, plan.tag, change=lambda t: t.replace("within 5%.", "within 6%.", 1))
    zp, ns = ses.run_session(tmp_path, _render(plan, d), plan_path, origin, env={"IBENCH_TEST_N51_QUESTIONS": "12"})
    assert ses.saved_output(ns) == [zp.name]
    with zipfile.ZipFile(zp) as zf:
        sess = json.loads(zf.read("results/n51-s1/session.json"))
        assert not [n for n in zf.namelist() if n.endswith("/run.json")]
    assert sess["failed_step"] == "setup" and "not the pinned" in "\n".join(sess["error_tail"] or [])
    assert all("setup failed" in (c["skipped"] or "") for c in sess["configs"].values())
