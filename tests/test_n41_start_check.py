"""N4.1 OD-2 (D-16): the SGLang start check. Six engine starts on Kaggle's 2x T4, each recording start or no start, a
few untimed requests and the engine log; a start check, not a scored run, so no timing is taken or written and no
bench, build, spread or land step runs. The notebook is rendered from ibench.n41_check and committed; its cells run
here on the CPU with the steps stubbed, and `ibench start-check` runs against the mock engine and stand-ins that
exit or never get healthy."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import sys
import zipfile
from pathlib import Path

import pytest

from ibench import cli, n41_check, n41_check_notebook, server

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ses = _load("n31_session", HERE / "n31_session.py")
@pytest.fixture(autouse=True)
def _keep_env(monkeypatch):
    """The first cell sets CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER and HF_HOME; undo it after each test."""
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HF_HOME", "LIBRARY_PATH", "FLASHINFER_EXTRA_LDFLAGS"):
        monkeypatch.setenv(key, os.environ.get(key, "unset-by-test"))


TIMING = re.compile(r"(_ms|_s$|^t_|time|latency|ttft|itl|tpot|tokens_per_s|wall|elapsed|duration|hours|_at$|minutes|_min$)")


def _keys(obj, out=None):
    out = set() if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k)
            _keys(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _keys(v, out)
    return out


# ---------------------------------------------------------------- the six starts (OD-2 a, as the owner accepted it)

def test_the_six_starts_are_the_ones_od2_names():
    man = n41_check.manifest()
    got = {s["id"]: (s["model"], s["precision"], s["tp"], s["radix"], s["speculative"]) for s in man["starts"]}
    assert got == {
        "small-fp16-tp1": ("Qwen/Qwen2.5-0.5B-Instruct", "fp16", 1, False, None),
        "small-awq-int4-tp1": ("Qwen/Qwen2.5-0.5B-Instruct-AWQ", "awq-int4", 1, False, None),
        "small-fp16-tp2": ("Qwen/Qwen2.5-0.5B-Instruct", "fp16", 2, False, None),
        "small-fp16-tp1-radix-on": ("Qwen/Qwen2.5-0.5B-Instruct", "fp16", 1, True, None),
        "mid-fp16-tp1-ngram": ("Qwen/Qwen2.5-1.5B-Instruct", "fp16", 1, False, "NGRAM"),
        "mid-fp16-tp1-standalone": ("Qwen/Qwen2.5-1.5B-Instruct", "fp16", 1, False, "STANDALONE"),
    }
    assert all(s["precision"] not in ("gptq-int4", "gptq-int8") for s in man["starts"])     # OD-1 a: no GPTQ
    assert (man["sglang"], man["label"]) == ("sglang==1.0.0", "start check, not scored")
    assert man["tag"] == "v0.4.1"                                # the tag session s2 ran from (pinned, not __version__)


def test_each_start_uses_the_n31_checkpoint_at_its_pinned_revision():
    from ibench import sweep
    plan = sweep.load_plan("n31")
    dec = plan.decisions(proposal=False)
    for s in n41_check.manifest()["starts"]:
        model = plan.models[dec["models"][s["role"]]]
        assert (s["model"], s["revision"]) == model.repo(s["precision"]), s["id"]
        assert re.fullmatch(r"[0-9a-f]{40}", s["revision"])
    sa = next(s for s in n41_check.manifest()["starts"] if s["id"] == "mid-fp16-tp1-standalone")
    small = plan.models[dec["models"]["small"]]
    assert (sa["draft_model"], sa["draft_revision"]) == (small.id, small.revision)


def test_every_command_is_the_n41_launch_command_with_every_setting_explicit():
    for s in n41_check.STARTS:
        cmd = n41_check.command(s.id, port=31000)
        joined = " ".join(cmd)
        assert cmd[1:3] == ["-m", "sglang.launch_server"], s.id
        for flag, value in (("--attention-backend", "triton"), ("--sampling-defaults", "openai"),
                            ("--tp-size", str(s.tp)), ("--dtype", "float16"), ("--context-length", "4096"),
                            ("--mem-fraction-static", "0.85"), ("--port", "31000")):
            assert cmd[cmd.index(flag) + 1] == value, (s.id, flag)
        assert ("--disable-radix-cache" in cmd) is (not s.radix), s.id
        assert ("--quantization awq" in joined) is (s.precision == "awq-int4"), s.id
        assert "gptq" not in joined and "flashinfer" not in joined
        assert cmd[cmd.index("--revision") + 1] == next(m["revision"] for m in n41_check.manifest()["starts"]
                                                        if m["id"] == s.id)


def test_the_speculative_starts_name_their_algorithm_and_only_they_do():
    ngram = n41_check.command("mid-fp16-tp1-ngram", port=1)
    assert ngram[ngram.index("--speculative-algorithm") + 1] == "NGRAM"
    assert "--speculative-draft-model-path" not in ngram
    sa = n41_check.command("mid-fp16-tp1-standalone", port=1)
    m = next(s for s in n41_check.manifest()["starts"] if s["id"] == "mid-fp16-tp1-standalone")
    assert sa[sa.index("--speculative-algorithm") + 1] == "STANDALONE"
    assert sa[sa.index("--speculative-draft-model-path") + 1] == m["draft_model"]
    assert sa[sa.index("--speculative-draft-model-revision") + 1] == m["draft_revision"]
    for s in n41_check.STARTS:
        if s.speculative is None:
            assert not any(a.startswith("--speculative") for a in n41_check.command(s.id, port=1)), s.id


def test_the_start_check_adds_no_way_to_a_scored_sglang_run(tmp_path):
    """A measured SGLang run outside a planned N4.1 block is refused (D-15.2); the start check never benches."""
    with pytest.raises(SystemExit, match="runs only as a planned block of the N4.1 sweep"):
        cli.main(["bench", "--engine", "sglang", "--model", "Qwen/Qwen2.5-0.5B-Instruct", "--revision", "a" * 40,
                  "--cell", "short", "--results", str(tmp_path / "r"), "--repo-root", str(ROOT)])
    assert not (tmp_path / "r").exists()


# ---------------------------------------------------------------- one start, on the CPU

def _mock_cmd(port, model="Qwen/Qwen2.5-0.5B-Instruct"):
    return [sys.executable, "-m", "ibench.mock_server", "--config-json",
            json.dumps({"host": "127.0.0.1", "port": port, "model": model})]


def test_a_start_that_comes_up_records_its_requests_and_no_timing(tmp_path):
    port = server._free_port("127.0.0.1")
    rec = n41_check.run_start("small-fp16-tp1", tmp_path, cmd=_mock_cmd(port), port=port, health_timeout_s=60)
    folder = tmp_path / "small-fp16-tp1"
    assert json.loads((folder / "start.json").read_text()) == rec
    assert rec["started"] is True and rec["requests_ok"] == n41_check.REQUESTS == len(rec["requests"])
    assert all(r["status"] == 200 and r["text"] for r in rec["requests"])
    assert rec["label"] == "start check, not scored" and rec["engine_command"] == _mock_cmd(port)
    assert not {k for k in _keys(rec) if TIMING.search(k)}, "a start record carries no timing"
    assert (folder / "engine.log").is_file()
    assert json.loads((folder / "logs" / "engine.json").read_text())["engine_stopped"] is True
    assert rec["engine_alive_before_stop"] is True and rec["engine_exit_code"] is not None
    assert sorted(p.name for p in folder.rglob("*") if p.is_file()) == ["engine.json", "engine.log", "start.json"]


def test_an_engine_that_exits_is_recorded_as_not_started_with_its_log(tmp_path):
    cmd = [sys.executable, "-c", "import sys; print('no kernel image is available for sm_75'); sys.exit(3)"]
    rec = n41_check.run_start("small-awq-int4-tp1", tmp_path, cmd=cmd, port=server._free_port("127.0.0.1"),
                              health_timeout_s=30)
    assert rec["started"] is False and rec["requests"] == [] and rec["requests_ok"] == 0
    assert rec["engine_exit_code"] == 3 and "no kernel image is available for sm_75" in rec["start_error"]
    assert "sm_75" in (tmp_path / "small-awq-int4-tp1" / "engine.log").read_text()


def test_an_engine_never_healthy_is_stopped_at_its_health_timeout(tmp_path):
    cmd = [sys.executable, "-c", "import time; time.sleep(120)"]
    rec = n41_check.run_start("small-fp16-tp2", tmp_path, cmd=cmd, port=server._free_port("127.0.0.1"),
                              health_timeout_s=1)
    assert rec["started"] is False and "not healthy after 1 s" in rec["start_error"]
    assert rec["engine_exit_code"] is not None                                  # stopped, not orphaned
    assert json.loads((tmp_path / "small-fp16-tp2" / "logs" / "engine.json").read_text())["engine_stopped"] is True


def test_a_failed_request_is_recorded_not_raised(tmp_path):
    cmd = [sys.executable, "-c", (
        "import http.server, sys\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.send_header('Content-Length', '2'); self.end_headers()\n"
        "        self.wfile.write(b'{}')\n"
        "    def do_POST(self):\n"
        "        self.rfile.read(int(self.headers['Content-Length']))\n"
        "        body = b'CUDA error: illegal memory access'\n"
        "        self.send_response(500); self.send_header('Content-Length', str(len(body))); self.end_headers()\n"
        "        self.wfile.write(body)\n"
        "    def log_message(self, *a): pass\n"
        "http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n")]
    port = server._free_port("127.0.0.1")
    rec = n41_check.run_start("mid-fp16-tp1-ngram", tmp_path, cmd=[*cmd, str(port)], port=port, health_timeout_s=30)
    assert rec["started"] is True and rec["requests_ok"] == 0
    assert all(r["status"] == 500 and not r["ok"] and "illegal memory access" in r["error"] for r in rec["requests"])


def test_an_unknown_start_and_a_second_check_of_one_start_are_refused(tmp_path):
    with pytest.raises(ValueError, match="not one of the start check's starts"):
        n41_check.run_start("small-gptq-int4-tp1", tmp_path)
    (tmp_path / "small-fp16-tp1").mkdir()
    with pytest.raises(ValueError, match="each start is checked once"):
        n41_check.run_start("small-fp16-tp1", tmp_path)
    with pytest.raises(SystemExit, match="not one of the start check's starts"):
        cli.main(["start-check", "--start", "nope", "--results", str(tmp_path)])


def test_the_cli_runs_one_start_and_exits_zero_when_the_engine_does_not_start(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(n41_check, "command", lambda sid, port, host="127.0.0.1": [sys.executable, "-c", "raise SystemExit(4)"])
    monkeypatch.setattr(n41_check, "HEALTH_TIMEOUT_S", 20)
    assert cli.main(["start-check", "--start", "small-fp16-tp1", "--results", str(tmp_path)]) == 0
    rec = json.loads((tmp_path / "small-fp16-tp1" / "start.json").read_text())
    assert rec["started"] is False and rec["engine_exit_code"] == 4
    assert "small-fp16-tp1: did not start" in capsys.readouterr().out


# ---------------------------------------------------------------- the notebook

def _cells():
    return ses.cells((ROOT / n41_check_notebook.NOTEBOOK).read_text())


def test_the_committed_notebook_and_manifest_are_the_ones_tag_v041_ran():
    """The start check ran from tag v0.4.1 (session s2): the committed notebook and manifest are that tag's, byte for
    byte, read from git; without the tag here (a shallow clone), the pinned constants stand in for it."""
    import subprocess

    for rel in (n41_check_notebook.NOTEBOOK, n41_check_notebook.MANIFEST):
        out = subprocess.run(["git", "-C", str(ROOT), "show", f"v0.4.1:{rel.as_posix()}"], capture_output=True,
                             check=False)
        if out.returncode != 0:
            pytest.skip("tag v0.4.1 is not in this checkout")
        assert (ROOT / rel).read_bytes() == out.stdout, rel
    assert (n41_check.TAG, n41_check.IBENCH_VERSION) == ("v0.4.1", "0.4.1")


def test_the_committed_notebook_and_manifest_are_exactly_what_the_check_renders():
    for rel, text in n41_check_notebook.files().items():
        assert (ROOT / rel).read_text() == text, rel
    assert sorted(p.name for p in (ROOT / n41_check_notebook.NOTEBOOK_DIR).iterdir()
                  if p.name.startswith("n41_start_check")) == ["n41_start_check.ipynb", "n41_start_check.manifest.json"]


def test_the_check_command_passes_on_the_committed_notebook_and_fails_on_drift(tmp_path, capsys):
    assert cli.main(["n41", "notebook", "--check", "--repo-root", str(ROOT)]) == 0
    assert cli.main(["n41", "notebook", "--repo-root", str(tmp_path)]) == 0           # writes into a fresh root
    nb = tmp_path / n41_check_notebook.NOTEBOOK
    assert nb.read_text() == (ROOT / n41_check_notebook.NOTEBOOK).read_text()
    nb.write_text(nb.read_text().replace("v0.4.1", "v9.9.9"))
    (tmp_path / n41_check_notebook.NOTEBOOK_DIR / "n41_start_check_stray.ipynb").write_text("{}")
    capsys.readouterr()
    assert cli.main(["n41", "notebook", "--check", "--repo-root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "n41_start_check.ipynb differs" in out and "n41_start_check_stray.ipynb is not" in out


def test_the_notebook_pins_the_tag_sglang_and_ibench_version_and_clones_outside_the_saved_folder():
    cs = _cells()
    ns: dict = {}
    exec(cs[0], ns)                                                   # noqa: S102 - our own rendered notebook
    assert (ns["TAG"], ns["IBENCH_VERSION"], ns["SGLANG_SPEC"]) == ("v0.4.1", "0.4.1", "sglang==1.0.0")
    assert (ns["REPO"], ns["VENV"], ns["HF_HOME"], ns["WORK"]) == ("/tmp/ibclone", "/tmp/ibvenv", "/tmp/hf",
                                                                 "/kaggle/working")
    setup = ses.cell(cs, 'measured("setup"')
    assert "git clone -q --depth 1 --branch {TAG}" in setup and "rm -rf results && mkdir results" in setup
    assert '"{SGLANG_SPEC}" -e {REPO}' in setup and "ibench.__version__ == '{IBENCH_VERSION}'" in setup
    assert setup.index("git clone") < setup.index("rm -rf results") < setup.index("uv pip install")


def test_the_notebook_never_runs_a_scored_step():
    """A start check, not a scored run: no bench, build, spread or land, and no prereg pin, which only a measured run
    needs; the intro says so."""
    text = (ROOT / n41_check_notebook.NOTEBOOK).read_text()
    for step in ("ibench bench", "ibench build", "ibench spread", "ibench land", "land-sweep", "PREREG_SHA256"):
        assert step not in text, step
    intro = "".join(json.loads(text)["cells"][0]["source"])
    assert "A start check, not a scored run" in intro and "No timing is taken or published" in intro


def test_each_start_runs_ibench_start_check_on_the_gpus_its_tp_size_says():
    cs = _cells()
    ns: dict = {}
    exec(cs[0], ns)                                                   # noqa: S102
    steps = []
    ns.update(run=lambda step, cmd, cwd=None: steps.append((step, cmd)), REPO="/nonexistent", HF_HOME="/nonexistent")
    exec(ses.cell(cs, 'for i, s in enumerate(MANIFEST["starts"])'), ns)  # noqa: S102
    starts = [(st, c) for st, c in steps if st.startswith("start:")]
    assert [st[6:] for st, _ in starts] == [s.id for s in n41_check.STARTS]
    for (st, c), s in zip(starts, n41_check.STARTS, strict=True):
        words = shlex.split(c)
        assert words[0] == f"CUDA_VISIBLE_DEVICES={','.join(str(i) for i in range(s.tp))}", st
        assert words[1:] == ["/tmp/ibvenv/bin/ibench", "start-check", "--start", s.id, "--results",
                             n41_check.RESULTS], st
    fetched = [st for st, _ in steps if st.startswith("fetch:")]
    assert fetched == ["fetch:small-fp16-tp1", "fetch:small-awq-int4-tp1", "fetch:mid-fp16-tp1-ngram"]
    assert all(steps.index(next(x for x in steps if x[0] == f)) < steps.index(next(x for x in steps if x[0] ==
               "start:" + f[6:])) for f in fetched)


def test_a_failed_start_step_is_recorded_and_the_next_start_still_runs(tmp_path):
    cs = _cells()
    ns = ses.namespace(cs, tmp_path)
    ran = []

    def run(step, cmd, cwd=None):
        ran.append(step)
        if step == "start:small-awq-int4-tp1":
            raise RuntimeError("step start:small-awq-int4-tp1 failed (exit 1)")

    ns["run"] = run
    exec(ses.cell(cs, 'for i, s in enumerate(MANIFEST["starts"])'), ns)  # noqa: S102
    assert "start:mid-fp16-tp1-standalone" in ran
    assert ns["STARTS"]["small-awq-int4-tp1"]["failed_step"] == "start:small-awq-int4-tp1"
    assert all(v["failed_step"] is None for k, v in ns["STARTS"].items() if k != "small-awq-int4-tp1")


def test_a_start_that_cannot_finish_inside_the_session_limit_is_skipped_and_recorded(tmp_path):
    cs = _cells()
    ns = ses.namespace(cs, tmp_path)
    ran = []
    ns.update(run=lambda step, cmd, cwd=None: ran.append(step), T0=ns["T0"] - ns["SESSION_MAX_S"] + 25 * 60)
    exec(ses.cell(cs, 'for i, s in enumerate(MANIFEST["starts"])'), ns)  # noqa: S102
    assert ran == []                                  # 25 min left less the 10 min reserve: no start's budget fits
    assert all("not enough session time left" in v["skipped"] for v in ns["STARTS"].values())


def test_a_failed_setup_skips_every_start_and_still_writes_the_record_and_only_the_zip(tmp_path, capsys):
    cs = _cells()
    ns = ses.namespace(cs, tmp_path)
    ns["FAILED"] = {"step": "setup", "error": "step setup failed (exit 1)", "tail": ["uv: resolution failed"]}
    for needle in ('for i, s in enumerate(MANIFEST["starts"])', "def _start_record", 'ZIP = f"{WORK}/'):
        exec(ses.cell(cs, needle), ns)                # noqa: S102
    rec = json.loads((Path(ns["REPO"]) / n41_check.RESULTS / "session.json").read_text())
    assert rec["failed_step"] == "setup" and rec["label"] == "start check, not scored"
    assert all(v["skipped"] == "session step setup failed" for v in rec["starts"].values())
    assert ses.saved_output(ns) == [n41_check_notebook.ZIP_NAME]
    with zipfile.ZipFile(Path(ns["WORK"]) / n41_check_notebook.ZIP_NAME) as z:
        assert "results/n41-start-check/session.json" in z.namelist()
    assert "!! FAILED step setup" in capsys.readouterr().out


def test_the_session_record_carries_each_starts_answer_and_no_timing_but_step_minutes(tmp_path):
    cs = _cells()
    ns = ses.namespace(cs, tmp_path)
    out = Path(ns["REPO"]) / n41_check.RESULTS
    for s in n41_check.STARTS:
        (out / s.id).mkdir(parents=True)
        (out / s.id / "start.json").write_text(json.dumps({"started": s.id != "mid-fp16-tp1-ngram", "requests_ok": 3,
                                                           "requests": [{}, {}, {}], "engine_exit_code": 0}))
    ns["run"] = lambda step, cmd, cwd=None: ns["STEPS"].__setitem__(step, 1.0) or ns["EXIT"].__setitem__(step, 0)
    for needle in ('for i, s in enumerate(MANIFEST["starts"])', "def _start_record"):
        exec(ses.cell(cs, needle), ns)                # noqa: S102
    rec = json.loads((out / "session.json").read_text())
    assert {k: v["started"] for k, v in rec["starts"].items()} == {s.id: s.id != "mid-fp16-tp1-ngram"
                                                                   for s in n41_check.STARTS}
    assert set(rec["diagnostics"]) == {"nvidia_smi", "nvcc", "cuda_home", "nvcc_at_cuda_home", "ldconfig_libcuda",
                                       "cuda_dirs", "nvidia_smi_topo", "dev_shm"}
    timing = {k for k in _keys({k: v for k, v in rec.items() if k not in ("steps_min", "starts")}) if TIMING.search(k)}
    assert timing == {"session_hours", "started_at", "finished_at"}       # compute accounting only (compute log)
    assert all(set(v["minutes"]) <= {"fetch", "start"} for v in rec["starts"].values())


def test_the_worst_case_is_every_budget_and_fits_kaggles_session_limit():
    man = n41_check.manifest()
    b = man["budget_min"]
    minutes = b["setup_min"] + b["session_min"] + b["package_min"] + sum(
        s["fetch_budget_min"] + b["gpu_wait_min"] + b["start_min"] for s in man["starts"])
    assert n41_check.worst_case_h() == round(minutes / 60, 2) == 3.08
    assert b["gpu_wait_min"] * 60 >= man["gpu_wait_s"]                 # the GPU wait fits its budget
    assert n41_check.worst_case_h() < man["session_max_h"]
    assert n41_check.HEALTH_TIMEOUT_S / 60 < b["start_min"]           # the health wait fits inside the start budget
    intro = "".join(json.loads((ROOT / n41_check_notebook.NOTEBOOK).read_text())["cells"][0]["source"])
    assert "Worst case: 3.08 GPU hours" in intro


# ---------------------------------------------------------------- after session s1 (v0.4.0): every start failed at
# flashinfer's JIT link, "/usr/bin/ld: cannot find -lcuda" (L-18). The fixes, and the minors of its review.

S1 = ROOT / "results" / "n41-start-check" / "s1"


def test_the_first_session_is_landed_and_no_start_counts():
    """Session s1 is committed as run, a start check, not scored. Under the reviewer's reading rule (started, every
    request ok, the engine alive before its stop) none of the six starts counts, and every engine log shows the
    link error, not anything about SGLang on sm75."""
    session = json.loads((S1 / "session.json").read_text())
    assert (session["tag"], session["label"], session["session_hours"]) == ("v0.4.0", "start check, not scored", 0.122)
    assert session["commit"].startswith("bb0cef3")
    recs = {p.parent.name: json.loads(p.read_text()) for p in sorted(S1.glob("*/start.json"))}
    assert sorted(recs) == sorted(s.id for s in n41_check.STARTS)
    assert [n41_check.counts(r) for r in recs.values()] == [False] * 6
    assert all(r["started"] is False and r["engine_exit_code"] == -9 for r in recs.values())
    for sid in recs:
        assert "/usr/bin/ld: cannot find -lcuda" in (S1 / sid / "engine.log").read_text(errors="replace"), sid
    row = next(ln for ln in (ROOT / "docs" / "compute-log.md").read_text().splitlines() if "N4.1 start check s1" in ln)
    assert row.split(" | ")[3] == "0.122" and "| 0 |" in row and "not scored" in row


@pytest.mark.parametrize(("rec", "want"), [
    ({"started": True, "requests_ok": 3, "requests": [{}] * 3, "engine_alive_before_stop": True}, True),
    ({"started": True, "requests_ok": 2, "requests": [{}] * 3, "engine_alive_before_stop": True}, False),
    ({"started": True, "requests_ok": 3, "requests": [{}] * 3, "engine_alive_before_stop": False}, False),
    ({"started": False, "requests_ok": 0, "requests": [], "engine_alive_before_stop": False}, False),
    ({"started": False, "requests_ok": 3, "requests": [{}] * 3, "engine_alive_before_stop": True}, False),
    ({"started": True, "requests_ok": 2, "requests": [{}] * 2, "engine_alive_before_stop": True}, False),
])
def test_a_start_counts_only_if_started_with_every_request_ok_and_alive_before_stop(rec, want):
    assert n41_check.counts(rec) is want


def test_a_record_that_names_its_requests_sent_must_agree_with_its_requests():
    """v0.4.1's start.json has no requests_sent field (the reading rule counts the requests list); a record that
    has one must agree with the list (session s2's review)."""
    ok = {"started": True, "requests_ok": 3, "requests": [{}] * 3, "engine_alive_before_stop": True}
    assert n41_check.counts({**ok, "requests_sent": 3}) is True
    assert n41_check.counts({**ok, "requests_sent": 4}) is False
    assert n41_check.counts({**ok, "requests_sent": None}) is True          # absent or null: the list is the count


def test_each_new_start_record_names_its_requests_sent(tmp_path):
    port = server._free_port("127.0.0.1")
    rec = n41_check.run_start("small-fp16-tp1", tmp_path, cmd=_mock_cmd(port), port=port, health_timeout_s=60)
    assert rec["requests_sent"] == len(rec["requests"]) == n41_check.REQUESTS


S2 = ROOT / "results" / "n41-start-check" / "s2"


def test_the_second_session_is_landed_and_every_start_counts():
    """Session s2 (tag v0.4.1) is committed as run, a start check, not scored: under the reading rule all six
    starts count, libcuda was linked from the driver's folder, and each engine log shows SGLang serving."""
    session = json.loads((S2 / "session.json").read_text())
    assert (session["tag"], session["label"], session["session_hours"]) == ("v0.4.1", "start check, not scored", 0.232)
    assert session["commit"].startswith("63daa1c") and session["failed_step"] is None
    assert session["libcuda"]["found"] == "/usr/local/nvidia/lib64/libcuda.so.1"
    recs = {p.parent.name: json.loads(p.read_text()) for p in sorted(S2.glob("*/start.json"))}
    assert sorted(recs) == sorted(s.id for s in n41_check.STARTS)
    assert all(n41_check.counts(r) for r in recs.values())
    assert all(r["link_env"]["FLASHINFER_EXTRA_LDFLAGS"] == "-L/tmp/iblibcuda" for r in recs.values())
    for sid in recs:
        log = (S2 / sid / "engine.log").read_text(errors="replace")
        assert "The server is fired up and ready to roll!" in log and "cannot find -lcuda" not in log, sid
    row = next(ln for ln in (ROOT / "docs" / "compute-log.md").read_text().splitlines() if "N4.1 start check s2" in ln)
    assert row.split(" | ")[3] == "0.232" and "| 0 |" in row and "not scored" in row and "6 of 6" in row


def _ldconfig(path):
    return (f"3 libs found in cache `/etc/ld.so.cache'\n\tlibcudart.so.12 (libc6,x86-64) => /usr/lib/libcudart.so.12\n"
            f"\tlibcuda.so.1 (libc6) => /nonexistent/i386/libcuda.so.1\n\tlibcuda.so.1 (libc6,x86-64) => {path}\n")


def test_libcuda_is_found_through_ldconfig_and_linked_as_libcuda_so(tmp_path):
    real = tmp_path / "driver" / "libcuda.so.580.178.04"
    real.parent.mkdir()
    real.write_bytes(b"\x7fELF")
    (tmp_path / "driver" / "libcuda.so.1").symlink_to(real.name)
    rec = n41_check.link_libcuda(tmp_path / "lib", ldconfig_text=_ldconfig(tmp_path / "driver" / "libcuda.so.1"),
                                 dirs=())
    link = tmp_path / "lib" / "libcuda.so"
    assert rec["found"] == str(tmp_path / "driver" / "libcuda.so.1") and rec["real_path"] == str(real.resolve())
    assert rec["link"] == str(link) and link.is_symlink() and link.resolve() == real.resolve()
    assert rec["checked"][0] == str(tmp_path / "driver" / "libcuda.so.1")            # the x86-64 entry first
    assert rec["env"]["LIBRARY_PATH"].split(":")[0] == str(tmp_path / "lib")
    assert rec["env"]["FLASHINFER_EXTRA_LDFLAGS"].split()[0] == f"-L{tmp_path / 'lib'}"


def test_libcuda_falls_back_to_the_driver_folders_and_keeps_existing_paths(tmp_path, monkeypatch):
    d = tmp_path / "usr-lib64"
    d.mkdir()
    (d / "libcuda.so.1").write_bytes(b"\x7fELF")
    monkeypatch.setenv("LIBRARY_PATH", "/opt/x")
    monkeypatch.setenv("FLASHINFER_EXTRA_LDFLAGS", "-L/opt/y")
    rec = n41_check.link_libcuda(tmp_path / "lib", ldconfig_text="", dirs=("/nonexistent/a", str(d)))
    assert rec["found"] == str(d / "libcuda.so.1") and rec["checked"] == ["/nonexistent/a/libcuda.so.1",
                                                                           str(d / "libcuda.so.1")]
    assert rec["env"] == {"LIBRARY_PATH": f"{tmp_path / 'lib'}:/opt/x",
                          "FLASHINFER_EXTRA_LDFLAGS": f"-L{tmp_path / 'lib'} -L/opt/y"}
    assert n41_check.LIBCUDA_DIRS == ("/usr/lib/x86_64-linux-gnu", "/usr/local/nvidia/lib64", "/usr/lib64",
                                      "/usr/local/nvidia/lib")


def test_no_libcuda_links_nothing_and_the_cli_fails_fast_with_a_record(tmp_path, monkeypatch, capsys):
    rec = n41_check.link_libcuda(tmp_path / "lib", ldconfig_text="", dirs=("/nonexistent/a",))
    assert rec["found"] is None and rec["link"] is None and rec["env"] == {} and not (tmp_path / "lib").exists()
    monkeypatch.setattr(n41_check, "LIBCUDA_DIRS", ("/nonexistent/b",))
    monkeypatch.setattr(n41_check, "_ldconfig_text", lambda: "")
    out = tmp_path / "out" / "libcuda.json"
    assert cli.main(["start-check", "--link-libcuda", str(tmp_path / "lib"), "--record", str(out)]) == 1
    assert json.loads(out.read_text())["found"] is None and "no libcuda.so.1" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--start or --link-libcuda"):
        cli.main(["start-check"])


def test_each_start_records_the_link_environment_it_ran_with(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBRARY_PATH", "/tmp/iblibcuda")
    monkeypatch.setenv("FLASHINFER_EXTRA_LDFLAGS", "-L/tmp/iblibcuda")
    port = server._free_port("127.0.0.1")
    rec = n41_check.run_start("small-fp16-tp1", tmp_path, cmd=_mock_cmd(port), port=port, health_timeout_s=60)
    assert rec["link_env"]["LIBRARY_PATH"] == "/tmp/iblibcuda"
    assert rec["link_env"]["FLASHINFER_EXTRA_LDFLAGS"] == "-L/tmp/iblibcuda"
    assert n41_check.counts(rec) is True


def _health_standin(port, health_status):
    return [sys.executable, "-c", (
        "import http.server, sys\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        f"        code = 200 if self.path == '/v1/models' else {health_status}\n"
        "        self.send_response(code); self.send_header('Content-Length', '2'); self.end_headers()\n"
        "        self.wfile.write(b'{}')\n"
        "    def log_message(self, *a): pass\n"
        f"http.server.HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n")]


def test_an_sglang_engine_is_healthy_only_when_its_health_endpoint_says_so(tmp_path):
    """SGLang's /v1/models answers before its warm-up is done; /health answers 503 until then."""
    port = server._free_port("127.0.0.1")
    eng = server.EngineServer(server.EngineSpec(engine="sglang", model="m", port=port), tmp_path / "a.log",
                              health_timeout_s=3, command=_health_standin(port, 503))
    with pytest.raises(server.EngineError, match="not healthy after 3 s"):
        eng.start()
    port = server._free_port("127.0.0.1")
    eng = server.EngineServer(server.EngineSpec(engine="sglang", model="m", port=port), tmp_path / "b.log",
                              health_timeout_s=30, command=_health_standin(port, 200))
    try:
        assert eng.start() == f"http://127.0.0.1:{port}"
    finally:
        eng.stop()
    port = server._free_port("127.0.0.1")
    eng = server.EngineServer(server.EngineSpec(engine="vllm", model="m", port=port), tmp_path / "c.log",
                              health_timeout_s=30, command=_health_standin(port, 503))
    try:
        assert eng.start()                                     # vLLM is still checked on /v1/models
    finally:
        eng.stop()


def test_the_speculative_draft_revision_is_a_reserved_sglang_flag():
    assert "--speculative-draft-model-revision" in server.SGLANG_RESERVED_ENGINE_ARGS
    with pytest.raises(ValueError, match="flag ibench sets itself"):
        server.check_extra_args(["--speculative-draft-model-revision=main"], "sglang")


def test_setup_links_libcuda_after_the_install_and_exports_it_to_every_start():
    cs = _cells()
    setup = ses.cell(cs, 'measured("setup"')
    assert "ibench start-check --link-libcuda {LIBCUDA_DIR} --record {OUT}/libcuda.json" in setup
    assert setup.index("uv pip install") < setup.index("--link-libcuda") < setup.index("os.environ.update(LIBCUDA")
    ns: dict = {}
    exec(cs[0], ns)                                                   # noqa: S102
    assert ns["LIBCUDA_DIR"].startswith("/tmp/")                       # writable, outside the saved folder


def test_a_missing_libcuda_fails_setup_so_every_start_is_skipped_and_the_record_says_why(tmp_path):
    cs = _cells()
    ns = ses.namespace(cs, tmp_path)
    out = Path(ns["REPO"]) / n41_check.RESULTS
    out.mkdir(parents=True)

    def run(step, cmd, cwd=None):
        if "--link-libcuda" in cmd:
            (out / "libcuda.json").write_text(json.dumps({"found": None, "link": None, "checked": ["/x"], "env": {}}))
            raise RuntimeError("step setup failed (exit 1)")

    ns["run"] = run
    for needle in ('measured("setup"', 'for i, s in enumerate(MANIFEST["starts"])', "def _start_record"):
        exec(ses.cell(cs, needle), ns)                # noqa: S102
    rec = json.loads((out / "session.json").read_text())
    assert rec["failed_step"] == "setup" and rec["libcuda"]["found"] is None
    assert all(v["skipped"] == "session step setup failed" for v in rec["starts"].values())


def test_each_start_waits_for_its_gpus_to_be_free_and_records_what_it_saw(tmp_path):
    cs = _cells()
    ns = ses.namespace(cs, tmp_path)
    readings = iter([{"0": 9000}, {"0": 120}, {"0": 100, "1": 90}, {"0": 80}, {"0": 80}, {"0": 7000}, {"0": 80}])
    ns.update(run=lambda step, cmd, cwd=None: None, GPU_POLL_S=0,
              _gpu_used=lambda devices: {k: v for k, v in next(readings).items() if k in devices.split(",")})
    ns["GPU_WAIT_S"] = 0.0
    exec(ses.cell(cs, 'for i, s in enumerate(MANIFEST["starts"])'), ns)  # noqa: S102
    seen = {k: v["gpu_before"] for k, v in ns["STARTS"].items()}
    assert seen["small-fp16-tp1"] == {"free": False, "memory_used_mib": {"0": 9000}, "polls": 1, "error": None}
    assert seen["small-awq-int4-tp1"]["free"] is True
    assert seen["small-fp16-tp2"] == {"free": True, "memory_used_mib": {"0": 100, "1": 90}, "polls": 1, "error": None}
    assert ns["MANIFEST"]["gpu_free_max_used_mib"] == 500


def test_the_intro_names_the_tag_it_clones():
    intro = "".join(json.loads((ROOT / n41_check_notebook.NOTEBOOK).read_text())["cells"][0]["source"])
    assert "at tag `v0.4.1`" in intro and "`TAG`" not in intro
