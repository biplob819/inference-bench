"""N2.1 Kaggle notebook (tag v0.2.1; v0.2.2 for the rerun with warm-up, D-8): the step helper records every
failure and kills the whole process group, the
session record is always written, the zip is always made, and the notebook raises only at the very end. The cells are
run here for real, with Kaggle's paths moved into a temp folder and no GPU (pre-run review 2, findings 2, 5, 10, 11).
After the re-review: the last cell prints a FAILED banner instead of raising (Kaggle may drop the output of a version
that errors), and a budget kill sends SIGTERM, then SIGKILL to the step and to any engine group bench names."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ibench import cli, land

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n21_first_gpu_run.ipynb"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"   # Qwen2.5-0.5B-Instruct main, from the HF API's model sha


def _cells() -> list[str]:
    nb = json.loads(NB.read_text())
    assert nb["metadata"]["kaggle"] == {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _code() -> str:
    return "\n".join(ln for ln in "\n".join(_cells()).splitlines() if not ln.lstrip().startswith("#"))


def _cell(needle: str) -> str:
    return next(c for c in _cells() if needle in c)


def _ibench_commands() -> list[list[str]]:
    out = []
    for m in re.finditer(r"/bin/ibench ([^\"]+)\"", _code()):
        filled = re.sub(r"\{(\w+)\}", lambda g: {"MODEL": "m", "REVISION": REVISION, "DEADLINE_S": "10800"}.get(
            g.group(1), "X"), m.group(1))
        out.append(shlex.split(filled))
    return out


def _ns(tmp_path) -> dict:
    """The first code cell (constants and helpers), with Kaggle's folders moved under tmp_path."""
    ns: dict = {}
    exec(_cells()[0], ns)                 # noqa: S102 - our own notebook, read from this repo
    ns["WORK"] = str(tmp_path / "working")
    ns["REPO"] = str(tmp_path / "working" / "inference-bench")
    ns["VENV"] = str(tmp_path / "venv")
    os.makedirs(ns["WORK"], exist_ok=True)
    return ns


def _exec(ns: dict, needle: str) -> None:
    exec(_cell(needle), ns)               # noqa: S102


@pytest.fixture(autouse=True)
def _keep_env(monkeypatch):
    """The first cell sets CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER; undo that after each test."""
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        monkeypatch.setenv(key, os.environ.get(key, "unset-by-test"))


# ---------------------------------------------------------------- what the notebook runs

def test_the_notebook_pins_tag_v022_and_landing_defaults_to_it():
    """v0.2.2: the N2.1 rerun with one untimed warm-up pass per level (D-8)."""
    assert re.search(r'^TAG = "v0\.2\.2"', _code(), re.MULTILINE)
    assert land.notebook_tag(ROOT) == "v0.2.2"


def test_the_notebook_uses_one_gpu_in_pci_order():
    code = _code()
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in code
    assert 'os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"' in code


def test_the_bench_command_pins_the_revision_and_sets_its_own_deadline_inside_the_session():
    code = _code()
    assert re.search(rf'^REVISION = "{REVISION}"', code, re.MULTILINE)
    bench = next(cli._parser().parse_args(c) for c in _ibench_commands() if c[0] == "bench")
    assert bench.revision == REVISION and bench.engine == "vllm"
    assert (bench.max_model_len, bench.gpu_memory_utilization) == (4096, 0.85)
    assert bench.engine_arg == []                                     # every engine setting is a recorded flag
    assert bench.deadline_s == 10800                                  # the {DEADLINE_S} placeholder, filled
    deadline = int(re.search(r"^DEADLINE_S = (\d+)", code, re.MULTILINE).group(1))
    budget = eval(re.search(r"^BUDGET_MIN = (\{.*?\})", code, re.MULTILINE | re.DOTALL).group(1))
    assert deadline <= 4 * 3600, "well inside Kaggle's 12 h session"
    assert budget["bench"] * 60 > deadline, "ibench stops itself before the step budget kills it"
    assert sum(budget.values()) <= 6 * 60
    assert set(budget) == {"setup", "bench", "build", "spread", "package"}


def test_the_spread_step_judges_every_level_at_three_repeats():
    spread = next(cli._parser().parse_args(c) for c in _ibench_commands() if c[0] == "spread")
    assert (spread.threshold_pct, spread.expect_concurrency, spread.min_repeats) == (5.0, [1, 4, 16], 3)


def _steps(tmp_path, needle: str) -> tuple[dict, list[tuple[str, str, str | None]]]:
    """The (step, command, cwd) calls one cell makes, recorded instead of run."""
    ns = _ns(tmp_path)
    calls: list[tuple[str, str, str | None]] = []
    ns["measured"] = lambda step, cmd, cwd=None: calls.append((step, cmd, cwd)) or True
    ns.update(EXTRA="", VLLM_SPEC="vllm==0.34.0")          # set by the CUDA cell
    _exec(ns, needle)
    return ns, calls


def test_the_session_starts_from_an_empty_results_folder_so_spread_covers_it_alone(tmp_path):
    """The v0.2.2 checkout held the first run's committed results/raw; build and spread then ran over both sessions.
    Setup now empties the checkout's results/ after the clone and before bench writes into it."""
    ns, setup = _steps(tmp_path, "git clone")
    clone = next(i for i, (_, cmd, _) in enumerate(setup) if "git clone" in cmd)
    wipes = [(i, cmd, cwd) for i, (_, cmd, cwd) in enumerate(setup) if "results" in cmd]
    assert len(wipes) == 1 and wipes[0][0] > clone and wipes[0][2] is None       # in the checkout (REPO)
    repo = Path(ns["REPO"])
    for rel in ("raw/20261208T193510Z-vllm-short-c1-r0-84b1e8a7/run.json", "warmup/x/run.json", "logs/a.json",
                "tidy/runs.parquet", "spread.json", "manifest.json", "n21-run2/raw/y/run.json", "session.json"):
        (repo / "results" / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / "results" / rel).write_text("{}")
    (repo / "docs").mkdir()
    (repo / "docs" / "prereg.md").write_text("kept")
    ns["run"]("setup", wipes[0][1])
    assert (repo / "results").is_dir() and list((repo / "results").iterdir()) == []
    assert (repo / "docs" / "prereg.md").read_text() == "kept"
    cells = _cells()
    assert cells.index(_cell("git clone")) < cells.index(_cell('measured("bench"'))
    for c in _ibench_commands():                       # bench, build and spread all work in that results/
        assert c[c.index("--results") + 1] == "results", c


def test_every_step_goes_through_the_recording_helper():
    code = _code()
    for step in ("setup", "bench", "build", "spread"):
        assert f'measured("{step}"' in code, step
    assert 'run("package"' in code
    for cell in _cells():
        if cell.strip() == "!nvidia-smi":                             # display only; cell 3 re-reads it in Python
            continue
        magics = [ln for ln in cell.splitlines() if ln.lstrip().startswith(("!", "%"))]
        assert not magics, f"a shell magic bypasses the helper, so its failure is never recorded: {magics}"


@pytest.mark.parametrize("smi_cuda, spec, extra", [
    ("12.2", "vllm==0.32.0", "--extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129"),
    ("12.9", "vllm==0.32.0", "--extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129"),
    ("13.0", "vllm==0.34.0", ""),
    ("13.2", "vllm==0.34.0", ""),
])
def test_the_vllm_pin_and_wheel_index_follow_the_drivers_cuda(smi_cuda, spec, extra, tmp_path, monkeypatch):
    ns = _ns(tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=f"| CUDA Version: {smi_cuda} |",
                                                                          returncode=0))
    _exec(ns, "CUDA Version")
    assert (ns["VLLM_SPEC"], ns["EXTRA"], ns["cuda"]) == (spec, extra, float(smi_cuda))
    assert ns["FAILED"] is None


def test_the_install_passes_the_extra_index_args_before_the_pinned_spec():
    setup = _cell('measured("setup"')
    line = next(ln for ln in setup.splitlines() if "uv pip install" in ln)
    assert "{EXTRA}" in line and line.index("{EXTRA}") < line.index('"{VLLM_SPEC}"')
    assert "-e {REPO}" in line


def test_no_nvidia_smi_is_a_recorded_failure_not_a_crash(tmp_path, monkeypatch):
    ns = _ns(tmp_path)

    def gone(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", gone)
    _exec(ns, "CUDA Version")
    assert ns["FAILED"]["step"] == "detect-gpu" and ns["cuda"] is None


# ---------------------------------------------------------------- the helper (ported from train-to-serve cell 1)

def test_a_failed_step_records_its_exit_code_and_tail_and_later_steps_are_skipped(tmp_path):
    ns = _ns(tmp_path)
    assert ns["measured"]("build", "echo ok", cwd=str(tmp_path)) is True and ns["FAILED"] is None
    assert ns["EXIT"]["build"] == 0
    assert ns["measured"]("bench", "echo boom; exit 3", cwd=str(tmp_path)) is False
    assert ns["FAILED"]["step"] == "bench" and "exit 3" in ns["FAILED"]["error"] and "boom" in ns["FAILED"]["tail"]
    assert ns["EXIT"]["bench"] == 3
    assert ns["measured"]("spread", "touch ran", cwd=str(tmp_path)) is False
    assert not (tmp_path / "ran").exists() and ns["FAILED"]["step"] == "bench"


def test_a_step_over_budget_is_killed_with_its_whole_process_group(tmp_path):
    """vLLM's EngineCore is a grandchild of the bench step: killing only the shell would orphan it on the GPU."""
    ns = _ns(tmp_path)
    ns["BUDGET_MIN"]["bench"] = 1 / 60                      # the floor is 1 s
    start = time.time()
    assert ns["measured"]("bench", "sleep 30 & echo $! > child.pid; wait", cwd=str(tmp_path)) is False
    assert time.time() - start < 25 and "bench" in ns["FAILED"]["error"]   # the sleep alone would take 30 s
    pid = int((tmp_path / "child.pid").read_text())
    deadline = start + 28                 # dead before its 30 s were up; a killed orphan is a zombie until reaped
    alive = True
    while alive and time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
            break
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                               check=False).stdout.strip()
        alive = state != "" and not state.startswith("Z")
        time.sleep(0.05)
    assert not alive, "the grandchild outlived its step"


def test_the_last_cell_never_raises():
    """Kaggle may not keep the output of a version whose Run All errors. run() raises inside measured(), which
    catches it; the package cell catches its own failure and prints the banner instead."""
    code = [ln for ln in _cell('run("package"').splitlines() if not ln.lstrip().startswith("#")]
    assert not [ln for ln in code if re.match(r"\s*raise\b", ln)]


def test_the_markdown_says_how_to_run_and_where_the_zip_is():
    md = "".join(json.loads(NB.read_text())["cells"][0]["source"])
    assert "Save Version → Save & Run All" in md and "the saved version's Output tab" in md
    assert "SIGTERM" in md and "SIGKILL" in md


class _TimerAfterReady:
    """threading.Timer for the notebook's step helper whose countdown starts only once `ready` exists: the child
    writes it right after installing its TERM trap. On a loaded host `sh` can take longer than the 1 s budget to
    reach its `trap`, and a SIGTERM before it kills the shell outright (the flake this replaces). The helper's own
    code, budget, SIGTERM, grace and SIGKILL are unchanged; only the moment its clock starts is."""

    def __init__(self, ready: Path):
        self.ready = ready

    def __call__(self, interval, function):
        import threading

        ready, cancelled = self.ready, threading.Event()

        def countdown():
            end = time.monotonic() + 120                        # the child must get to its trap in 2 min
            while not ready.exists() and not cancelled.is_set() and time.monotonic() < end:
                time.sleep(0.01)
            if not cancelled.wait(interval):
                function()

        t = threading.Thread(target=countdown, daemon=True)
        t.cancel = cancelled.set
        return t


def test_a_budget_kill_sends_sigterm_first(tmp_path):
    """bench stops its engine on SIGTERM; the helper gives it KILL_GRACE_S before SIGKILL."""
    ns = _ns(tmp_path)
    ns["BUDGET_MIN"]["bench"] = 1 / 60
    ns["KILL_GRACE_S"] = 5
    ready = tmp_path / "trap-installed"
    ns["threading"] = SimpleNamespace(Timer=_TimerAfterReady(ready))
    # The handler takes a second, as bench does to stop its engine: it finishes only if SIGKILL waits for it.
    start = time.monotonic()
    assert ns["measured"]("bench", f"trap 'sleep 1; echo got-term; exit 7' TERM; touch {shlex.quote(str(ready))}; "
                          "sleep 30 & wait", cwd=str(tmp_path)) is False
    assert ready.exists()                                  # the trap was in place before the budget ran out
    assert "got-term" in ns["FAILED"]["tail"] and ns["EXIT"]["bench"] == 7      # SIGTERM came first, and was waited for
    assert time.monotonic() - start < 25, "the step ran until its sleep ended by itself"


def test_a_budget_kill_reaches_an_engine_group_that_bench_left_running(tmp_path):
    """The engine runs in its own process group (so bench can stop all its workers). If bench cannot stop it
    (it ignores SIGTERM, or is SIGKILLed), the helper kills every engine group the bench record names and has not
    marked stopped."""
    import sys

    ns = _ns(tmp_path)
    logs = Path(ns["REPO"]) / "results" / "logs"
    logs.mkdir(parents=True)
    spawn = (f"{shlex.quote(sys.executable)} -c \"import json, subprocess; p = subprocess.Popen(['sleep', '60'], "
             f"start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); json.dump({{'engine_pgid': p.pid, 'engine_stopped': False}}, "
             f"open('{logs}/x-vllm.json', 'w'))\"")
    ns["BUDGET_MIN"]["bench"] = 0.25                                 # room for the spawn on a loaded host
    ns["KILL_GRACE_S"] = 1
    start = time.time()
    assert ns["measured"]("bench", f"trap '' TERM; {spawn}; sleep 60", cwd=str(tmp_path)) is False
    assert time.time() - start < 45, "the step ran until its sleeps ended by themselves"
    pgid = json.loads((logs / "x-vllm.json").read_text())["engine_pgid"]
    end = time.time() + 20
    gone = False
    while not gone and time.time() < end:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pgid)], capture_output=True,
                               text=True, check=False).stdout.strip()
        gone = state == "" or state.startswith("Z")
        time.sleep(0.05)
    assert gone, "the engine group outlived the step's budget kill"


def test_a_stopped_engine_group_is_left_alone(tmp_path):
    """A bench record that marks its engine stopped is not killed again (its pgid may belong to someone else)."""
    ns = _ns(tmp_path)
    logs = Path(ns["REPO"]) / "results" / "logs"
    logs.mkdir(parents=True)
    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        (logs / "x-vllm.json").write_text(json.dumps({"engine_pgid": other.pid, "engine_stopped": True}))
        assert ns["measured"]("build", "true", cwd=str(tmp_path)) is True
        try:                                   # a SIGKILL lands asynchronously: give it time to show
            other.wait(timeout=2)
            died = True
        except subprocess.TimeoutExpired:
            died = False
        assert not died, "an engine group the record marks stopped was killed"
    finally:
        other.kill()
        other.wait()


def test_a_step_that_ends_still_takes_its_background_children_with_it(tmp_path):
    """A step that exits 0 but leaves a child running (an engine left behind) must not leave it on the GPU."""
    ns = _ns(tmp_path)
    assert ns["measured"]("build", "sleep 30 >/dev/null 2>&1 & echo $! > child.pid", cwd=str(tmp_path)) is True
    pid = int((tmp_path / "child.pid").read_text())
    deadline = time.time() + 20
    alive = True
    while alive and time.time() < deadline:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                               check=False).stdout.strip()
        alive = state != "" and not state.startswith("Z")
        time.sleep(0.05)
    assert not alive, "the step's background child outlived it"


# ---------------------------------------------------------------- the session record and the zip, pass or fail

def _fake_repo(ns: dict) -> Path:
    repo = Path(ns["REPO"])
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "prereg.md").write_bytes((ROOT / "docs" / "prereg.md").read_bytes())
    (repo / "results" / "logs").mkdir(parents=True)
    (repo / "results" / "logs" / "20000101T000000Z-vllm.json").write_text(json.dumps(
        {"engine_command": ["python", "-m", "vllm.entrypoints.openai.api_server", "--generation-config", "vllm"],
         "stop_reason": "completed"}))
    return repo


def _finish(ns: dict, capsys):
    """Cells 7 (session record) and 8 (zip). They never raise. Returns the session dict and the last cell's output."""
    _exec(ns, '"failed_step"')
    capsys.readouterr()
    _exec(ns, 'run("package"')
    printed = capsys.readouterr().out
    zip_path = Path(ns["WORK"]) / "n21_results.zip"
    assert zip_path.is_file(), "the zip is always made"
    with zipfile.ZipFile(zip_path) as z:
        session = json.loads(z.read("results/session.json"))
    return session, printed


BANNER = "!! FAILED"


def test_a_failed_bench_is_recorded_zipped_and_announced_by_a_banner_without_raising(tmp_path, capsys):
    ns = _ns(tmp_path)
    repo = _fake_repo(ns)
    ns.update(cuda=12.2, VLLM_SPEC="vllm==0.32.0", EXTRA="x")
    ns["measured"]("bench", "echo engine died; exit 4", cwd=str(repo))
    ns["measured"]("build", "touch built", cwd=str(repo))
    session, printed = _finish(ns, capsys)
    banner = [ln for ln in printed.splitlines() if ln.startswith(BANNER)]
    assert banner and "bench" in banner[0] and "exit 4" in banner[0]
    assert "n21_results.zip" in printed
    assert session["failed_step"] == "bench" and "exit 4" in session["error"]
    assert "engine died" in session["error_tail"]
    assert not (repo / "built").exists()


def test_a_clean_session_records_null_failure_fields_and_prints_no_banner(tmp_path, capsys):
    ns = _ns(tmp_path)
    repo = _fake_repo(ns)
    ns.update(cuda=13.0, VLLM_SPEC="vllm==0.34.0", EXTRA="")
    session, printed = _finish(ns, capsys)
    assert BANNER not in printed
    assert session["failed_step"] is None and session["error"] is None and session["error_tail"] is None
    assert session["prereg_sha256"] == hashlib.sha256((repo / "docs" / "prereg.md").read_bytes()).hexdigest()
    assert session["engine_command"][-2:] == ["--generation-config", "vllm"]
    assert session["bench_stop_reason"] == "completed"
    assert session["model_revision"] == REVISION and session["cuda_visible_devices"] == "0"
    assert session["session_hours"] >= 0 and session["started_at"] <= session["finished_at"]


def test_the_session_record_has_every_key_landing_reads(tmp_path, capsys):
    ns = _ns(tmp_path)
    _fake_repo(ns)
    ns.update(cuda=13.0, VLLM_SPEC="vllm==0.34.0", EXTRA="")
    session, _ = _finish(ns, capsys)
    for key in (*land.SESSION_STR_KEYS, *land.SESSION_NUM_KEYS, *land.SESSION_NULLABLE_KEYS, "gpus", "steps_min",
                "step_exit"):
        assert key in session, key


def test_a_session_with_no_gpu_still_writes_its_record_and_zip(tmp_path, monkeypatch, capsys):
    ns = _ns(tmp_path)

    def gone(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", gone)
    _exec(ns, "CUDA Version")
    monkeypatch.setattr(subprocess, "run", real)
    _exec(ns, 'measured("setup"')                                    # skipped: no clone, no install
    assert not Path(ns["REPO"]).exists()
    session, printed = _finish(ns, capsys)
    assert BANNER in printed and session["failed_step"] == "detect-gpu"
    assert session["prereg_sha256"] is None and session["driver_cuda"] is None
