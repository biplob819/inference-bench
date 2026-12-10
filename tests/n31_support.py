"""Shared helpers for the N3.1 tests (loaded with importlib, like the fixture maker; not a conftest)."""
from __future__ import annotations

import copy
import hashlib
import tempfile
from pathlib import Path

import yaml

from ibench import sweep
from ibench.prereg import N31_AMENDMENT, N31_SLOTS

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "src" / "ibench" / "sweeps" / "n31.yaml"


def base_prereg() -> str:
    """This repo's prereg up to (not including) amendment 2: the text a test adds its own amendment 2 to."""
    text = (ROOT / "docs" / "prereg.md").read_text()
    cut = text.find("\n" + N31_AMENDMENT + "\n")
    return text if cut < 0 else text[:cut].rstrip("\n") + "\n"


def n31_prereg_sha(repo: Path) -> str:
    """sha256 of repo's docs/prereg.md through amendment 2: what an N3.1 plan pins (a later amendment is appended)."""
    from ibench.prereg import prereg_through
    text = (repo / "docs" / "prereg.md").read_text()
    if N31_AMENDMENT + "\n" not in text:           # a test prereg without amendment 2: the whole file, as before
        return hashlib.sha256(text.encode()).hexdigest()
    return hashlib.sha256(prereg_through(text, N31_AMENDMENT).encode()).hexdigest()


def slots_of(raw: dict) -> dict[str, str]:
    """Amendment 2's slots as the given plan's owner decisions write them (sweep.prereg_slots)."""
    with tempfile.TemporaryDirectory() as d:
        plan = load(raw, Path(d))
    return sweep.prereg_slots(plan, raw["owner"])


def amendment(values: dict[str, str] | None = None, raw: dict | None = None) -> str:
    """Amendment 2 with every slot as the plan `raw` (default: filled_raw()) writes it, or the given values."""
    slots = {**slots_of(raw if raw is not None else filled_raw()), **(values or {})}
    lines = [N31_AMENDMENT, ""]
    lines += [f"- **{label}**: {slots[label]}" for label in N31_SLOTS]
    return "\n".join(lines) + "\n"


def prereg_text(raw: dict | None = None, values: dict[str, str] | None = None) -> str:
    """A prereg whose amendment 2 is what the plan `raw` says (the shape `ibench bench --sweep` accepts)."""
    return base_prereg() + "\n" + amendment(values, raw)


def prereg_repo(tmp_path: Path, text: str | None = None, raw: dict | None = None) -> Path:
    """A repo root whose docs/prereg.md is this repo's prereg with amendment 2 as the plan `raw` writes it (default:
    filled_raw()), or the given text."""
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True, exist_ok=True)
    (repo / "docs" / "prereg.md").write_text(prereg_text(raw) if text is None else text)
    return repo


def raw_plan() -> dict:
    return yaml.safe_load(PLAN.read_text())


def filled_raw(repo: Path | None = None, small: bool = True, **owner) -> dict:
    """The built-in plan with the owner slots filled from the proposal (overridable), as a test would after the
    owner answers. small=True shrinks the run shape so a mock bench of one block takes a second."""
    raw = raw_plan()
    dec = copy.deepcopy(raw["proposal"])
    if small:
        dec.update(concurrency=[1], repeats=1)
        raw["run_shape"].update(requests=2, warmup=1)
    dec.update(owner)
    raw["owner"] = dec
    raw["estimate"]["baseline"] = str(ROOT / raw["estimate"]["baseline"])
    if repo is not None:
        raw["prereg_sha256"] = n31_prereg_sha(repo)
    else:
        raw["prereg_sha256"] = "0" * 64
    return raw


def write_plan(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def load(raw: dict, tmp_path: Path) -> sweep.Plan:
    return sweep.load_plan(write_plan(tmp_path, raw))


# ---------------------------------------------------------------- the vLLM path of `ibench bench` without a GPU

from ibench import server
from ibench.server import EngineServer, EngineSpec, engine_command


class VllmStandIn(EngineServer):
    """The real vLLM command and flags, served by the mock (as in tests/test_n21_review2.py)."""

    def __init__(self, spec, log_path, health_timeout_s=900.0, command=None, mock_config=None, on_spawn=None):
        super().__init__(spec, log_path, health_timeout_s, command, mock_config, on_spawn)
        self.vllm_command = engine_command(spec)
        self.command = server.engine_command(EngineSpec("mock", spec.model, port=spec.port), mock_config)

    def start(self):
        url = super().start()
        self.version = "0.34.0-standin"
        self.command = self.vllm_command
        return url


def two_t4s(t_s):
    return [{"t_s": t_s, "gpu_idx": i, "util_pct": 50.0, "mem_used_mb": 9000.0, "power_w": 40.0} for i in (0, 1)]
