"""N3.1: the owner's Kaggle hours (OD-10, D-10: up to 20 h from 2026-12-12) hold across sessions. Before each session,
`ibench sweep budget --session sN` adds the landed sessions' session_hours to that session's worst-case budget and
refuses when the total would pass the owner's hours (pre-run review of v0.3.0, M1)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ibench import cli, sweep, sweep_notebook

ROOT = Path(__file__).resolve().parents[1]


def _repo(tmp_path: Path, landed: dict[str, float]) -> Path:
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "n21-run2").symlink_to(ROOT / "results" / "n21-run2")     # the estimate's baseline
    for sid, hours in landed.items():
        (tmp_path / "results" / f"n31-{sid}").mkdir()
        (tmp_path / "results" / f"n31-{sid}" / "session.json").write_text(json.dumps({"session_hours": hours}))
    return tmp_path


def _budget(repo: Path, sid: str, capsys) -> tuple[int, str]:
    capsys.readouterr()
    code = cli.main(["sweep", "budget", "--session", sid, "--repo-root", str(repo)])
    return code, capsys.readouterr().out


def _worst(sid: str) -> float:
    plan = sweep.load_plan("n31")
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, False)
    return sweep_notebook.worst_case_h(plan, next(s for s in ss if s.id == sid))


def test_the_first_session_fits_the_owners_hours(tmp_path, capsys):
    code, out = _budget(_repo(tmp_path, {}), "s1", capsys)
    assert code == 0 and "0.00 h landed" in out and "of 20 h" in out and "OK" in out


def test_a_session_whose_worst_case_would_pass_the_owners_hours_is_refused(tmp_path, capsys):
    landed = {"s1": 9.0, "s2": 20.0 - 9.0 - _worst("s3") + 0.01}
    code, out = _budget(_repo(tmp_path, landed), "s3", capsys)
    assert code == 1 and "STOP: ask the owner before running s3" in out


def test_a_session_that_just_fits_is_allowed(tmp_path, capsys):
    landed = {"s1": 9.0, "s2": 20.0 - 9.0 - _worst("s3") - 0.01}
    code, out = _budget(_repo(tmp_path, landed), "s3", capsys)
    assert code == 0 and "OK" in out


def test_the_landed_hours_are_summed_from_every_landed_session(tmp_path, capsys):
    code, out = _budget(_repo(tmp_path, {"s1": 1.25, "s2": 2.5}), "s3", capsys)
    assert code == 0 and "3.75 h landed (s1, s2)" in out


def test_a_session_already_landed_is_refused(tmp_path, capsys):
    code, out = _budget(_repo(tmp_path, {"s1": 1.0}), "s1", capsys)
    assert code == 1 and "s1 has already landed" in out


@pytest.mark.parametrize("hours", [None, "3", -1])
def test_a_landed_session_without_its_hours_is_refused(hours, tmp_path, capsys):
    repo = _repo(tmp_path, {})
    (repo / "results" / "n31-s1").mkdir()
    (repo / "results" / "n31-s1" / "session.json").write_text(json.dumps({} if hours is None else {"session_hours": hours}))
    code, out = _budget(repo, "s2", capsys)
    assert code == 1 and "n31-s1/session.json has no session_hours" in out


def test_an_unknown_session_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not one of"):
        cli.main(["sweep", "budget", "--session", "s9", "--repo-root", str(_repo(tmp_path, {}))])


def test_the_worst_case_is_capped_at_the_session_limit():
    plan = sweep.load_plan("n31")
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, False)
    assert all(0 < sweep_notebook.worst_case_h(plan, s) <= plan.raw["kaggle"]["session_max_h"] for s in ss)


def test_a_session_whose_budgets_pass_the_session_limit_counts_only_the_limit(tmp_path):
    """The notebook skips what cannot finish inside Kaggle's limit, so a session never uses more than the limit."""
    import yaml
    raw = yaml.safe_load((ROOT / "src" / "ibench" / "sweeps" / "n31.yaml").read_text())
    raw["kaggle"]["session_max_h"] = 2
    raw["estimate"]["baseline"] = str(ROOT / raw["estimate"]["baseline"])
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    plan = sweep.load_plan(tmp_path / "plan.yaml")
    _, _, ss, _ = sweep.plan_sessions(plan, ROOT, False)
    assert sweep_notebook.worst_case_h(plan, ss[0]) == 2.0
