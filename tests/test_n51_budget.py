"""N5.1: `ibench quality budget` (OD-11's hours against landed and running sessions) and `ibench quality prereg`."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from ibench import n51, prereg, quality_cli

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import n51_support as sup


def _repo(tmp_path, landed: dict[str, object] | None = None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    plan_path, repo = sup.filled_plan(tmp_path)
    for rel in ("results/n31-report/report.json",):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    for sess in ROOT.glob("results/n31-s*"):
        shutil.copytree(sess, repo / "results" / sess.name)
    for sid, hours in (landed or {}).items():
        (repo / f"results/n51-{sid}").mkdir(parents=True)
        (repo / f"results/n51-{sid}/session.json").write_text(json.dumps({"session_hours": hours}))
    return plan_path, repo


def _budget(plan_path, repo, *extra):
    return quality_cli.main(["budget", "--plan", str(plan_path), "--repo-root", str(repo), *extra])


def test_budget_prints_every_session_and_passes_inside_the_owners_hours(tmp_path, capsys):
    plan_path, repo = _repo(tmp_path)
    assert _budget(plan_path, repo, "--session", "s1") == 0
    out = capsys.readouterr().out
    assert "s1: 8 configurations, expected 1.31 h, worst case 6.40 h" in out
    assert "s2: 4 configurations, expected 1.97 h, worst case 7.11 h" in out


def test_budget_refuses_past_the_owners_hours_counting_landed_and_running(tmp_path, capsys):
    plan_path, repo = _repo(tmp_path, {"s1": 6.5})
    assert _budget(plan_path, repo, "--session", "s2") == 1                  # 6.5 + 7.11 > 13.51
    assert "REFUSE" in capsys.readouterr().out
    plan_path, repo = _repo(tmp_path / "b")
    assert _budget(plan_path, repo, "--session", "s2", "--running", "s1") == 0   # 6.40 + 7.11 = 13.51, not over
    raw = yaml.safe_load(plan_path.read_text())
    raw["owner"]["kaggle"]["max_h"] = 13.5
    plan_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    assert _budget(plan_path, repo, "--session", "s2", "--running", "s1") == 1


def test_budget_refuses_a_landed_session_and_hours_that_are_not_hours(tmp_path):
    plan_path, repo = _repo(tmp_path, {"s1": 1.0})
    with pytest.raises(SystemExit, match="landed already"):
        _budget(plan_path, repo, "--session", "s1")
    for bad in (None, -1, "1", True):
        plan_path, repo = _repo(tmp_path / str(bad), {"s1": bad})
        with pytest.raises(SystemExit, match="session_hours"):
            _budget(plan_path, repo, "--session", "s2")


def test_prereg_draft_and_append(tmp_path, capsys):
    plan_path, repo = sup.filled_plan(tmp_path)
    (repo / "docs" / "prereg.md").write_text(sup.base_prereg())
    assert quality_cli.main(["prereg", "--plan", str(plan_path), "--repo-root", str(repo)]) == 0
    assert prereg.N51_AMENDMENT not in (repo / "docs" / "prereg.md").read_text(), "without --append nothing is written"
    assert quality_cli.main(["prereg", "--plan", str(plan_path), "--append", "--repo-root", str(repo)]) == 0
    text = (repo / "docs" / "prereg.md").read_text()
    sha = hashlib.sha256(prereg.prereg_through(text, prereg.N51_AMENDMENT).encode()).hexdigest()
    assert sha in capsys.readouterr().out
    assert text.startswith(sup.base_prereg().rstrip("\n")), "appended, nothing before changed"
    # Through amendment 4 only: an amendment appended later (N5.2's amendment 5) is not N5.1's to write.
    committed = prereg.prereg_through((ROOT / "docs" / "prereg.md").read_text(), prereg.N51_AMENDMENT)
    assert text == committed, "the committed amendment is what --append writes"
    with pytest.raises(SystemExit, match="already has"):
        quality_cli.main(["prereg", "--plan", str(plan_path), "--append", "--repo-root", str(repo)])
    assert quality_cli.main(["prereg", "--plan", str(plan_path), "--draft", "--repo-root", str(repo)]) == 0
    assert (repo / prereg.N51_DRAFT).read_text() == n51.draft_text(n51.load_plan(plan_path))


def test_prereg_append_needs_the_owners_answers(tmp_path):
    raw = yaml.safe_load((n51.PLAN_DIR / "n51.yaml").read_text())
    raw["owner"]["rule"] = "OWNER TO SET"
    plan = tmp_path / "n51.yaml"
    plan.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(SystemExit, match="unfilled owner decisions"):
        quality_cli.main(["prereg", "--plan", str(plan), "--append", "--repo-root", str(ROOT)])
