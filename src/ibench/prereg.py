"""Prereg guard: no measured (non-simulated) run while docs/prereg.md has an unfilled threshold."""
from __future__ import annotations

import re
from pathlib import Path

PLACEHOLDER = re.compile(r"\[[A-Z]\]|\(date\)|\bTBD\b|\bTODO\b")


def prereg_unfilled(repo_root: Path) -> list[str]:
    """Unfilled slots in repo_root/docs/prereg.md. A repo without a prereg file counts as unfilled."""
    path = repo_root / "docs" / "prereg.md"
    if not path.is_file():
        return ["docs/prereg.md missing"]
    return PLACEHOLDER.findall(path.read_text(encoding="utf-8"))
