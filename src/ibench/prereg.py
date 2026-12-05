"""Prereg guard: no measured (non-simulated) run while docs/prereg.md has an unfilled threshold."""
from __future__ import annotations

import re
from pathlib import Path

PLACEHOLDER = re.compile(r"\[[^\]\n]{0,15}\](?!\()|<[A-Za-z?]+>|\{[A-Za-z?]+\}|\bX+(?:\.X+)?%|_{3,}|\(date\)|\bTBD\b|\bTODO\b")


def prereg_unfilled(repo_root: Path) -> list[str]:
    """Unfilled slots in repo_root/docs/prereg.md. A repo without a prereg file counts as unfilled."""
    path = repo_root / "docs" / "prereg.md"
    if not path.is_file():
        return ["docs/prereg.md missing"]
    text = path.read_text(encoding="utf-8")
    if not re.search(r"\d", text):
        return ["docs/prereg.md states no thresholds"]
    return PLACEHOLDER.findall(text)
