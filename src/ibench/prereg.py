"""Prereg guard: no measured (non-simulated) run while docs/prereg.md has an unfilled threshold.

N3.1 adds a second guard for sweep runs: docs/prereg.md must hold amendment 2 (the N3.1 sweep) with every one of its
slots filled. Until the owner fills them, the amendment lives in docs/prereg-n31-draft.md with each slot OWNER TO SET,
so docs/prereg.md stays filled for every other node.
"""
from __future__ import annotations

import re
from pathlib import Path

PLACEHOLDER = re.compile(r"\[[^\]\n]{0,15}\](?!\()|<[A-Za-z?]+>|\{[A-Za-z?]+\}|\bX+(?:\.X+)?%|_{3,}|\(date\)|\bTBD\b|\bTODO\b"
                         r"|\bOWNER TO SET\b")

N31_AMENDMENT = "## Amendment 2: the N3.1 sweep"
N31_DRAFT = Path("docs") / "prereg-n31-draft.md"
# Every slot amendment 2 must fill, by its bold label, with the owner decision it records (spec, "Owner decisions").
N31_SLOTS = {"Models": "OD-1", "Precisions": "OD-2", "Concurrency levels": "OD-3", "Repeats": "OD-4a",
             "Spread rule": "OD-4b", "Speculative decoding": "OD-5", "Re-run rule": "OD-6", "Workload cells": "OD-7",
             "Tensor parallel comparison": "OD-8", "Prefix caching comparison": "OD-9"}


def prereg_unfilled(repo_root: Path) -> list[str]:
    """Unfilled slots in repo_root/docs/prereg.md. A repo without a prereg file counts as unfilled."""
    path = repo_root / "docs" / "prereg.md"
    if not path.is_file():
        return ["docs/prereg.md missing"]
    text = path.read_text(encoding="utf-8")
    if not re.search(r"\d", text):
        return ["docs/prereg.md states no thresholds"]
    return PLACEHOLDER.findall(text)


def amendment_slots(text: str) -> dict[str, str] | None:
    """The `- **Label**: value` lines of amendment 2 in a prereg text; None when the amendment is absent."""
    start = text.find(N31_AMENDMENT + "\n")
    if start < 0:
        return None
    body = text[start + len(N31_AMENDMENT):]
    end = body.find("\n## ")
    body = body if end < 0 else body[:end]
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^- \*\*([^*\n]+)\*\*: (.*)$", body, re.MULTILINE)}


def n31_prereg_unfilled(repo_root: Path) -> list[str]:
    """Why a measured N3.1 sweep run is refused: the base prereg guard, then amendment 2 and each of its slots."""
    base = prereg_unfilled(repo_root)
    if base:
        return base
    text = (repo_root / "docs" / "prereg.md").read_text(encoding="utf-8")
    slots = amendment_slots(text)
    if slots is None:
        return [f"docs/prereg.md has no '{N31_AMENDMENT[3:]}' (the owner fills the draft, {N31_DRAFT}, first)"]
    out = []
    for label, od in N31_SLOTS.items():
        value = slots.get(label)
        if value is None:
            out.append(f"amendment 2 has no '{label}' slot ({od})")
        elif not value:              # a placeholder in a slot is already refused by the base guard above
            out.append(f"amendment 2 slot '{label}' ({od}) is empty")
    return out
