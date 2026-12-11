"""Prereg guard: no measured (non-simulated) run while docs/prereg.md has an unfilled threshold.

N3.1 adds a second guard for sweep runs: docs/prereg.md must hold amendment 2 (the N3.1 sweep) with every one of its
slots filled. Until the owner answered (2026-12-09, D-10) the amendment lived in a draft with each slot OWNER TO SET,
so docs/prereg.md stayed filled for every other node. `ibench bench --sweep` also refuses unless each slot is
exactly what the sweep plan's decisions say (ibench.sweep.prereg_slots).

N4.1 adds amendment 3 (the SGLang comparison) the same way: drafted with every slot OWNER TO SET, then written into
docs/prereg.md from the owner's answers (D-16) and the start check (D-19) by `ibench sweep prereg --plan n41`. Each
sweep plan pins the prereg *through its own amendment* (`prereg_through`): a later amendment, appended after it, does
not change the prereg an earlier sweep ran under.
"""
from __future__ import annotations

import re
from pathlib import Path

PLACEHOLDER = re.compile(r"\[[^\]\n]{0,15}\](?!\()|<[A-Za-z?]+>|\{[A-Za-z?]+\}|\bX+(?:\.X+)?%|_{3,}|\(date\)|\bTBD\b|\bTODO\b"
                         r"|\bOWNER TO SET\b")

N31_AMENDMENT = "## Amendment 2: the N3.1 sweep"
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


N41_AMENDMENT = "## Amendment 3: the N4.1 SGLang comparison"
# Every slot amendment 3 must fill, with the owner decision it records (specs/N4.1-sglang-comparison/spec.md).
N41_SLOTS = {"Hardware": "OD-1", "Engine version": "OD-3", "Models": "OD-4", "Precisions": "OD-4",
             "Attention backend": "OD-5", "Speculative decoding": "OD-6", "Spread rule": "OD-7", "Re-run rule": "OD-8",
             "Concurrency levels": "OD-9", "Repeats": "OD-9", "Workload cells": "OD-9",
             "Tensor parallel comparison": "OD-10", "Prefix caching comparison": "OD-10", "Kaggle hours": "OD-11"}
N41_DRAFT = "docs/prereg-n41-draft.md"   # removed once amendment 3 was written (D-19), as N3.1's draft was
AMENDMENTS = {2: N31_AMENDMENT, 3: N41_AMENDMENT}


def prereg_through(text: str, heading: str) -> str:
    """The prereg up to the end of the amendment `heading`: everything before the next `## Amendment` heading after
    it. An amendment is appended as "\n## Amendment N...", so this is byte-identical to the file as it stood before."""
    start = text.find(heading + "\n")
    if start < 0 or (start > 0 and text[start - 1] != "\n"):
        raise ValueError(f"the prereg has no '{heading}'")
    nxt = text.find("\n## Amendment ", start + len(heading))
    return text if nxt < 0 else text[:nxt]


def amendment_slots(text: str, heading: str = N31_AMENDMENT) -> dict[str, str] | None:
    """The `- **Label**: value` lines of one amendment (default: amendment 2) in a prereg text; None when absent."""
    start = text.find(heading + "\n")
    if start < 0:
        return None
    body = text[start + len(heading):]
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
        return [f"docs/prereg.md has no '{N31_AMENDMENT[3:]}' (write it from the owner's decisions: ibench sweep prereg)"]
    out = []
    for label, od in N31_SLOTS.items():
        value = slots.get(label)
        if value is None:
            out.append(f"amendment 2 has no '{label}' slot ({od})")
        elif not value:              # a placeholder in a slot is already refused by the base guard above
            out.append(f"amendment 2 slot '{label}' ({od}) is empty")
    return out


def n41_prereg_unfilled(repo_root: Path) -> list[str]:
    """Why a measured N4.1 (SGLang) run is refused: the base prereg guard, then amendment 3 and each of its slots."""
    base = prereg_unfilled(repo_root)
    if base:
        return base
    slots = amendment_slots((repo_root / "docs" / "prereg.md").read_text(encoding="utf-8"), N41_AMENDMENT)
    if slots is None:
        return [(f"docs/prereg.md has no '{N41_AMENDMENT[3:]}' (write it from the N4.1 plan: ibench sweep prereg "
                "--plan n41)")]
    out = []
    for label, od in N41_SLOTS.items():
        value = slots.get(label)
        if value is None:
            out.append(f"amendment 3 has no '{label}' slot ({od})")
        elif not value:
            out.append(f"amendment 3 slot '{label}' ({od}) is empty")
    return out


# N5.1 adds its amendment the same way: drafted with every slot OWNER TO SET (docs/prereg-n51-draft.md), then written
# into docs/prereg.md from the owner's answers by `ibench quality prereg`. The N5.1 plan pins the prereg through it.
N51_AMENDMENT = "## Amendment 4: the N5.1 quality check"
# Every slot the N5.1 amendment must fill, with the owner decision it records (specs/N5.1-quality-next-to-speed/spec.md).
N51_SLOTS = {"Task and eval set": "OD-1", "Questions": "OD-2", "Score": "OD-3", "Configurations": "OD-4",
             "Engine": "OD-4", "Decoding": "OD-5", "Two-point rule": "OD-6", "8-bit": "OD-7", "Unjudged": "OD-8",
             "Passes": "OD-9", "Re-run rule": "OD-10", "Kaggle hours": "OD-11"}
N51_DRAFT = "docs/prereg-n51-draft.md"


def n51_prereg_unfilled(repo_root: Path) -> list[str]:
    """Why a measured N5.1 quality run is refused: the base prereg guard, then the N5.1 amendment and each slot."""
    base = prereg_unfilled(repo_root)
    if base:
        return base
    slots = amendment_slots((repo_root / "docs" / "prereg.md").read_text(encoding="utf-8"), N51_AMENDMENT)
    if slots is None:
        return [f"docs/prereg.md has no '{N51_AMENDMENT[3:]}' (write it from the owner's answers: ibench quality prereg)"]
    out = []
    for label, od in N51_SLOTS.items():
        value = slots.get(label)
        if value is None:
            out.append(f"the N5.1 amendment has no '{label}' slot ({od})")
        elif not value:
            out.append(f"the N5.1 amendment slot '{label}' ({od}) is empty")
    return out
