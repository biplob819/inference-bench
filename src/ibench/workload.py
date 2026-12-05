"""Workload grid: load and validate the versioned YAML, and synthesise prompts deterministically."""
from __future__ import annotations

import random
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml

# Short, common English words: each is close to one token in the usual BPE vocabularies.
WORDS = ["the", "of", "and", "to", "in", "is", "that", "for", "it", "as", "was", "with", "be", "by", "on", "not", "he", "this", "are", "or", "his", "from", "at", "which", "but", "have", "an", "had", "they", "you", "were", "their", "one", "all", "we", "can", "her", "has", "there", "been", "if", "more", "when", "will", "would", "who", "so", "no", "she", "other", "its", "may", "these", "about", "some", "than", "into", "could", "time", "only", "new", "very", "after", "first", "also", "two", "any", "most", "made", "over", "such", "way", "many", "then", "them", "well", "use", "just", "where", "much", "now", "each", "own", "same", "long", "through", "down", "work", "part", "even", "back", "good", "world", "year", "still", "place", "under", "last", "right", "never", "city", "found", "house", "small", "large", "show", "water", "number", "open", "line", "light", "point", "state", "power", "order", "since", "hand", "early", "kind", "study", "night"]


class WorkloadError(ValueError):
    """The workload grid file is invalid."""


@dataclass(frozen=True)
class Cell:
    name: str
    prompt_tokens: int
    output_tokens: int
    prefix_tokens: int = 0  # >0 only for the shared-prefix workload


@dataclass(frozen=True)
class Workload:
    workload_id: str
    version: int
    seed: int
    warmup_requests: int
    requests_per_level: int
    repeats: int
    cells: tuple[Cell, ...]
    concurrency: tuple[int, ...]
    poisson_rates_rps: tuple[float, ...]
    shared_prefix: Cell | None = None

    def cell(self, name: str) -> Cell:
        for c in self.all_cells():
            if c.name == name:
                return c
        raise WorkloadError(f"no cell named {name!r} in workload {self.workload_id}")

    def all_cells(self) -> tuple[Cell, ...]:
        return self.cells + ((self.shared_prefix,) if self.shared_prefix else ())


def _pos_int(d: dict, key: str, where: str, allow_zero: bool = False) -> int:
    if key not in d:
        raise WorkloadError(f"{where}: missing {key!r}")
    v = d[key]
    if not isinstance(v, int) or isinstance(v, bool) or v < 0 or (v == 0 and not allow_zero):
        raise WorkloadError(f"{where}: {key!r} must be a {'non-negative' if allow_zero else 'positive'} integer")
    return v


def _cell(d: dict, where: str, prefix: bool = False) -> Cell:
    if not isinstance(d, dict) or not isinstance(d.get("name"), str) or not d["name"]:
        raise WorkloadError(f"{where}: each cell needs a name")
    return Cell(d["name"], _pos_int(d, "prompt_tokens", where), _pos_int(d, "output_tokens", where),
                _pos_int(d, "prefix_tokens", where) if prefix else 0)


def parse_workload(data: dict) -> Workload:
    if not isinstance(data, dict):
        raise WorkloadError("workload file must be a mapping")
    if not isinstance(data.get("workload_id"), str) or not data["workload_id"]:
        raise WorkloadError("missing 'workload_id'")
    cells_raw = data.get("cells")
    if not isinstance(cells_raw, list) or not cells_raw:
        raise WorkloadError("'cells' must be a non-empty list")
    cells = tuple(_cell(c, f"cells[{i}]") for i, c in enumerate(cells_raw))
    shared = _cell(data["shared_prefix"], "shared_prefix", prefix=True) if data.get("shared_prefix") else None
    names = [c.name for c in cells] + ([shared.name] if shared else [])
    if len(set(names)) != len(names):
        raise WorkloadError(f"cell names must be unique, got {names}")
    conc = data.get("concurrency")
    if (not isinstance(conc, list) or not conc
            or any(not isinstance(c, int) or isinstance(c, bool) or c < 1 for c in conc)):
        raise WorkloadError("'concurrency' must be a non-empty list of positive integers")
    rates = data.get("poisson_rates_rps", [])
    if not isinstance(rates, list) or any(not isinstance(r, (int, float)) or r <= 0 for r in rates):
        raise WorkloadError("'poisson_rates_rps' must be a list of positive numbers")
    return Workload(
        workload_id=data["workload_id"], version=_pos_int(data, "version", "workload"),
        seed=_pos_int(data, "seed", "workload", allow_zero=True),
        warmup_requests=_pos_int(data, "warmup_requests", "workload", allow_zero=True),
        requests_per_level=_pos_int(data, "requests_per_level", "workload"),
        repeats=_pos_int(data, "repeats", "workload"),
        cells=cells, concurrency=tuple(conc), poisson_rates_rps=tuple(float(r) for r in rates),
        shared_prefix=shared,
    )


def builtin_workloads() -> list[str]:
    """Names of the grids shipped inside the package (e.g. "v1")."""
    return sorted(p.name[:-5] for p in resources.files("ibench.workloads").iterdir() if p.name.endswith(".yaml"))


def load_workload(path: str | Path) -> Workload:
    """Load a grid from a file path, or a built-in grid by name ("v1"), shipped with the package so every repo
    that pins ibench runs the same grid."""
    text_path = Path(path)
    if not text_path.exists() and str(path) in builtin_workloads():
        text = (resources.files("ibench.workloads") / f"{path}.yaml").read_text(encoding="utf-8")
    elif text_path.is_file():
        text = text_path.read_text(encoding="utf-8")
    else:
        raise WorkloadError(f"no workload file {path} and no built-in grid of that name ({builtin_workloads()})")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise WorkloadError(f"{path}: not valid YAML: {exc}") from exc
    return parse_workload(data)


def synthesize_text(seed: int, stream: str, index: int, n_words: int) -> str:
    """Same (seed, stream, index, n_words) gives the same text on every machine (str seeds hash with SHA-512)."""
    rng = random.Random(f"ibench:{seed}:{stream}:{index}")
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def prompts_for(workload: Workload, cell: Cell, n: int, start: int = 0) -> list[str]:
    """n prompts for a cell. Shared-prefix cells put one common prefix before each unique suffix."""
    prefix = synthesize_text(workload.seed, f"{cell.name}:prefix", 0, cell.prefix_tokens) if cell.prefix_tokens else ""
    out = []
    for i in range(start, start + n):
        body = synthesize_text(workload.seed, cell.name, i, cell.prompt_tokens)
        out.append(f"{prefix} {body}" if prefix else body)
    return out
