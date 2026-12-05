"""N1.1: workload grid loads, validates and synthesises prompts deterministically."""
from pathlib import Path

import pytest

from ibench.workload import (
    WorkloadError,
    builtin_workloads,
    load_workload,
    parse_workload,
    prompts_for,
    synthesize_text,
)

ROOT = Path(__file__).resolve().parents[1]
V1 = "v1"  # the built-in grid, shipped inside the package


def _grid(**over):
    base = {"workload_id": "t", "version": 1, "seed": 7, "warmup_requests": 2, "requests_per_level": 4,
            "repeats": 3, "cells": [{"name": "a", "prompt_tokens": 16, "output_tokens": 8}],
            "concurrency": [1, 2], "poisson_rates_rps": [1.0]}
    base.update(over)
    return base


def test_v1_grid_loads():
    wl = load_workload(V1)
    assert wl.workload_id == "v1" and wl.repeats == 3
    assert wl.concurrency == (1, 2, 4, 8, 16, 32, 64)
    assert {c.name for c in wl.all_cells()} == {"short", "medium", "long", "shared-system-prompt"}


def test_same_seed_gives_identical_prompts_and_another_seed_does_not():
    wl = load_workload(V1)
    cell = wl.cell("short")
    a, b = prompts_for(wl, cell, 5), prompts_for(wl, cell, 5)
    assert a == b
    assert len(set(a)) == 5  # each prompt in a level is different
    other = parse_workload({**_grid(seed=8), "cells": [{"name": "short", "prompt_tokens": 128, "output_tokens": 1}]})
    assert prompts_for(other, other.cell("short"), 5) != a
    # Pinned value: guards against a change in synthesis silently changing every published workload.
    assert synthesize_text(1234, "short", 0, 6) == "right would place her she use"
    assert len(a[0].split()) == 128


def test_shared_prefix_prompts_share_their_prefix():
    wl = load_workload(V1)
    cell = wl.cell("shared-system-prompt")
    ps = prompts_for(wl, cell, 3)
    prefixes = {" ".join(p.split()[:1024]) for p in ps}
    assert len(prefixes) == 1
    assert len({p for p in ps}) == 3
    assert all(len(p.split()) == 1024 + 128 for p in ps)


@pytest.mark.parametrize("over, msg", [
    ({"cells": []}, "cells"),
    ({"cells": [{"name": "a", "prompt_tokens": -1, "output_tokens": 8}]}, "prompt_tokens"),
    ({"cells": [{"name": "a", "prompt_tokens": 4, "output_tokens": 8},
                {"name": "a", "prompt_tokens": 4, "output_tokens": 8}]}, "unique"),
    ({"concurrency": [0]}, "concurrency"),
    ({"concurrency": [True]}, "concurrency"),
    ({"poisson_rates_rps": [0]}, "poisson"),
    ({"repeats": 0}, "repeats"),
    ({"workload_id": ""}, "workload_id"),
])
def test_invalid_grids_are_rejected(over, msg):
    with pytest.raises(WorkloadError, match=msg):
        parse_workload(_grid(**over))


def test_unknown_cell_is_an_error():
    with pytest.raises(WorkloadError, match="no cell"):
        load_workload(V1).cell("nope")


def test_v1_ships_inside_the_package_and_loads_by_name_or_path():
    assert "v1" in builtin_workloads()
    path = ROOT / "src" / "ibench" / "workloads" / "v1.yaml"
    assert load_workload(path) == load_workload("v1")
    with pytest.raises(WorkloadError, match="no workload file"):
        load_workload("v99")
