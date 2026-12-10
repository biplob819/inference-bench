"""N4.1's GPU-hour estimate: from N3.1's measured per-block minutes on the same Kaggle T4s (results/n31-s*/session.json,
`minutes` of each block's fetch, bench, build and spread steps), recomputed here without ibench.n41's helpers. Every
scaling assumption is a named constant; the spec's table quotes exactly what `ibench.n41.estimate` returns (L-10)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ibench import n41, sweep

ROOT = Path(__file__).resolve().parents[1]


def _sessions() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((ROOT / "results").glob("n31-s*/session.json"))]


def _minutes() -> dict[str, tuple[str, float]]:
    out = {}
    for s in _sessions():
        for b, info in s["blocks"].items():
            out[b] = (s["session_id"], sum(info["minutes"].values()))
    return out


def test_measured_minutes_are_the_session_records():
    mins = n41.measured_block_minutes(ROOT)
    mine = _minutes()
    assert set(mins) == set(mine) and len(mins) == 21
    assert all(mins[b] == pytest.approx(mine[b][1]) for b in mins)
    total_h = (sum(v for _, v in mine.values()) + sum(s["steps_min"]["setup"] for s in _sessions())) / 60
    assert total_h == pytest.approx(sum(s["session_hours"] for s in _sessions()), abs=0.01)


def test_the_t4_grid_leaves_out_exactly_what_sglang_v1_cannot_run_on_sm75():
    plan = sweep.load_plan("n31")
    _, blocks, _, _ = sweep.plan_sessions(plan, ROOT, proposal=False)
    assert set(n41.SGLANG_T4_UNSUPPORTED) == {"gptq-int4", "gptq-int8"}
    t4 = n41.grid(ROOT, "t4")
    assert t4 == [b.id for b in blocks if b.precision not in ("gptq-int4", "gptq-int8")] and len(t4) == 15
    assert n41.grid(ROOT, "t4-no-sd") == [b for b in t4 if "-sd-" not in b] and len(n41.grid(ROOT, "t4-no-sd")) == 13
    assert n41.grid(ROOT, "full") == [b.id for b in blocks]
    assert n41.grid(ROOT, "t4-fp16-tp") == [b for b in t4 if "-sd-" not in b and (
        "-fp16-" in b or b.startswith("large-awq-int4"))]


@pytest.mark.parametrize("option", list(n41.GRID_OPTIONS))
@pytest.mark.parametrize("factor", [1.0, 1.5, 2.0])
def test_each_estimate_recomputes_from_the_session_records(option, factor):
    blocks = n41.grid(ROOT, option)
    mine = _minutes()
    sessions = {mine[b][0] for b in blocks}
    want = (sum(mine[b][1] for b in blocks) * factor + len(sessions) * n41.ASSUMPTIONS["setup_min_per_session"]) \
        * n41.ASSUMPTIONS["safety"] / 60
    got = n41.estimate(ROOT, option, engine_factor=factor)
    assert got["hours"] == pytest.approx(round(want, 2), abs=0.005)
    assert (got["blocks"], got["sessions"]) == (len(blocks), len(sessions))
    assert got["cells"] == 4 * len(blocks)


def test_the_assumptions_are_named_and_the_start_check_is_estimated_from_them():
    a = n41.ASSUMPTIONS
    assert set(a) == {"setup_min_per_session", "safety", "engine_factors", "start_check_starts", "start_min_per_start"}
    want = (a["setup_min_per_session"] + a["start_check_starts"] * a["start_min_per_start"]) * a["safety"] / 60
    assert n41.start_check_hours() == pytest.approx(round(want, 2), abs=0.005)


def test_the_spec_quotes_the_estimates_the_code_gives():
    spec = (ROOT / "specs" / "N4.1-sglang-comparison" / "spec.md").read_text()
    table = spec.split("## GPU-hour estimate")[1].split("\n## ")[0]
    for option in n41.GRID_OPTIONS:
        row = next(ln for ln in table.splitlines() if ln.startswith(f"| {option} |"))
        cells = [c.strip() for c in row.strip("|").split("|")]
        est = {f: n41.estimate(ROOT, option, engine_factor=f) for f in n41.ASSUMPTIONS["engine_factors"]}
        first = est[n41.ASSUMPTIONS["engine_factors"][0]]
        assert cells[1:4] == [str(first["blocks"]), str(first["cells"]), str(first["sessions"])], option
        assert cells[4:] == [f"{est[f]['hours']:.2f}" for f in n41.ASSUMPTIONS["engine_factors"]], option
    assert f"{n41.start_check_hours():.2f} h" in table
    assert re.search(r"N3\.1 measured: 8\.157 session hours", table)
