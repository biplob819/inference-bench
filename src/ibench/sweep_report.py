"""`ibench sweep report`: the N3.1 sweep's tables, from every landed session under results/n31-<session>/.

One row per planned cell (block x concurrency level), nothing dropped: a cell that failed its spread, was not judged,
belongs to a partial block or was never landed is a row with its status and reason. Each cell carries the median of
its repeats' output tokens/s and median TTFT, the p95 TTFT over its valid repeats' requests, and both spreads, judged
under the owner's spread rule (OD-4b): `base_pct` for both metrics, and, when set, `ttft_pct_high` for TTFT at and
above `high_from_concurrency`. Comparisons (TP 1 vs 2 against the ideal 2x, prefix cache on vs off, speculative
decoding on vs off, each quantised precision against fp16 at the same model, cell and TP, and each extra cell against
the grid cell) are ratios of the cells' medians; each says whether its two blocks ran in the same session. The FAIL
summary counts failed cells by the metric that failed, by level, by cell and by session. Simulated runs are labelled
simulated.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import pandas as pd

from . import sweep

STATUSES = ("PASS", "FAIL", "UNJUDGED", "PARTIAL", "MISSING")


def ttft_limit(rule: dict, concurrency: int) -> float:
    high = rule.get("ttft_pct_high")
    start = rule.get("high_from_concurrency")
    if high is not None and start is not None and concurrency >= int(start):
        return float(high)
    return float(rule["base_pct"])


def judge(rule: dict, concurrency: int, tps_pct: float | None, ttft_pct: float | None) -> str:
    if tps_pct is None or ttft_pct is None:
        return "FAIL"                      # a zero median: spread undefined, judged FAIL (D-4.6)
    ok = tps_pct <= float(rule["base_pct"]) and ttft_pct <= ttft_limit(rule, concurrency)
    return "PASS" if ok else "FAIL"


def _landed(repo: Path) -> dict[str, tuple[str, Path, str]]:
    """block id -> (session folder, block folder, landed | partial) for every landed block."""
    out: dict[str, tuple[str, Path, str]] = {}
    for sess in sorted((repo / "results").glob("n31-*")):
        if not sess.is_dir() or sess.name == "n31-report":
            continue
        marker = sess / "partial.json"
        states = json.loads(marker.read_text()).get("blocks", {}) if marker.is_file() else {}
        for b in sorted(sess.iterdir()):
            if b.is_dir() and (b / "spread.json").is_file():
                if b.name in out:
                    raise ValueError(f"block {b.name} is landed twice ({out[b.name][0]} and {sess.name}); a re-run "
                                     "block has its own id")
                out[b.name] = (sess.name, b, "partial" if states.get(b.name) == "partial" else "landed")
    return out


def _p95_ttft(folder: Path, run_ids: list[str]) -> float | None:
    path = folder / "tidy" / "requests.parquet"
    if not path.is_file() or not run_ids:
        return None
    reqs = pd.read_parquet(path)
    ok = reqs[reqs["run_id"].isin(run_ids) & reqs["ok"]]["ttft_ms"].dropna()
    return round(float(ok.quantile(0.95)), 3) if len(ok) else None


def report(repo: Path, plan: sweep.Plan, proposal: bool = False) -> dict:
    dec = plan.decisions(proposal=proposal)
    rule = dec["spread_rule"]
    _, blocks, ss, _ = sweep.plan_sessions(plan, repo, proposal)
    where = {b.id: s.id for s in ss for b in s.blocks}
    landed = _landed(repo)
    rows: list[dict] = []
    for b in blocks:
        sess, folder, state = landed.get(b.id, (None, None, None))
        spread = json.loads((folder / "spread.json").read_text()) if folder else None
        partial = state == "partial"
        by_level = {c["concurrency"]: c for c in (spread or {}).get("configs", {}).values() if c["mode"] == "closed"}
        for conc in b.concurrency:
            row = {"block": b.id, "session": where[b.id], "landed_in": sess, "role": b.role, "model": b.model,
                   "precision": b.precision, "tp": b.tp, "prefix_cache": b.prefix_cache, "spec_decode": b.spec_decode,
                   "cell": b.cell, "concurrency": conc, "group": b.group, "simulated": None,
                   "tokens_per_s_median": None, "ttft_ms_median": None, "ttft_ms_p95": None,
                   "spread_tokens_per_s_pct": None, "spread_ttft_pct": None, "valid_repeats": 0,
                   "ttft_limit_pct": ttft_limit(rule, conc), "status": "MISSING", "reason": None}
            c = by_level.get(conc)
            if folder is None:
                row["reason"] = "not landed"
            elif c is None:
                row["status"], row["reason"] = ("PARTIAL" if partial else "UNJUDGED"), "no runs at this level"
            else:
                valid = [i for i, v in enumerate(c["valid"]) if v]
                tps = [c["tokens_per_s"][i] for i in valid if c["tokens_per_s"][i] is not None]
                ttft = [c["median_ttft_ms"][i] for i in valid if c["median_ttft_ms"][i] is not None]
                row.update(simulated=c["simulated"], valid_repeats=c["valid_repeats"],
                           spread_tokens_per_s_pct=c["spread_tokens_per_s_pct"], spread_ttft_pct=c["spread_ttft_pct"],
                           tokens_per_s_median=round(statistics.median(tps), 3) if tps else None,
                           ttft_ms_median=round(statistics.median(ttft), 3) if ttft else None,
                           ttft_ms_p95=_p95_ttft(folder, [c["run_ids"][i] for i in valid]))
                if c["pass"] is None:
                    why = [r for r in c.get("invalid_reasons") or [] if r]
                    row["status"] = "PARTIAL" if partial else "UNJUDGED"
                    row["reason"] = (f"{c['valid_repeats']} valid repeat(s) of {c['repeats']}"
                                     + (f": {'; '.join(why)}" if why else ""))
                else:
                    row["status"] = judge(rule, conc, c["spread_tokens_per_s_pct"], c["spread_ttft_pct"])
                    if row["status"] == "FAIL":
                        row["reason"] = (f"spread tokens/s {c['spread_tokens_per_s_pct']}% (limit {rule['base_pct']}%), "
                                         f"TTFT {c['spread_ttft_pct']}% (limit {row['ttft_limit_pct']}%)")
            rows.append(row)
    counts = {s: sum(r["status"] == s for r in rows) for s in STATUSES}
    return {"sweep_id": plan.sweep_id, "source": "proposal" if proposal else "owner decisions", "spread_rule": rule,
            "planned_cells": sum(len(b.concurrency) for b in blocks), "cells": rows, "counts": counts,
            "comparisons": _comparisons(rows, blocks, list(dec["cells"]["grid"])),
            "fail_summary": fail_summary(rows, rule), "all_pass": counts["PASS"] == len(rows) and bool(rows)}


def fail_summary(rows: list[dict], rule: dict) -> dict:
    """Failed cells by the metric over its limit, by concurrency level, by cell and by planned session, each against
    the cells judged there (PASS or FAIL)."""
    judged = [r for r in rows if r["status"] in ("PASS", "FAIL")]
    fails = [r for r in judged if r["status"] == "FAIL"]

    def over(r: dict) -> tuple[bool | None, bool | None]:
        t, f = r["spread_tokens_per_s_pct"], r["spread_ttft_pct"]
        return (None if t is None else t > float(rule["base_pct"]),
                None if f is None else f > r["ttft_limit_pct"])

    kinds = [over(r) for r in fails]
    ttft_only = [r for r, (t, f) in zip(fails, kinds, strict=True) if f is True and t is False]

    def tally(key: str) -> dict:
        keys = sorted({r[key] for r in judged}, key=lambda k: (isinstance(k, str), k))
        return {str(k): {"judged": sum(r[key] == k for r in judged), "FAIL": sum(r[key] == k for r in fails)}
                for k in keys}

    return {"fail_cells": len(fails),
            "by_metric": {"ttft_only": len(ttft_only),
                          "tokens_per_s_only": sum(t is True and f is False for t, f in kinds),
                          "both": sum(t is True and f is True for t, f in kinds),
                          "undefined": sum(t is None or f is None for t, f in kinds)},
            "by_concurrency": tally("concurrency"), "by_cell": tally("cell"), "by_session": tally("session"),
            "blocks_with_fail": list(dict.fromkeys(r["block"] for r in fails)),
            "max_tokens_per_s_spread_pct_in_ttft_only_fails":
                max(r["spread_tokens_per_s_pct"] for r in ttft_only) if ttft_only else None,
            "ttft_spread_pct_range_in_ttft_only_fails":
                [min(r["spread_ttft_pct"] for r in ttft_only), max(r["spread_ttft_pct"] for r in ttft_only)]
                if ttft_only else None}


def _plain(b: sweep.Block) -> bool:
    return not b.prefix_cache and b.spec_decode == "off"


def _comparisons(rows: list[dict], blocks: list[sweep.Block], grid: list[str]) -> list[dict]:
    """Lever effects as ratios of medians per concurrency level: within each comparison group (TP, prefix cache,
    speculative decoding), each quantised precision against fp16 at the same model, cell and TP, and each cell
    outside the grid against the first grid cell. A variant with no baseline block is listed with a note."""
    cell = {(r["block"], r["concurrency"]): r for r in rows}
    pairs: list[tuple[str, sweep.Block | None, sweep.Block, str | None]] = []
    groups: dict[str, list[sweep.Block]] = {}
    for b in blocks:
        if b.group:
            groups.setdefault(b.group, []).append(b)
    for g, members in groups.items():
        base = next(b for b in members if b.tp == 1 and not b.prefix_cache and b.spec_decode == "off")
        pairs += [(g.rsplit("-", 1)[1], base, other, None) for other in members if other is not base]
    for b in blocks:
        if b.precision != "fp16" and _plain(b):
            base = next((x for x in blocks if (x.role, x.cell, x.tp, x.precision) == (b.role, b.cell, b.tp, "fp16")
                         and _plain(x)), None)
            note = None if base else f"no fp16 block of the {b.role} model at TP {b.tp} on the {b.cell} cell"
            pairs.append(("precision", base, b, note))
    for b in blocks:
        if b.group is None and b.cell not in grid:
            base = next((x for x in blocks if (x.role, x.precision, x.tp, x.cell) == (b.role, b.precision, b.tp,
                                                                                      grid[0]) and _plain(x)), None)
            note = None if base else f"no {grid[0]}-cell block of the {b.role} model at {b.precision}, TP {b.tp}"
            pairs.append(("cell", base, b, note))
    out = []
    for lever, base, other, note in pairs:
        for conc in other.concurrency:
            z = cell[(other.id, conc)]
            a = cell.get((base.id, conc)) if base else None
            ratio = (round(z["tokens_per_s_median"] / a["tokens_per_s_median"], 4)
                     if a and a["tokens_per_s_median"] and z["tokens_per_s_median"] else None)
            ttft = (round(z["ttft_ms_median"] / a["ttft_ms_median"], 4)
                    if a and a["ttft_ms_median"] and z["ttft_ms_median"] else None)
            ideal = float(other.tp) / float(base.tp) if lever == "tp" and base else None
            out.append({"group": other.group if lever in ("tp", "pc", "sd") else None, "lever": lever,
                        "baseline": base.id if base else None, "variant": other.id, "concurrency": conc,
                        "tokens_per_s_ratio": ratio, "ttft_ratio": ttft, "ideal_tokens_per_s_ratio": ideal,
                        "scaling_efficiency": round(ratio / ideal, 4) if ideal and ratio is not None else None,
                        "same_session": (a["session"] == z["session"]) if a else None,
                        "both_pass": bool(a) and a["status"] == "PASS" and z["status"] == "PASS", "note": note})
    return out


def _fmt(v: object) -> str:
    return "-" if v is None else f"{v:g}" if isinstance(v, float) else str(v)


def markdown(rep: dict) -> str:
    rule = rep["spread_rule"]
    lines = [f"# N3.1 sweep report ({rep['source']})", "",
             f"Spread rule: tokens/s and TTFT within {rule['base_pct']}%"
             + (f", TTFT within {rule['ttft_pct_high']}% at concurrency {rule['high_from_concurrency']} and above"
                if rule.get("ttft_pct_high") is not None else "") + " (D-4, D-6). Every planned cell is listed.", "",
             f"Cells: {rep['planned_cells']} planned; " + ", ".join(f"{k} {v}" for k, v in rep["counts"].items()), ""]
    keys = []
    for r in rep["cells"]:
        k = (r["model"], r["precision"])
        if k not in keys:
            keys.append(k)
    for model, prec in keys:
        lines += [f"## {model}, {prec}", "",
                  ("| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | "
                  "TTFT p95 ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | Simulated |"),
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in (x for x in rep["cells"] if (x["model"], x["precision"]) == (model, prec)):
            lines.append("| " + " | ".join(_fmt(r[k]) for k in (
                "block", "tp", "prefix_cache", "spec_decode", "cell", "concurrency", "tokens_per_s_median",
                "ttft_ms_median", "ttft_ms_p95", "spread_tokens_per_s_pct", "spread_ttft_pct", "valid_repeats",
                "status", "simulated")) + " |")
        lines.append("")
    lines += ["## Levers", "",
              ("Ratios are variant over baseline, of the cells' medians. A ratio across sessions also compares two "
               "Kaggle machines."), "",
              ("| Lever | Baseline | Variant | Concurrency | Tokens/s ratio | Ideal | Scaling efficiency | TTFT ratio | "
               "Both pass | Same session | Note |"),
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines += ["| " + " | ".join(_fmt(c[k]) for k in ("lever", "baseline", "variant", "concurrency", "tokens_per_s_ratio",
                                                   "ideal_tokens_per_s_ratio", "scaling_efficiency", "ttft_ratio",
                                                   "both_pass", "same_session", "note")) + " |"
              for c in rep["comparisons"]]
    fs = rep["fail_summary"]
    lines += ["", "## Failed cells by metric, level, cell and session", "",
              f"{fs['fail_cells']} failed cells in {len(fs['blocks_with_fail'])} blocks.", "",
              "| Metric over its limit | Failed cells |", "| --- | --- |",
              f"| TTFT spread only | {fs['by_metric']['ttft_only']} |",
              f"| Tokens/s spread only | {fs['by_metric']['tokens_per_s_only']} |",
              f"| Both | {fs['by_metric']['both']} |", f"| Undefined (zero median) | {fs['by_metric']['undefined']} |",
              "", f"Largest tokens/s spread in a TTFT-only failed cell: "
              f"{_fmt(fs['max_tokens_per_s_spread_pct_in_ttft_only_fails'])}%; TTFT spread in those cells: "
              + ("-" if fs["ttft_spread_pct_range_in_ttft_only_fails"] is None else
                 " to ".join(f"{v:g}%" for v in fs["ttft_spread_pct_range_in_ttft_only_fails"])) + "."]
    for title, key in (("Concurrency", "by_concurrency"), ("Cell", "by_cell"), ("Session", "by_session")):
        lines += ["", f"| {title} | Judged cells | Failed |", "| --- | --- | --- |"]
        lines += [f"| {k} | {v['judged']} | {v['FAIL']} |" for k, v in fs[key].items()]
    bad = [r for r in rep["cells"] if r["status"] != "PASS"]
    lines += ["", "## Failed, unjudged, partial and missing cells (published, never dropped)", ""]
    lines += [f"- {r['block']} c{r['concurrency']}: {r['status']}" + (f" ({r['reason']})" if r["reason"] else "")
              for r in bad] or ["- none"]
    return "\n".join(lines) + "\n"


def write(repo: Path, plan: sweep.Plan, out: Path, proposal: bool = False) -> dict:
    rep = report(repo, plan, proposal)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (out / "report.md").write_text(markdown(rep))
    return rep
