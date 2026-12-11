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

Two checks travel with the tables (N3.1 close). Each cell carries its decode ITL (per repeat, the median over ok
requests of each request's mean inter-token latency): a cell whose ITL is above its own block's at the next level on
every repeat is listed, with the same model's other blocks at that level for context, and each lever ratio over it as
a baseline carries a note. And a block whose same repeat is farthest from the level's median at every level, for TTFT
or tokens/s, is listed: D-9 names that shape as a reason to reopen. report.md is rendered from report.json alone.

N4.1 (`--plan n41`, results/n41-report/) is the same report over results/n41-<session>/, plus the engine comparison:
each landed SGLang cell against the same vLLM cell of N3.1 (results/n31-*), as ratios of the medians with both
verdicts, always flagged as two different Kaggle sessions, and the engine differences amendment 3 states.
"""
from __future__ import annotations

import itertools
import json
import shutil
import statistics
import tempfile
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


def _landed(repo: Path, sweep_id: str = "n31") -> dict[str, tuple[str, Path, str]]:
    """block id -> (session folder, block folder, landed | partial) for every landed block of the sweep."""
    out: dict[str, tuple[str, Path, str]] = {}
    for sess in sorted((repo / "results").glob(f"{sweep_id}-*")):
        if not sess.is_dir() or sess.name == f"{sweep_id}-report":
            continue
        marker = sess / "partial.json"
        states = json.loads(marker.read_text()).get("blocks", {}) if marker.is_file() else {}
        for b in sorted(sess.iterdir()):
            if b.is_dir() and ((b / "spread.json").is_file() or (b / "raw").is_dir()):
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


def _itl_repeats(folder: Path, run_ids: list[str]) -> list[float] | None:
    """Per repeat, the median over its ok requests of the per-request mean ITL; None without an ITL column."""
    path = folder / "tidy" / "requests.parquet"
    if not path.is_file() or not run_ids:
        return None
    reqs = pd.read_parquet(path)
    if "itl_ms_mean" not in reqs.columns:
        return None
    meds = [reqs[(reqs["run_id"] == rid) & reqs["ok"]]["itl_ms_mean"].dropna() for rid in run_ids]
    return [float(m.median()) for m in meds] if all(len(m) for m in meds) else None


def _farthest(values: list[float | None]) -> int | None:
    """The one repeat farthest from the median of the values; None on a tie or with fewer than three values."""
    vals = [(i, v) for i, v in enumerate(values) if v is not None]
    if len(vals) < 3:
        return None
    m = statistics.median(v for _, v in vals)
    dist = sorted(((abs(v - m), i) for i, v in vals), reverse=True)
    return dist[0][1] if dist[0][0] > dist[1][0] else None


def _block_data(folder: Path, b: sweep.Block, rule: dict, scratch: Path) -> tuple[Path, dict]:
    """The folder whose tidy tables the report reads, and the block's spread report. A block that stopped before its
    build and spread steps (a partial block, N4.1 session s2) has raw runs only: its tables and spread are built from
    them in a scratch folder, with the rule's threshold, the block's levels and repeats; the repo is not changed."""
    if (folder / "spread.json").is_file():
        return folder, json.loads((folder / "spread.json").read_text())
    from .results import build
    from .spread import spread_report
    work = scratch / folder.name
    shutil.copytree(folder / "raw", work / "raw")
    if (folder / "warmup").is_dir():
        shutil.copytree(folder / "warmup", work / "warmup")
    build(work)
    return work, spread_report(work, float(rule["base_pct"]), list(b.concurrency), b.repeats, write=False)


def report(repo: Path, plan: sweep.Plan, proposal: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="ibench-report-") as scratch:
        return _report(repo, plan, proposal, Path(scratch))


def _report(repo: Path, plan: sweep.Plan, proposal: bool, scratch: Path) -> dict:
    dec = plan.decisions(proposal=proposal)
    rule = dec["spread_rule"]
    _, blocks, ss, _ = sweep.plan_sessions(plan, repo, proposal)
    where = {b.id: s.id for s in ss for b in s.blocks}
    landed = _landed(repo, plan.sweep_id)
    rows: list[dict] = []
    far: dict[tuple[str, str], list[tuple[int, int | None]]] = {}
    for b in blocks:
        sess, folder, state = landed.get(b.id, (None, None, None))
        folder, spread = _block_data(folder, b, rule, scratch) if folder else (None, None)
        partial = state == "partial"
        by_level = {c["concurrency"]: c for c in (spread or {}).get("configs", {}).values() if c["mode"] == "closed"}
        for conc in b.concurrency:
            row = {"block": b.id, "session": where[b.id], "landed_in": sess, "role": b.role, "model": b.model,
                   "precision": b.precision, "tp": b.tp, "prefix_cache": b.prefix_cache, "spec_decode": b.spec_decode,
                   "cell": b.cell, "concurrency": conc, "group": b.group, "simulated": None,
                   "tokens_per_s_median": None, "ttft_ms_median": None, "ttft_ms_p95": None,
                   "itl_ms_median": None, "itl_ms_repeat_range": None,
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
                itl = _itl_repeats(folder, [c["run_ids"][i] for i in valid])
                if itl:
                    row.update(itl_ms_median=round(statistics.median(itl), 3),
                               itl_ms_repeat_range=[round(min(itl), 3), round(max(itl), 3)])
                for metric, key in (("ttft", "median_ttft_ms"), ("tokens_per_s", "tokens_per_s")):
                    far.setdefault((b.id, metric), []).append(
                        (conc, _farthest([c[key][i] if c["valid"][i] else None for i in range(len(c[key]))])))
                if c["pass"] is None:
                    why = [r for r in c.get("invalid_reasons") or [] if r]
                    row["status"] = "PARTIAL" if partial else "UNJUDGED"
                    row["reason"] = (f"{c['valid_repeats']} valid repeat(s) of {b.repeats} planned"
                                     + (f": {'; '.join(why)}" if why else ""))
                else:
                    row["status"] = judge(rule, conc, c["spread_tokens_per_s_pct"], c["spread_ttft_pct"])
                    if row["status"] == "FAIL":
                        row["reason"] = (f"spread tokens/s {c['spread_tokens_per_s_pct']}% (limit {rule['base_pct']}%), "
                                         f"TTFT {c['spread_ttft_pct']}% (limit {row['ttft_limit_pct']}%)")
            rows.append(row)
    counts = {s: sum(r["status"] == s for r in rows) for s in STATUSES}
    checks = decode_itl_checks(rows, blocks)
    patterns = [{"block": bid, "metric": metric, "repeat": got[0][1], "levels": [c for c, _ in got]}
                for (bid, metric), got in far.items()
                if len(got) > 1 and got[0][1] is not None and all(i == got[0][1] for _, i in got)]
    out = {"sweep_id": plan.sweep_id, "source": "proposal" if proposal else "owner decisions", "spread_rule": rule,
            "planned_cells": sum(len(b.concurrency) for b in blocks), "cells": rows, "counts": counts,
            "comparisons": _comparisons(rows, blocks, list(dec["cells"]["grid"]), checks),
            "decode_itl_checks": checks, "repeat_patterns": patterns,
            "fail_summary": fail_summary(rows, rule), "all_pass": counts["PASS"] == len(rows) and bool(rows)}
    if plan.engine == "sglang":
        out["engine_comparison"] = engine_comparison(repo, rows)
    return out


SGLANG_CAP = 48        # SGLang 1.0.0's max running requests with speculative decoding (amendment 3, D-19.8)


def engine_comparison(repo: Path, rows: list[dict]) -> list[dict]:
    """Each landed SGLang cell (a median exists) against the same block and level of N3.1's vLLM sweep: ratios of the
    medians (SGLang over vLLM), both verdicts and both sessions. The two ran in different Kaggle sessions, so the
    ratio may also compare two machines."""
    vllm = {(r["block"], r["concurrency"]): r for r in report(repo, sweep.load_plan("n31"))["cells"]}
    out = []
    for r in rows:
        if r["tokens_per_s_median"] is None and r["ttft_ms_median"] is None:
            continue
        v = vllm.get((r["block"], r["concurrency"]))
        note = (f"SGLang ran at most {SGLANG_CAP} requests at once ({r['concurrency'] - SGLANG_CAP} of the "
                f"{r['concurrency']} queued in the engine, amendment 3)"
                if r["spec_decode"] != "off" and r["concurrency"] > SGLANG_CAP else None)
        out.append({"block": r["block"], "concurrency": r["concurrency"], "cell": r["cell"],
                    "sglang_tokens_per_s": r["tokens_per_s_median"], "vllm_tokens_per_s": v and v["tokens_per_s_median"],
                    "tokens_per_s_ratio": round(r["tokens_per_s_median"] / v["tokens_per_s_median"], 4)
                    if v and v["tokens_per_s_median"] and r["tokens_per_s_median"] else None,
                    "sglang_ttft_ms": r["ttft_ms_median"], "vllm_ttft_ms": v and v["ttft_ms_median"],
                    "ttft_ratio": round(r["ttft_ms_median"] / v["ttft_ms_median"], 4)
                    if v and v["ttft_ms_median"] and r["ttft_ms_median"] else None,
                    "sglang_status": r["status"], "vllm_status": v["status"] if v else "MISSING",
                    "sglang_session": r["landed_in"], "vllm_session": v["landed_in"] if v else None,
                    "same_session": False, "note": note})
    return out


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


def _span(r: list[float]) -> str:
    return f"{r[0]:g}-{r[1]:g}"


def decode_itl_checks(rows: list[dict], blocks: list[sweep.Block]) -> list[dict]:
    """Cells whose decode ITL is above their own block's at the next concurrency level on every repeat (the lowest
    repeat above the highest one there), with the ITL range of the same model's other blocks at the same precision,
    TP and level without speculative decoding (peers), for context."""
    cell = {(r["block"], r["concurrency"]): r for r in rows}
    out = []
    for b in blocks:
        levels = sorted(b.concurrency)
        for conc, nxt in itertools.pairwise(levels):
            here, there = cell[(b.id, conc)]["itl_ms_repeat_range"], cell[(b.id, nxt)]["itl_ms_repeat_range"]
            if not here or not there or here[0] <= there[1]:
                continue
            peers = [x.id for x in blocks if x.id != b.id and (x.role, x.precision, x.tp) == (b.role, b.precision, b.tp)
                     and x.spec_decode == "off" and (x.id, conc) in cell and cell[(x.id, conc)]["itl_ms_repeat_range"]]
            spans = [cell[(p, conc)]["itl_ms_repeat_range"] for p in peers]
            out.append({"block": b.id, "concurrency": conc, "itl_ms_repeat_range": here, "next_concurrency": nxt,
                        "next_itl_ms_repeat_range": there, "peers": peers,
                        "peer_itl_ms_range": [min(s[0] for s in spans), max(s[1] for s in spans)] if spans else None})
    return out


def _itl_note(check: dict) -> str:
    """The note on a ratio over a listed baseline cell. It calls the baseline slow only when it is also slower per
    decode step than the same model's other blocks at that level, or when there is no such block to compare."""
    here, peer, c = check["itl_ms_repeat_range"], check["peer_itl_ms_range"], check["concurrency"]
    head = (f"baseline decode ITL at c{c} ({_span(here)} ms) is above its own at c{check['next_concurrency']} "
            f"({_span(check['next_itl_ms_repeat_range'])} ms)")
    slow = "; a slow baseline cell raises the tokens/s ratios over it"
    if not peer:
        return head + ", with no other block of the same model, precision and TP to compare" + slow
    where = "above" if here[0] > peer[1] else "below" if here[1] < peer[0] else "within the range of"
    return (head + f" and {where} the same model's other blocks at c{c} ({_span(peer)} ms)"
            + (slow if where == "above" else ""))


def _plain(b: sweep.Block) -> bool:
    return not b.prefix_cache and b.spec_decode == "off"


def _comparisons(rows: list[dict], blocks: list[sweep.Block], grid: list[str],
                 checks: list[dict] | None = None) -> list[dict]:
    """Lever effects as ratios of medians per concurrency level: within each comparison group (TP, prefix cache,
    speculative decoding), each quantised precision against fp16 at the same model, cell and TP, and each cell
    outside the grid against the first grid cell. A variant with no baseline block is listed with a note, and so is
    a ratio over a baseline cell the decode ITL check lists."""
    cell = {(r["block"], r["concurrency"]): r for r in rows}
    flagged = {(c["block"], c["concurrency"]): _itl_note(c) for c in checks or []}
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
                        "both_pass": bool(a) and a["status"] == "PASS" and z["status"] == "PASS",
                        "note": "; ".join(n for n in (note, flagged.get((base.id, conc)) if base else None) if n)
                        or None})
    return out


def _fmt(v: object) -> str:
    return "-" if v is None else f"{v:g}" if isinstance(v, float) else str(v)


def markdown(rep: dict) -> str:
    rule = rep["spread_rule"]
    label = {"n31": "N3.1", "n41": "N4.1"}.get(rep["sweep_id"], rep["sweep_id"])
    lines = [f"# {label} sweep report ({rep['source']})", "",
             f"Spread rule: tokens/s and TTFT within {rule['base_pct']}%"
             + (f", TTFT within {rule['ttft_pct_high']}% at concurrency {rule['high_from_concurrency']} and above"
                if rule.get("ttft_pct_high") is not None else "") + " (D-4, D-6). Every planned cell is listed.", "",
             f"Cells: {rep['planned_cells']} planned; " + ", ".join(f"{k} {rep['counts'][k]}" for k in STATUSES), ""]
    keys = []
    for r in rep["cells"]:
        k = (r["model"], r["precision"])
        if k not in keys:
            keys.append(k)
    for model, prec in keys:
        lines += [f"## {model}, {prec}", "",
                  ("| Block | TP | Prefix cache | Speculative | Cell | Concurrency | Tokens/s (median) | TTFT p50 ms | "
                  "TTFT p95 ms | Decode ITL ms | Spread tokens/s % | Spread TTFT % | Valid repeats | Status | "
                  "Simulated |"),
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in (x for x in rep["cells"] if (x["model"], x["precision"]) == (model, prec)):
            lines.append("| " + " | ".join(_fmt(r[k]) for k in (
                "block", "tp", "prefix_cache", "spec_decode", "cell", "concurrency", "tokens_per_s_median",
                "ttft_ms_median", "ttft_ms_p95", "itl_ms_median", "spread_tokens_per_s_pct", "spread_ttft_pct", "valid_repeats",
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
    lines += ["", "## Decode ITL across levels", "",
              ("A cell whose decode ITL (per repeat, the median over ok requests of each request's mean inter-token "
               "latency) is above its own block's at the next level on every repeat. Peers: the same model's other "
               "blocks at the same precision, TP and level, without speculative decoding. Each lever ratio over such "
               "a baseline cell carries a note."), "",
              "| Block | Concurrency | ITL ms (repeats) | Next level | ITL ms (repeats) | Peers' ITL ms | Peers |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {c['block']} | {c['concurrency']} | {_span(c['itl_ms_repeat_range'])} | {c['next_concurrency']} | "
              f"{_span(c['next_itl_ms_repeat_range'])} | "
              f"{_span(c['peer_itl_ms_range']) if c['peer_itl_ms_range'] else '-'} | {', '.join(c['peers']) or '-'} |"
              for c in rep["decode_itl_checks"]] or ["| none | | | | | | |"]
    lines += ["", "## Repeat patterns (D-9)", "",
              ("Blocks where the same repeat is farthest from the level's median at every level (a tie names no "
               "repeat)."), ""]
    label = {"ttft": "TTFT", "tokens_per_s": "tokens/s"}
    lines += [f"- {p['block']}: r{p['repeat']} is farthest from the level's {label[p['metric']]} median at every level "
              f"({', '.join(f'c{c}' for c in p['levels'])})" for p in rep["repeat_patterns"]] or ["- none"]
    if rep["repeat_patterns"] and rep["sweep_id"] == "n31":
        lines += ["", ("D-9 names this shape as a reason to reopen (\"r0 consistently off at every level\"). The "
                       "owner's answer: not reopened, disclosed here (D-17).")]
    if "engine_comparison" in rep:
        lines += ["", "## SGLang against vLLM (same cell)", "",
                  ("Each landed SGLang 1.0.0 cell against the same block and level of N3.1's vLLM 0.34.0 sweep "
                   "(results/n31-*): ratios of the medians, SGLang over vLLM. Every pair ran in different Kaggle "
                   "sessions, so a ratio may also compare two machines. Amendment 3 states what the engines differ in "
                   "on this T4: SGLang captures decode CUDA graphs only for batch sizes 1 to 8 (vLLM up to 512), so it "
                   "decodes without them at c16 and c64; AWQ runs SGLang's dequantize path against vLLM's Marlin "
                   "kernel; STANDALONE drafts 3 tokens per step against vLLM's 4; and the speculative blocks run at "
                   "most 48 requests at once on SGLang, so at c64 16 of the 64 queue in the engine."), "",
                  ("| Block | Concurrency | SGLang tokens/s | vLLM tokens/s | Tokens/s ratio | SGLang TTFT ms | "
                   "vLLM TTFT ms | TTFT ratio | SGLang | vLLM | Sessions | Note |"),
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        lines += ["| " + " | ".join([_fmt(c["block"]), _fmt(c["concurrency"]), _fmt(c["sglang_tokens_per_s"]),
                                     _fmt(c["vllm_tokens_per_s"]), _fmt(c["tokens_per_s_ratio"]),
                                     _fmt(c["sglang_ttft_ms"]), _fmt(c["vllm_ttft_ms"]), _fmt(c["ttft_ratio"]),
                                     c["sglang_status"], c["vllm_status"],
                                     f"{c['sglang_session']} / {c['vllm_session']}", _fmt(c["note"])]) + " |"
                  for c in rep["engine_comparison"]] or ["| none landed | | | | | | | | | | | |"]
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
        keys = sorted(fs[key], key=lambda k: (not k.isdigit(), int(k) if k.isdigit() else 0, k))
        lines += [f"| {k} | {fs[key][k]['judged']} | {fs[key][k]['FAIL']} |" for k in keys]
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
