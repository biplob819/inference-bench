"""Spread across repeats per configuration (D-4, D-6): (max - min) / median of output tokens/s and of median TTFT.

A run is valid only when every measured request it planned was sent and succeeded: one failed or timed-out request
makes it invalid (D-6). Spread is taken over a configuration's valid runs, and a configuration is judged only with at
least `min_repeats` of them (the prereg's 3). `all_pass` is true only when every expected concurrency level has a
judged configuration and every configuration passes: nothing unjudged, nothing missing.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pandas as pd

from .loadgen import is_timeout


def _spread_pct(values: list[float | None]) -> float | None:
    """None when any repeat has no value or the median is zero: such a configuration fails."""
    if any(v is None or math.isnan(v) for v in values):
        return None
    med = statistics.median(values)
    return round((max(values) - min(values)) / med * 100, 6) if med > 0 else None


def _num(v: float) -> float | None:
    return None if v is None or math.isnan(v) else round(v, 6)


def run_metrics(reqs: pd.DataFrame) -> tuple[float, float, int]:
    """(output tokens/s over the run's wall time, median TTFT of ok requests, failed request count).

    Wall time runs from the first send of any measured request to the last finish of an ok one, on the client's
    clock (requests.start_s and e2e_ms). Failed requests add no tokens and no end time."""
    ok = reqs[reqs["ok"]]
    failed = int((~reqs["ok"]).sum())
    if ok.empty:
        return 0.0, float("nan"), failed
    wall = _wall_s(reqs)
    return float(ok["output_tokens"].sum()) / wall if wall > 0 else 0.0, float(ok["ttft_ms"].median()), failed


def _wall_s(reqs: pd.DataFrame) -> float:
    ok = reqs[reqs["ok"]]
    if ok.empty:
        return float("nan")
    return float((ok["start_s"] + ok["e2e_ms"] / 1000).max() - reqs["start_s"].min())


def _present(v: object) -> bool:
    return v is not None and v is not pd.NA and not (isinstance(v, float) and math.isnan(v))


def invalid_reason(reqs: pd.DataFrame, run: pd.Series) -> str | None:
    """Why a run cannot be judged (D-6), or None when it is valid."""
    failed = int((~reqs["ok"]).sum())
    if reqs.empty:
        return "no measured requests"
    if failed:
        timed_out = int(sum(is_timeout(e) for e in reqs.loc[~reqs["ok"], "error"]))
        return f"{failed} failed measured request(s), {timed_out} of them timed out"
    stop = run.get("stop_reason")
    if _present(stop) and stop != "completed":
        return f"stopped early: {stop}"
    planned = run.get("requests")
    if _present(planned) and len(reqs) != int(planned):
        return f"{len(reqs)} request rows, {int(planned)} planned"
    return None


def spread_report(results_dir: Path, threshold_pct: float, expect_concurrency, min_repeats: int = 3,
                  write: bool = True) -> dict:
    results_dir = Path(results_dir)
    expected = sorted(int(c) for c in expect_concurrency)
    if not expected:
        raise ValueError("expect_concurrency is empty: all_pass would hold without any level judged (D-6)")
    runs = pd.read_parquet(results_dir / "tidy" / "runs.parquet")
    reqs = pd.read_parquet(results_dir / "tidy" / "requests.parquet")
    configs: dict[str, dict] = {}
    for h, group in runs.sort_values(["config_hash", "repeat", "run_id"]).groupby("config_hash", sort=True):
        tps, ttft, failed, timed_out, wall, valid, reasons = [], [], [], [], [], [], []
        for _, run in group.iterrows():
            r = reqs[reqs["run_id"] == run["run_id"]]
            a, b, c = run_metrics(r)
            tps.append(_num(a))
            ttft.append(_num(b))
            failed.append(c)
            timed_out.append(int(sum(is_timeout(e) for e in r.loc[~r["ok"], "error"])))
            wall.append(_num(_wall_s(r)))
            why = invalid_reason(r, run)
            valid.append(why is None)
            reasons.append(why)
        first = group.iloc[0]
        good = [i for i, v in enumerate(valid) if v]
        entry = {"run_ids": list(group["run_id"]), "repeats": len(group), "valid_repeats": len(good),
                 "engine": first["engine"], "model": first["model"], "precision": first["precision"],
                 "mode": first["mode"], "concurrency": int(first["concurrency"]),
                 "simulated": bool(group["simulated"].any()), "tokens_per_s": tps, "median_ttft_ms": ttft,
                 "wall_s": wall, "failed_requests": failed, "timed_out_requests": timed_out, "valid": valid,
                 "invalid_reasons": reasons}
        if len(good) < min_repeats:
            short = len(group) - len(good)
            entry.update(spread_tokens_per_s_pct=None, spread_ttft_pct=None, pass_=None,
                         note=f"{len(good)} valid repeats, {min_repeats} needed"
                              + (f" ({short} invalid run(s): see invalid_reasons)" if short else "")
                              + ": not judged")
        else:
            s_tps = _spread_pct([tps[i] for i in good])
            s_ttft = _spread_pct([ttft[i] for i in good])
            ok = s_tps is not None and s_ttft is not None and s_tps <= threshold_pct and s_ttft <= threshold_pct
            entry.update(spread_tokens_per_s_pct=s_tps, spread_ttft_pct=s_ttft, pass_=ok)
            if s_tps is None or s_ttft is None:
                entry["note"] = "a zero median: spread undefined, judged FAIL"
        entry["pass"] = entry.pop("pass_")
        configs[str(h)] = entry
    verdicts = [c["pass"] for c in configs.values()]
    judged_levels = {c["concurrency"] for c in configs.values() if c["mode"] == "closed" and c["pass"] is not None}
    missing = [c for c in expected if c not in judged_levels]
    present = {c["concurrency"] for c in configs.values() if c["mode"] == "closed"}
    judged = sum(v is not None for v in verdicts)
    unjudged = len(verdicts) - judged
    passed = sum(v is True for v in verdicts)
    report = {"threshold_pct": float(threshold_pct), "metric": "(max - min) / median, per configuration (D-4)",
              "min_repeats": int(min_repeats), "expected_concurrency": expected,
              "missing_concurrency": [c for c in expected if c not in present],
              "judged": judged, "unjudged": unjudged, "passed": passed, "failed": judged - passed,
              "all_pass": unjudged == 0 and passed == judged and not missing,
              "configs": configs}
    if write:
        (results_dir / "spread.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report
