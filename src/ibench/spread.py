"""Spread across repeats per configuration (D-4): (max - min) / median of output tokens/s and of median TTFT."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pandas as pd


def _spread_pct(values: list[float | None]) -> float | None:
    """None when any repeat has no value (every request failed) or the median is zero: such a config fails."""
    if any(v is None or math.isnan(v) for v in values):
        return None
    med = statistics.median(values)
    return round((max(values) - min(values)) / med * 100, 6) if med > 0 else None


def _num(v: float) -> float | None:
    return None if math.isnan(v) else round(v, 6)


def run_metrics(reqs: pd.DataFrame) -> tuple[float, float, int]:
    """(output tokens/s over the run's wall time, median TTFT of ok requests, failed request count)."""
    ok = reqs[reqs["ok"]]
    failed = int((~reqs["ok"]).sum())
    if ok.empty:
        return 0.0, float("nan"), failed
    wall = float((ok["start_s"] + ok["e2e_ms"] / 1000).max() - reqs["start_s"].min())
    return float(ok["output_tokens"].sum()) / wall if wall > 0 else 0.0, float(ok["ttft_ms"].median()), failed


def spread_report(results_dir: Path, threshold_pct: float, write: bool = True) -> dict:
    results_dir = Path(results_dir)
    runs = pd.read_parquet(results_dir / "tidy" / "runs.parquet")
    reqs = pd.read_parquet(results_dir / "tidy" / "requests.parquet")
    configs: dict[str, dict] = {}
    for h, group in runs.sort_values(["config_hash", "repeat", "run_id"]).groupby("config_hash", sort=True):
        tps, ttft, failed = [], [], []
        for run_id in group["run_id"]:
            a, b, c = run_metrics(reqs[reqs["run_id"] == run_id])
            tps.append(_num(a))
            ttft.append(_num(b))
            failed.append(c)
        first = group.iloc[0]
        entry = {"run_ids": list(group["run_id"]), "repeats": len(group), "engine": first["engine"],
                 "model": first["model"], "precision": first["precision"], "mode": first["mode"],
                 "concurrency": int(first["concurrency"]), "simulated": bool(group["simulated"].any()),
                 "tokens_per_s": tps, "median_ttft_ms": ttft, "failed_requests": failed}
        if len(group) < 2:
            entry.update(spread_tokens_per_s_pct=None, spread_ttft_pct=None, pass_=None,
                         note="fewer than 2 repeats: spread not judged")
        else:
            s_tps, s_ttft = _spread_pct(tps), _spread_pct(ttft)
            ok = s_tps is not None and s_ttft is not None and s_tps <= threshold_pct and s_ttft <= threshold_pct
            entry.update(spread_tokens_per_s_pct=s_tps, spread_ttft_pct=s_ttft, pass_=ok)
            if s_tps is None or s_ttft is None:
                entry["note"] = "a repeat had no successful request or a zero median: spread undefined, judged FAIL"
        entry["pass"] = entry.pop("pass_")
        configs[str(h)] = entry
    judged = [c["pass"] for c in configs.values() if c["pass"] is not None]
    report = {"threshold_pct": float(threshold_pct), "metric": "(max - min) / median, per configuration (D-4)",
              "all_pass": all(judged), "configs": configs}
    if write:
        (results_dir / "spread.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report
