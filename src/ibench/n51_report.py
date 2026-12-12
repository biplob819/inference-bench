"""`ibench quality report`: quality next to speed, from every landed N5.1 session (results/n51-s*/).

Every number is recomputed from the landed records with EvalKit (never read from a score file) and set next to
N3.1's speed for the same (model, precision, TP) on the short cell (results/n31-report/report.json). Every planned
configuration is listed: landed, partial (stopped early: unjudged), missing (failed or skipped) or not landed yet.
Verdicts follow the owner's rule (OD-6 to OD-8) with the base prereg's 2 points. Writes results/n51-report/
quality.parquet (the shared QUALITY schema), report.json and report.md.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import pandas as pd

from . import n51, quality, quality_cli
from .schema import validate

OUT = Path("results") / "n51-report"
# A disclosure, not a verdict: an fp16 reference whose first pass gives one label to at least this share of the
# questions is noted in the report, since its model's differences then mostly reflect which label each checkpoint
# answers by default.
ONE_LABEL_SHARE = 0.9
SPEED_LEVELS = (1, 64)


def _landed(repo: Path, plan: n51.Plan) -> dict[str, tuple[str, dict]]:
    """config id -> (session, its landing.json entry), from every landed session; a config landed twice is refused."""
    out: dict[str, tuple[str, dict]] = {}
    for lj in sorted(repo.glob(f"results/{plan.eval_id}-s*/landing.json")):
        sid = lj.parent.name.split("-", 1)[1]
        for cid, entry in json.loads(lj.read_text(encoding="utf-8"))["configs"].items():
            if cid in out:
                raise SystemExit(f"{cid} landed in two sessions ({out[cid][0]}, {sid})")
            out[cid] = (sid, entry)
    return out


def _speed(report: dict, c: n51.Config) -> dict:
    cells = {(x["block"], x["concurrency"]): x for x in report["cells"]}
    out = {}
    for lv in SPEED_LEVELS:
        x = cells.get((c.n31_block, lv))
        out[f"c{lv}"] = None if x is None else {"tokens_per_s": x["tokens_per_s_median"],
                                                "ttft_ms_p50": x["ttft_ms_median"], "status": x["status"],
                                                "landed_in": x["landed_in"]}
    return out


def build(repo: Path, plan: n51.Plan) -> dict:
    d = n51.decisions(plan, "owner")
    cases = quality.select(quality.load_cases(), d["questions"]["n"], d["questions"]["seed"])
    speed_report = json.loads((repo / "results/n31-report/report.json").read_text(encoding="utf-8"))
    landed = _landed(repo, plan)
    cfgs = n51.configs(plan, d)
    sessions = {r: s for s in d["kaggle"]["order"] for r in d["kaggle"]["sessions"][s]}
    rows: dict[str, dict] = {}
    records: dict[str, list[list[dict]]] = {}
    for c in cfgs:
        sid, entry = landed.get(c.id, (sessions[c.role], None))
        row = {"config": c.id, "role": c.role, "model": c.model, "precision": c.precision, "tp": c.tp,
               "session": sid, "state": entry["state"] if entry else "not landed",
               "reason": entry["reason"] if entry else None, "score": None, "speed": _speed(speed_report, c)}
        if entry and entry["state"] != "missing":
            folder = repo / "results" / f"{plan.eval_id}-{sid}" / c.id
            run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            passes = []
            for k in range(c.passes):
                path = folder / quality_cli.records_name(k)
                passes.append(quality_cli.read_records(path) if path.is_file() else [])
            records[c.id] = passes
            row["run_id"] = f"{plan.eval_id}-{sid}-{c.id}-p0"
            # Amendment 4: "a configuration with any failed request, or that stopped early ... is unjudged". Failed
            # requests are counted in every pass (a second fp16 pass included); a run that stopped early in any pass
            # has no score, so a second fp16 pass that stops early drops the first pass's score too.
            row["failed_requests"] = sum(r.get("error") == "transport" for rows_k in passes for r in rows_k)
            row["failed_requests_by_pass"] = [sum(r.get("error") == "transport" for r in rows_k) for rows_k in passes]
            row["stopped"] = None if run["stop_reason"] == "completed" else run["stop_reason"]
            if row["stopped"] is None:
                row["score"] = quality.score(passes[0], cases)
        rows[c.id] = row
    ref_of = {c.role: c.id for c in cfgs if c.precision == "fp16"}
    pct = d["unjudged"]["schema_error_pct"]
    for c in cfgs:
        row = rows[c.id]
        ref = rows.get(ref_of.get(c.role))
        row["reference"] = ref["config"] if ref else None
        diff = None
        if c.precision != "fp16" and row["score"] and ref and ref["score"]:
            diff = quality.paired_difference(records[c.id][0], records[ref["config"]][0], cases)
        row["difference"] = diff
        if c.precision == "fp16" and row["score"] and c.passes > 1 and len(records[c.id][1]) == len(cases):
            row["noise_floor"] = quality.paired_difference(records[c.id][1], records[c.id][0], cases)

        def state(r):
            if r is None or r["state"] in ("missing", "not landed"):
                return None
            return {"failed_requests": r.get("failed_requests", 0), "stopped": r.get("stopped")}

        v = quality.verdict(c.precision, state(row), diff, rule=d["rule"],
                            threshold_points=float(plan.raw["prereg_threshold_points"]),
                            label_int8=d["int8"] == "labelled", reference=state(ref) if ref is not row else None)
        if v["verdict"] in ("acceptable", "not acceptable") and pct is not None:
            for who, r in (("this configuration", row), ("its fp16", ref)):
                share = 100 * r["score"]["schema_errors"] / r["score"]["n"]
                if share > float(pct):
                    v = {"verdict": "unjudged", "reason": f"{who}'s schema-error share {share:.1f}% is above {pct}% "
                                                          "(OD-8 b)"}
                    break
        row["verdict"], row["verdict_reason"] = v["verdict"], v["reason"]
        if row["state"] == "not landed":
            row["verdict"], row["verdict_reason"] = "not landed", None
        if c.precision == "fp16":
            if row["state"] == "not landed":
                row["verdict"], row["verdict_reason"] = "not landed", None
            elif row["score"] and not row.get("failed_requests"):
                row["verdict"], row["verdict_reason"] = "reference", None
            else:
                row["verdict"] = "unjudged"
                row["verdict_reason"] = (f"stopped early ({row['stopped']})" if row.get("stopped") else
                                         f"{row.get('failed_requests')} failed request(s) over its passes "
                                         f"{row.get('failed_requests_by_pass')} (OD-8)" if row.get("failed_requests")
                                         else row.get("reason") or "no score")
        fp16_speed = ref["speed"] if ref else None
        row["speed_ratio_to_fp16"] = {
            lv: (round(row["speed"][lv]["tokens_per_s"] / fp16_speed[lv]["tokens_per_s"], 4)
                 if row["speed"].get(lv) and fp16_speed and fp16_speed.get(lv) else None)
            for lv in row["speed"]}
    notes = []
    case_ids = {c.id for c in cases}
    for c in cfgs:
        row = rows[c.id]
        row["top_label"] = None
        if c.precision != "fp16" or c.id not in records or not records[c.id][0]:
            continue
        labels = collections.Counter(r.get("label") for r in records[c.id][0]
                                     if r.get("case_id") in case_ids and r.get("label") is not None)
        if labels:
            label, count = labels.most_common(1)[0]
            row["top_label"] = {"label": label, "count": count, "of": len(cases)}
            if count >= ONE_LABEL_SHARE * len(cases):
                notes.append({"config": c.id, "model": c.model, "label": label, "count": count, "of": len(cases)})
    counts = {k: sum(r["verdict"] == k for r in rows.values())
              for k in ("reference", "acceptable", "not acceptable", "not labelled", "unjudged", "not landed")}
    return {"eval_id": plan.eval_id, "rule": d["rule"], "threshold_points": plan.raw["prereg_threshold_points"],
            "label_int8": d["int8"] == "labelled", "questions": len(cases), "eval_set": quality.EVAL_SET,
            "evalkit_version": quality.EVALKIT_VERSION, "metric": quality.METRIC, "counts": counts,
            "configs": list(rows.values()), "notes": notes}


def quality_table(rep: dict) -> pd.DataFrame:
    rows = []
    for r in rep["configs"]:
        s = r["score"]
        if not s:
            continue
        for metric, score, lo, hi in ((quality.METRIC, s["score"], s["ci_low"], s["ci_high"]),
                                      ("citation_valid", s["citation_valid"], None, None)):
            rows.append({"run_id": r["run_id"], "model": r["model"], "precision": r["precision"],
                         "eval_set": rep["eval_set"], "metric": metric, "score": float(score),
                         "ci_low": None if lo is None else float(lo), "ci_high": None if hi is None else float(hi),
                         "evalkit_version": rep["evalkit_version"]})
    df = pd.DataFrame(rows, columns=["run_id", "model", "precision", "eval_set", "metric", "score", "ci_low",
                                     "ci_high", "evalkit_version"])
    df["ci_low"] = df["ci_low"].astype(float)
    df["ci_high"] = df["ci_high"].astype(float)
    df["score"] = df["score"].astype(float)
    return validate("quality", df)


def _f(x, nd=1):
    return "" if x is None else f"{x:.{nd}f}"


def _rule_text(rep: dict) -> str:
    """Amendment 4's two-point rule, as the verdicts apply it (one-sided: a gain over fp16 is acceptable)."""
    t = f"{rep['threshold_points']:g}"
    if rep["rule"] == "interval":
        return (f"acceptable when the lower end of the paired 95% interval of its difference to fp16 is at least "
                f"minus {t} points (amendment 4)")
    return (f"acceptable when its score is at least its model's fp16 score minus {t} points (amendment 4, on the point "
            "estimate; the paired 95% interval is published beside it)")


def markdown(rep: dict) -> str:
    lines = [f"# N5.1 quality next to speed ({rep['eval_set']}, EvalKit {rep['evalkit_version']})", "",
             f"Score: label accuracy x 100 on {rep['questions']} questions, EvalKit's bootstrap 95% interval. Rule: "
             f"a quantised precision is {_rule_text(rep)}" + ("; int8 labelled the same way" if rep["label_int8"] else
                                                       "; int8 not labelled") + ". Speed: N3.1, vLLM 0.34.0 on a T4, "
             "short cell, median tokens/s of 3 repeats (results/n31-report/report.json). A configuration with any "
             "failed request, in any pass (the second fp16 pass included), or that stopped early in any pass, is "
             "unjudged, and so are its model's quantised rows when it is the fp16 (amendment 4); failed requests are "
             "counted over every pass. PubMedQA is public and may "
             "be in the models' training data; a precision difference is within one model.", "",
             "Counts: " + ", ".join(f"{k} {v}" for k, v in rep["counts"].items()), "",
             ("| Configuration | Precision | TP | State | Score | 95% CI | Diff to fp16 | Diff CI | Changed answers | "
             "Schema errors | Failed requests | Verdict | Tokens/s c1 | Tokens/s c64 | x fp16 c64 | TTFT p50 c1 ms |"),
             "| " + " | ".join(["---"] * 16) + " |"]
    by_id = {r["config"]: r for r in rep["configs"]}
    marked = False

    def mark(text: str, *cells: dict) -> str:
        """A speed number whose N3.1 cell (or either cell of a ratio) is not a PASS gets a *; pass or fail stays
        visible, and the line under the table says what it means."""
        nonlocal marked
        if text and any(c and c.get("status") != "PASS" for c in cells):
            marked = True
            return text + " *"
        return text

    for r in rep["configs"]:
        s, dif = r["score"] or {}, r["difference"] or {}
        sp1, sp64 = r["speed"].get("c1") or {}, r["speed"].get("c64") or {}
        ref64 = (by_id.get(r.get("reference")) or {}).get("speed", {}).get("c64") or {}
        lines.append(" | ".join([
            f"| {r['config']}", r["precision"], str(r["tp"]), r["state"], _f(s.get("score")),
            f"{_f(s.get('ci_low'))} to {_f(s.get('ci_high'))}" if s else "", _f(dif.get("delta")),
            f"{_f(dif.get('ci_low'))} to {_f(dif.get('ci_high'))}" if dif else "",
            str(dif.get("disagree", "")), str(s.get("schema_errors", "")), str(r.get("failed_requests", "")),
            r["verdict"] + (f" ({r['verdict_reason']})" if r.get("verdict_reason") and r["verdict"] == "unjudged" else ""),
            mark(_f(sp1.get("tokens_per_s")), sp1), mark(_f(sp64.get("tokens_per_s")), sp64),
            mark(_f((r["speed_ratio_to_fp16"] or {}).get("c64"), 3), sp64, ref64),
            mark(_f(sp1.get("ttft_ms_p50")), sp1)]) + " |")
    if marked:
        lines += ["", ("A * marks a speed number whose N3.1 cell (for x fp16, either of its two cells) did not pass "
                       "N3.1's spread rule (its repeats spread more than 5%); the median is shown as measured, and the "
                       "quality verdicts above do not depend on speed.")]
    for n in rep.get("notes") or []:
        lines += ["", (f"Note: {n['config']}, the fp16 reference for {n['model']}, answers \"{n['label']}\" to "
                       f"{n['count']} of {n['of']} questions. The differences of that model's quantised rows mostly show "
                       "which label each checkpoint answers by default, so they say little about quantisation itself.")]
    floors = [r for r in rep["configs"] if r.get("noise_floor")]
    if floors:
        lines += ["", "## Noise floor (two greedy passes of each fp16)", "",
                  "| Configuration | Pass 2 minus pass 1 | CI | Changed answers |", "| --- | --- | --- | --- |"]
        lines += [f"| {r['config']} | {_f(r['noise_floor']['delta'])} | {_f(r['noise_floor']['ci_low'])} to "
                  f"{_f(r['noise_floor']['ci_high'])} | {r['noise_floor']['disagree']} |" for r in floors]
    return "\n".join(lines) + "\n"


def command(args: argparse.Namespace) -> int:
    plan = n51.load_plan(args.plan)
    rep = build(args.repo_root, plan)
    out = args.repo_root / OUT
    out.mkdir(parents=True, exist_ok=True)
    quality_table(rep).to_parquet(out / "quality.parquet", index=False)
    (out / "report.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "report.md").write_text(markdown(rep), encoding="utf-8")
    print(f"wrote {out}: " + ", ".join(f"{k} {v}" for k, v in rep["counts"].items()))
    return 0
