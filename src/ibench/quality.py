"""N5.1: the thin wrapper that scores an engine with EvalKit (Tech Spec section 2, `quality.py`).

EvalKit (github.com/biplob819/evalkit, MIT) is pinned to one release, `evalkit-harness[openai]==0.4.1`, in ibench's
optional extra `quality` (D-20.1). ibench uses EvalKit's built-in `pubmedqa` task (prompt and answer schema), its
checksum-pinned PubMedQA PQA-L loader and label-stratified sampler, its OpenAI-compatible adapter, its `label_correct`
and `citation_valid` scorers and its bootstrap. It does not use `evalkit run`, which needs paid model judges (spec,
"EvalKit"). EvalKit sends no sampling fields (its D-22); ibench's adapter subclass sends every one in every request
(L-14), and makes one attempt per question, never a retry (D-6.6).

Scores are on the 0-100 scale the prereg names: label accuracy x 100, a failed request or a reply that is not the
answer JSON counting as wrong (EvalKit's rule), with EvalKit's percentile bootstrap interval.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EVALKIT_VERSION = "0.4.1"
EVALKIT_SPEC = f"evalkit-harness[openai]=={EVALKIT_VERSION}"
EVALKIT_TAG, EVALKIT_COMMIT = "v0.4.1", "b4be5a5d4252043ed8bcccfd9fbd22dc333ed020"
TASK = "pubmedqa"
LABELS = ("yes", "no", "maybe")
EVAL_SET = "pubmedqa/pqa_l"
DATASET_SHA256 = "2f5f7fa1355bf5e577e29eb150dd9802687c193a24e48cbc21387e7d0a244911"   # EvalKit's pin (2026-11-14)
DATASET_ROWS = 1000
TEMPLATE_SHA256 = "3c5531734481ff4fdf775f8b8700c2092426d35d24e66bedc394589feac9216c"  # the task's prompt template
METRIC = "label_accuracy"
SCALE = 100.0
RESAMPLES, BOOTSTRAP_SEED = 10_000, 7
SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
                   "frequency_penalty", "seed")
OPENAI_FIELDS = ("temperature", "top_p", "presence_penalty", "frequency_penalty", "seed")   # the rest: extra_body
PRECISION_BITS = {"fp16": 16, "awq-int4": 4, "gptq-int4": 4, "gptq-int8": 8}
RULES = ("point", "interval")
# Every EvalKit name ibench uses. Public in 0.4.1: tasks, scorers, stats, schemas. Internal, held by the exact pin:
# datasets.pubmedqa, sampling, pipeline.answer, adapters.openai (spec, "EvalKit"). tests/test_n51_quality.py imports
# each one.
EVALKIT_NAMES = frozenset({
    "evalkit.tasks.builtin_task", "evalkit.tasks.render_prompt", "evalkit.scorers.label_correct",
    "evalkit.scorers.citation_valid", "evalkit.stats.Resamples", "evalkit.stats.interval", "evalkit.stats.paired",
    "evalkit.schemas.Case", "evalkit.schemas.Completion", "evalkit.schemas.Answer",
    "evalkit.adapters.base.CompletionRequest", "evalkit.datasets.pubmedqa.load_pqa_l",
    "evalkit.datasets.pubmedqa.DatasetError", "evalkit.datasets.pubmedqa.EXPECTED_SHA256",
    "evalkit.sampling.stratified_sample", "evalkit.pipeline.answer.answer_schema",
    "evalkit.pipeline.answer.parse_answer", "evalkit.adapters.openai.OpenAICompatibleAdapter",
})


class QualityError(RuntimeError):
    """A quality run, score or verdict that cannot be made as asked."""


def check_evalkit() -> str:
    """The installed EvalKit must be the pinned release."""
    try:
        got = importlib.metadata.version("evalkit-harness")
    except importlib.metadata.PackageNotFoundError:
        raise QualityError(f"EvalKit is not installed: pip install 'ibench[quality]' ({EVALKIT_SPEC})") from None
    if got != EVALKIT_VERSION:
        raise QualityError(f"EvalKit {got} is installed; N5.1 is pinned to {EVALKIT_VERSION} ({EVALKIT_SPEC})")
    return got


def task():
    from evalkit.tasks import builtin_task

    t = builtin_task(TASK)
    if tuple(t.labels) != LABELS:
        raise QualityError(f"EvalKit's {TASK} task has labels {t.labels}, not {LABELS}")
    return t


def template_sha256() -> str:
    return hashlib.sha256(task().prompt_template.encode("utf-8")).hexdigest()


def load_cases(path: Path | None = None) -> list:
    """PubMedQA PQA-L through EvalKit's loader, always verified against its pinned checksum (downloads on first use)."""
    from evalkit.datasets import pubmedqa

    if pubmedqa.EXPECTED_SHA256 != DATASET_SHA256:
        raise QualityError("EvalKit's PQA-L checksum is not the one N5.1 records")
    try:
        return pubmedqa.load_pqa_l(path=path, verify=True)
    except pubmedqa.DatasetError as exc:
        raise QualityError(str(exc)) from None


def select(cases: Sequence, n: int, seed: int = BOOTSTRAP_SEED) -> list:
    """All the cases in their order, or EvalKit's label-stratified sample of n at `seed` (OD-2)."""
    if not 0 < n <= len(cases):
        raise QualityError(f"cannot select {n} questions from {len(cases)}")
    if n == len(cases):
        return list(cases)
    from evalkit.sampling import stratified_sample

    return list(stratified_sample(cases, n, seed).cases)


def case_ids_sha256(cases: Sequence) -> str:
    return hashlib.sha256("\n".join(c.id for c in cases).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- requests

@dataclass(frozen=True)
class Settings:
    sampling: dict[str, float | int]
    max_tokens: int
    structured_output: bool
    concurrency: int
    timeout_s: float = 300.0          # per read, as `ibench bench` (D-6.6)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [f for f in SAMPLING_FIELDS if f not in self.sampling]
        unknown = sorted(set(self.sampling) - set(SAMPLING_FIELDS))
        if missing or unknown:
            raise QualityError(f"sampling must set exactly {list(SAMPLING_FIELDS)}: missing {missing}, unknown {unknown}")
        for k, v in self.sampling.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise QualityError(f"sampling {k} must be a number, got {v!r}")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise QualityError(f"max_tokens must be a positive integer, got {self.max_tokens!r}")
        if isinstance(self.concurrency, bool) or not isinstance(self.concurrency, int) or self.concurrency < 1:
            raise QualityError(f"concurrency must be a positive integer, got {self.concurrency!r}")
        if not isinstance(self.structured_output, bool):
            raise QualityError("structured_output must be true or false")


def _adapter_class():
    from evalkit.adapters.openai import OpenAICompatibleAdapter

    class SampledAdapter(OpenAICompatibleAdapter):
        """EvalKit's OpenAI-compatible adapter, with every sampling field sent explicitly (vLLM's own fields in
        extra_body) and one attempt per request."""

        def __init__(self, base_url: str, settings: Settings, client: Any = None):
            super().__init__(base_url, client=client, attempts=1)
            self.settings = settings

        def parse(self, resp, req, latency_ms, *, batch=False):
            with warnings.catch_warnings():       # a local model has no price: EvalKit costs it at $0 and says so
                warnings.simplefilter("ignore", UserWarning)
                return super().parse(resp, req, latency_ms, batch=batch)

        def build_params(self, req):
            params = super().build_params(req)
            s = self.settings.sampling
            params.update({k: s[k] for k in OPENAI_FIELDS})
            params["extra_body"] = {k: s[k] for k in SAMPLING_FIELDS if k not in OPENAI_FIELDS}
            return params

    return SampledAdapter


def _request(case, model: str, settings: Settings):
    from evalkit.adapters.base import CompletionRequest
    from evalkit.pipeline.answer import answer_schema
    from evalkit.tasks import render_prompt

    return CompletionRequest(model=model, model_id=model, prompt=render_prompt(task(), case),
                             max_output_tokens=settings.max_tokens,
                             json_schema=answer_schema(LABELS) if settings.structured_output else None)


def request_params(case, model: str, settings: Settings) -> dict:
    """The exact chat-completions parameters sent for one question."""
    return _adapter_class()("http://127.0.0.1/v1", settings, client=object()).build_params(_request(case, model, settings))


def make_client(base_url: str, timeout_s: float):
    import openai

    return openai.AsyncOpenAI(base_url=base_url, api_key="not-needed", max_retries=0, timeout=timeout_s)


def _parse(raw_text: str):
    """(answer, None) or (None, "schema"): EvalKit's strict parser."""
    from evalkit.pipeline.answer import parse_answer

    try:
        return parse_answer(raw_text, LABELS), None
    except ValueError:
        return None, "schema"


async def evaluate(cases: Sequence, base_url: str, model: str, settings: Settings, *, client: Any = None,
                   pass_no: int = 0, should_stop: Callable[[], str | None] | None = None,
                   on_record: Callable[[dict], None] | None = None) -> list[dict]:
    """Every question once, at most `settings.concurrency` in flight. One record per question, in the cases' order;
    a failed request is a record with error "transport". `should_stop` is asked before each request: a reason stops
    new requests (in-flight ones finish), and the unsent questions get no record. `on_record` gets each record as it
    completes (so a run killed mid-way keeps what it had)."""
    own = client is None
    client = make_client(base_url, settings.timeout_s) if own else client
    adapter = _adapter_class()(base_url, settings, client=client)
    sem = asyncio.Semaphore(settings.concurrency)
    out: list[dict | None] = [None] * len(cases)

    async def one(i: int, case) -> None:
        async with sem:
            if should_stop is not None and should_stop():
                return
            req = _request(case, model, settings)
            t0 = time.perf_counter()
            try:
                raw = await adapter.complete(req)
            except Exception as exc:  # noqa: BLE001 - kept as the question's record
                out[i] = {"case_id": case.id, "pass": pass_no, "raw_text": "", "label": None, "citations": None,
                          "error": "transport", "error_detail": f"{type(exc).__name__}: {exc}"[:500],
                          "tokens_in": 0, "tokens_out": 0,
                          "latency_ms": int((time.perf_counter() - t0) * 1000), "finish_reason": None}
                if on_record is not None:
                    on_record(out[i])
                return
            answer, error = _parse(raw.raw_text)
            out[i] = {"case_id": case.id, "pass": pass_no, "raw_text": raw.raw_text,
                      "label": answer.label if answer else None,
                      "citations": list(answer.citations) if answer else None, "error": error, "error_detail": None,
                      "tokens_in": raw.tokens_in, "tokens_out": raw.tokens_out, "latency_ms": raw.latency_ms,
                      "finish_reason": raw.stop_reason or None}
            if on_record is not None:
                on_record(out[i])

    try:
        await asyncio.gather(*(one(i, c) for i, c in enumerate(cases)))
    finally:
        if own:
            await client.close()           # before the event loop goes
    return [r for r in out if r is not None]


# ---------------------------------------------------------------- scores

def _completion(rec: dict):
    """The EvalKit Completion a record stands for, re-parsed from its raw reply; refuses a record whose stored label
    or error is not what its reply parses to."""
    from evalkit.schemas import Completion

    if rec.get("error") == "transport":
        answer, error = None, "transport"
    else:
        answer, error = _parse(rec.get("raw_text") or "")
        stored = (rec.get("label"), rec.get("error"))
        parsed = (answer.label if answer else None, error)
        if stored != parsed:
            raise QualityError(f"{rec.get('case_id')}: the record says {stored}, its reply parses as {parsed}")
        if answer is not None and list(answer.citations) != list(rec.get("citations") or []):
            raise QualityError(f"{rec.get('case_id')}: the record's citations are not its reply's")
    return Completion(model="m", model_snapshot="", params={}, raw_text=rec.get("raw_text") or "", answer=answer,
                      tokens_in=0, tokens_out=0, latency_ms=0, cost_usd=0.0, error=error)


def _aligned(records: Sequence[dict], cases: Sequence) -> list[tuple[Any, dict]]:
    by_id: dict[str, dict] = {}
    for r in records:
        cid = r.get("case_id")
        if cid in by_id:
            raise QualityError(f"{cid}: answered twice")
        by_id[cid] = r
    wanted = {c.id for c in cases}
    extra = sorted(set(by_id) - wanted)
    if extra:
        raise QualityError(f"records for questions not selected: {extra[:5]}")
    missing = [c.id for c in cases if c.id not in by_id]
    if missing:
        raise QualityError(f"{len(missing)} selected questions missing: {missing[:5]}")
    return [(c, by_id[c.id]) for c in cases]


def _correct(case, rec: dict) -> float:
    from evalkit.scorers import label_correct

    return label_correct(case, _completion(rec)).value


def score(records: Sequence[dict], cases: Sequence) -> dict:
    """Accuracy x 100 with EvalKit's bootstrap interval, citation validity x 100, and the error counts."""
    from evalkit.scorers import citation_valid
    from evalkit.stats import Resamples, interval

    pairs = _aligned(records, cases)
    correct = [_correct(c, r) for c, r in pairs]
    cites = [citation_valid(c, _completion(r)).value for c, r in pairs]
    n = len(pairs)
    k = int(sum(correct))
    ci = interval(correct, Resamples(n, RESAMPLES, seed=BOOTSTRAP_SEED))
    return {"metric": METRIC, "n": n, "correct": k, "score": k * SCALE / n, "ci_low": SCALE * ci.lo,
            "ci_high": SCALE * ci.hi, "citation_valid": SCALE * sum(cites) / n,
            "schema_errors": sum(r.get("error") == "schema" for _, r in pairs),
            "failed_requests": sum(r.get("error") == "transport" for _, r in pairs),
            "truncated": sum(r.get("finish_reason") == "length" for _, r in pairs),
            "case_ids_sha256": case_ids_sha256(cases)}


def paired_difference(records: Sequence[dict], reference: Sequence[dict], cases: Sequence) -> dict:
    """(this - reference) x 100 on the same questions, with EvalKit's paired bootstrap interval; `disagree` counts
    the questions whose outcome (label, or error kind) differs."""
    from evalkit.stats import Resamples, paired

    a, b = _aligned(records, cases), _aligned(reference, cases)
    ca = [_correct(c, r) for c, r in a]
    cb = [_correct(c, r) for c, r in b]
    ci, p = paired(ca, cb, Resamples(len(cases), RESAMPLES, seed=BOOTSTRAP_SEED))
    disagree = sum((ra.get("label"), ra.get("error")) != (rb.get("label"), rb.get("error"))
                   for (_, ra), (_, rb) in zip(a, b, strict=True))
    return {"delta": (sum(ca) - sum(cb)) * SCALE / len(cases), "ci_low": SCALE * ci.lo, "ci_high": SCALE * ci.hi,
            "p_value": p, "disagree": disagree, "n": len(cases)}


# ---------------------------------------------------------------- verdicts

def _not_judgeable(state: dict | None, who: str) -> str | None:
    if state is None:
        return f"{who} has no score"
    if state.get("stopped"):
        return f"{who} stopped early ({state['stopped']})"
    if state.get("failed_requests"):
        return f"{who} has {state['failed_requests']} failed request(s) (OD-8)"
    return None


def verdict(precision: str, state: dict | None, diff: dict | None, *, rule: str, threshold_points: float,
            label_int8: bool, reference: dict | None = None) -> dict:
    """The owner's rule for one configuration (OD-6 to OD-8): "reference" for fp16; "unjudged" with a reason when it
    or its fp16 failed a request or stopped early, or has no fp16 score; "not labelled" for int8 under OD-7 (b);
    otherwise "acceptable" when (point) the difference to fp16, or (interval) the lower end of its paired 95% interval,
    is at least minus the threshold."""
    if precision not in PRECISION_BITS:
        raise QualityError(f"unknown precision {precision!r}")
    if precision == "fp16":
        return {"verdict": "reference", "reason": None}
    if rule not in RULES:
        raise QualityError(f"unknown rule {rule!r}: one of {RULES} (OD-6)")
    if isinstance(threshold_points, bool) or not isinstance(threshold_points, (int, float)) or threshold_points < 0:
        raise QualityError(f"threshold must be a non-negative number of points, got {threshold_points!r}")
    why = _not_judgeable(state, "this configuration")
    if why is None and diff is None:
        why = "no fp16 score for this model"
    if why is None and reference is not None:
        why = _not_judgeable(reference, "its fp16")
    if why:
        return {"verdict": "unjudged", "reason": why}
    if PRECISION_BITS[precision] == 8 and not label_int8:
        return {"verdict": "not labelled", "reason": "OD-7 (b): int8 is published without a label"}
    value = diff["delta"] if rule == "point" else diff["ci_low"]
    ok = value >= -float(threshold_points)
    return {"verdict": "acceptable" if ok else "not acceptable",
            "reason": f"{rule}: {value:.2f} points against fp16, limit -{float(threshold_points):g}"}
