"""Async load generator for OpenAI-compatible endpoints: closed loop (fixed concurrency) and open loop (Poisson)."""
from __future__ import annotations

import asyncio
import itertools
import json
import math
import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import httpx

from .mock_server import MOCK_HEADER


@dataclass
class RequestRecord:
    run_id: str
    req_id: int
    start_s: float              # send time, seconds since the run started
    prompt_tokens: int
    output_tokens: int
    ttft_ms: float              # first text chunk; NaN when the request failed before it
    itl_ms_mean: float          # mean gap between text chunks; NaN with fewer than 2 chunks
    itl_ms_p95: float
    tpot_ms: float              # time per output token after the first: (last - first) / (tokens - 1)
    e2e_ms: float               # NaN when the request failed
    ok: bool
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


NAN = float("nan")

# Sent explicitly in every request (D-7). vLLM's --generation-config defaults to "auto", which fills any field a request
# leaves out from the model's generation_config.json (Qwen2.5-0.5B-Instruct: repetition_penalty 1.1, top_k 20,
# top_p 0.8). Greedy decoding with no penalty, and exactly max_tokens tokens: the engine never stops early.
SAMPLING: dict = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
                  "presence_penalty": 0.0, "frequency_penalty": 0.0, "ignore_eos": True}

# httpx's timeout exceptions; a request error starts with the exception's class name (send_one).
TIMEOUT_ERRORS = ("ReadTimeout", "WriteTimeout", "ConnectTimeout", "PoolTimeout")

# `ibench bench` stops after this many failed requests in a row, with no success between (D-7).
MAX_CONSECUTIVE_FAILURES = 3


def is_timeout(error: str | None) -> bool:
    """True when a failed request's error is an httpx timeout (the per-read --timeout-s, or connect/pool)."""
    return bool(error) and error.split(":", 1)[0].strip() in TIMEOUT_ERRORS


def sampling_json() -> str:
    """The sampling settings as recorded in run.json and hashed into config_hash."""
    return json.dumps(SAMPLING, sort_keys=True)


@dataclass
class StopRule:
    """Why a bench session must stop sending requests: too many failures in a row, its deadline, or a dead engine.
    One rule spans the whole session (warm-up included); once it has a reason it keeps it."""
    max_consecutive_failures: int = 0          # 0 = never stop on failures
    deadline: float | None = None              # a time.monotonic() value
    alive: Callable[[], bool] | None = None    # the engine process is still running
    reason: str | None = None
    streak: int = field(default=0)

    def record(self, ok: bool) -> None:
        self.streak = 0 if ok else self.streak + 1
        if self.max_consecutive_failures and self.streak >= self.max_consecutive_failures and self.reason is None:
            self.reason = f"{self.streak} consecutive failed requests"

    def check(self) -> str | None:
        if self.reason is None and self.deadline is not None and time.monotonic() >= self.deadline:
            self.reason = "deadline reached"
        if self.reason is None and self.alive is not None and not self.alive():
            self.reason = "engine process exited"
        return self.reason


@dataclass
class ClosedLoopResult:
    records: list[RequestRecord]
    warmup_sent: int = 0
    warmup_failed: int = 0
    t0_perf: float = 0.0        # the measured requests' start_s origin, on time.perf_counter()
    t0_unix: float = 0.0        # the same instant on the epoch clock
    stop_reason: str | None = None


class ApiKeyError(ValueError):
    """The API key cannot be sent as an HTTP header. The message never contains the key."""


def check_api_key(api_key: str | None) -> str | None:
    """Strip surrounding whitespace (a trailing \\r from a .env file) and refuse anything else unsendable."""
    if api_key is None:
        return None
    key = api_key.strip()
    if not key:
        return None
    if any(ord(ch) < 0x21 or ord(ch) > 0x7E for ch in key):
        raise ApiKeyError("IBENCH_API_KEY contains characters that cannot go in an HTTP header")
    return key


def redact(text: str, secret: str | None) -> str:
    if not secret:
        return text
    for form in {secret, repr(secret)[1:-1], secret.encode().hex()}:
        text = text.replace(form, "[redacted]")
    return text


def _p95(values: Sequence[float]) -> float:
    if not values:
        return NAN
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


class _StreamError(Exception):
    pass


def _chunk_text(event: object, chat: bool) -> str:
    if not isinstance(event, dict):
        raise _StreamError("malformed chunk: not an object")
    if event.get("error"):
        err = event["error"]
        msg = err.get("message") if isinstance(err, dict) else err
        raise _StreamError(f"stream error: {msg}")
    choices = event.get("choices") or []
    if not choices:
        return ""
    c = choices[0]
    if not isinstance(c, dict):
        raise _StreamError("malformed chunk: choice is not an object")
    text = (c.get("delta") or {}).get("content") if chat else c.get("text")
    return text if isinstance(text, str) else ""


def request_payload(model: str, prompt: str, max_tokens: int, api: str = "completions") -> dict:
    payload: dict = {"model": model, "max_tokens": max_tokens, "stream": True,
                     "stream_options": {"include_usage": True}, **SAMPLING}
    if api == "chat":
        payload["messages"] = [{"role": "user", "content": prompt}]
    else:
        payload["prompt"] = prompt
    return payload


async def send_one(client: httpx.AsyncClient, base_url: str, model: str, prompt: str, max_tokens: int,
                   run_id: str, req_id: int, t0: float, api: str = "completions",
                   secret: str | None = None) -> RequestRecord:
    """Send one streaming request and time it, once (no retry). Never raises: any failure comes back ok=False."""
    chat = api == "chat"
    url = f"{base_url.rstrip('/')}/v1/{'chat/completions' if chat else 'completions'}"
    payload = request_payload(model, prompt, max_tokens, api)
    hint = len(prompt.split())
    start = time.perf_counter()
    first: float | None = None
    stamps: list[float] = []
    usage: dict | None = None
    try:
        async with client.stream("POST", url, json=payload) as resp:
            if resp.status_code != 200:
                await resp.aread()
                raise _StreamError(f"http {resp.status_code}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                text = _chunk_text(event, chat)
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                if text:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    stamps.append(now)
        end = time.perf_counter()
        if first is None:
            raise _StreamError("stream ended without any token")
    except Exception as exc:  # noqa: BLE001 - one bad request must never end the run
        msg = str(exc) if isinstance(exc, _StreamError) else f"{type(exc).__name__}: {exc}".rstrip(": ")
        return RequestRecord(run_id, req_id, start - t0, hint, 0, (first - start) * 1000 if first else NAN,
                             NAN, NAN, NAN, NAN, False, redact(msg, secret))
    gaps = [(b - a) * 1000 for a, b in itertools.pairwise(stamps)]

    def _int(key: str, fallback: int) -> int:
        v = (usage or {}).get(key)
        return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else fallback

    output_tokens = _int("completion_tokens", len(stamps))
    return RequestRecord(
        run_id=run_id, req_id=req_id, start_s=start - t0,
        prompt_tokens=_int("prompt_tokens", hint), output_tokens=output_tokens,
        ttft_ms=(first - start) * 1000, itl_ms_mean=statistics.fmean(gaps) if gaps else NAN,
        itl_ms_p95=_p95(gaps),
        tpot_ms=(stamps[-1] - first) * 1000 / (output_tokens - 1) if output_tokens > 1 else NAN,
        e2e_ms=(end - start) * 1000, ok=True,
    )


def _client(max_connections: int | None, timeout_s: float, api_key: str | None) -> httpx.AsyncClient:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), headers=headers,
                             limits=httpx.Limits(max_connections=max_connections,
                                                 max_keepalive_connections=max_connections))


async def is_mock_endpoint(base_url: str, timeout_s: float = 5.0) -> bool:
    """True when the endpoint answers with the ibench mock's marker header."""
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(f"{base_url.rstrip('/')}/v1/models")
    except httpx.HTTPError:
        return False
    return resp.headers.get(MOCK_HEADER) == "1"


async def run_closed_loop(base_url: str, model: str, prompts: Sequence[str], concurrency: int, max_tokens: int,
                          run_id: str, api: str = "completions", timeout_s: float = 120.0,
                          api_key: str | None = None, warmup: Sequence[str] = ()) -> list[RequestRecord]:
    """Keep exactly `concurrency` requests in flight until every prompt is sent. Warm-up prompts are discarded."""
    out = await closed_loop(base_url, model, prompts, concurrency, max_tokens, run_id, api=api, timeout_s=timeout_s,
                            api_key=api_key, warmup=warmup)
    return out.records


async def closed_loop(base_url: str, model: str, prompts: Sequence[str], concurrency: int, max_tokens: int,
                      run_id: str, api: str = "completions", timeout_s: float = 120.0, api_key: str | None = None,
                      warmup: Sequence[str] = (), stop: StopRule | None = None) -> ClosedLoopResult:
    """run_closed_loop with the details `ibench bench` records: warm-up failures, the measured start on both clocks,
    and why it stopped early, if it did. Once `stop` has a reason no new request is sent (in-flight ones finish)."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    key = check_api_key(api_key)
    async with _client(concurrency, timeout_s, key) as client:
        warm: list[RequestRecord] = []
        if warmup:
            warm, _, _ = await _pool(client, base_url, model, list(warmup), concurrency, max_tokens,
                                     f"{run_id}-warmup", api, key, stop)
        records, t0, t0_unix = await _pool(client, base_url, model, list(prompts), concurrency, max_tokens, run_id,
                                           api, key, stop)
    return ClosedLoopResult(records, warmup_sent=len(warm), warmup_failed=sum(not r.ok for r in warm), t0_perf=t0,
                            t0_unix=t0_unix, stop_reason=stop.reason if stop else None)


async def _pool(client: httpx.AsyncClient, base_url: str, model: str, prompts: list[str], concurrency: int,
                max_tokens: int, run_id: str, api: str, key: str | None,
                stop: StopRule | None = None) -> tuple[list[RequestRecord], float, float]:
    queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
    for item in enumerate(prompts):
        queue.put_nowait(item)
    records: list[RequestRecord] = []
    t0, t0_unix = time.perf_counter(), time.time()

    async def worker() -> None:
        while True:
            try:
                i, prompt = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            if stop is not None and stop.check():      # only a request still to send is stopped
                return
            rec = await send_one(client, base_url, model, prompt, max_tokens, run_id, i, t0, api, key)
            records.append(rec)
            if stop is not None:
                stop.record(rec.ok)

    await asyncio.gather(*(worker() for _ in range(min(concurrency, len(prompts)))))
    return sorted(records, key=lambda r: r.req_id), t0, t0_unix


def poisson_arrivals(n: int, rate_rps: float, seed: int) -> list[float]:
    """Send offsets (seconds) for n requests arriving as a Poisson process at rate_rps. Deterministic per seed."""
    if rate_rps <= 0 or not math.isfinite(rate_rps):
        raise ValueError("rate_rps must be a positive number")
    rng = random.Random(f"ibench-poisson:{seed}:{rate_rps}")
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate_rps)
        out.append(t)
    return out


async def run_open_loop(base_url: str, model: str, prompts: Sequence[str], rate_rps: float, seed: int,
                        max_tokens: int, run_id: str, api: str = "completions", timeout_s: float = 120.0,
                        api_key: str | None = None) -> list[RequestRecord]:
    """Send each prompt at its Poisson arrival time, regardless of how many are still in flight."""
    offsets = poisson_arrivals(len(prompts), rate_rps, seed)
    key = check_api_key(api_key)
    async with _client(None, timeout_s, key) as client:
        t0 = time.perf_counter()

        async def at(i: int, prompt: str, offset: float) -> RequestRecord:
            delay = offset - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            return await send_one(client, base_url, model, prompt, max_tokens, run_id, i, t0, api, key)

        records = await asyncio.gather(*(at(i, p, o) for i, (p, o) in enumerate(zip(prompts, offsets, strict=True))))
    return list(records)
