"""N1.1 integration (CPU): the load generator against the mock server with known delays.

Timing tests run the mock in its own process (ProcessMockServer), as a real engine runs; sharing the client's
process would charge the mock's work to the client's measurements.
"""
import math
import statistics

import pytest
from conftest import require_quiet_host

from ibench.loadgen import (
    ApiKeyError,
    check_api_key,
    poisson_arrivals,
    redact,
    run_closed_loop,
    run_open_loop,
)
from ibench.mock_server import MockConfig, MockServer, ProcessMockServer

TTFT, ITL = 50.0, 10.0


def _prompts(n, words=32):
    return [" ".join(f"w{i}" for i in range(words)) + f" q{j}" for j in range(n)]


async def test_closed_loop_reproduces_injected_ttft_and_itl():
    with ProcessMockServer(MockConfig(ttft_ms=TTFT, itl_ms=ITL)) as server:
        await require_quiet_host(server.base_url)
        recs = await run_closed_loop(server.base_url, "mock-model", _prompts(40), concurrency=4, max_tokens=20,
                                     run_id="t")
        await require_quiet_host(server.base_url)
    assert len(recs) == 40 and all(r.ok for r in recs)
    assert [r.req_id for r in recs] == list(range(40))
    ttft = statistics.median(r.ttft_ms for r in recs)
    itl = statistics.median(r.itl_ms_mean for r in recs)
    assert abs(ttft - TTFT) < 5.0, f"median TTFT {ttft:.2f} ms vs injected {TTFT}"
    # Gaps between chunks do not include the HTTP round trip, so ITL is held to 1 ms, tighter than TTFT.
    assert abs(itl - ITL) < 1.0, f"median ITL {itl:.2f} ms vs injected {ITL}"
    assert abs(statistics.median(r.tpot_ms for r in recs) - ITL) < 1.0
    assert all(r.output_tokens == 20 and r.prompt_tokens == 33 for r in recs)
    # End to end = TTFT + 19 gaps + a short tail (usage chunk, [DONE], close). The tail is never negative,
    # and its median stays small: e2e is timed to the end of the stream, not to some other event.
    tails = [r.e2e_ms - r.ttft_ms - 19 * r.itl_ms_mean for r in recs]
    assert min(tails) >= -0.01, min(tails)
    assert statistics.median(tails) < 3.0, statistics.median(tails)


async def test_closed_loop_holds_exactly_the_requested_concurrency():
    async with MockServer(MockConfig(ttft_ms=20, itl_ms=2)) as server:
        await run_closed_loop(server.base_url, "m", _prompts(24), concurrency=6, max_tokens=5, run_id="t")
        assert server.stats.max_in_flight == 6
        assert server.stats.requests == 24


async def test_warmup_requests_are_sent_but_not_recorded():
    async with MockServer(MockConfig(ttft_ms=1, itl_ms=1)) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(5), concurrency=2, max_tokens=3, run_id="t",
                                     warmup=_prompts(3))
        assert server.stats.requests == 8
    assert len(recs) == 5 and {r.run_id for r in recs} == {"t"}


def test_poisson_arrivals_are_seeded_and_hit_the_rate():
    a = poisson_arrivals(4000, rate_rps=20.0, seed=1)
    assert a == poisson_arrivals(4000, rate_rps=20.0, seed=1)
    assert a != poisson_arrivals(4000, rate_rps=20.0, seed=2)
    gaps = [b - x for x, b in zip([0.0, *a], a, strict=False)]
    assert abs(statistics.fmean(gaps) - 1 / 20) < 0.05 * (1 / 20)
    # exponential gaps: standard deviation equals the mean
    assert abs(statistics.pstdev(gaps) / statistics.fmean(gaps) - 1) < 0.1
    with pytest.raises(ValueError):
        poisson_arrivals(3, 0, 1)


async def test_open_loop_sends_on_schedule_regardless_of_in_flight():
    with ProcessMockServer(MockConfig(ttft_ms=200, itl_ms=1)) as server:  # slow server: requests pile up
        await require_quiet_host(server.base_url)
        recs = await run_open_loop(server.base_url, "m", _prompts(30), rate_rps=60.0, seed=3, max_tokens=2,
                                   run_id="t")
        await require_quiet_host(server.base_url)
        assert server.stats.max_in_flight > 4  # closed loop at 1 would never exceed 1
    planned = poisson_arrivals(30, 60.0, 3)
    assert all(r.ok for r in recs)
    late_ms = sorted((r.start_s - planned[r.req_id]) * 1000 for r in recs)
    # Never early. Medians and p90 rather than the max: an idle macOS event loop stalls ~14 ms about once per
    # 20 s, which is OS scheduling, not the generator (D-3). Waiting for in-flight requests would be ~200 ms late.
    assert late_ms[0] > -1.0, late_ms[0]
    assert statistics.median(late_ms) < 3.0, late_ms
    assert late_ms[int(len(late_ms) * 0.9)] < 15.0, late_ms
    assert late_ms[-1] < 50.0, late_ms  # loose cap above the worst OS stall seen (14.4 ms)


async def test_failed_and_timed_out_requests_are_recorded_not_dropped():
    async with MockServer(MockConfig(ttft_ms=5, itl_ms=1, fail_every=3)) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(9), concurrency=1, max_tokens=4, run_id="t")
    assert len(recs) == 9
    failed = [r for r in recs if not r.ok]
    assert len(failed) == 3 and all(r.error == "http 500" for r in failed)
    assert all(math.isnan(r.ttft_ms) and math.isnan(r.e2e_ms) for r in failed)

    async with MockServer(MockConfig(ttft_ms=5, itl_ms=1, stream_error_every=2, malformed_every=3)) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(6), concurrency=2, max_tokens=8, run_id="t")
    assert len(recs) == 6
    errors = {r.req_id: r.error for r in recs if not r.ok}
    assert sorted(errors) == [1, 2, 3, 5] or len(errors) == 4, errors  # requests 2, 4, 6 error; 3, 6 malformed
    assert any(e.startswith("stream error:") for e in errors.values())
    assert any(e.startswith("malformed chunk") for e in errors.values())
    assert all(r.output_tokens == 0 for r in recs if not r.ok)

    # A chunk whose shape raises inside the parser (choices is a number) fails that request, not the run.
    async with MockServer(MockConfig(ttft_ms=1, itl_ms=1, malformed_every=1, malformed_chunk='{"choices": 5}')) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(3), concurrency=1, max_tokens=4, run_id="t")
    assert len(recs) == 3 and not any(r.ok for r in recs) and all(r.error for r in recs)

    async with MockServer(MockConfig(ttft_ms=5, itl_ms=1, fail_every=2)) as server:
        recs = await run_open_loop(server.base_url, "m", _prompts(6), rate_rps=100.0, seed=1, max_tokens=4,
                                   run_id="t")
    assert len(recs) == 6 and sum(not r.ok for r in recs) == 3

    async with MockServer(MockConfig(ttft_ms=5, itl_ms=1, hang_every=2)) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(4), concurrency=2, max_tokens=4, run_id="t",
                                     timeout_s=0.5)
    assert len(recs) == 4
    hung = [r for r in recs if not r.ok]
    assert len(hung) == 2 and all("Timeout" in r.error for r in hung)

    # A server that is not there at all: every request fails with a connection error, none raise.
    recs = await run_closed_loop("http://127.0.0.1:9", "m", _prompts(2), concurrency=1, max_tokens=4, run_id="t",
                                 timeout_s=1)
    assert len(recs) == 2 and not any(r.ok for r in recs) and all(r.error for r in recs)


async def test_chat_api_streams_the_same_way():
    with ProcessMockServer(MockConfig(ttft_ms=TTFT, itl_ms=ITL)) as server:
        await require_quiet_host(server.base_url)
        recs = await run_closed_loop(server.base_url, "m", _prompts(8), concurrency=2, max_tokens=10, run_id="t",
                                     api="chat")
        await require_quiet_host(server.base_url)
    assert all(r.ok and r.output_tokens == 10 for r in recs)
    assert abs(statistics.median(r.ttft_ms for r in recs) - TTFT) < 5.0


async def test_mock_binds_loopback_by_default():
    async with MockServer() as server:
        assert server.bound_host == "127.0.0.1"
        assert server.base_url.startswith("http://127.0.0.1:")
    with ProcessMockServer() as threaded:
        assert threaded.bound_host == "127.0.0.1"


async def test_token_counts_come_from_usage_not_chunks():
    with ProcessMockServer(MockConfig(ttft_ms=20, itl_ms=10, tokens_per_chunk=2)) as server:
        await require_quiet_host(server.base_url)
        recs = await run_closed_loop(server.base_url, "m", _prompts(6), concurrency=2, max_tokens=20, run_id="t")
        await require_quiet_host(server.base_url)
    assert all(r.ok and r.output_tokens == 20 for r in recs)  # 10 chunks carrying 2 tokens each
    # ITL is per chunk (10 ms); time per output token spreads the same 90 ms over 19 tokens
    assert abs(statistics.median(r.itl_ms_mean for r in recs) - 10) < 1.0
    assert abs(statistics.median(r.tpot_ms for r in recs) - 90 / 19) < 1.0

    async with MockServer(MockConfig(ttft_ms=1, itl_ms=1, tokens_per_chunk=2, send_usage=False)) as server:
        recs = await run_closed_loop(server.base_url, "m", _prompts(2), concurrency=1, max_tokens=20, run_id="t")
    assert all(r.ok and r.output_tokens == 10 for r in recs)  # no usage sent: fall back to the chunk count


SECRET = "sk-live-abcdefghijklmnopqrstuvwx"


def test_api_key_is_cleaned_or_refused_without_echoing_it():
    assert check_api_key(f"{SECRET}\r\n") == SECRET
    assert check_api_key("  ") is None and check_api_key(None) is None
    for bad in [f"{SECRET}\x00", "sk live", f"{SECRET}\u00e9"]:
        with pytest.raises(ApiKeyError) as info:
            check_api_key(bad)
        assert SECRET not in str(info.value) and "sk live" not in str(info.value)
    assert redact(f"Illegal header value b'Bearer {SECRET}\\r'", SECRET) == "Illegal header value b'Bearer [redacted]\\r'"


async def test_failed_requests_never_record_the_api_key():
    recs = await run_closed_loop("http://127.0.0.1:9", "m", _prompts(2), concurrency=1, max_tokens=4, run_id="t",
                                 timeout_s=1, api_key=f"{SECRET}\r")
    assert all(not r.ok for r in recs)
    assert not any(SECRET in (r.error or "") for r in recs)
