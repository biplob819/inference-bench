"""OpenAI-compatible mock server with injected delays, for testing the load generator on CPU.

Every response carries the header `X-Ibench-Mock: 1`, so a run pointed at the mock is always recorded as
simulated, even when it was started as a separate process and reached through --base-url.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Self

import httpx
from aiohttp import web

MOCK_HEADER = "X-Ibench-Mock"
SPIN_S = 0.002  # finish the last ~2 ms of each wait by yielding, because asyncio.sleep overshoots
_OWN_PROCESS = False  # set by _main(): only a mock in its own process may exit itself (die_after)


async def sleep_until(deadline: float) -> None:
    """Wait until a perf_counter deadline. Deadlines are absolute, so per-token overshoot never accumulates."""
    remaining = deadline - time.perf_counter()
    if remaining > SPIN_S:
        await asyncio.sleep(remaining - SPIN_S)
    while time.perf_counter() < deadline:
        await asyncio.sleep(0)


@dataclass
class MockConfig:
    ttft_ms: float = 50.0          # delay before the first token
    itl_ms: float = 10.0           # delay between later chunks
    model: str = "mock-model"
    host: str = "127.0.0.1"        # loopback only unless told otherwise
    port: int = 0                  # 0 = pick a free port
    tokens_per_chunk: int = 1      # >1 mimics engines that stream several tokens per chunk
    send_usage: bool = True        # False mimics a server that ignores stream_options.include_usage
    fail_every: int = 0            # every Nth request answers HTTP 500 (0 = never)
    hang_every: int = 0            # every Nth request never answers (0 = never)
    stream_error_every: int = 0    # every Nth request sends an error event after 2 chunks (0 = never)
    malformed_every: int = 0       # every Nth request sends a malformed chunk (0 = never)
    malformed_chunk: str = '{"choices": [null]}'  # what the malformed chunk contains
    die_after: int = 0             # the process exits when request N+1 arrives (0 = never; own process only)


@dataclass
class MockStats:
    requests: int = 0
    in_flight: int = 0
    max_in_flight: int = 0
    arrivals_s: list[float] = field(default_factory=list)  # perf_counter arrival times


@web.middleware
async def _mark_mock(request: web.Request, handler):
    resp = await handler(request)
    resp.headers[MOCK_HEADER] = "1"
    return resp


class MockServer:
    def __init__(self, config: MockConfig | None = None):
        self.config = config or MockConfig()
        self.stats = MockStats()
        self._runner: web.AppRunner | None = None
        self.base_url = ""
        self.bound_host = ""

    async def start(self) -> str:
        app = web.Application(middlewares=[_mark_mock])
        app.router.add_get("/health", self._health)
        app.router.add_get("/v1/models", self._models)
        app.router.add_get("/mock/stats", self._stats)
        app.router.add_post("/v1/completions", self._completions)
        app.router.add_post("/v1/chat/completions", self._chat)
        self._runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.5)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.config.host, self.config.port)
        await site.start()
        sock = site._server.sockets[0]  # type: ignore[union-attr]
        host, port = sock.getsockname()[:2]
        self.bound_host = host
        self.base_url = f"http://{host}:{port}"
        return self.base_url

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()
            self._runner = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    async def _health(self, _: web.Request) -> web.StreamResponse:
        return web.json_response({"status": "ok"})

    async def _models(self, _: web.Request) -> web.StreamResponse:
        return web.json_response({"object": "list", "data": [{"id": self.config.model, "object": "model"}]})

    async def _stats(self, _: web.Request) -> web.StreamResponse:
        return web.json_response(asdict(self.stats))

    async def _completions(self, request: web.Request) -> web.StreamResponse:
        return await self._serve(request, chat=False)

    async def _chat(self, request: web.Request) -> web.StreamResponse:
        return await self._serve(request, chat=True)

    def _every(self, n: int, every: int) -> bool:
        return bool(every) and n % every == 0

    async def _serve(self, request: web.Request, chat: bool) -> web.StreamResponse:
        arrived = time.perf_counter()
        s, cfg = self.stats, self.config
        s.requests += 1
        n = s.requests
        s.arrivals_s.append(arrived)
        s.in_flight += 1
        s.max_in_flight = max(s.max_in_flight, s.in_flight)
        if cfg.die_after and n > cfg.die_after and _OWN_PROCESS:
            os._exit(3)  # an engine that dies mid-run (bench tests)
        try:
            body = await request.json()
            if self._every(n, cfg.hang_every):
                await asyncio.sleep(3600)
            if self._every(n, cfg.fail_every):
                return web.json_response({"error": {"message": "injected failure"}}, status=500)
            if chat:
                prompt = " ".join(str(m.get("content", "")) for m in body.get("messages", []))
            else:
                prompt = str(body.get("prompt", ""))
            prompt_tokens = len(prompt.split())
            max_tokens = int(body.get("max_tokens") or 16)
            if body.get("stream"):
                usage = cfg.send_usage and bool((body.get("stream_options") or {}).get("include_usage"))
                return await self._stream(request, n, chat, prompt_tokens, max_tokens, usage, arrived)
            await sleep_until(arrived + (cfg.ttft_ms + cfg.itl_ms * (max_tokens - 1)) / 1000)
            text = "tok " * max_tokens
            choice = ({"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}
                      if chat else {"index": 0, "text": text, "finish_reason": "length"})
            return web.json_response({
                "id": f"mock-{n}", "object": "chat.completion" if chat else "text_completion",
                "model": cfg.model, "choices": [choice],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": max_tokens,
                          "total_tokens": prompt_tokens + max_tokens},
            })
        finally:
            s.in_flight -= 1

    async def _stream(self, request: web.Request, n: int, chat: bool, prompt_tokens: int, max_tokens: int,
                      usage: bool, arrived: float) -> web.StreamResponse:
        cfg = self.config
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                           MOCK_HEADER: "1"})
        await resp.prepare(request)
        obj = "chat.completion.chunk" if chat else "text_completion"
        per = max(1, cfg.tokens_per_chunk)
        chunks = -(-max_tokens // per)  # ceil
        for i in range(chunks):
            # chunk i is due at arrival + ttft + i * itl, however long the previous write took
            await sleep_until(arrived + (cfg.ttft_ms + i * cfg.itl_ms) / 1000)
            if i == 2 and self._every(n, cfg.stream_error_every):
                err = {"error": {"message": "injected mid-stream error", "code": 500}}
                await resp.write(f"data: {json.dumps(err)}\n\n".encode())
                break
            if i == 1 and self._every(n, cfg.malformed_every):
                await resp.write(f"data: {cfg.malformed_chunk}\n\n".encode())
                continue
            text = "tok " * min(per, max_tokens - i * per)
            choice = ({"index": 0, "delta": {"content": text}, "finish_reason": None} if chat
                      else {"index": 0, "text": text, "finish_reason": None})
            await resp.write(f"data: {json.dumps({'object': obj, 'choices': [choice]})}\n\n".encode())
        if usage:
            u = {"prompt_tokens": prompt_tokens, "completion_tokens": max_tokens,
                 "total_tokens": prompt_tokens + max_tokens}
            await resp.write(f"data: {json.dumps({'object': obj, 'choices': [], 'usage': u})}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp


class ProcessMockServer:
    """Runs the mock in a separate Python process, as a real engine runs apart from the client.

    A separate process has its own interpreter lock, so the mock's work is never charged to the client's
    timings. Stats are read over HTTP from /mock/stats.

        with ProcessMockServer(MockConfig(ttft_ms=50)) as server:
            ... await run_closed_loop(server.base_url, ...)
    """

    def __init__(self, config: MockConfig | None = None):
        self.config = config or MockConfig()
        self._proc: subprocess.Popen[str] | None = None
        self.base_url = ""
        self.bound_host = ""

    def start(self) -> str:
        cmd = [sys.executable, "-m", "ibench.mock_server", "--config-json", json.dumps(asdict(self.config))]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env={**os.environ,
                                      "PYTHONUNBUFFERED": "1"})
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline().strip()
        if not line.startswith("http://"):
            self.stop()
            raise RuntimeError(f"mock process did not start: {line!r}")
        self.base_url = line
        self.bound_host = line.removeprefix("http://").rsplit(":", 1)[0]
        return line

    @property
    def stats(self) -> MockStats:
        data = httpx.get(f"{self.base_url}/mock/stats", timeout=10).json()
        return MockStats(**data)

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=10)
        if self._proc and self._proc.stdout:
            self._proc.stdout.close()
        self._proc = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


async def _serve_forever(config: MockConfig) -> None:
    async with MockServer(config) as server:
        print(server.base_url, flush=True)
        await asyncio.Event().wait()


def _main() -> None:
    global _OWN_PROCESS
    _OWN_PROCESS = True
    p = argparse.ArgumentParser(description="ibench mock server (used by ProcessMockServer)")
    p.add_argument("--config-json", required=True)
    cfg = MockConfig(**json.loads(p.parse_args().config_json))
    try:
        asyncio.run(_serve_forever(cfg))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    _main()
