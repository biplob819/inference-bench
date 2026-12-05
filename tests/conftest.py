"""Shared test helpers."""
import asyncio
import sys

import pytest

# Raw socket round trip to the mock (no ibench code involved), p90 in ms. Measured on the dev machine
# (16 cores): idle and half-loaded <= 0.30 ms; every core busy >= 1.9 ms. See D-3.
BUSY_HOST_P90_MS = 1.0


_PROBE = r"""
import socket, statistics, sys, time
host, port, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
samples = []
for _ in range(n):
    s = socket.create_connection((host, port))
    t = time.perf_counter()
    s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    while s.recv(65536):
        pass
    samples.append((time.perf_counter() - t) * 1000)
    s.close()
print(statistics.quantiles(samples, n=10)[-1])
"""


async def host_rtt_p90_ms(base_url: str, n: int = 30) -> float:
    """Socket round-trip p90 measured from a separate process, so nothing in the client's process (a busy thread,
    a blocked event loop) can move it: only the machine's own load can."""
    host, port = base_url.removeprefix("http://").rsplit(":", 1)
    proc = await asyncio.create_subprocess_exec(sys.executable, "-c", _PROBE, host, port, str(n),
                                                stdout=asyncio.subprocess.PIPE)
    out, _ = await proc.communicate()
    return float(out.decode().strip())


async def require_quiet_host(base_url: str) -> None:
    """Skip (visibly) when the CPU is too saturated for millisecond timing to mean anything.

    The probe is a raw socket round trip run from another process, never touching ibench's load generator or the
    client's process, so a client bug that adds latency cannot turn into a skip; it still fails the timing assertions.
    """
    p90 = await host_rtt_p90_ms(base_url)
    if p90 > BUSY_HOST_P90_MS:
        pytest.skip(f"host too busy for ms timing: socket round-trip p90 {p90:.2f} ms > {BUSY_HOST_P90_MS} ms")
