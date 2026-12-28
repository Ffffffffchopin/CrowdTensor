"""Small deterministic transport wrapper for weak-network integration gates."""
from __future__ import annotations

import time


class ChaosTransport:
    def __init__(self, client, *, latency_ms: float = 0, bandwidth_bytes_per_second: int | None = None,
                 fail_chunk_once: int | None = None):
        self.client = client
        self.latency_ms = latency_ms
        self.bandwidth = bandwidth_bytes_per_second
        self.fail_chunk_once = fail_chunk_once
        self.failed = False
        self.chunk_attempts: dict[int, int] = {}

    def _wait(self, size: int = 0) -> None:
        if self.latency_ms:
            time.sleep(self.latency_ms / 1000)
        if self.bandwidth and size:
            time.sleep(size / self.bandwidth)

    def put_chunk(self, url: str, index: int, payload: bytes, **kwargs):
        self._wait(len(payload))
        self.chunk_attempts[index] = self.chunk_attempts.get(index, 0) + 1
        if self.fail_chunk_once == index and not self.failed:
            self.failed = True
            raise ConnectionError(f"injected_chunk_failure:{index}")
        return self.client.put(url, content=payload, **kwargs)
