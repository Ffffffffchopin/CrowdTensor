"""Framework-neutral inference task scheduling and failover state."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import uuid

from .contracts import CompactVerifyResponse, InferenceRequest, InferenceResult, InferenceTask, TokenChunk


class WorkerHealth:
    def __init__(self, worker_id: str, capabilities: dict, now: datetime):
        self.worker_id = worker_id
        self.capabilities = dict(capabilities)
        self.last_seen = now
        self.latency_ms = float(self.capabilities.get("latency_ms", 0.0))
        self.in_flight = 0
        self.failures = 0


class InferenceScheduler:
    """Lease-backed request queue for outbound inference workers."""

    def __init__(self, lease_seconds: int = 30):
        self.lease_seconds = max(1, int(lease_seconds))
        self.queue: deque[str] = deque()
        self.tasks: dict[str, InferenceTask] = {}
        self.leases: dict[str, tuple[str, datetime]] = {}
        self.chunks: dict[str, list[TokenChunk]] = {}
        self.results: dict[str, InferenceResult] = {}
        self.workers: dict[str, WorkerHealth] = {}

    def register_worker(self, worker_id: str, capabilities: dict | None = None,
                        now: datetime | None = None) -> WorkerHealth:
        now = now or datetime.now(timezone.utc)
        health = WorkerHealth(worker_id, capabilities or {}, now)
        self.workers[worker_id] = health
        return health

    def heartbeat_worker(self, worker_id: str, now: datetime | None = None,
                         latency_ms: float | None = None) -> None:
        now = now or datetime.now(timezone.utc)
        health = self.workers.get(worker_id) or self.register_worker(worker_id, now=now)
        health.last_seen = now
        if latency_ms is not None:
            health.latency_ms = float(latency_ms)

    def submit(self, request: InferenceRequest, now: datetime | None = None) -> InferenceTask:
        now = now or datetime.now(timezone.utc)
        task_id = request.request_id or f"infer-{uuid.uuid4().hex}"
        task = InferenceTask(task_id, request, now, now + timedelta(seconds=self.lease_seconds))
        self.tasks[task_id] = task
        self.chunks[task_id] = []
        self.queue.append(task_id)
        return task

    def reap(self, now: datetime | None = None) -> tuple[str, ...]:
        now = now or datetime.now(timezone.utc)
        recovered = []
        for task_id, (worker_id, expires_at) in list(self.leases.items()):
            if expires_at > now:
                continue
            self.leases.pop(task_id, None)
            if worker_id in self.workers:
                self.workers[worker_id].in_flight = max(0, self.workers[worker_id].in_flight - 1)
                self.workers[worker_id].failures += 1
            task = self.tasks[task_id]
            self.chunks[task_id] = []
            self.tasks[task_id] = replace(task, attempt=task.attempt + 1,
                                          expires_at=now + timedelta(seconds=self.lease_seconds))
            self.queue.append(task_id)
            recovered.append(task_id)
        return tuple(recovered)

    def claim(self, worker_id: str, now: datetime | None = None) -> InferenceTask | None:
        now = now or datetime.now(timezone.utc)
        self.reap(now)
        while self.queue:
            task_id = self.queue.popleft()
            if task_id in self.results or task_id in self.leases:
                continue
            task = replace(self.tasks[task_id], expires_at=now + timedelta(seconds=self.lease_seconds))
            self.tasks[task_id] = task
            self.leases[task_id] = (worker_id, task.expires_at)
            health = self.workers.get(worker_id) or self.register_worker(worker_id, now=now)
            health.in_flight += 1
            return task
        return None

    def heartbeat(self, worker_id: str, task_id: str, now: datetime | None = None) -> None:
        now = now or datetime.now(timezone.utc)
        owner, _ = self.leases[task_id]
        if owner != worker_id:
            raise ValueError("inference_worker_mismatch")
        expiry = now + timedelta(seconds=self.lease_seconds)
        self.leases[task_id] = (owner, expiry)
        self.tasks[task_id] = replace(self.tasks[task_id], expires_at=expiry)
        self.heartbeat_worker(owner, now)

    def push_chunk(self, worker_id: str, chunk: TokenChunk) -> None:
        owner, _ = self.leases[chunk.request_id]
        if owner != worker_id:
            raise ValueError("inference_worker_mismatch")
        chunks = self.chunks[chunk.request_id]
        if not any(existing.index == chunk.index for existing in chunks):
            chunks.append(chunk)
            chunks.sort(key=lambda item: item.index)

    def complete(self, worker_id: str, request_id: str, finish_reason: str = "stop",
                 compact: CompactVerifyResponse | None = None) -> InferenceResult:
        owner, _ = self.leases[request_id]
        if owner != worker_id:
            raise ValueError("inference_worker_mismatch")
        result = InferenceResult(request_id, tuple(self.chunks[request_id]), finish_reason, None, compact)
        self.results[request_id] = result
        self.leases.pop(request_id, None)
        if worker_id in self.workers:
            self.workers[worker_id].in_flight = max(0, self.workers[worker_id].in_flight - 1)
        return result

    def fail(self, worker_id: str, request_id: str, error: str) -> None:
        owner, _ = self.leases[request_id]
        if owner != worker_id:
            raise ValueError("inference_worker_mismatch")
        self.leases.pop(request_id, None)
        if worker_id in self.workers:
            self.workers[worker_id].in_flight = max(0, self.workers[worker_id].in_flight - 1)
            self.workers[worker_id].failures += 1
        self.chunks[request_id] = []
        task = self.tasks[request_id]
        self.tasks[request_id] = replace(task, attempt=task.attempt + 1)
        self.queue.append(request_id)

    def get_chunks(self, request_id: str) -> tuple[TokenChunk, ...]:
        return tuple(self.chunks.get(request_id, ()))

    def get_result(self, request_id: str) -> InferenceResult | None:
        return self.results.get(request_id)

    def complete_compact(self, worker_id: str, request_id: str,
                         response: CompactVerifyResponse) -> InferenceResult:
        return self.complete(worker_id, request_id, "stop", compact=response)
