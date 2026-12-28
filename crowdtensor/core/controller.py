"""Framework-neutral controller state machine for elastic work units."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .contracts import AggregatePlan, DataSlice, DeltaSyncConfig, ResultEnvelope, WorkUnit
from .delta_policy import make_plan
from .recovery import expired
from .validation import DefaultVerifier


@dataclass
class Lease:
    worker_id: str
    work: WorkUnit
    last_heartbeat: datetime


class Controller:
    def __init__(self, config: DeltaSyncConfig, lease_seconds: int = 300):
        self.config = config
        self.lease_seconds = lease_seconds
        self.leases: dict[str, Lease] = {}
        self._requeue: list[WorkUnit] = []
        self.verifier = DefaultVerifier(config.max_staleness)
        self.current_step = 0
        self._next = 0

    def issue(self, worker_id: str, *, project_id: str, checkpoint, dataset_id: str,
              shard_id: str, count: int, inner_steps: int, generation: int,
              expires_at: datetime) -> WorkUnit:
        if self._requeue:
            work = replace(self._requeue.pop(0), expires_at=expires_at)
            self.leases[work.work_id] = Lease(worker_id, work, datetime.now(timezone.utc))
            return work
        data = DataSlice(dataset_id, "pinned", shard_id, self._next,
                         self._next + count, str(self._next), 0)
        self._next += count
        work = WorkUnit(f"work-{self._next}", project_id, "elastic_delta", checkpoint,
                        checkpoint.step, data, inner_steps, generation, expires_at)
        self.leases[work.work_id] = Lease(worker_id, work, datetime.now(timezone.utc))
        return work

    def claim(self, worker_id: str, checkpoint, *, project_id="p", count=32,
              inner_steps=2, generation=0, now=None):
        now = now or datetime.now(timezone.utc)
        return self.issue(worker_id, project_id=project_id, checkpoint=checkpoint,
                          dataset_id="synthetic", shard_id="train", count=count,
                          inner_steps=inner_steps, generation=generation,
                          expires_at=now + timedelta(seconds=self.lease_seconds))

    def heartbeat(self, worker_id: str, work_id: str, now: datetime | None = None) -> None:
        lease = self.leases[work_id]
        if lease.worker_id != worker_id:
            raise ValueError("worker_mismatch")
        now = now or datetime.now(timezone.utc)
        lease.last_heartbeat = now
        lease.work = replace(lease.work,
                             expires_at=now + timedelta(seconds=self.lease_seconds))

    def reclaim(self, now: datetime | None = None) -> list[WorkUnit]:
        now = now or datetime.now(timezone.utc)
        lost = [key for key, value in self.leases.items() if expired(value.work, now)]
        recovered = [self.leases.pop(key).work for key in lost]
        self._requeue.extend(recovered)
        return recovered

    def plan(self, results: list[ResultEnvelope]) -> AggregatePlan:
        good = []
        for result in results:
            if result.work_id not in self.leases:
                continue
            verification = self.verifier.verify(self.leases[result.work_id].work,
                                                result, self.current_step)
            if verification.accepted:
                good.append(result.delta)
        return make_plan(self.current_step, good, self.config)

    def save_state(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {'current_step': self.current_step, 'next': self._next,
                   'receipts': sorted(self.verifier._seen)}
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(payload, sort_keys=True))
        os.replace(temporary, path)

    @classmethod
    def load_state(cls, path, config):
        data = json.loads(Path(path).read_text())
        controller = cls(config)
        controller.current_step = data['current_step']
        controller._next = data['next']
        controller.verifier._seen = set(data.get('receipts', []))
        return controller
