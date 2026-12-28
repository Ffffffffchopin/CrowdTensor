"""Minimal v0.1 controller state machine over the canonical contracts."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from .contracts import DataSlice, WorkUnit, ResultEnvelope, AggregatePlan, DeltaSyncConfig
from .delta_policy import make_plan
from .validation import DefaultVerifier
from .recovery import expired
@dataclass
class Lease:
    worker_id: str; work: WorkUnit; last_heartbeat: datetime
class Controller:
    def __init__(self, config: DeltaSyncConfig): self.config=config; self.leases={}; self.verifier=DefaultVerifier(config.max_staleness); self.current_step=0; self._next=0
    def issue(self, worker_id: str, *, project_id: str, checkpoint, dataset_id: str, shard_id: str, count: int, inner_steps: int, generation: int, expires_at: datetime) -> WorkUnit:
        data=DataSlice(dataset_id, "pinned", shard_id, self._next, self._next+count, str(self._next), 0); self._next += count
        work=WorkUnit(f"work-{self._next}", project_id, "elastic_delta", checkpoint, checkpoint.step, data, inner_steps, generation, expires_at); self.leases[work.work_id]=Lease(worker_id, work, datetime.now(timezone.utc)); return work
    def heartbeat(self, worker_id: str, work_id: str) -> None:
        lease=self.leases[work_id]
        if lease.worker_id != worker_id: raise ValueError("worker_mismatch")
        lease.last_heartbeat=datetime.now(timezone.utc)
    def reclaim(self, now: datetime | None = None) -> list[WorkUnit]:
        now=now or datetime.now(timezone.utc); lost=[k for k,v in self.leases.items() if expired(v.work, now)]
        return [self.leases.pop(k).work for k in lost]
    def plan(self, results: list[ResultEnvelope]) -> AggregatePlan:
        good=[]
        for result in results:
            if result.work_id not in self.leases: continue
            v=self.verifier.verify(self.leases[result.work_id].work, result, self.current_step)
            if v.accepted: good.append(result.delta)
        return make_plan(self.current_step, good, self.config)
