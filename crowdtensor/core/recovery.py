"""Pure recovery decisions; execution and storage are injected by callers."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from .contracts import WorkUnit
@dataclass(frozen=True)
class RecoveryDecision:
    work_id: str; action: str
def expired(work: WorkUnit, now: datetime | None = None) -> bool:
    return (now or datetime.now(timezone.utc)) >= work.expires_at
