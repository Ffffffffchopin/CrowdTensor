"""Default lightweight result verification."""
from __future__ import annotations
import math
from .contracts import ResultEnvelope, VerificationResult, WorkUnit
class DefaultVerifier:
    def __init__(self, max_staleness: int = 0): self.max_staleness = max_staleness; self._seen: set[str] = set()
    def verify(self, work: WorkUnit, result: ResultEnvelope, current_step: int) -> VerificationResult:
        d = result.delta; stale = current_step - d.base_step
        if result.receipt_id in self._seen: return VerificationResult(False, "duplicate_receipt")
        if result.generation != work.generation: return VerificationResult(False, "stale_generation")
        if stale < 0 or stale > self.max_staleness: return VerificationResult(False, "max_staleness")
        if not d.is_finite or not all(math.isfinite(x) for x in (d.loss_start, d.loss_end, d.grad_norm)) or d.grad_norm < 0: return VerificationResult(False, "invalid_metrics")
        self._seen.add(result.receipt_id); return VerificationResult(True)
