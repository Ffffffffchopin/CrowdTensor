"""Pure-Python admission and weighting policy; tensor math belongs elsewhere."""
from __future__ import annotations
from .v01_contracts import AggregatePlan, DeltaArtifact, DeltaSyncConfig

def make_plan(current_step: int, updates: list[DeltaArtifact], config: DeltaSyncConfig) -> AggregatePlan:
    accepted, rejected, weights = [], [], []
    for item in updates:
        stale = current_step - item.base_step
        if stale < 0: rejected.append((item.artifact.artifact_id, "future_base_step")); continue
        if stale > config.max_staleness: rejected.append((item.artifact.artifact_id, "max_staleness")); continue
        if item.tokens_processed < config.min_tokens: rejected.append((item.artifact.artifact_id, "min_tokens")); continue
        if not item.is_finite or item.grad_norm < 0: rejected.append((item.artifact.artifact_id, "invalid_metrics")); continue
        weight = max(0.0, float(item.tokens_processed) * (config.staleness_decay ** stale))
        if weight == 0: rejected.append((item.artifact.artifact_id, "zero_weight")); continue
        accepted.append(item); weights.append(weight)
    return AggregatePlan(current_step, tuple(accepted), tuple(rejected), tuple(weights))

