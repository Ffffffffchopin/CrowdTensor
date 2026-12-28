"""Framework-neutral contracts for the v0.1 elastic delta protocol."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Mapping, Protocol

Codec = Literal["raw_fp32", "raw_fp16", "int8_blockwise"]
Algorithm = Literal["fedavg", "diloco_nesterov", "decoupled_diloco"]

@dataclass(frozen=True)
class DataSlice:
    dataset_id: str; revision: str; shard_id: str; start: int; end: int; cursor: str; seed: int
    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start: raise ValueError("invalid_data_slice")

@dataclass(frozen=True)
class ArtifactRef:
    artifact_id: str; uri: str; byte_length: int; sha256: str; codec: Codec; chunk_size: int; total_chunks: int

@dataclass(frozen=True)
class CheckpointRef:
    checkpoint_id: str; step: int; artifact: ArtifactRef; parent_id: str | None = None; outer_state_artifact: ArtifactRef | None = None

@dataclass(frozen=True)
class WorkUnit:
    work_id: str; project_id: str; mode: str; base_checkpoint: CheckpointRef; base_step: int
    data_slice: DataSlice; inner_steps: int; generation: int; expires_at: datetime
    def __post_init__(self) -> None:
        if self.base_step != self.base_checkpoint.step or self.inner_steps <= 0: raise ValueError("invalid_work_unit")

@dataclass(frozen=True)
class DeltaArtifact:
    artifact: ArtifactRef; base_step: int; target_step: int; tokens_processed: int; samples_processed: int
    loss_start: float; loss_end: float; grad_norm: float; is_finite: bool

@dataclass(frozen=True)
class DeltaSyncConfig:
    algorithm: Algorithm = "fedavg"; outer_lr: float = 1.0; outer_momentum: float = 0.0
    max_staleness: int = 0; staleness_decay: float = 1.0; min_tokens: int = 1
    def __post_init__(self) -> None:
        if self.outer_lr <= 0 or self.outer_momentum < 0 or not 0 <= self.staleness_decay <= 1: raise ValueError("invalid_delta_config")

@dataclass(frozen=True)
class AggregatePlan:
    base_step: int; accepted: tuple[DeltaArtifact, ...]; rejected: tuple[tuple[str, str], ...]; weights: tuple[float, ...]

@dataclass(frozen=True)
class ModelSpec:
    model_id: str; revision: str; architecture: str = "unknown"
    metadata: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class ComputeIsland:
    island_id: str; runtime: str; capabilities: Mapping[str, Any]; topology_id: str = "local"

@dataclass(frozen=True)
class TokenChunk:
    request_id: str; index: int; token_ids: tuple[int, ...]; text: str | None = None; finish_reason: str | None = None

@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    model: str
    messages: tuple[Mapping[str, str], ...]
    max_tokens: int = 16
    temperature: float = 0.0
    stream: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class InferenceTask:
    task_id: str
    request: InferenceRequest
    created_at: datetime
    expires_at: datetime
    attempt: int = 0

@dataclass(frozen=True)
class CompactVerifyResponse:
    """Wire-safe target response; it never contains a vocabulary matrix."""
    accepted_token_ids: tuple[int, ...]
    accepted_count: int
    bonus_token_id: int | None
    rejected_at: int | None = None

@dataclass(frozen=True)
class InferenceResult:
    request_id: str
    chunks: tuple[TokenChunk, ...] = ()
    finish_reason: str = "stop"
    error: str | None = None
    compact: CompactVerifyResponse | None = None

@dataclass(frozen=True)
class DraftProposal:
    token_ids: tuple[int, ...]
    probabilities: tuple[tuple[float, ...], ...]

@dataclass(frozen=True)
class VerifyResponse:
    probabilities: tuple[tuple[float, ...], ...]
    accepted_tokens: int
    next_token_id: int | None = None

@dataclass(frozen=True)
class ResultEnvelope:
    work_id: str; delta: DeltaArtifact; generation: int; receipt_id: str

@dataclass(frozen=True)
class VerificationResult:
    accepted: bool; reason: str = "ok"

class VerifierHook(Protocol):
    def verify(self, work: WorkUnit, result: ResultEnvelope, current_step: int) -> VerificationResult: ...

