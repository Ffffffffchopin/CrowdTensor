"""Framework-neutral contracts for the v0.1 elastic delta protocol."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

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

