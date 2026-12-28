# RFC 0002: Training-First Architecture v2

- Status: Accepted; compact control-plane implementation is active
- Date: 2026-08-11

## Context

CrowdTensor coordinates bounded, intermittent work without taking ownership of
model layers or numerical kernels. The differentiating property is durable
progress from contributors that can join and leave, not a replacement for
Transformers, PEFT, FSDP2, vLLM, or other upstream executors.

## Decision

CrowdTensor owns Work Units, capability-aware placement, checkpoint lineage,
restart and recovery, validation, contribution receipts, outbound transport,
and the user-owned host/join workflow. Upstream libraries own model execution,
kernels, optimizer semantics, and collectives.

## Active Modules

- `crowdtensor/core`: framework-neutral contracts, leases, lineage, and
  validation;
- `crowdtensor/transport`: outbound control and resumable artifact transfer;
- `crowdtensor/aggregation`: optional streaming tensor aggregation;
- `crowdtensor/backends`: lazy execution adapters;
- `crowdtensor/runtime` and `crowdtensor/inference`: lifecycle, failover, and
  compact speculative decoding;
- `crowdtensor/cli.py`: thin lazy dispatcher.

## Evidence Boundary

The active Gates 1--5B are deterministic CPU and local-protocol tests. They
cover restart, HTTP chaos, PEFT export/reload, OpenAI JSON/SSE, and split
Draft/Target verification. They do not claim production multi-host GPU
throughput, large-model quality, permissionless admission, or an SLA.

Historical model/provider experiments and old command families are retained in
Git history and the `archive/pre-v03-research` branch. They are not imported by
the active package.
