# CrowdTensor 0.3.0a1

This alpha is a compact, framework-neutral control plane for bounded
collaborative training and inference over intermittent heterogeneous compute.

## Included

- outbound `host` / `join` sessions with Work Units, leases, lineage, and
  resumable artifacts;
- TinyTorch CPU and Transformers/PEFT training boundaries;
- blockwise INT8 `.ctpack` deltas and streaming aggregation;
- OpenAI-compatible JSON/SSE gateway with upstream engine proxying;
- request failover and split local-Draft / remote-Target speculative
  verification with O(K) responses;
- 45 deterministic CPU and local-protocol verification gates.

## Evidence Boundary

The release gates are bounded local CPU/protocol tests. They do not claim
production multi-host GPU throughput, large-model quality, hosted accelerator
availability, permissionless admission, or an SLA. Model weights and datasets
are not included.
