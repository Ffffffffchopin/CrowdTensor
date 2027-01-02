# CrowdTensor 0.3.0

This release includes the first [auditable dual-T4 results](https://github.com/Ffffffffchopin/CrowdTensor/blob/v0.3.0/docs/benchmarks/README.md)
for collaborative LoRA training and split speculative inference.

## Included

- outbound `host` / `join` sessions with Work Units, leases, lineage, and
  resumable artifacts;
- TinyTorch CPU and Transformers/PEFT training, including left-padding-aware
  prompt masks and strict LoRA checkpoint/export comparisons;
- blockwise INT8 `.ctpack` deltas and streaming aggregation;
- OpenAI-compatible JSON/SSE gateway with upstream engine proxying;
- request failover, optional NF4 targets and KV-cached greedy split
  verification with O(K) result bodies;
- 60 CPU and offline evidence checks, including a standalone verifier:
  `python -I -S tests/test_benchmark_evidence.py` from the source root.

## Evidence Boundary

Training took 72.22 seconds on two T4s with INT8 updates versus 114.13 seconds
on one T4 for centralized training. The base scored highest on GSM8K. The
historical reload discrepancy is unresolved; a separate control reloaded
exactly. The 7B NF4 inference run matched all 320 greedy target tokens and
improved throughput 1.972x over per-token lockstep at 150 ms simulated RTT.
This is not a comparison with uninterrupted server-side streaming. Both GPU
runs used a single host. Model weights and full datasets are not included.
