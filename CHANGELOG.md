# Changelog

## 0.3.0

- Published [dual-T4 training, reload and inference records](docs/benchmarks/README.md)
  with a standard-library verifier. The network experiment measures a
  simulated lockstep protocol, not a multi-host deployment.
- Added request-local KV caching for greedy decoding and block verification,
  explicit CUDA device selection, and optional NF4 inference.
- Corrected prompt masking for left-padded batches, preserved precision-sensitive
  model buffers and added bytewise PEFT export/reload checks in evaluation mode.
- Extended CPU regression coverage and made the release workflow distinguish
  final version tags from prereleases.

## 0.3.0a2

- Added framework-neutral Work Units, checkpoint lineage, leases, validation,
  and resumable chunked artifacts.
- Added TinyTorch CPU and Transformers/PEFT training adapters with streaming
  `.ctpack` aggregation and blockwise INT8 deltas.
- Added OpenAI-compatible JSON/SSE inference, proxy-engine integration,
  request failover, and compact speculative verification.
- Added 45 deterministic CPU and local-protocol tests covering restart,
  network chaos, PEFT export/reload, and split Draft/Target SSE.

This alpha is for bounded, operator-owned sessions. It does not claim
permissionless admission, production multi-host GPU throughput, semantic
poisoning resistance, or an SLA.
