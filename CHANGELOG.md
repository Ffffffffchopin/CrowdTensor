# Changelog

## Unreleased

- Added a real split speculative path: a local Draft proposes tokens while an
  independent outbound Target Worker performs compact O(K) verification.
- Added release-boundary checks for the public tree and documented the active
  compatibility surface separately from historical research artifacts.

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
