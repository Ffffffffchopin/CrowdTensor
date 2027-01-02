# Repository Archive

The public tree contains the current compact control plane, deterministic CPU
and local-protocol tests, examples, and release documentation. Historical
model/provider experiments are preserved in the Git history and in the local
pre-release snapshot branch `archive/pre-v03-research`; they are not part of
the active package or wheel.

## Active Tree

- `crowdtensor/core`: framework-neutral contracts, leases, lineage, and
  validation;
- `crowdtensor/transport`: outbound control and resumable artifacts;
- `crowdtensor/aggregation`: streaming `.ctpack` updates;
- `crowdtensor/backends`: lazy execution adapters;
- `crowdtensor/runtime` and `crowdtensor/inference`: host/join lifecycle,
  failover, and compact speculative decoding;
- `examples/` and `tests/`: runnable configurations and CPU gates;
- [benchmarks](benchmarks/README.md): small, offline-verifiable records for
  the current training and inference paths.

## Historical Material

The archive branch retains the former campaign, provider, model-specific,
research, UI, and legacy command surfaces. These files are not silently
imported by the active package. Reproduce an old result from its original Git
ref in a separate worktree rather than copying an old command into the active
CLI.

The source distribution includes the benchmark records with example outputs.
It does not ship checkpoints, full datasets, credentials or runtime state.
